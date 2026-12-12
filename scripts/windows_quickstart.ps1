#requires -Version 5.1
<#
.SYNOPSIS
  Bootstrap and launch XIONA locally on Windows (Windows PowerShell 5.1+ / PowerShell 7+).
.DESCRIPTION
  - Bypasses a broken `py` launcher (stale registry path) by testing real python.exe binaries.
  - If no 64-bit Python 3.10-3.13 is usable, downloads the official CPython installer from
    python.org over HTTPS and installs it per-user under %LOCALAPPDATA% (no admin required).
  - Creates .venv, installs core + FAISS + PDF extras and the prebuilt win_amd64 llama-cpp wheel
    (--only-binary so no MSVC C++ build tools are required).
  - Builds apps/web/dist with npm.cmd (immune to PowerShell npm.ps1 ExecutionPolicy blocks).
  - Ensures .env, downloads Qwen2.5-0.5B Q4_K_M only with consent (SHA-256 verified), then serves
    http://127.0.0.1:<Port>/ unless -NoServe is passed.
.EXAMPLE
  powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\windows_quickstart.ps1 -WithTraining
#>
[CmdletBinding()]
param(
  [string]$ProjectRoot = $(if ($PSScriptRoot) { Split-Path -Parent $PSScriptRoot } else { (Get-Location).Path }),
  [switch]$WithTraining,
  [switch]$RebuildWeb,
  [switch]$NoModelDownload,
  [switch]$ConfirmOnline,
  [switch]$NoServe,
  [string]$PythonVersion = '3.13.17',
  [string]$ModelId = 'qwen2.5-0.5b-instruct-q4_k_m',
  [string]$LlamaCppSpec = 'llama-cpp-python',
  [switch]$SkipDependencyInstall,
  [int]$Port = 8420
)

$ErrorActionPreference = 'Stop'

function Write-Step([string]$Message) {
  Write-Host ""
  Write-Host "==> $Message" -ForegroundColor Cyan
}

function Assert-LastExit([string]$Step) {
  $code = $LASTEXITCODE
  if ($code -ne 0) {
    throw "$Step failed with exit code $code. Fix this step before continuing."
  }
}

function Invoke-NativeCapture {
  <#
    Runs a native executable without Windows PowerShell 5.1 turning its first stderr line
    into a terminating NativeCommandError under $ErrorActionPreference='Stop' (which `2>$null`
    triggers while discarding the rest of a Python traceback). Stdout and stderr stay separate
    so JSON on stdout is never mixed with warnings/tracebacks on stderr.
  #>
  param(
    [Parameter(Mandatory = $true)][string]$FilePath,
    [string[]]$Arguments = @()
  )
  $errFile = [IO.Path]::GetTempFileName()
  $ErrorActionPreference = 'Continue'  # Function-scoped: caller's 'Stop' remains untouched.
  $global:LASTEXITCODE = 1
  $stdout = @(& $FilePath @Arguments 2>$errFile)
  $exitCode = $LASTEXITCODE
  $stderr = ''
  if (Test-Path -LiteralPath $errFile) {
    # No -Encoding override: PS 5.1 redirection writes UTF-16LE (BOM), pwsh 7 writes UTF-8.
    $rawErr = Get-Content -LiteralPath $errFile -Raw -ErrorAction SilentlyContinue
    if ($null -ne $rawErr) { $stderr = [string]$rawErr }
  }
  Remove-Item -LiteralPath $errFile -Force -ErrorAction SilentlyContinue
  [pscustomobject]@{
    ExitCode = [int]$exitCode
    StdOut   = ($stdout -join [Environment]::NewLine)
    StdErr   = $stderr.Trim()
  }
}

function Invoke-PythonProbe {
  <#
    Windows PowerShell 5.1 legacy native argument passing strips embedded double quotes
    inside `python -c "<multi-line code>"` (turning f"..." into f... -> SyntaxError).
    Writing probe code to a temporary .py file avoids argv quote mangling entirely.
  #>
  param(
    [Parameter(Mandatory = $true)][string]$PythonExe,
    [Parameter(Mandatory = $true)][string]$Code
  )
  $tmpBase = [IO.Path]::GetTempFileName()
  $tmpPy = [IO.Path]::ChangeExtension($tmpBase, '.py')
  Move-Item -LiteralPath $tmpBase -Destination $tmpPy -Force
  try {
    [IO.File]::WriteAllText($tmpPy, $Code, (New-Object System.Text.UTF8Encoding($false)))
    return (Invoke-NativeCapture -FilePath $PythonExe -Arguments @('-X', 'utf8', $tmpPy))
  } finally {
    Remove-Item -LiteralPath $tmpPy -Force -ErrorAction SilentlyContinue
  }
}

function Test-NativeCrashExit([int]$Code) {
  # Windows fatal NTSTATUS codes (e.g. 0xC000001D illegal instruction = -1073741795,
  # 0xC0000005 access violation = -1073741819) are negative int32; Python exceptions exit 1/2.
  if ($Code -lt 0) { return $true }
  return (@(132, 134, 136, 138, 139) -contains $Code)  # POSIX 128 + SIGILL/SIGABRT/SIGFPE/SIGBUS/SIGSEGV
}

function Test-WorkingPython([string]$Exe) {
  $ErrorActionPreference = 'Continue'  # Function-scoped: native stderr must never abort probing.
  if (-not $Exe -or -not (Test-Path -LiteralPath $Exe -PathType Leaf)) { return $false }
  if ($Exe -match '\\WindowsApps\\') { return $false }  # Microsoft Store alias stub
  $probe = "import sys,struct; sys.exit(0 if (3,10) <= sys.version_info[:2] <= (3,13) and struct.calcsize('P') == 8 else 1)"
  $global:LASTEXITCODE = 1
  & $Exe -c $probe 2>$null | Out-Null
  return ($LASTEXITCODE -eq 0)
}

function Get-PythonCandidates {
  # Pure string path combine: Join-Path throws DriveNotFoundException under EAP='Stop' when D: is absent.
  $roots = @()
  if ($env:LOCALAPPDATA) { $roots += [IO.Path]::Combine($env:LOCALAPPDATA, 'Programs\Python') }
  if ($env:ProgramFiles) { $roots += $env:ProgramFiles }
  $roots += @('C:\Program Files', 'C:\', 'D:\')
  $list = @()
  foreach ($ver in @('Python313', 'Python312', 'Python311', 'Python310')) {
    foreach ($r in $roots) {
      if ($r) { $list += [IO.Path]::Combine($r, "$ver\python.exe") }
    }
  }
  if ($env:USERPROFILE) {
    $list += @(
      [IO.Path]::Combine($env:USERPROFILE, 'miniconda3\python.exe'),
      [IO.Path]::Combine($env:USERPROFILE, 'anaconda3\python.exe')
    )
  }
  if ($env:SystemRoot) {
    $whereExe = Join-Path $env:SystemRoot 'System32\where.exe'
    if (Test-Path -LiteralPath $whereExe) {
      $found = Invoke-NativeCapture -FilePath $whereExe -Arguments @('python')
      if ($found.ExitCode -eq 0 -and $found.StdOut) {
        $list += @($found.StdOut -split '\r?\n' | Where-Object { $_ })
      }
    }
  }
  return $list | Where-Object { $_ } | Select-Object -Unique
}

function Find-WorkingPython {
  foreach ($candidate in (Get-PythonCandidates)) {
    if (Test-WorkingPython $candidate) { return $candidate }
  }
  return $null
}

function Install-OfficialPythonPerUser([string]$Version) {
  $parts = $Version.Split('.')
  if ($parts.Count -ne 3) { throw "PythonVersion must look like 3.13.17 (got '$Version')." }
  $tag = $parts[0] + $parts[1]
  $url = "https://www.python.org/ftp/python/$Version/python-$Version-amd64.exe"
  $installer = Join-Path $env:TEMP "python-$Version-amd64.exe"
  $targetDir = Join-Path $env:LOCALAPPDATA "Programs\Python\Python$tag"

  Write-Step "No usable Python found; downloading official CPython $Version (x64) from python.org"
  [Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12
  $curlExe = Join-Path $env:SystemRoot 'System32\curl.exe'
  if (Test-Path -LiteralPath $curlExe) {
    & $curlExe -fL --retry 3 -o $installer $url
    Assert-LastExit 'Python installer download (curl.exe)'
  } else {
    Invoke-WebRequest -UseBasicParsing -Uri $url -OutFile $installer
  }
  if ((Get-Item -LiteralPath $installer).Length -lt 20MB) {
    throw "Downloaded Python installer looks truncated: $installer"
  }

  Write-Step "Installing CPython $Version per-user into $targetDir (no admin needed)"
  $argLine = "/quiet InstallAllUsers=0 TargetDir=`"$targetDir`" AssociateFiles=0 PrependPath=0 Shortcuts=0 Include_doc=0 Include_debug=0 Include_launcher=0 Include_pip=1 Include_tcltk=0 Include_test=0 SimpleInstall=1"
  $proc = Start-Process -FilePath $installer -ArgumentList $argLine -Wait -PassThru
  $targetExe = Join-Path $targetDir 'python.exe'
  if ($proc.ExitCode -ne 0 -and -not (Test-WorkingPython $targetExe)) {
    throw "Python installer exited with code $($proc.ExitCode). Log: ${env:TEMP}\Python $($parts[0]).$($parts[1])*.log"
  }
  if (Test-WorkingPython $targetExe) { return $targetExe }
  return (Find-WorkingPython)
}

Set-Location -LiteralPath $ProjectRoot
if (-not (Test-Path -LiteralPath '.\pyproject.toml') -or -not (Test-Path -LiteralPath '.\configs\profiles.yaml')) {
  throw "Run from the XIONA repository root (pyproject.toml + configs\profiles.yaml required). Current: $ProjectRoot"
}
Remove-Item Env:PYTHONHOME, Env:PYTHONPATH, Env:VIRTUAL_ENV -ErrorAction SilentlyContinue

Write-Step 'Locating a working 64-bit Python 3.10-3.13 (bypassing broken py launcher)'
$PyExe = Find-WorkingPython
if (-not $PyExe) {
  $PyExe = Install-OfficialPythonPerUser $PythonVersion
}
if (-not (Test-WorkingPython $PyExe)) {
  throw 'Still no working 64-bit Python 3.10-3.13 after install.'
}
& $PyExe -c "import sys,struct; print('Using:', sys.executable); print('Python:', sys.version.split()[0], struct.calcsize('P')*8, 'bit')"
Assert-LastExit 'Python version probe'

Write-Step 'Preparing .venv'
$venvDir = Join-Path $ProjectRoot '.venv'
$vpy = Join-Path $venvDir 'Scripts\python.exe'
$xiona = Join-Path $venvDir 'Scripts\xiona.exe'
if ((Test-Path -LiteralPath $vpy) -and -not (Test-WorkingPython $vpy)) {
  Remove-Item -LiteralPath $venvDir -Recurse -Force
} elseif ((Test-Path -LiteralPath $venvDir) -and -not (Test-Path -LiteralPath $vpy)) {
  Remove-Item -LiteralPath $venvDir -Recurse -Force
}
if (-not (Test-Path -LiteralPath $vpy)) {
  & $PyExe -m venv $venvDir
  Assert-LastExit 'python -m venv'
}
if (-not (Test-Path -LiteralPath $vpy -PathType Leaf)) {
  throw "venv was not created at $vpy"
}

if ($SkipDependencyInstall) {
  if (-not (Test-Path -LiteralPath $xiona -PathType Leaf)) {
    throw "-SkipDependencyInstall requires an already-provisioned .venv ($xiona missing). Run without this switch first."
  }
  Write-Step 'Skipping pip dependency installation (-SkipDependencyInstall); using existing .venv as-is'
  if ($WithTraining) { Write-Host 'Note: -WithTraining pip installs are skipped under -SkipDependencyInstall.' -ForegroundColor Yellow }
} else {
  Write-Step 'Installing XIONA runtime (core + FAISS vectors + PDF docs)'
  & $vpy -m pip install --upgrade --retries 8 --timeout 60 pip setuptools wheel
  Assert-LastExit 'pip upgrade'
  & $vpy -m pip install --retries 8 --timeout 60 -e '.[vectors,docs]'
  Assert-LastExit 'pip install -e .[vectors,docs]'

  Write-Step "Installing llama-cpp-python wheel ($LlamaCppSpec; prebuilt by default, or pass -LlamaCppSpec <local .whl>)"
  & $vpy -m pip install --retries 8 --timeout 60 --only-binary=:all: $LlamaCppSpec --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu
  Assert-LastExit 'llama-cpp-python wheel install'

  if ($WithTraining) {
    Write-Step 'Installing CPU PyTorch + native NN / ONNX extras (-WithTraining)'
    & $vpy -m pip install --retries 8 --timeout 60 torch --index-url https://download.pytorch.org/whl/cpu
    Assert-LastExit 'torch CPU install'
    & $vpy -m pip install --retries 8 --timeout 60 -e '.[nn,onnx]'
    Assert-LastExit 'pip install -e .[nn,onnx]'
  }
}

Write-Step 'Checking native CPU/DLL compatibility (NumPy, FAISS, llama-cpp)'
# NumPy >=2.4 official x86_64 wheels require x86-64-v2 (SSE4.2/POPCNT). Older CPUs and VMs
# exposing generic models (qemu64/kvm64) fail at `import numpy` with a RuntimeError; NumPy
# 2.3.x wheels keep the SSE3 baseline and work with faiss-cpu 1.16.x.
$npCode = 'import numpy; print(numpy.__version__)'
$npProbe = Invoke-PythonProbe -PythonExe $vpy -Code $npCode
if ($npProbe.ExitCode -ne 0 -and (($npProbe.StdOut + "`n" + $npProbe.StdErr) -match "X86_V2|baseline optimizations|doesn't support")) {
  Write-Host 'This CPU/VM does not expose x86-64-v2 (SSE4.2/POPCNT) required by NumPy >=2.4.' -ForegroundColor Yellow
  Write-Host 'Installing NumPy <2.4 (2.3.x wheel with SSE3 baseline)...' -ForegroundColor Yellow
  & $vpy -m pip install --only-binary=:all: 'numpy<2.4'
  Assert-LastExit 'numpy<2.4 install for pre-x86-64-v2 CPU/VM'
  $npProbe = Invoke-PythonProbe -PythonExe $vpy -Code $npCode
}
if ($npProbe.ExitCode -ne 0) {
  if ($npProbe.StdOut) { Write-Host $npProbe.StdOut }
  if ($npProbe.StdErr) { Write-Host $npProbe.StdErr -ForegroundColor Red }
  throw "import numpy failed (exit code $($npProbe.ExitCode)). See output above."
}
Write-Host "NumPy $($npProbe.StdOut.Trim()) import OK"

# Probe native extensions in a subprocess: STATUS_ILLEGAL_INSTRUCTION (0xC000001D) kills the
# process and cannot be caught by Python try/except, so detect it here before serving/downloading.
$faissCode = @'
import sys
try:
    import faiss
    faiss.IndexIDMap2(faiss.IndexFlatIP(8))
except (ImportError, OSError) as exc:
    print(f"FAISS unavailable ({type(exc).__name__}: {exc}); XIONA will use exact NumPy index.")
    sys.exit(0)
print("FAISS native index OK")
'@
$faissProbe = Invoke-PythonProbe -PythonExe $vpy -Code $faissCode
if (Test-NativeCrashExit $faissProbe.ExitCode) {
  Write-Host "faiss-cpu crashed natively (exit $($faissProbe.ExitCode)); removing it so XIONA uses its exact NumPy index." -ForegroundColor Yellow
  if ($faissProbe.StdErr) { Write-Host $faissProbe.StdErr -ForegroundColor DarkYellow }
  & $vpy -m pip uninstall -y faiss-cpu
  Assert-LastExit 'faiss-cpu uninstall after native crash'
} elseif ($faissProbe.ExitCode -ne 0) {
  if ($faissProbe.StdOut) { Write-Host $faissProbe.StdOut }
  if ($faissProbe.StdErr) { Write-Host $faissProbe.StdErr -ForegroundColor Red }
  throw "FAISS probe raised a Python error (exit $($faissProbe.ExitCode)); no packages were removed. See output above."
} elseif ($faissProbe.StdOut) {
  Write-Host $faissProbe.StdOut.Trim()
}

$llamaCode = @'
import sys
try:
    import llama_cpp
    init = getattr(llama_cpp, "llama_backend_init", None)
    if init is not None:
        init()
except (ImportError, OSError) as exc:
    print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
    sys.exit(2)
print("llama-cpp native backend OK")
'@
$llamaProbe = Invoke-PythonProbe -PythonExe $vpy -Code $llamaCode
if ($llamaProbe.ExitCode -ne 0) {
  if ($llamaProbe.StdOut) { Write-Host $llamaProbe.StdOut }
  if ($llamaProbe.StdErr) { Write-Host $llamaProbe.StdErr -ForegroundColor Red }
  $illegalInsn = (Test-NativeCrashExit $llamaProbe.ExitCode) -or ($llamaProbe.StdErr -match '(?i)-1073741795|0xc000001d|illegal instruction')
  if ($illegalInsn) {
    $cpuName = ''
    try { $cpuName = [string](Get-CimInstance Win32_Processor -ErrorAction SilentlyContinue | Select-Object -First 1 -ExpandProperty Name) } catch {}
    Write-Host "llama-cpp hit STATUS_ILLEGAL_INSTRUCTION (0xC000001D) on CPU: $cpuName" -ForegroundColor Yellow
    Write-Host 'This is NOT a missing VC++ Redistributable: prebuilt abetlen win_amd64 wheels contain AVX2/FMA/SSE4.2 code that pre-Nehalem/Core2 CPUs (and qemu64/kvm64 VMs) cannot execute.' -ForegroundColor Yellow
    Write-Host 'Fix for VM: expose host / x86-64-v2 CPU flags and cold-restart. Fix for older physical CPU: with MSVC C++ Build Tools installed, run scripts\windows_build_llama_noavx.ps1 once (builds with GGML_NATIVE/SSE42/AVX/AVX_VNNI/AVX2/AVX512/FMA/F16C/BMI2=OFF into .\wheelhouse and verifies native load), then rerun quickstart with -LlamaCppSpec <path-to.whl> (see docs/INSTALL_FA.md).' -ForegroundColor Yellow
  } elseif ($llamaProbe.ExitCode -eq 2) {
    Write-Host 'llama-cpp DLL failed to load (missing dependency, e.g. WinError 126). Install/repair Microsoft Visual C++ x64 Redistributable: winget install -e --id Microsoft.VCRedist.2015+.x64' -ForegroundColor Yellow
  }
  throw "llama-cpp native check failed (exit code $($llamaProbe.ExitCode)) before model download."
}
Write-Host $llamaProbe.StdOut.Trim()

$webDistIndex = Join-Path $ProjectRoot 'apps\web\dist\index.html'
if ($RebuildWeb -or -not (Test-Path -LiteralPath $webDistIndex -PathType Leaf)) {
  Write-Step 'Building Web UI with npm.cmd (bypasses npm.ps1 ExecutionPolicy block)'
  $npmCmd = (Get-Command 'npm.cmd' -ErrorAction SilentlyContinue).Source
  if (-not $npmCmd -and (Test-Path -LiteralPath "$env:ProgramFiles\nodejs\npm.cmd")) {
    $npmCmd = "$env:ProgramFiles\nodejs\npm.cmd"
  }
  if (-not $npmCmd) {
    throw 'Node.js >= 18 (npm.cmd) not found. Install Node LTS: winget install -e --id OpenJS.NodeJS.LTS ; reopen PowerShell and rerun.'
  }
  Push-Location (Join-Path $ProjectRoot 'apps\web')
  try {
    & $npmCmd ci
    Assert-LastExit 'npm ci'
    & $npmCmd run build
    Assert-LastExit 'npm run build'
  } finally {
    Pop-Location
  }
}
if (-not (Test-Path -LiteralPath $webDistIndex -PathType Leaf)) {
  throw "Web UI build output missing: $webDistIndex"
}

if (-not (Test-Path -LiteralPath '.\.env') -and (Test-Path -LiteralPath '.\.env.example')) {
  Copy-Item -LiteralPath '.\.env.example' -Destination '.\.env'
  Write-Host 'Created .env from .env.example'
}

Write-Step 'Checking local models'
$hadPio = Test-Path Env:\PYTHONIOENCODING
$oldPio = $env:PYTHONIOENCODING
$env:PYTHONIOENCODING = 'utf-8'
try {
  $modelProbe = Invoke-NativeCapture -FilePath $xiona -Arguments @('models', 'list')
} finally {
  if ($hadPio) { $env:PYTHONIOENCODING = $oldPio } else { Remove-Item Env:\PYTHONIOENCODING -ErrorAction SilentlyContinue }
}
$installedAny = @()
$installedTarget = $false
$models = $null
$parseError = $null
if ($modelProbe.ExitCode -eq 0 -and -not [string]::IsNullOrWhiteSpace($modelProbe.StdOut)) {
  try {
    $models = @($modelProbe.StdOut | ConvertFrom-Json)
    $installedAny = @($models | Where-Object { $_.installed })
    $installedTarget = @($models | Where-Object { $_.id -eq $ModelId -and $_.installed }).Count -gt 0
  } catch {
    $parseError = $_.Exception.Message
  }
}
if ($modelProbe.ExitCode -ne 0 -or $null -eq $models) {
  Write-Host 'xiona models list failed; full unmasked output below (existing .venv and Web UI were kept):' -ForegroundColor Red
  if ($modelProbe.StdOut) { Write-Host $modelProbe.StdOut }
  if ($modelProbe.StdErr) { Write-Host $modelProbe.StdErr -ForegroundColor Red }
  if ($parseError) { Write-Host "JSON parse error: $parseError" -ForegroundColor Red }
  throw "xiona models list failed (exit code $($modelProbe.ExitCode)). Fix the Python error shown above, then rerun with -NoModelDownload or resume via .venv\Scripts\xiona.exe."
}
if ($modelProbe.StdErr) {
  Write-Host 'xiona models list reported non-fatal stderr:' -ForegroundColor Yellow
  Write-Host $modelProbe.StdErr -ForegroundColor DarkYellow
}
if ($installedTarget) {
  Write-Host "Model already installed: $ModelId"
} elseif ($installedAny.Count -gt 0) {
  Write-Host ("Installed model(s) present: " + (($installedAny | ForEach-Object { $_.id }) -join ', '))
} elseif (-not $NoModelDownload) {
  $ok = $ConfirmOnline
  if (-not $ok) {
    $answer = Read-Host "No model installed. Download $ModelId (~491 MB from Hugging Face, SHA-256 verified)? [Y/n]"
    $ok = ([string]::IsNullOrWhiteSpace($answer) -or $answer -match '^(?i)y(es)?$')
  }
  if ($ok) {
    $env:XIONA_NETWORK_MODE = 'allow_updates'
    try {
      & $xiona models download $ModelId --confirm-online
      Assert-LastExit 'model download'
    } finally {
      Remove-Item Env:\XIONA_NETWORK_MODE -ErrorAction SilentlyContinue
    }
  } else {
    Write-Host 'Skipped online download. Register a local GGUF later: .\.venv\Scripts\xiona.exe models register <path-to-model.gguf>'
  }
}

$url = "http://127.0.0.1:$Port/"
if ($NoServe) {
  Write-Step "Setup complete. Start later with: .\.venv\Scripts\xiona.exe serve --host 127.0.0.1 --port $Port  ->  $url"
  return
}

Write-Step "Starting XIONA at $url  (keep this window open; Ctrl+C to stop)"
& $xiona serve --host 127.0.0.1 --port $Port
Assert-LastExit 'xiona serve'
