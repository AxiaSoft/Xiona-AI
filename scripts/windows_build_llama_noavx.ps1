#requires -Version 5.1
<#
.SYNOPSIS
  Build (and install) a pre-SSE4.2 / non-AVX llama-cpp-python wheel on Windows for older CPUs
  such as Intel Core2 Quad Q9650 where prebuilt win_amd64 wheels fail with 0xC000001D.
.DESCRIPTION
  Prebuilt abetlen win_amd64 wheels compile AVX2/FMA/SSE4.2 into ggml-cpu/llama DLLs. This helper:
    1. Locates an installed MSVC x64 C++ toolchain via vswhere (never installs multi-GB VS silently).
    2. Imports VsDevCmd.bat (-arch=amd64) environment and adds VS-bundled CMake/Ninja if present.
    3. Installs only missing build helpers (scikit-build-core/pathspec, and cmake/ninja if absent).
       With -FetchWithCurl, downloads pinned PyPI artifacts via Windows curl.exe (Schannel) and
       verifies every file against its PyPI-published SHA-256 before any --no-index install.
    4. Builds llama-cpp-python with GGML_NATIVE/SSE42/AVX/AVX_VNNI/AVX2/AVX512/FMA/F16C/BMI2=OFF.
    5. Unless -NoInstall is passed, installs the built wheel into .venv (offline --no-deps when all
       runtime deps already exist) and runs a real native probe via a temporary .py file.
.EXAMPLE
  powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\windows_build_llama_noavx.ps1
.EXAMPLE
  # When Python/OpenSSL pip fails with SSL: RECORD_LAYER_FAILURE but Windows curl.exe reaches PyPI:
  powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\windows_build_llama_noavx.ps1 -FetchWithCurl
#>
[CmdletBinding()]
param(
  [string]$ProjectRoot = $(if ($PSScriptRoot) { Split-Path -Parent $PSScriptRoot } else { (Get-Location).Path }),
  [string]$LlamaVersion = '0.3.38',
  [int]$Jobs = 4,
  [switch]$NoInstall,
  [switch]$FetchWithCurl,
  [string]$SdistPath = ''
)

$ErrorActionPreference = 'Stop'

function Write-Step([string]$Message) {
  Write-Host ""
  Write-Host "==> $Message" -ForegroundColor Cyan
}

function Assert-LastExit([string]$Step) {
  $code = $LASTEXITCODE
  if ($code -ne 0) { throw "$Step failed with exit code $code." }
}

function Invoke-NativeCapture {
  param([Parameter(Mandatory = $true)][string]$FilePath, [string[]]$Arguments = @())
  $errFile = [IO.Path]::GetTempFileName()
  $ErrorActionPreference = 'Continue'  # Function-scoped: PS 5.1 native stderr must not abort capture.
  $global:LASTEXITCODE = 1
  $stdout = @(& $FilePath @Arguments 2>$errFile)
  $exitCode = $LASTEXITCODE
  $stderr = ''
  if (Test-Path -LiteralPath $errFile) {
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
  param([Parameter(Mandatory = $true)][string]$PythonExe, [Parameter(Mandatory = $true)][string]$Code)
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

function Find-SystemTool([string]$WindowsSystem32Name, [string]$GenericName) {
  if ($env:SystemRoot) {
    $p = Join-Path $env:SystemRoot "System32\$WindowsSystem32Name"
    if (Test-Path -LiteralPath $p -PathType Leaf) { return $p }
  }
  $c = Get-Command $WindowsSystem32Name -ErrorAction SilentlyContinue
  if (-not $c) { $c = Get-Command $GenericName -ErrorAction SilentlyContinue }
  if ($c) { return $c.Source }
  return $null
}

function Receive-PinnedFile {
  param(
    [Parameter(Mandatory = $true)][hashtable]$Item,
    [Parameter(Mandatory = $true)][string]$DestDir,
    [Parameter(Mandatory = $true)][string]$CurlExe
  )
  New-Item -ItemType Directory -Path $DestDir -Force | Out-Null
  $dest = Join-Path $DestDir $Item.Name
  if (Test-Path -LiteralPath $dest -PathType Leaf) {
    $existing = (Get-FileHash -LiteralPath $dest -Algorithm SHA256).Hash.ToLowerInvariant()
    if ($existing -eq $Item.Sha256.ToLowerInvariant()) {
      Write-Host "Reusing SHA-256 verified file: $($Item.Name)"
      return $dest
    }
    Write-Host "Discarding corrupt/mismatched cached file: $($Item.Name)" -ForegroundColor Yellow
    Remove-Item -LiteralPath $dest -Force
  }
  $part = "$dest.part"
  Remove-Item -LiteralPath $part -Force -ErrorAction SilentlyContinue
  Write-Host "Downloading $($Item.Name) ($($Item.Mb) MB) with Windows curl (Schannel)..."
  & $CurlExe -fL --retry 4 --connect-timeout 30 -o $part $Item.Url | Out-Null
  Assert-LastExit "curl download of $($Item.Name)"
  $got = (Get-FileHash -LiteralPath $part -Algorithm SHA256).Hash.ToLowerInvariant()
  if ($got -ne $Item.Sha256.ToLowerInvariant()) {
    Remove-Item -LiteralPath $part -Force -ErrorAction SilentlyContinue
    throw "SHA-256 mismatch for $($Item.Name): expected $($Item.Sha256), got $got"
  }
  Move-Item -LiteralPath $part -Destination $dest -Force
  Write-Host "SHA-256 verified: $($Item.Name)" -ForegroundColor Green
  return $dest
}

# PyPI-published URLs + SHA-256 digests (verified byte-for-byte against pypi.org/pypi/<pkg>/json).
$pinned = @{
  scikit_build_core = @{ Name = 'scikit_build_core-1.1.2-py3-none-any.whl'; Sha256 = '7f4f959a467692db50bdd1ea7ce1507f2c7972e6023b753ee302d169bc4cec85'; Url = 'https://files.pythonhosted.org/packages/cb/8e/f13e5d7dc75fc979464d5bcc1bc762b07133df3d09d667c34727dfd8b0e8/scikit_build_core-1.1.2-py3-none-any.whl'; Mb = 0.3 }
  pathspec          = @{ Name = 'pathspec-1.1.1-py3-none-any.whl'; Sha256 = 'a00ce642f577bf7f473932318056212bc4f8bfdf53128c78bbd5af0b9b20b189'; Url = 'https://files.pythonhosted.org/packages/f1/d9/7fb5aa316bc299258e68c73ba3bddbc499654a07f151cba08f6153988714/pathspec-1.1.1-py3-none-any.whl'; Mb = 0.06 }
  packaging         = @{ Name = 'packaging-26.4-py3-none-any.whl'; Sha256 = '81383611a09c1bc0b08b76e0fd5829d7c6824c65b27a6aee339da133f4233ea2'; Url = 'https://files.pythonhosted.org/packages/ba/7b/5504f91c9c2733f693d7759e50ede5d27119d4da7e5836c46d3b5ff81d56/packaging-26.4-py3-none-any.whl'; Mb = 0.14 }
  cmake             = @{ Name = 'cmake-4.5.1-py3-none-win_amd64.whl'; Sha256 = '0ed06e4d5cee956328663a33ad6b76f0ec36a8df611dba8b212c282776263fdb'; Url = 'https://files.pythonhosted.org/packages/fc/a1/d8c4cfbf1a484915cdc4019597754e69d2a7a7d0d2397a9f1543f279decc/cmake-4.5.1-py3-none-win_amd64.whl'; Mb = 43.91 }
  ninja             = @{ Name = 'ninja-1.13.2-py3-none-win_amd64.whl'; Sha256 = '1293f4078278b70d0ee4b6cc8f3a9e030656c9b2f59909970343c4fe76070118'; Url = 'https://files.pythonhosted.org/packages/3f/dd/3766b5f4d32e8a9b97d195496b0b01fbbe2e1a41669dab0cd6492a6ce199/ninja-1.13.2-py3-none-win_amd64.whl'; Mb = 0.31 }
  sdist_0_3_38      = @{ Name = 'llama_cpp_python-0.3.38.tar.gz'; Sha256 = '0570c9736b5e2a239b651da18687238eeba7fc2369dcdfd8cbb009dc1321e23f'; Url = 'https://files.pythonhosted.org/packages/6c/50/e3eba8a25c3927659da15d80bdc3f5ce8692f4f7cda16eeabde5185e1164/llama_cpp_python-0.3.38.tar.gz'; Mb = 79.44 }
}

Set-Location -LiteralPath $ProjectRoot
Remove-Item Env:PYTHONHOME, Env:PYTHONPATH, Env:VIRTUAL_ENV -ErrorAction SilentlyContinue
$vpy = Join-Path $ProjectRoot '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $vpy -PathType Leaf)) {
  throw "Missing $vpy. Run scripts\windows_quickstart.ps1 first (it creates .venv + NumPy + FAISS)."
}
if ($Jobs -lt 1) { $Jobs = 1 }
if ($LlamaVersion -notmatch '^\d+\.\d+\.\d+$') { throw "LlamaVersion must look like 0.3.38 (got '$LlamaVersion')." }
if ($FetchWithCurl -and $LlamaVersion -ne '0.3.38' -and -not $SdistPath) {
  throw "-FetchWithCurl has pinned hashes for llama-cpp-python 0.3.38 only; for '$LlamaVersion' pass -SdistPath <verified local .tar.gz>."
}

Write-Step 'Locating MSVC x64 C++ Build Tools (vswhere)'
$pf86 = [Environment]::GetFolderPath('ProgramFilesX86')
$vswhere = $null
if ($pf86) {
  $candidateVswhere = Join-Path $pf86 'Microsoft Visual Studio\Installer\vswhere.exe'
  if (Test-Path -LiteralPath $candidateVswhere -PathType Leaf) { $vswhere = $candidateVswhere }
}
if (-not $vswhere) {
  $cmd = Get-Command 'vswhere.exe' -ErrorAction SilentlyContinue
  if ($cmd) { $vswhere = $cmd.Source }
}
$vsPath = $null
if ($vswhere -and (Test-Path -LiteralPath $vswhere -PathType Leaf)) {
  $vsFound = Invoke-NativeCapture -FilePath $vswhere -Arguments @('-latest', '-products', '*', '-requires', 'Microsoft.VisualStudio.Component.VC.Tools.x86.x64', '-property', 'installationPath')
  if ($vsFound.StdOut) { $vsPath = ($vsFound.StdOut -split '\r?\n')[0].Trim() }
}
if (-not $vsPath) {
  $wingetArgs = '--passive --wait --add Microsoft.VisualStudio.Workload.VCTools --includeRecommended'
  throw @"
MSVC x64 C++ toolchain was not found. Install Visual Studio 2022 Build Tools with the C++ workload
(Administrator/UAC prompt and several GB download required), reopen PowerShell, then rerun this script:
  winget install -e --id Microsoft.VisualStudio.2022.BuildTools --override "$wingetArgs"
"@
}
$devCmd = Join-Path $vsPath 'Common7\Tools\VsDevCmd.bat'
if (-not (Test-Path -LiteralPath $devCmd -PathType Leaf)) { throw "VsDevCmd.bat not found under $vsPath" }
Write-Host "MSVC installation: $vsPath"

Write-Step 'Importing VsDevCmd.bat -arch=amd64 environment'
$cmdExe = Find-SystemTool 'cmd.exe' 'cmd'
if (-not $cmdExe) { throw 'cmd.exe not found.' }
$envImport = Invoke-NativeCapture -FilePath $cmdExe -Arguments @('/d', '/s', '/c', "`"$devCmd`" -arch=amd64 -host_arch=amd64 >nul 2>&1 && set")
if ($envImport.ExitCode -ne 0 -or -not $envImport.StdOut) { throw "VsDevCmd.bat environment import failed (exit $($envImport.ExitCode))." }
foreach ($line in ($envImport.StdOut -split '\r?\n')) {
  $eq = $line.IndexOf('=')
  if ($eq -gt 0) {
    $name = $line.Substring(0, $eq)
    if ($name -notin @('PYTHONHOME', 'PYTHONPATH', 'VIRTUAL_ENV')) {
      Set-Item -Path "Env:$name" -Value $line.Substring($eq + 1)
    }
  }
}
Remove-Item Env:PYTHONHOME, Env:PYTHONPATH, Env:VIRTUAL_ENV -ErrorAction SilentlyContinue

# Prefer VS-bundled CMake & Ninja when present (avoids ~44 MB PyPI cmake wheel download).
foreach ($toolDir in @(
  (Join-Path $vsPath 'Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja'),
  (Join-Path $vsPath 'Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin')
)) {
  if ((Test-Path -LiteralPath $toolDir -PathType Container) -and ($env:PATH -notlike "*$toolDir*")) {
    $env:PATH = "$toolDir$([IO.Path]::PathSeparator)$env:PATH"
    Write-Host "Added VS tool dir: $toolDir"
  }
}

Write-Step 'Checking build helpers in .venv'
$pyDepsCode = @'
import importlib.metadata as md
import importlib.util
import re
missing = []
try:
    nums = tuple(int(x) for x in re.findall(r"\d+", md.version("packaging"))[:2])
    if nums < (23, 2):
        missing.append("packaging")
except md.PackageNotFoundError:
    missing.append("packaging")
for mod in ("pathspec", "scikit_build_core"):
    if importlib.util.find_spec(mod) is None:
        missing.append(mod)
print("MISSING:" + ",".join(missing))
'@
$depProbe = Invoke-PythonProbe -PythonExe $vpy -Code $pyDepsCode
$depMatch = [regex]::Match([string]$depProbe.StdOut, 'MISSING:([^\r\n]*)')
if ($depProbe.ExitCode -ne 0 -or -not $depMatch.Success) {
  if ($depProbe.StdErr) { Write-Host $depProbe.StdErr -ForegroundColor Red }
  throw 'Could not inspect build helpers in .venv (packaging module is required).'
}
$missingPy = @($depMatch.Groups[1].Value.Split(',') | Where-Object { $_ })
$needCmake = -not (Get-Command 'cmake' -ErrorAction SilentlyContinue)
$needNinja = -not (Get-Command 'ninja' -ErrorAction SilentlyContinue)
Write-Host ("Missing Python build modules: " + $(if ($missingPy.Count) { $missingPy -join ', ' } else { 'none' }))
Write-Host "Need cmake wheel: $needCmake | Need ninja wheel: $needNinja"

$wheelhouse = Join-Path $ProjectRoot 'wheelhouse'
$downloadDir = Join-Path $wheelhouse 'downloads'
New-Item -ItemType Directory -Path $wheelhouse -Force | Out-Null
$curlExe = $null
if ($FetchWithCurl) {
  $curlExe = Find-SystemTool 'curl.exe' 'curl'
  if (-not $curlExe) { throw '-FetchWithCurl requires curl.exe (Windows 10 1803+ ships System32\curl.exe).' }
}

if ($FetchWithCurl) {
  Write-Step 'Fetching SHA-256-pinned build helpers via curl.exe (Schannel) and installing with --no-index'
  $localWheels = @()
  foreach ($key in $missingPy) {
    if (-not $pinned.ContainsKey($key) -or -not $pinned[$key].Sha256) {
      throw "No pinned offline artifact for '$key'. Install packaging>=23.2 into .venv first, then rerun."
    }
    $localWheels += (Receive-PinnedFile -Item $pinned[$key] -DestDir $downloadDir -CurlExe $curlExe)
  }
  if ($needCmake) { $localWheels += (Receive-PinnedFile -Item $pinned.cmake -DestDir $downloadDir -CurlExe $curlExe) }
  if ($needNinja) { $localWheels += (Receive-PinnedFile -Item $pinned.ninja -DestDir $downloadDir -CurlExe $curlExe) }
  if ($localWheels.Count -gt 0) {
    & $vpy -m pip install --no-index --upgrade @localWheels
    Assert-LastExit 'offline build helper install (--no-index)'
  }
} else {
  $specs = @()
  foreach ($key in $missingPy) {
    if ($key -eq 'scikit_build_core') { $specs += 'scikit-build-core' }
    elseif ($key -eq 'packaging') { $specs += 'packaging>=23.2' }
    else { $specs += $key }
  }
  if ($needCmake) { $specs += 'cmake' }
  if ($needNinja) { $specs += 'ninja' }
  if ($specs.Count -gt 0) {
    Write-Step ("Installing missing wheel-only build helpers via pip: " + ($specs -join ', '))
    & $vpy -m pip install --upgrade --retries 8 --timeout 60 --only-binary=:all: @specs
    if ($LASTEXITCODE -ne 0) {
      throw "build helper install failed (exit $LASTEXITCODE). If you saw SSL: RECORD_LAYER_FAILURE / TLS errors above, do NOT use --trusted-host; check VPN/proxy/AV TLS inspection or rerun with -FetchWithCurl (Windows curl.exe + pinned PyPI SHA-256 + --no-index install)."
    }
  } else {
    Write-Host 'All build helpers already present; no pip network call needed.'
  }
}

# Re-verify helper availability after install.
$depProbe2 = Invoke-PythonProbe -PythonExe $vpy -Code $pyDepsCode
if ($depProbe2.ExitCode -ne 0 -or -not [regex]::IsMatch([string]$depProbe2.StdOut, 'MISSING:\s*$')) {
  throw "Build helpers still incomplete after install: $($depProbe2.StdOut) $($depProbe2.StdErr)"
}
foreach ($tool in @('cmake', 'ninja')) {
  $tc = Get-Command $tool -ErrorAction SilentlyContinue
  if (-not $tc) { throw "$tool is still not on PATH after helper setup." }
}

$wheelTag = "llama_cpp_python-$LlamaVersion-*.whl"
$beforeWheels = @(Get-ChildItem -LiteralPath $wheelhouse -Filter $wheelTag -ErrorAction SilentlyContinue | ForEach-Object { $_.FullName })
$env:CMAKE_ARGS = '-DGGML_NATIVE=OFF -DGGML_SSE42=OFF -DGGML_AVX=OFF -DGGML_AVX_VNNI=OFF -DGGML_AVX2=OFF -DGGML_AVX512=OFF -DGGML_FMA=OFF -DGGML_F16C=OFF -DGGML_BMI2=OFF -DCMAKE_BUILD_TYPE=Release'
$env:CMAKE_BUILD_PARALLEL_LEVEL = [string]$Jobs
$env:FORCE_CMAKE = '1'

Write-Step "Building llama-cpp-python==$LlamaVersion without SSE4.2/AVX/AVX2/FMA/F16C (Jobs=$Jobs; can take 10-30+ min on older CPUs)"
Write-Host "CMAKE_ARGS=$env:CMAKE_ARGS"
if ($SdistPath) {
  if (-not (Test-Path -LiteralPath $SdistPath -PathType Leaf)) { throw "SdistPath not found: $SdistPath" }
  $srcInput = (Resolve-Path -LiteralPath $SdistPath).Path
  Write-Host ("Using user-supplied sdist: $srcInput | SHA-256=" + (Get-FileHash -LiteralPath $srcInput -Algorithm SHA256).Hash.ToLowerInvariant())
  & $vpy -m pip wheel --no-build-isolation --no-deps -w $wheelhouse $srcInput
} elseif ($FetchWithCurl) {
  $srcInput = Receive-PinnedFile -Item $pinned.sdist_0_3_38 -DestDir $downloadDir -CurlExe $curlExe
  & $vpy -m pip wheel --no-build-isolation --no-deps -w $wheelhouse $srcInput
} else {
  # Scope --no-binary to llama-cpp-python only; build tools come from installed wheels/VS.
  & $vpy -m pip wheel --no-build-isolation --no-deps --no-binary llama-cpp-python -w $wheelhouse "llama-cpp-python==$LlamaVersion"
}
if ($LASTEXITCODE -ne 0) {
  throw "llama-cpp-python source wheel build failed (exit $LASTEXITCODE). If download failed with SSL/TLS errors, rerun with -FetchWithCurl."
}

$newWheel = Get-ChildItem -LiteralPath $wheelhouse -Filter $wheelTag -ErrorAction SilentlyContinue |
  Where-Object { $beforeWheels -notcontains $_.FullName } | Sort-Object LastWriteTime -Descending | Select-Object -First 1
if (-not $newWheel) {
  $newWheel = Get-ChildItem -LiteralPath $wheelhouse -Filter $wheelTag | Sort-Object LastWriteTime -Descending | Select-Object -First 1
}
if (-not $newWheel) { throw "Built wheel not found in $wheelhouse ($wheelTag)." }
$wheel = $newWheel
Write-Host "Built wheel: $($wheel.FullName)" -ForegroundColor Green

if ($NoInstall) {
  Write-Step "Done (-NoInstall). Install with quickstart: -LlamaCppSpec '$($wheel.FullName)'"
  return
}

Write-Step 'Installing the locally built wheel into .venv'
$rtCode = @'
import importlib.util
missing = [m for m in ("typing_extensions", "numpy", "diskcache", "jinja2") if importlib.util.find_spec(m) is None]
print("RT_MISSING:" + ",".join(missing))
'@
$rtProbe = Invoke-PythonProbe -PythonExe $vpy -Code $rtCode
if ($rtProbe.ExitCode -eq 0 -and [regex]::IsMatch([string]$rtProbe.StdOut, 'RT_MISSING:\s*$')) {
  # All runtime deps already satisfied (e.g. from previous install): keep numpy<2.4 untouched & stay offline.
  & $vpy -m pip install --no-index --no-deps --force-reinstall $wheel.FullName
} else {
  & $vpy -m pip install --force-reinstall $wheel.FullName
}
Assert-LastExit 'local llama-cpp wheel install'

Write-Step 'Verifying native llama-cpp load (temp .py probe; no PS 5.1 -c quote stripping)'
$probeCode = @'
import sys
import numpy as np
print("numpy:", np.__version__)
try:
    import llama_cpp
    init = getattr(llama_cpp, "llama_backend_init", None)
    if init is not None:
        init()
    info = getattr(llama_cpp, "llama_print_system_info", None)
    if info is not None:
        raw = info()
        print((raw.decode("utf-8", "replace") if isinstance(raw, bytes) else str(raw)).strip())
except (ImportError, OSError) as exc:
    print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
    sys.exit(2)
print("LLAMA_NATIVE_OK", llama_cpp.__version__)
'@
$verify = Invoke-PythonProbe -PythonExe $vpy -Code $probeCode
if ($verify.StdOut) { Write-Host $verify.StdOut }
if ($verify.ExitCode -ne 0) {
  if ($verify.StdErr) { Write-Host $verify.StdErr -ForegroundColor Red }
  throw "Native verification still failed (exit $($verify.ExitCode))."
}

$resumeFlags = "-LlamaCppSpec '$($wheel.FullName)'"
if ($FetchWithCurl) { $resumeFlags += ' -SkipDependencyInstall' }
Write-Step "llama-cpp-python $LlamaVersion (non-AVX) ready. Continue with: powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\windows_quickstart.ps1 $resumeFlags"
