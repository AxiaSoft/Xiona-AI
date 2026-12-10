# راهنمای نصب و راه‌اندازی زیونا (XIONA)
### لوکال‌هاست · شبکه محلی (LAN) · سرور مجازی / VPS با دامنه و HTTPS · نکات هاست اشتراکی

این راهنما با کد همین مخزن (`xiona-ai` نسخه `0.1.0`) تطبیق داده شده است: دستورهای CLI، نام متغیرهای محیطی، مسیر فایل‌ها، سقف حجم آپلودها و رفتار احراز هویت بر اساس `src/xiona/` و `apps/web/` نوشته شده‌اند.

> **سیاست مدل به‌روزشده (۲۰۲۶-۱۲-۰۷):** فقط checkpointهای تأییدشدهٔ Xio/Xode که از صفر آموزش یافته‌اند قابل بارگذاری‌اند. بخش‌ها و مثال‌های قدیمی همین راهنما که نام GGUF، Qwen، دانلود، یا ثبت مدل بیرونی را آورده‌اند، منسوخ‌اند و با سیاست فعلی محصول کار نمی‌کنند. نه مدل آمادهٔ شخص ثالث بارگذاری می‌شود و نه نسخهٔ `v1.0` منتشر شده است؛ این شماره فعلاً هدف نقشهٔ راه است.

---

## ۰. در یک نگاه: چه چیزی نصب می‌کنید؟

زیونا **یک فرایند پایتون (FastAPI + Uvicorn)** است که هر دو بخش زیر را هم‌زمان سرو می‌کند:

- **رابط کاربری وب (SPA):** خروجی بیلد React/Vite در `apps/web/dist/` روی `/`؛
- **API و استریم چت:** زیر `/api/v1/*` (پاسخ استریمی چت با **SSE** روی `POST /api/v1/chat/stream`) و فایل‌های تولیدشده زیر `/artifacts/*`.

برای اجرای پایه به **دیتابیس جداگانه، Redis، کلود یا CDN نیاز ندارید**: داده‌ها در SQLite + FAISS روی دیسک محلی ذخیره می‌شوند و رابط وب فقط فایل‌های same-origin را بارگیری می‌کند.

### کدام سناریو برای شما مناسب است؟

| سناریو | کاربرد | آدرس پیشنهادی | بخش راهنما |
|---|---|---|---|
| **لوکال‌هاست شخصی** | استفاده روی همان لپ‌تاپ/PC (ویندوز، مک، لینوکس) | `http://127.0.0.1:8420` | [بخش ۲](#sec-local) و [بخش ۳](#sec-platforms) |
| **شبکه محلی خانه/دفتر (LAN)** | دسترسی از موبایل/سیستم‌های دیگر همان شبکه | `http://<IP-سیستم>:8420` + توکن API | [بخش ۴](#sec-lan-dev) |
| **VPS / سرور ابری لینوکسی** | اجرای دائمی روی دامنه یا زیردامنه مثل `https://ai.example.com` | Uvicorn روی `127.0.0.1:8420` پشت Nginx/Caddy + TLS | [بخش ۵](#sec-vps) |
| **هاست اشتراکی cPanel / DirectAdmin** | سایت اشتراکی معمولی | بک‌اند روی VPS؛ هاست اشتراکی فقط در شرایط خاص فرانت/پراکسی | [بخش ۶](#sec-shared) |

> **نکته مهم درباره `apps/web/dist/`:** این پوشه در `.gitignore` است و در `git clone` وجود ندارد. اگر بعد از اجرا به‌جای رابط گرافیکی یک پیام JSON با متن `Build the frontend` دیدید، یعنی هنوز فرانت را بیلد نکرده‌اید یا فرایند را خارج از ریشه پروژه و بدون نصب editable اجرا کرده‌اید ([بخش ۸](#sec-troubleshooting)).

---

## ۱. پیش‌نیازها و منابع سخت‌افزاری

### نرم‌افزار
- **Python ≥ 3.10** نسخه ۶۴‌بیتی (پیشنهاد: Python **3.11 تا 3.13** روی x86_64 یا arm64؛ نسخه پروژه روی Python 3.13 / Debian x86_64 تست شده است).
- **Node.js ≥ 18** (پیشنهاد: LTS نسخه **20 یا 22**) + `npm` — فقط برای بیلد رابط وب لازم است؛ برای اجرای سرور نیازی به Node نیست.
- **Git** و فضای دیسک آزاد:
  - حداقل حدود **۴–۵ گیگابایت** برای وابستگی‌های پایتون، PyTorch نسخه CPU، بیلد فرانت و مدل 0.5B؛
  - پیشنهاد **۸–۱۰ گیگابایت** اگر مدل 1.5B، دیتاست‌ها و چک‌پوینت‌های آموزش هم داشته باشید.
- روی لینوکس برای بسته‌هایی که wheel آماده نداشته باشند: `build-essential`, `python3-venv`, `python3-dev` (و `cmake` فقط اگر مجبور به کامپایل سورس شدید).

### حافظه RAM (گیت امنیتی واقعی زیونا)
زیونا قبل از لود هر مدل، حافظه آزاد لحظه‌ای را می‌سنجد تا سرور OOM نشود:

- در **Profile A (`low_end`)** بودجه مدل برابر `min(available − 192 MB, available × 0.62)` است؛ بنابراین لود `Qwen2.5-0.5B Q4_K_M` (تخمین ~۶۰۰ مگابایت RAM) به حدود **۹۶۸ مگابایت RAM آزاد** هنگام لود نیاز دارد.
- **Profile B (`standard`)** وقتی فعال می‌شود که کل RAM حداقل **۸ گیگابایت** و RAM آزاد حداقل **۴ گیگابایت** باشد.

| RAM سرور / سیستم | مدل پیشنهادی | توضیح |
|---|---|---|
| **۲ گیگابایت** (حداقل عملی) | `qwen2.5-0.5b-instruct-q4_k_m` | کار می‌کند؛ برنامه‌های سنگین کنار سرور (مثل مرورگر دسکتاپ یا کانتینرهای اضافه) را هنگام لود مدل ببندید. Swap ‏۲–۴GB برای جهش‌های سیستم و بیلد مفید است، ولی جای RAM واقعی در گیت لود را نمی‌گیرد. |
| **۴ گیگابایت** | `0.5B` راحت‌تر / `1.5B` مشروط به RAM آزاد | `qwen2.5-1.5b-instruct-q4_k_m` (~۱.۱GB فایل، بودجه تخمینی ~۱.۵GB) فقط در صورت کافی بودن حافظه آزاد لود می‌شود. |
| **۸ گیگابایت و بیشتر** | `1.5B` / `3B Q4` و آموزش مدل بومی | برای فارسی طولانی و کیفیت بالاتر، مدل 1.5B+ مناسب‌تر از 0.5B است؛ برای آموزش `from_scratch` / `LoRA` بومی هم حداقل ۴–۸GB توصیه می‌شود. |

**GPU اختیاری است.** مسیر پیش‌فرض این راهنما CPU-first است و روی CPU بدون GPU کاملاً کار می‌کند. امکانات چندوجهی (تولید تصویر، گفتاربه‌متن و…) بدون وزن‌های محلی مربوطه عمداً پاسخ صادقانه `503 unavailable` می‌دهند؛ این خطای نصب بخش متن نیست.

---

<a id="sec-local"></a>

## ۲. نصب لوکال — لینوکس و macOS

> برای **Windows** هم همین مراحل را می‌توانید در **WSL2 (Ubuntu)** اجرا کنید؛ دستور PowerShell نیتیو در [بخش ۳](#sec-platforms) آمده است.

### گام ۱ — دریافت کد
```bash
git clone https://github.com/YOUR-ACCOUNT/xiona.git xiona   # آدرس مخزن خودتان را بگذارید
cd xiona
# یا اگر آرشیو ZIP دارید: unzip xiona.zip && cd xiona
```
تا انتهای راهنما فرض می‌کنیم دستورها از **ریشه پروژه** (`xiona/`) اجرا می‌شوند.

### گام ۲ — ساخت محیط مجازی پایتون
```bash
python3 --version          # باید >= 3.10 باشد
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel
```
در اوبونتو/دبیان اگر ساخت `venv` خطا داد یا سیستم PEP 668 (`externally-managed-environment`) نشان داد، فقط `sudo apt install -y python3-venv python3-dev build-essential` را نصب کنید و **همیشه داخل `.venv` نصب کنید**، نه پایتون سیستم.

### گام ۳ — نصب وابستگی‌ها

**الف) نصب پایه برای چت GGUF + حافظه برداری + ورود سند PDF:**
```bash
pip install -e ".[vectors,docs]"
pip install llama-cpp-python --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu
```

**ب) کامل (پیشنهادی): آموزش مدل بومی XIONA، LoRA و خروجی ONNX/INT8:**
```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[nn,onnx]"
# برای اجرای تست‌ها نیز: pip install -e ".[dev]"
```

> `-e` (نصب editable) باعث می‌شود زیونا ریشه پروژه را از روی `configs/profiles.yaml` پیدا کند و `.env`، کانفیگ‌ها و `apps/web/dist/` را در هر دایرکتوری کاری درست تشخیص دهد.
>
> Extraهای اختیاری دیگر: `embeddings` (`sentence-transformers`)، `image` (`diffusers`, `transformers`, `accelerate`)، `stt` (`faster-whisper`). بدون آن‌ها و بدون وزن‌های محلی، چت متنی و حافظه کار می‌کنند و ماتریس قابلیت‌ها وضعیت واقعی را نشان می‌دهد.

### گام ۴ — بیلد رابط وب (Glisse + React + Vite)
```bash
cd apps/web
npm ci                # نصب دقیق بر اساس package-lock.json (در نبود lockfile: npm install)
npm run build         # خروجی در apps/web/dist/
cd ../..
```
اگر روی سرور خیلی کم‌رم بیلد می‌کنید، می‌توانید این دو دستور را روی سیستم شخصی خود اجرا کنید و فقط پوشه `apps/web/dist/` را با همان ساختار به سرور منتقل کنید.

### گام ۵ — فایل تنظیمات `.env`
```bash
cp .env.example .env
```
برای لوکال‌هاست تک‌کاربره، این مقادیر پایه کافی است:
```dotenv
XIONA_HOST=127.0.0.1
XIONA_PORT=8420
XIONA_DATA_DIR=./data
XIONA_MODELS_DIR=~/.cache/xiona/models
XIONA_NETWORK_MODE=strict
XIONA_PROFILE=auto
XIONA_AUTOLOAD_MODEL=true
# XIONA_API_TOKEN=
```

**مرجع متغیرهای محیطی** (از `src/xiona/core/config.py` و `src/xiona/server/app.py`):

| متغیر | پیش‌فرض | توضیح |
|---|---|---|
| `XIONA_HOST` / `XIONA_PORT` | `0.0.0.0` / `8420` | برای لوکال یا پشت Nginx روی VPS، `127.0.0.1` بگذارید؛ فلگ‌های `--host` / `--port` در `xiona serve` اولویت دارند. |
| `XIONA_DATA_DIR` | `./data` (نسبت به ریشه پروژه) | دیتابیس `xiona.db`، کلید رمزنگاری حافظه `.xiona_personal.key`، بردارها، دیتاست‌ها، چک‌پوینت‌ها و `artifacts/`. سطح دسترسی پوشه `0700` می‌شود. |
| `XIONA_MODELS_DIR` | `~/.cache/xiona/models` | محل نگهداری فایل‌های `.gguf` دانلودشده/ثبت‌شده و مدل‌های بومی اکسپورت‌شده. |
| `XIONA_NETWORK_MODE` | `strict` | `strict` = کاملاً آفلاین؛ `allow_updates` = فقط اجازه دانلود مدل با رضایت صریح کاربر. |
| `XIONA_API_TOKEN` | خالی (غیرفعال) | با تنظیم آن، همه مسیرهای `/api/v1/*` به هدر `Authorization: Bearer <token>` نیاز دارند. |
| `XIONA_PROFILE` | `auto` | `auto` / `low_end` / `standard` / `high_performance`. |
| `XIONA_AUTOLOAD_MODEL` | `true` | لود خودکار مدل نصب‌شده‌ای که در بودجه RAM جا شود هنگام استارت سرور (`xiona serve --no-autoload` آن را غیرفعال می‌کند). |
| `XIONA_ALLOWED_ROOTS` | `data`, `models`, `configs`, `tests` | ریشه‌های مجاز برای `PathGuard` در ثبت مدل محلی و ورود سند از مسیر فایل‌سیستم؛ جداکننده **ویرگول `,`** است (نه `:`). |
| `XIONA_ENCRYPT_PERSONAL_MEMORY` | `true` | رمزنگاری حافظه شخصی در حالت سکون با کلید محلی `0600`. |
| `XIONA_REDACT_PII_IN_DATASETS` | `true` | حذف ایمیل/تلفن/کارت بانکی معتبر و … پیش از ورود نمونه به دیتاست آموزشی. |
| `XIONA_EMBEDDER` | `auto` | `auto` / `sentence_transformers` / `tfidf`. |
| `XIONA_SHORT_TERM_TURNS` | `12` | تعداد نوبت‌های حافظه کوتاه‌مدت گفتگو. |
| `XIONA_LOG_LEVEL` | `INFO` | سطح لاگ (`DEBUG`, `INFO`, `WARNING`, …). |

نکات خواندن `.env`:
- فایل از `<ریشه پروژه>/.env` خوانده می‌شود و **متغیرهایی که از قبل در محیط export شده‌اند را بازنویسی نمی‌کند**.
- خط‌های `#` کامنت‌اند؛ اگر از systemd `EnvironmentFile=` استفاده می‌کنید، مسیرها را **کامل و مطلق** بنویسید (گسترش `~` در همه لایه‌ها یکسان نیست).

### گام ۶ — مدل‌های اختصاصی زیونا

سامانه فقط checkpointهای Xio و Xode را می‌پذیرد که از مقداردهی اولیهٔ تصادفی و بدون مدل پایه آموزش یافته و manifest آن‌ها تأیید شده باشد. دانلود مدل شخص ثالث، ثبت فایل GGUF و وزن‌های ترجمهٔ بیرونی غیرفعال‌اند؛ مسیرهای API مربوط به دانلود و ثبت نیز `403` می‌دهند. هیچ خانواده‌ای هنوز نسخهٔ منتشرشده یا checkpoint آموزش‌دیدهٔ محصول ندارد. `v1.0` در رابط، هدف نقشهٔ راه و صریحاً منتشرنشده است.

برای آموزش پایلوت، ابتدا manifest دادهٔ مجاز و دارای منشأ را اعتبارسنجی کنید؛ سپس فرمان `xiona family train xio|xode` را با مسیرهای محلی مناسب اجرا کنید. وزن خروجی صرفاً در صورت داشتن manifest معتبر XIONA و قرارگرفتن در ریشهٔ checkpointهای پیکربندی‌شده وارد فهرست قابل‌بارگذاری می‌شود. آموزش پایلوت به‌تنهایی ادعای کیفیت تولیدی یا پوشش یکنواخت ۱۰۰ زبان نیست.

### گام ۷ — اجرا و تست
```bash
xiona serve --host 127.0.0.1 --port 8420
# یا با مقادیر .env:  xiona serve
```

حالا باز کنید:
- رابط کاربری: `http://127.0.0.1:8420/`
- مستندات OpenAPI محلی: `http://127.0.0.1:8420/api/docs`
- بررسی سلامت در ترمینال دوم:
```bash
source .venv/bin/activate
xiona status
curl -s http://127.0.0.1:8420/api/v1/system/health
# اگر XIONA_API_TOKEN تنظیم کرده‌اید:
curl -s -H "Authorization: Bearer $XIONA_API_TOKEN" http://127.0.0.1:8420/api/v1/system/health
```
> **تست CLI در کنار سرور روشن:** دستورهای `xiona chat` و `xiona models load` یک فرایند جداگانه باز می‌کنند و در پایان بسته می‌شوند؛ روی سیستم ۲ گیگابایتی اجرای هم‌زمان `xiona chat` در کنار `xiona serve` مدل را دوبار در RAM لود می‌کند و ممکن است `507` بدهد. وقتی سرور روشن است، چت و Load/Unload را از **رابط وب یا API سرور** انجام دهید و دستورهای زیر را برای زمانی نگه دارید که سرور متوقف است:
```bash
xiona chat "What is 17 * 6?" --temp 0
curl -s -X POST http://127.0.0.1:8420/api/v1/models/unload   # آزاد کردن مدل سرور (با هدر Bearer اگر توکن فعال است)
```

اگر `/system/health` کد HTTP `200` با `"status": "degraded"` برگرداند اما گزارش موتورهای اختیاری تصویر/صوت `unavailable` است، برای چت متنی طبیعی است.

برای اجرای خودکار هنگام بالا آمدن دسکتاپ لینوکس شخصی هم می‌توانید از **systemd --user** یا سرویس سیستم [بخش ۵](#sec-vps) استفاده کنید.

---

<a id="sec-platforms"></a>

## ۳. نکات اختصاصی Windows و macOS

### Windows (PowerShell)
**اسکریپت آماده خودکار (در نسخه به‌روز مخزن):**
```powershell
# بوت‌استرپ کامل چت + اجرا (بدون نیاز به ادمین؛ توقف خودکار روی اولین خطا):
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\windows_quickstart.ps1

# همان کار + نصب CPU PyTorch و بسته‌های آموزش مدل بومی / ONNX و تأیید غیرتعاملی دانلود مدل:
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\windows_quickstart.ps1 -WithTraining -ConfirmOnline

# بعد از git pull برای بیلد دوباره فرانت: ... -RebuildWeb
# اجرای دفعات بعد:
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\windows_start.ps1
```
`windows_quickstart.ps1` پایتون ۶۴‌بیتی 3.10–3.13 سالم را خودش تست می‌کند (لانچر خراب `py` و شِیم `WindowsApps` را دور می‌زند)، در نبود آن نصب‌کننده رسمی CPython `3.13.17` را از `python.org` گرفته و فقط برای کاربر فعلی زیر `%LOCALAPPDATA%\Programs\Python\Python313` نصب می‌کند، سپس `.venv`، ویل `llama-cpp-python`، بیلد با `npm.cmd`، `.env` و (با تأیید شما) مدل 0.5B را آماده و سرور `http://127.0.0.1:8420/` را بالا می‌آورد. پیش‌نیاز آن فقط **Node.js ≥ 18 (`npm.cmd`)** و دسترسی اینترنت هنگام نصب/دانلود است.

قبل از دانلود مدل، سازگاری native در پروسه جدا و با فایل `.py` موقت تست می‌شود: روی CPU/VM بدون `x86-64-v2` (`SSE4.2`/`POPCNT`) خودکار `numpy<2.4` (`2.3.x`) نصب می‌شود و اگر `faiss-cpu` کرش بومی واقعی کند حذف می‌شود تا ایندکس دقیق NumPy استفاده شود. اگر `llama_cpp` خطای `0xC000001D` (`WinError -1073741795`) بدهد — مثل Core2 Quad Q9650 که ویل‌های آماده `abetlen` به‌خاطر `AVX2` روی آن اجرا نمی‌شوند — یک‌بار با **MSVC C++ Build Tools** و `scripts/windows_build_llama_noavx.ps1` ویل بدون AVX بسازید ([بخش ۸](#sec-troubleshooting)) و با `-LlamaCppSpec <مسیر .whl>` ادامه دهید؛ NumPy `2.3.x` و `faiss-cpu` روی Q9650 سالم کار می‌کنند.

**پیش‌نیازها برای نصب دستی (یک بار، در PowerShell):** Python 3.12 نسخه ۶۴‌بیتی، Node.js LTS و Git:
```powershell
winget install -e --id Python.Python.3.12
winget install -e --id OpenJS.NodeJS.LTS
winget install -e --id Git.Git
```
بعد از نصب پیش‌نیازها PowerShell را **ببندید و دوباره باز کنید** تا `PATH` تازه شود؛ سپس `py -3.12 --version`، `node -v` و `npm -v` را چک کنید (Node باید ≥ 18 باشد).

**اگر قبلاً نصب کرده‌اید — اجرای دفعات بعد فقط این دو خط است:**
```powershell
cd C:\path\to\xiona
.\.venv\Scripts\xiona.exe serve --host 127.0.0.1 --port 8420
```
سپس `http://127.0.0.1:8420` را در مرورگر باز کنید (توقف با `Ctrl+C`).

**اگر بار اول است — نصب و اجرای نیتیو در PowerShell:**
در دستورهای زیر مستقیماً `.\.venv\Scripts\python.exe` و `xiona.exe` صدا زده می‌شوند تا نیازی به `Activate.ps1` نباشد و **خطای ExecutionPolicy هم رخ ندهد**:
```powershell
# اگر هنوز کد را ندارید: git clone https://github.com/YOUR-ACCOUNT/xiona.git xiona
cd C:\path\to\xiona

Remove-Item Env:PYTHONHOME, Env:PYTHONPATH, Env:VIRTUAL_ENV -ErrorAction SilentlyContinue
py -3.12 -m venv .venv
Test-Path .\.venv\Scripts\python.exe   # باید True باشد؛ اگر False شد ادامه ندهید و نکته زیر را ببینید

.\.venv\Scripts\python.exe -m pip install --upgrade pip setuptools wheel
.\.venv\Scripts\python.exe -m pip install -e ".[vectors,docs]"
.\.venv\Scripts\python.exe -m pip install --only-binary=:all: llama-cpp-python --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -e ".[nn,onnx]"

Push-Location apps\web
npm.cmd ci
npm.cmd run build
Pop-Location
Test-Path .\apps\web\dist\index.html   # باید True باشد

if (-not (Test-Path .env)) { Copy-Item .env.example .env }

$env:XIONA_NETWORK_MODE = "allow_updates"
.\.venv\Scripts\xiona.exe models download qwen2.5-0.5b-instruct-q4_k_m --confirm-online
Remove-Item Env:\XIONA_NETWORK_MODE

.\.venv\Scripts\xiona.exe serve --host 127.0.0.1 --port 8420
```
حالا `http://127.0.0.1:8420` را باز کنید.

- **چرا `--only-binary=:all:` برای `llama-cpp-python`؟** روی PyPI آخرین نسخه برای ویندوز فقط سورس (`sdist`) منتشر می‌شود و نصب عادی بدون MSVC تلاش می‌کند C++ کامپایل کند؛ ایندکس رسمی CPU پروژه (`abetlen`) ویل‌های آماده `win_amd64` (تا Python 3.13) دارد و `--only-binary` جدیدترین ویل سازگار را انتخاب می‌کند. اگر روی پایتون خیلی جدیدتری (مثلاً 3.14) پیام «No matching distribution» گرفتید، از **Python 3.12 یا 3.13** استفاده کنید، یا **Visual Studio Build Tools (Desktop development with C++) + CMake** نصب کرده و همان نصب را بدون `--only-binary=:all:` اجرا کنید؛ مسیر جایگزین هم **WSL2 + Ubuntu** و دستورهای [بخش ۲](#sec-local) است.
- **اگر فقط چت GGUF می‌خواهید:** دو خط نصب `torch` و `-e ".[nn,onnx]"` اختیاری‌اند و برای آموزش مدل بومی/ONNX لازم‌اند؛ حذفشان زمان و حجم نصب را کم می‌کند.
- **اگر به‌جای `py -3.12` پایتون دیگری دارید:** `python --version` را چک کنید؛ روی Python 3.10 تا 3.13 نسخه ۶۴‌بیتی می‌توانید `python -m venv .venv` را جایگزین خط ساخت venv کنید (3.12 توصیه می‌شود).
- **اگر `py` خطای `Unable to create process using '...\python.exe'` داد:** لانچر `py` از رجیستری به یک پایتون حذف‌شده/پرتابلِ پروژه دیگر اشاره می‌کند. لانچر را دور بزنید و مسیر مستقیم پایتون رسمی را بدهید:
  ```powershell
  Get-ChildItem "$env:LOCALAPPDATA\Programs\Python\Python3*\python.exe", "C:\Program Files\Python3*\python.exe" -ErrorAction SilentlyContinue | Select-Object -ExpandProperty FullName
  # اگر پایتون رسمی نصب نیست: winget install -e --id Python.Python.3.12 --scope user --force (بعد PowerShell را دوباره باز کنید)
  Remove-Item Env:PYTHONHOME, Env:PYTHONPATH, Env:VIRTUAL_ENV -ErrorAction SilentlyContinue
  if ((Test-Path .\.venv) -and (-not (Test-Path .\.venv\Scripts\python.exe))) { Remove-Item -Recurse -Force .\.venv }
  & "$env:LOCALAPPDATA\Programs\Python\Python312\python.exe" -m venv .venv
  Test-Path .\.venv\Scripts\python.exe   # فقط وقتی True شد ادامه دهید
  ```
- **چرا `npm.cmd`؟** در PowerShell نام `npm` اول به `npm.ps1` resolve می‌شود که با `ExecutionPolicy = Restricted` مسدود می‌شود؛ `npm.cmd` فایل batch است و بدون تغییر سیاست اجرا می‌شود (یا یک‌بار `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` بزنید).
- **پشت‌سرهم رد نشوید:** اگر ساخت `.venv` یا بیلد فرانت خطا داد، دستورهای بعدی را اجرا نکنید؛ اول `Test-Path .\.venv\Scripts\python.exe` و بعد `Test-Path .\apps\web\dist\index.html` باید `True` شوند.
- **اگر ترمینال شما CMD است نه PowerShell:** به‌جای سه خط `$env:...` از `set XIONA_NETWORK_MODE=allow_updates`، سپس دستور `download`، و بعد `set XIONA_NETWORK_MODE=` استفاده کنید؛ به‌جای `Push-Location`/`Pop-Location` هم `cd apps\web` و `cd ..\..` بگذارید (`npm` در CMD مستقیم `npm.cmd` را اجرا می‌کند).
- **ترجیح می‌دهید محیط فعال باشد؟** می‌توانید `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` و بعد `.\.venv\Scripts\Activate.ps1` را اجرا کنید تا نام‌های کوتاه `python`، `pip` و `xiona` مستقیم در همان پنجره کار کنند.
- در `.env` ویندوز برای مسیرهای `XIONA_ALLOWED_ROOTS` از ویرگول استفاده کنید، مثلاً:
  `XIONA_ALLOWED_ROOTS=./data,C:\Users\you\.cache\xiona\models,./configs,D:\models`

### macOS (Apple Silicon / Intel)
```bash
xcode-select --install          # ابزارهای کامپایل خط فرمان (در صورت نیاز)
brew install python@3.12 node git
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel
pip install -e ".[vectors,docs]"
pip install llama-cpp-python --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[nn,onnx]"
```
ادامه مراحل (بیلد فرانت، `.env`، دانلود/ثبت مدل و `xiona serve`) دقیقاً مثل [بخش ۲](#sec-local) است. کامپایل Metal برای `llama-cpp-python` اختیاری است؛ پیش‌فرض CPU بدون تنظیم اضافه کار می‌کند. برای اجرای دائمی روی مک می‌توانید یک `LaunchAgent` در `~/Library/LaunchAgents/` با `WorkingDirectory` روی ریشه پروژه بسازید.

---

<a id="sec-lan-dev"></a>

## ۴. اشتراک‌گذاری در شبکه محلی (LAN) و حالت توسعه

### دسترسی از سایر دستگاه‌های همان شبکه
وقتی سرور را فراتر از همان سیستم باز می‌کنید، **توکن API را حتماً فعال کنید**:
```bash
TOKEN="$(openssl rand -hex 32)"
printf 'توکن خود را امن نگه دارید: %s\n' "$TOKEN"
```
در `.env`:
```dotenv
XIONA_HOST=0.0.0.0
XIONA_PORT=8420
XIONA_API_TOKEN=PASTE_GENERATED_TOKEN_HERE   # خروجی openssl rand -hex 32 را اینجا بگذارید
```
سپس `xiona serve` را اجرا کنید و در فایروال سیستم فقط به شبکه محلی اجازه دهید (نمونه ufw):
```bash
sudo ufw allow from 192.168.1.0/24 to any port 8420 proto tcp   # ساب‌نت خودتان را بگذارید
```
از دستگاه دیگر `http://<IP-سیستم>:8420` را باز کنید.

**رفتار ورود توکن در رابط وب:** با اولین پاسخ `401`، مرورگر پنجره `XIONA API token required` را نشان می‌دهد و توکن را در `sessionStorage` با کلید `xiona_token` برای همان تب نگه می‌دارد. اگر بارگذاری اولیه صفحه پیش از ورود توکن خطا گرفته بود، بعد از وارد کردن توکن **یک بار صفحه را Refresh کنید**. با بستن تب/نشست مرورگر، توکن پاک می‌شود.

### توسعه فرانت با Hot Reload (Vite)
- ترمینال ۱: `xiona serve --host 127.0.0.1 --port 8420`
- ترمینال ۲: `cd apps/web && npm run dev` → `http://localhost:5173`

Vite مسیرهای `/api` و `/artifacts` را به `http://127.0.0.1:8420` پراکسی می‌کند و CORS بک‌اند هم `http://localhost:5173` و `http://127.0.0.1:5173` را مجاز می‌داند. در محیط نهایی (Production) به Vite dev نیاز نیست؛ همان `xiona serve` نسخه بیلدشده را سرو می‌کند.

---

<a id="sec-vps"></a>

## ۵. نصب روی هاست VPS / سرور لینوکسی (برای دامنه و HTTPS)

این روش برای **Ubuntu 22.04 / 24.04 و Debian 12+** نوشته شده و معماری توصیه‌شده برای انتشار زیونا است:

```text
Browser ──HTTPS──▶ Nginx / Caddy (443, TLS, no SSE buffering)
                        │ same-origin: / , /api/* , /artifacts/*
                        ▼
                systemd: xiona.service
                Uvicorn on 127.0.0.1:8420 (single process)
                        ├── /opt/xiona            (کد + configs + apps/web/dist + .env + .venv)
                        ├── /var/lib/xiona        (XIONA_DATA_DIR: db, key, vectors, datasets, …)
                        └── /var/lib/xiona-models (XIONA_MODELS_DIR: GGUFs & native exports)
```

### گام ۱ — آماده‌سازی سیستم و Swap (برای VPS ‏۲ گیگابایتی)
```bash
sudo apt update
sudo apt install -y git curl ca-certificates build-essential \
  python3 python3-venv python3-dev nginx ufw openssl sqlite3

# Swap اختیاری اما توصیه‌شده روی VPS کوچک بدون Swap (۲ گیگابایت):
if ! swapon --show | grep -q .; then
  sudo fallocate -l 2G /swapfile
  sudo chmod 600 /swapfile
  sudo mkswap /swapfile
  sudo swapon /swapfile
  echo '/swapfile none swap sw 0 0' | sudo tee -a /etc/fstab
fi
free -h
```

**Node.js برای بیلد فرانت روی سرور** (Node 22 LTS از NodeSource) — یا به‌جای آن، `apps/web/dist` را از سیستم خودتان کپی کنید:
```bash
curl -fsSL https://deb.nodesource.com/setup_22.x | sudo -E bash -
sudo apt install -y nodejs
node -v && npm -v     # Node باید >= 18 باشد
```

### گام ۲ — کاربر سرویس و دایرکتوری‌ها
هرگز زیونا را با `root` اجرا نکنید:
```bash
sudo useradd --create-home --shell /bin/bash xiona
sudo mkdir -p /opt/xiona /var/lib/xiona /var/lib/xiona-models /srv/xiona-inbox
sudo chown -R xiona:xiona /opt/xiona /var/lib/xiona /var/lib/xiona-models /srv/xiona-inbox
sudo chmod 700 /var/lib/xiona /var/lib/xiona-models /srv/xiona-inbox
```

### گام ۳ — انتقال کد، نصب پایتون و بیلد فرانت
اگر مخزن git خصوصی/عمومی دارید:
```bash
sudo -u xiona git clone https://github.com/YOUR-ACCOUNT/xiona.git /opt/xiona   # آدرس مخزن خودتان
```
یا کد را با `rsync`/`scp` کپی کنید و مالکیت را بدهید (`sudo chown -R xiona:xiona /opt/xiona`). سپس:
```bash
sudo -u xiona bash -lc '
  set -euo pipefail
  cd /opt/xiona
  python3 -m venv .venv
  source .venv/bin/activate
  python -m pip install --upgrade pip setuptools wheel
  pip install -e ".[vectors,docs]"
  pip install llama-cpp-python --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu
  pip install torch --index-url https://download.pytorch.org/whl/cpu
  pip install -e ".[nn,onnx]"
  cd apps/web
  npm ci
  npm run build
'
```
> روی VPS ‏۲ گیگابایتی، نصب PyTorch و بیلد Vite را پیش از استارت سرویس انجام دهید. اگر خودِ سرور برای بیلد حافظه کم آورد، `dist` را لوکال بسازید و فقط پوشه `apps/web/dist` را منتقل کنید.

### گام ۴ — فایل `/opt/xiona/.env`
ابتدا یک توکن قوی بسازید (`openssl rand -hex 32`) و در فایل زیر جایگزین کنید:
```bash
sudo -u xiona tee /opt/xiona/.env > /dev/null <<'EOF'
XIONA_HOST=127.0.0.1
XIONA_PORT=8420
XIONA_DATA_DIR=/var/lib/xiona
XIONA_MODELS_DIR=/var/lib/xiona-models
XIONA_ALLOWED_ROOTS=/var/lib/xiona,/var/lib/xiona-models,/opt/xiona/configs,/srv/xiona-inbox
XIONA_NETWORK_MODE=strict
XIONA_PROFILE=auto
XIONA_AUTOLOAD_MODEL=true
XIONA_ENCRYPT_PERSONAL_MEMORY=true
XIONA_REDACT_PII_IN_DATASETS=true
XIONA_LOG_LEVEL=INFO
XIONA_API_TOKEN=REPLACE_WITH_OPENSSL_RAND_HEX_32
EOF
sudo -u xiona chmod 600 /opt/xiona/.env

# جایگزینی خودکار placeholder با یک توکن تصادفی قوی:
TOKEN="$(openssl rand -hex 32)"
sudo -u xiona sed -i "s/^XIONA_API_TOKEN=.*/XIONA_API_TOKEN=$TOKEN/" /opt/xiona/.env
printf 'XIONA_API_TOKEN شما: %s\n' "$TOKEN"   # در جای امن ذخیره کنید
```
- در `EnvironmentFile` و systemd از مسیر مطلق استفاده کنید (نه `~`).
- جداکننده `XIONA_ALLOWED_ROOTS` **ویرگول** است. فایل‌های `.gguf` یا اسنادی که می‌خواهید با مسیر فایل‌سیستم ثبت/ورود کنید را در `/srv/xiona-inbox` یا `/var/lib/xiona-models` بگذارید و مالکیت `xiona:xiona` بدهید.

### گام ۵ — دانلود یا ثبت مدل با کاربر سرویس
```bash
sudo -u xiona bash -lc '
  set -euo pipefail
  cd /opt/xiona
  source .venv/bin/activate
  set -a; source /opt/xiona/.env; set +a
  XIONA_NETWORK_MODE=allow_updates xiona models download qwen2.5-0.5b-instruct-q4_k_m --confirm-online
  xiona models list
'
```
برای فایل GGUF آپلودشده دستی:
```bash
sudo chown xiona:xiona /var/lib/xiona-models/your-model.gguf
sudo -u xiona bash -lc 'cd /opt/xiona && source .venv/bin/activate && set -a && source .env && set +a && xiona models register /var/lib/xiona-models/your-model.gguf'
```

### گام ۶ — سرویس دائمی `systemd`
فایل `/etc/systemd/system/xiona.service`:
```ini
[Unit]
Description=XIONA AI (FastAPI + local GGUF/NN runtime + built Web UI)
Wants=network-online.target
After=network-online.target

[Service]
Type=simple
User=xiona
Group=xiona
WorkingDirectory=/opt/xiona
EnvironmentFile=/opt/xiona/.env
ExecStart=/opt/xiona/.venv/bin/xiona serve
Restart=on-failure
RestartSec=5
# خروج تمیز تا lifespan مدل را unload و منابع را آزاد کند:
KillSignal=SIGINT
TimeoutStopSec=60
LimitNOFILE=65536

# هاردنینگ سازگار با نوشتن در data/models:
NoNewPrivileges=true
PrivateTmp=true
ProtectHome=true
ProtectSystem=full

[Install]
WantedBy=multi-user.target
```

فعال‌سازی و بررسی:
```bash
sudo systemctl daemon-reload
sudo systemctl enable --now xiona
sudo systemctl status xiona --no-pager
sudo journalctl -u xiona -n 50 --no-pager
```
خط لاگ موفق مشابه این است:
`XIONA started | profile=low_end | active_model=qwen2.5-0.5b-instruct-q4_k_m | data_dir=/var/lib/xiona`

**قواعد مهم اجرا:**
- **فقط یک فرایند Uvicorn** اجرا کنید؛ `xiona serve` وضعیت مدل لودشده و رجیستری لغو استریم را در حافظه همان فرایند نگه می‌دارد. `--workers 4` یا چند replica هم‌زمان روی یک `data_dir` و مدل مشترک اجرا نکنید.
- Uvicorn در `xiona serve` با `proxy_headers=True` اجرا می‌شود؛ به همین دلیل بایند `127.0.0.1` پشت پراکسی معکوسِ همان سرور درست و امن است و پورت `8420` را به اینترنت باز نکنید.

### گام ۷ — Nginx + HTTPS با دامنه (مثلاً `ai.example.com`)
ابتدا رکورد `A`/`AAAA` دامنه را به IP سرور بدهید. سپس `/etc/nginx/sites-available/xiona` را بسازید.

> **سقف حجم آپلود:** در کد برنامه سقف تصویر **۲۰MB**، صوت **۵۰MB** و سند آموزشی **۶۴MB** است؛ مقدار `client_max_body_size 70m` فضای سربار `multipart` را هم پوشش می‌دهد.
>
> **نکته Nginx:** `proxy_set_header` فقط وقتی از بلوک بیرونی به `location` ارث می‌رسد که داخل همان `location` هیچ `proxy_set_header` دیگری نباشد؛ برای جلوگیری از گم‌شدن `Host` یا `Authorization`، هدرها در هر دو `location` کامل نوشته شده‌اند.

```nginx
server {
    listen 80;
    listen [::]:80;
    server_name ai.example.com;

    client_max_body_size 70m;
    client_body_timeout 120s;

    # استریم SSE چت: بدون بافر، بدون کش، بدون فشرده‌سازی و با تایم‌اوت بلند
    location = /api/v1/chat/stream {
        proxy_pass http://127.0.0.1:8420;
        proxy_http_version 1.1;
        proxy_set_header Connection "";
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
        proxy_set_header X-Forwarded-Proto $scheme;
        proxy_set_header Authorization $http_authorization;

        proxy_buffering off;
        proxy_cache off;
        proxy_request_buffering on;
        gzip off;
        add_header X-Accel-Buffering "no" always;
        proxy_read_timeout 3600s;
        proxy_send_timeout 3600s;
    }

    # SPA + بقیه API ها + /artifacts + /brand /assets /manifest.webmanifest
    location / {
        proxy_pass http://127.0.0.1:8420;
        proxy_http_version 1.1;
        proxy_set_header Connection "";
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
        proxy_set_header X-Forwarded-Proto $scheme;
        proxy_set_header Authorization $http_authorization;

        proxy_read_timeout 300s;
        proxy_send_timeout 300s;
    }

    # اختیاری: بستن مستندات API از دسترس عموم (IP خودتان را جایگزین کنید)
    # location ~ ^/api/(docs|openapi\.json)$ {
    #     allow 203.0.113.10;
    #     deny all;
    #     proxy_pass http://127.0.0.1:8420;
    #     proxy_http_version 1.1;
    #     proxy_set_header Host $host;
    #     proxy_set_header X-Real-IP $remote_addr;
    #     proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
    #     proxy_set_header X-Forwarded-Proto $scheme;
    #     proxy_set_header Authorization $http_authorization;
    # }
}
```

فعال‌سازی و گواهی TLS:
```bash
sudo ln -sf /etc/nginx/sites-available/xiona /etc/nginx/sites-enabled/xiona
sudo nginx -t
sudo systemctl reload nginx

sudo apt install -y certbot python3-certbot-nginx
sudo certbot --nginx -d ai.example.com
```

**فایروال (UFW):**
```bash
sudo ufw allow OpenSSH
sudo ufw allow 'Nginx Full'     # فقط 80 و 443
sudo ufw enable
sudo ufw status
```
پورت `8420` روی `127.0.0.1` گوش می‌دهد و نباید در UFW برای اینترنت باز شود.

#### جایگزین ساده Nginx: Caddy
اگر Caddy نصب دارید، TLS خودکار و تنظیم SSE بسیار کوتاه است (`/etc/caddy/Caddyfile`):
```caddy
ai.example.com {
    request_body {
        max_size 70MB
    }

    reverse_proxy 127.0.0.1:8420 {
        flush_interval -1
        transport http {
            read_timeout 3600s
        }
    }
}
```
سپس `sudo systemctl reload caddy`.

### گام ۸ — نکات امنیتی انتشار عمومی
1. **HTTPS + `XIONA_API_TOKEN` قوی:** توکن، تمام روت‌های `/api/v1/*` را با مقایسه constant-time بررسی می‌کند. هدر `Authorization` را در لاگ پراکسی ثبت نکنید.
2. **سطح پوشش توکن را بدانید:** صفحات SPA، `/api/docs`، `/api/openapi.json` و `/artifacts/*` پشت `require_auth` نیستند. اگر نمونه کاملاً خصوصی می‌خواهید، دسترسی کل سایت را در لایه لبه محدود کنید: **VPN (مثل WireGuard/Tailscale)، Allowlist آی‌پی در Nginx، یا Cloudflare Access**.
3. **تداخل Basic Auth با Bearer:** HTTP Basic Auth و توکن API زیونا هر دو از هدر `Authorization` استفاده می‌کنند؛ گذاشتن Basic Auth هم‌زمان روی `/api/` باعث خراب شدن `Bearer <token>` می‌شود. به‌جای آن از IP allowlist / VPN / Cloudflare Access (که هدر جداگانه دارد) استفاده کنید.
4. **Cloudflare یا CDN جلوی دامنه:** اگر پروکسی ابری فعال است، مطمئن شوید مسیر `/api/v1/chat/stream` کش نمی‌شود، بافر پاسخ ندارد و تایم‌اوت `100s` پیش‌فرض برخی پلن‌ها درخواست‌های طولانی را قطع نمی‌کند؛ در صورت مشکل، زیردامنه `ai.` را `DNS only` بگذارید و Certbot را مستقیم روی Nginx/Caddy نگه دارید.

### گام ۹ — تست انتها‌به‌انتهای روی VPS
```bash
source /opt/xiona/.env
curl -sS -o /dev/null -w "SPA: %{http_code}\n" https://ai.example.com/
curl -sS -H "Authorization: Bearer $XIONA_API_TOKEN" https://ai.example.com/api/v1/system/health
curl -sS https://ai.example.com/api/v1/system/status    # بدون توکن باید 401 بدهد
```
در مرورگر `https://ai.example.com/` را باز کنید، توکن را وارد کنید (در صورت نیاز Refresh)، زبان فارسی را انتخاب کنید و یک نوبت چت ساده مثل `What is 17 * 6?` بفرستید.

### به‌روزرسانی نسخه روی VPS
```bash
sudo systemctl stop xiona        # روی میزبان ۲ گیگابایتی RAM آزاد شود
sudo -u xiona bash -lc '
  set -euo pipefail
  cd /opt/xiona
  git pull --ff-only
  source .venv/bin/activate
  pip install -e ".[vectors,docs,nn,onnx]"
  (cd apps/web && npm ci && npm run build)
'
sudo systemctl start xiona
sudo journalctl -u xiona -n 30 --no-pager
```
اگر نسخه `llama-cpp-python` یا `torch` را ارتقا می‌دهید، دستور نصب همان بخش را با index URL مربوطه تکرار کنید. فایل `index.html` با `Cache-Control: no-cache` و فایل‌های `assets/` هش‌دار با کش طولانی سرو می‌شوند، بنابراین بعد از بیلد جدید کاربران نسخه تازه را می‌گیرند.

---

<a id="sec-shared"></a>

## ۶. هاست اشتراکی cPanel / DirectAdmin — آنچه ممکن است و آنچه نیست

### آیا می‌توان کل زیونا را روی هاست اشتراکی معمولی اجرا کرد؟
**در اکثر هاست‌های اشتراکی: خیر، برای بک‌اند مناسب نیست.** حتی اگر پنل «Setup Python App» یا SSH داشته باشد، بک‌اند زیونا به موارد زیر نیاز دارد که هاست اشتراکی معمولاً نمی‌دهد یا محدود می‌کند:

- **فرایند دائمی (daemon):** پروسه‌های پس‌زمینه معمولاً توسط محدودکننده‌ها یا تایم‌اوت کشته می‌شوند و دسترسی `systemd` ندارید.
- **RAM واقعی حداقل ~۲GB برای خودِ سرویس + مدل:** سقف LVE/CloudLinux روی بسیاری پلن‌ها ۵۱۲MB تا ۱GB است؛ حتی با نصب شدن بسته‌ها، گیت لود مدل `507` می‌دهد یا پروسه OOM می‌شود.
- **افزونه‌های بومی سنگین:** `llama-cpp-python`، `faiss-cpu` و `torch` نیاز به معماری و کتابخانه‌های سازگار و CPU کافی دارند.
- **SSE طولانی بدون بافر:** لایه LiteSpeed/Apache/فایروال وب هاست اشتراکی ممکن است پاسخ استریم را بافر کند یا زود قطع کند.

### چه نوع «هاستی» مناسب زیوناست؟
هنگام خرید هاست این چک‌لیست را از پشتیبانی بپرسید:
- [ ] VPS لینوکسی (KVM) یا سرویس کانتینری با **فرایند دائمی** و بدون kill پروسه پس‌زمینه؛
- [ ] حداقل **۲ vCPU و ۲GB RAM** برای مدل 0.5B — **۴GB یا بیشتر** توصیه می‌شود؛
- [ ] **دیسک ماندگار (Persistent Volume)** حداقل ۸–۱۰GB برای `data/` و مدل‌ها (فایل‌سیستم ephemeral مناسب نیست)؛
- [ ] امکان اجرای باینری‌های بومی Python و دسترسی `venv` (بدون نیاز به root در زمان اجرا)؛
- [ ] پشتیبانی **HTTP streaming / SSE بدون بافر** و تایم‌اوت بلند برای درخواست `POST`؛
- [ ] اجازه آپلود بدنه حداقل **۷۰MB** (اگر ورود سند تا ۶۴MB یا صوت تا ۵۰MB می‌خواهید).

> روی پلتفرم‌های مقیاس‌پذیر ابری نیز **یک replica** با دیسک ماندگار اجرا کنید و Auto-Sleep را خاموش نگه دارید (با Sleep، اولین درخواست کند است و مدل باید دوباره لود شود).

### ترکیب «هاست اشتراکی برای سایت + VPS برای زیونا»
**گزینه ۱ — تمیز و توصیه‌شده (بدون تغییر کد):**
سایت اصلی روی هاست اشتراکی بماند و زیونا روی زیردامنه‌ای مثل `ai.yourdomain.ir` طبق [بخش ۵](#sec-vps) روی VPS سرو شود؛ از سایت اصلی به آن لینک بدهید.

**گزینه ۲ — فایل‌های استاتیک `dist` روی cPanel + پراکسی same-origin به VPS (فقط در صورت پشتیبانی هاست):**
رابط وب آدرس‌های **نسبی** `/api/v1` و `/artifacts` را صدا می‌زند و CORS بک‌اند فقط برای Vite dev (`localhost:5173` / `127.0.0.1:5173`) باز است؛ بنابراین قرار دادن `dist` روی `example.com` و صدا زدن مستقیم بک‌اندِ دامنه دیگر بدون پراکسی same-origin **به CORS می‌خورد**.

اگر — و فقط اگر — هاست اشتراکی شما `mod_rewrite` + `mod_proxy` + `mod_proxy_http` به مقصد خارجی و عبور استریم بدون بافر را اجازه می‌دهد:
1. **محتوای داخل** `apps/web/dist/` (شامل `index.html`, `assets/`, `brand/`, `favicon.ico`, `apple-touch-icon.png`, `manifest.webmanifest`) را در `public_html/xiona/` آپلود کنید.
2. بک‌اند روی `https://ai.yourdomain.ir` (VPS) طبق بخش ۵ بالا باشد.
3. نمونه `public_html/xiona/.htaccess` (آپاچی؛ روی LiteSpeed ممکن است `[P]` خارجی یا SSE بسته باشد):
```apache
RewriteEngine On

# API و خروجی‌های تولیدشده به بک‌اند VPS (same-origin از دید مرورگر)
RewriteRule ^api/(.*)$ https://ai.yourdomain.ir/api/$1 [P,L,QSA]
RewriteRule ^artifacts/(.*)$ https://ai.yourdomain.ir/artifacts/$1 [P,L,QSA]

# فایل‌های واقعی dist مستقیم سرو شوند؛ بقیه مسیرها به SPA fallback بروند
RewriteCond %{REQUEST_FILENAME} -f [OR]
RewriteCond %{REQUEST_FILENAME} -d
RewriteRule ^ - [L]
RewriteRule ^ index.html [L]
```
اگر با این تنظیم خطای `403/500` پراکسی گرفتید یا پاسخ چت یک‌جا و با تأخیر کامل رسید، هاست اشتراکی پراکسی/SSE مناسب ندارد؛ از **گزینه ۱** یا یک **subdomain پراکسی در سطح DNS/Edge** که `/`، `/api/*` و `/artifacts/*` را بدون بافر به VPS می‌فرستد استفاده کنید. برای سرو `dist` از زیرپوشه در حالت کاملاً استاتیک هم بهتر است همان زیردامنه مستقل (ریشه `/`) انتخاب شود تا مسیر `/api/v1` بدون تغییر کد کار کند.

---

<a id="sec-backup"></a>

## ۷. داده‌ها، بکاپ‌گیری و بازیابی

### نقشه داده‌های حساس

| مسیر | محتوا | اهمیت بکاپ |
|---|---|---|
| `$XIONA_DATA_DIR/xiona.db` (+ `-wal`, `-shm`) | گفتگوها، رجیستری مدل‌ها، متادیتای حافظه رمزشده، دیتاست‌ها، جاب‌ها و لاگ ممیزی | حیاتی |
| `$XIONA_DATA_DIR/.xiona_personal.key` | کلید محلی Fernet (سطح دسترسی `0600`) برای رمزنگاری حافظه شخصی | **حیاتی‌ترین فایل:** بدون آن، حافظه شخصی رمزشده قابل بازیابی نیست |
| `$XIONA_DATA_DIR/vectors/` | ایندکس برداری FAISS / NumPy | مهم (قابل بازسازی جزئی، ولی با دیتابیس هماهنگ نگه دارید) |
| `$XIONA_DATA_DIR/datasets/`, `checkpoints/` | نسخه‌های دیتاست و وزن‌های مدل بومی XIONA | در صورت آموزش مدل، حیاتی |
| `$XIONA_DATA_DIR/artifacts/` | خروجی‌های مولد (تصویر/صوت در صورت فعال بودن موتور) | بر اساس نیاز |
| `$XIONA_MODELS_DIR/` | فایل‌های `.gguf` و اکسپورت‌های مدل بومی | بزرگ؛ GGUFهای خارجی را می‌توان دوباره گرفت، اما اکسپورت‌های بومی را بکاپ بگیرید |
| `.env` | تنظیمات و `XIONA_API_TOKEN` | امن و خارج از دسترس عموم نگه دارید |

این مسیرها (`data/`, `.env`, `*.key`, `*.gguf`, `checkpoints/`, `artifacts/`) در `.gitignore` هستند و نباید وارد git شوند.

### بکاپ سازگار روی VPS (توقف کوتاه → آرشیو → استارت)
```bash
sudo systemctl stop xiona
sudo tar --xattrs -czpf "/root/xiona-backup-$(date +%F-%H%M).tar.gz" \
  -C / var/lib/xiona opt/xiona/.env
# در صورت نیاز به مدل‌های بومی/محلی نیز: var/lib/xiona-models را اضافه کنید (حجم بالا)
sudo systemctl start xiona
```
برای بکاپ بدون توقف هم می‌توانید دیتابیس را با `sqlite3 /var/lib/xiona/xiona.db ".backup '/path/xiona.db.bak'"` کپی کنید و همراه آن `.xiona_personal.key`، `vectors/`، `datasets/`، `checkpoints/` و `.env` را هماهنگ بردارید.

### انتقال از لوکال به سرور یا بازیابی
1. سرویس مقصد را متوقف کنید.
2. آرشیو را با همان مالکیت `xiona:xiona` در `XIONA_DATA_DIR` مقصد باز کنید (`data/` با `0700` و کلید با `0600`).
3. مدل‌ها را در `XIONA_MODELS_DIR` جدید قرار دهید؛ اگر مسیر ذخیره‌شده مدل‌ها در `model_registry` عوض شده است، با `xiona models register <مسیر-جدید-model.gguf>` دوباره ثبت کنید.
4. سرویس را استارت و `/api/v1/system/status` را با توکن بررسی کنید.

---

<a id="sec-troubleshooting"></a>

## ۸. عیب‌یابی سریع

| نشانه / خطا | علت محتمل | راه‌حل |
|---|---|---|
| روی `/` JSON با متن `Backend running. Build the frontend...` می‌آید | `apps/web/dist/` ساخته نشده یا `project_root` درست تشخیص نشده | در ریشه پروژه `cd apps/web && npm ci && npm run build`؛ بک‌اند را با `pip install -e ...` نصب و از ریشه پروژه اجرا کنید (`WorkingDirectory=/opt/xiona`). |
| `401 Missing bearer token` / `Invalid bearer token` | `XIONA_API_TOKEN` روشن است و هدر Bearer نرسیده | در UI توکن را در prompt وارد و صفحه را Refresh کنید؛ در Nginx حذف نشدن `Authorization` را چک کنید؛ Basic Auth هم‌زمان روی `/api/` نگذارید. |
| `403 path_violation` / `outside XIONA allowed roots` | فایل مدل یا سند بیرون از `XIONA_ALLOWED_ROOTS` است (یا symlink به بیرون دارد) | پوشه را با **ویرگول** به `XIONA_ALLOWED_ROOTS` اضافه کنید و سرویس را ری‌استارت کنید، یا فایل را داخل `XIONA_MODELS_DIR` / `/srv/xiona-inbox` بگذارید. |
| `403 Network download blocked` | حالت شبکه `strict` است یا رضایت آنلاین داده نشده | برای CLI هر دو مورد `XIONA_NETWORK_MODE=allow_updates` و `--confirm-online`؛ در UI هم تأیید صریح دانلود آنلاین لازم است. |
| `422 ... has no pinned SHA-256 digest` | مدل کاتالوگ هضم پین‌شده ندارد و دانلودر آن را رد می‌کند | مدل دارای SHA پین‌شده (`qwen2.5-0.5b...` یا `qwen2.5-1.5b...`) را انتخاب کنید، یا فایل رسمی را خودتان دانلود و با `xiona models register` ثبت کنید. |
| `507 exceeds safe RAM budget` | RAM آزاد فعلی برای مدل کافی نیست (محافظ ضد OOM درست کار می‌کند) | مدل کوچک‌تر (`0.5B Q4_K_M`) انتخاب کنید، مصرف‌کنندگان سنگین RAM (مرورگر دسکتاپ/کانتینر اضافه/بیلد هم‌زمان) را ببندید یا RAM سرور را افزایش دهید. |
| `503 no_model_available` | هیچ مدل فعالی در سرور لود نشده | با پنل **Models** یا `curl -X POST -H "Authorization: Bearer $TOKEN" https://ai.example.com/api/v1/models/load/qwen2.5-0.5b-instruct-q4_k_m` مدل نصب‌شده را لود کنید (`xiona models load` در ترمینال فرایند جدایی است و با بسته شدنش مدل سرور لود نمی‌ماند). |
| `503 unavailable` در تصویر / inpaint / صوت | بسته یا وزن محلی آن موتور اختیاری نصب نیست | برای چت متنی طبیعی است؛ برای فعال‌سازی، extra مربوط و وزن‌های محلی مطابق مستندات کامپوننت‌ها لازم است. |
| `413 Request Entity Too Large` پشت Nginx | سقف بدنه پراکسی کمتر از فایل است | `client_max_body_size 70m;` (سقف‌های خود برنامه: تصویر ۲۰MB، صوت ۵۰MB، سند ۶۴MB). |
| متن چت تا پایان یک‌جا می‌رسد یا وسط تولید قطع می‌شود | بافرینگ / gzip / تایم‌اوت کوتاه پراکسی یا CDN | برای `/api/v1/chat/stream`: `proxy_buffering off`, `gzip off`, `X-Accel-Buffering: no`, `proxy_read_timeout 3600s`؛ در Caddy `flush_interval -1`؛ در CDN کش/بافر آن مسیر را خاموش کنید. |
| تغییرات UI دیده نمی‌شود | بیلد قدیمی `dist` یا اجرای سرویس از کپی دیگری از کد | `npm run build` را در همان `apps/web` زیر `project_root` سرویس اجرا کنید؛ مسیر `WorkingDirectory` را در `systemctl cat xiona` چک کنید. |
| `Address already in use` روی `8420` | نمونه دیگری از سرور در حال اجراست | `ss -ltnp | grep 8420`؛ نمونه قبلی را متوقف کنید یا `XIONA_PORT` / `--port` دیگری بدهید. |
| `pytest` یا `npm run build` روی VPS ‏۲ گیگابایتی OOM می‌دهد | مدل لودشده + تست/بیلد هم‌زمان RAM را پر می‌کند | اول `systemctl stop xiona` (یا `xiona models unload`)، بعد بیلد/تست، سپس `systemctl start xiona`؛ Swap نیز برای جهش‌ها کمک می‌کند. |
| خطای نصب `llama-cpp-python` / `torch` | پایتون < 3.10، پایتون ۳۲‌بیتی، یا نبود wheel برای پلتفرم | پایتون ۶۴‌بیتی 3.11–3.13 و `pip` به‌روز استفاده کنید؛ index URL نسخه CPU را مطابق راهنما بدهید؛ روی ویندوز نصب با `--only-binary=:all:` و ایندکس `abetlen` از [بخش ۳](#sec-platforms) بدون کامپایل C++ ویل آماده می‌گیرد (یا WSL2 / Build Tools C++ + CMake). |
| ویندوز: `Unable to create process using '...\python.exe -m venv .venv'` | لانچر `py` به پایتون حذف‌شده/پرتابل دیگری در رجیستری اشاره می‌کند یا `PYTHONHOME`/`VIRTUAL_ENV` کهنه ست شده | `Remove-Item Env:PYTHONHOME, Env:PYTHONPATH, Env:VIRTUAL_ENV -ErrorAction SilentlyContinue` و ساخت venv با مسیر مستقیم `& "$env:LOCALAPPDATA\Programs\Python\Python312\python.exe" -m venv .venv` ([بخش ۳](#sec-platforms)). |
| ویندوز: `npm.ps1 cannot be loaded because running scripts is disabled` | PowerShell شِیم `npm.ps1` را به‌خاطر ExecutionPolicy مسدود می‌کند | `npm.cmd ci` و `npm.cmd run build` بزنید، یا `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`. |
| ویندوز (PS 5.1): `NativeCommandError` با خط اول `xiona.exe : Traceback (most recent call last):` در مرحله `Checking local models` | در Windows PowerShell 5.1 ترکیب `$ErrorActionPreference='Stop'` با `2>$null` اولین خط stderr برنامه native را به خطای توقف‌کننده تبدیل می‌کند و ادامه Traceback پایتون را پنهان می‌کند | نسخه به‌روز `windows_quickstart.ps1` با `Invoke-NativeCapture` خروجی stdout/stderr را جدا و کامل نشان می‌دهد. برای دیدن خطای واقعی بدون نصب مجدد، در `D:\xiona` دستور `.\.venv\Scripts\xiona.exe models list` را **بدون `2>$null`** اجرا کنید؛ پایتون، پکیج‌ها و بیلد وب از قبل نصب‌اند. |
| `RuntimeError: NumPy was built with baseline optimizations: (X86_V2) but your machine doesn't support: (X86_V2)` | ویل‌های رسمی **NumPy ≥ 2.4** روی x86_64 (از جمله `win_amd64`) حداقل `SSE4.2`/`POPCNT` می‌خواهند؛ CPU قدیمی‌تر یا VM با مدل عمومی `qemu64`/`kvm64` آن را ندارد | `windows_quickstart.ps1` این حالت را خودکار تشخیص می‌دهد و `numpy<2.4` (ویل `2.3.x` با baseline ‏`SSE3`، سازگار با `faiss-cpu`) می‌گذارد. دستی: `.\.venv\Scripts\python.exe -m pip install --only-binary=:all: "numpy<2.4"`. اگر VM است، بهتر است مدل CPU را روی `host` یا `x86-64-v2` بگذارید و VM را کامل خاموش/روشن (cold start) کنید؛ نسخه نصب‌شده NumPy را بعداً با `pip install -U numpy` بدون چک CPU ارتقا ندهید. |
| `OSError: [WinError -1073741795] Windows Error 0xc000001d` (یا خروج `-1073741795`) هنگام `import llama_cpp` | `STATUS_ILLEGAL_INSTRUCTION`: ویل‌های آماده `abetlen` برای `win_amd64` حاوی کد `AVX2`/`FMA`/`SSE4.2` هستند و روی CPUهای قبل از آن (مثل Core2 Quad Q9650) یا VM با `qemu64`/`kvm64` اجرا نمی‌شوند؛ **به VC++ Redistributable مربوط نیست و دانگرید به ویل دیگر `abetlen` هم جواب نمی‌دهد** | NumPy (`<2.4`) و `faiss-cpu` روی Q9650 سالم‌اند. برای VM مدل CPU را `host`/`x86-64-v2` کنید؛ برای CPU فیزیکی قدیمی یک‌بار با MSVC C++ Build Tools ویل بدون AVX بسازید ([بخش ۳](#sec-platforms) و زیرِ همین جدول: `GGML_NATIVE=OFF` + خاموش کردن `GGML_SSE42/AVX/AVX_VNNI/AVX2/AVX512/FMA/F16C/BMI2`) و با `-LlamaCppSpec <مسیر .whl>` یا `pip install <مسیر .whl>` نصب کنید. |
| ویندوز / pip: `SSL: RECORD_LAYER_FAILURE` (یا قطع TLS به `pypi.org` / `files.pythonhosted.org`) | ناپایداری مسیر TLS بین OpenSSL پایتون و CDN (VPN/پروکسی/TUN، TLS inspection آنتی‌ویروس، یا افت لحظه‌ای شبکه)؛ `curl.exe` ویندوز از Schannel استفاده می‌کند و ممکن است سالم کار کند | اول با `--retries 8 --timeout 60` امتحان کنید و پروکسی/VPN/فیلترینگ TLS آنتی‌ویروس را چک کنید؛ **`--trusted-host` خطای record-layer را حل نمی‌کند و امنیت TLS را کم می‌کند**. برای بیلد `llama-cpp` بدون AVX از `windows_build_llama_noavx.ps1 -FetchWithCurl` (دانلود با `curl.exe` + تطبیق SHA-256 پین‌شده PyPI + نصب `--no-index`) و سپس `windows_quickstart.ps1 -SkipDependencyInstall` روی `.venv` کامل استفاده کنید. |
| ویندوز: `OSError: [WinError 126]` / `DLL load failed` هنگام `import faiss` یا `import llama_cpp` | یک DLL بومی (اغلب ران‌تایم Microsoft Visual C++ x64 یا OpenMP) روی سیستم پیدا نمی‌شود | Microsoft Visual C++ Redistributable x64 را نصب/تعمیر کنید (`winget install -e --id Microsoft.VCRedist.2015+.x64` یا `https://aka.ms/vs/17/release/vc_redist.x64.exe`) و سپس `.\.venv\Scripts\python.exe -c "import faiss, llama_cpp; print('native imports OK')"` را بزنید. اگر FAISS لود نشود، XIONA به ایندکس دقیق NumPy برمی‌گردد؛ اگر اسنپ‌شات قبلی با FAISS ساخته شده باشد، موتور حافظه آن را با پسوند `.faiss-unavailable.bak` نگه می‌دارد و ایندکس NumPy (با همان رمزنگاری) را از SQLite بازسازی می‌کند؛ جزئیات خطای `llama_cpp` در `xiona status` / `/api/v1/system/health` دیده می‌شود. |

بیلد یک‌باره `llama-cpp-python` بدون AVX روی ویندوز برای CPUهای قدیمی (مثل Core2 Quad Q9650):
```powershell
# ۱) اگر MSVC C++ Build Tools ندارید (چند گیگابایت دانلود + تأیید UAC)، یک‌بار نصب و PowerShell را باز/بسته کنید:
winget install -e --id Microsoft.VisualStudio.2022.BuildTools --override "--passive --wait --add Microsoft.VisualStudio.Workload.VCTools --includeRecommended"

# ۲) ساخت ویل در .\wheelhouse، نصب در همان .venv و تست native با فایل .py موقت:
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\windows_build_llama_noavx.ps1

# ۲-الف) اگر pip به‌خاطر SSL: RECORD_LAYER_FAILURE به pypi.org وصل نمی‌شود ولی curl.exe ویندوز وصل می‌شود:
# دانلود با Schannel + تطبیق اجباری SHA-256 رسمی PyPI + نصب --no-index (بدون --trusted-host):
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\windows_build_llama_noavx.ps1 -FetchWithCurl

# ۳) ادامه نصب/اجرای XIONA با همان ویل محلی (بدون بازگشت به ویل AVX2):
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\windows_quickstart.ps1 -LlamaCppSpec (Get-ChildItem .\wheelhouse\llama_cpp_python-0.3.38-*.whl | Sort-Object LastWriteTime -Descending | Select-Object -First 1).FullName

# ۳-الف) وقتی .venv از قبل کامل است و شبکه pip ناپایدار است، بدون تماس مراحل pip با ایندکس:
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\windows_quickstart.ps1 -SkipDependencyInstall -ConfirmOnline
```
این اسکریپت `VsDevCmd.bat -arch=amd64` را پیدا و import می‌کند، در صورت وجود `cmake`/`ninja` همراه VS (`CommonExtensions\Microsoft\CMake`) را به `PATH` اضافه می‌کند و فقط ابزارهای بیلد غایب (`scikit-build-core`/`pathspec` و در نبودشان `cmake`/`ninja`) را به‌صورت ویل می‌گیرد. `CMAKE_ARGS` برابر است با: `-DGGML_NATIVE=OFF -DGGML_SSE42=OFF -DGGML_AVX=OFF -DGGML_AVX_VNNI=OFF -DGGML_AVX2=OFF -DGGML_AVX512=OFF -DGGML_FMA=OFF -DGGML_F16C=OFF -DGGML_BMI2=OFF`. در حالت `-FetchWithCurl` فایل‌های پین‌شده (`scikit_build_core 1.1.2`، `pathspec 1.1.1`، `packaging 26.4` در نبودن یا قدیمی‌بودن `<23.2`، در صورت نیاز `cmake 4.5.1`/`ninja 1.13.2`، و `llama_cpp_python-0.3.38.tar.gz`) با `curl.exe` گرفته و پیش از نصب `--no-index` SHA-256 آن‌ها با هضم رسمی PyPI تطبیق داده می‌شود؛ فایل سالم قبلی در `.\wheelhouse\downloads` دوباره دانلود نمی‌شود. NumPy `2.3.x` (`<2.4`) و `faiss-cpu` دست‌نخورده سازگار می‌مانند.

مشاهده لاگ زنده روی VPS:
```bash
sudo journalctl -u xiona -f
# لاگ دقیق‌تر موقت: XIONA_LOG_LEVEL=DEBUG در .env و سپس sudo systemctl restart xiona
```

---

<a id="sec-checklist"></a>

## ۹. چک‌لیست نهایی و دستورهای پرکاربرد

### بعد از نصب
- [ ] `xiona status` پروفایل سخت‌افزار و مدل نصب‌شده را درست نشان می‌دهد.
- [ ] `GET /` رابط وب را برمی‌گرداند (نه پیام `Build the frontend`).
- [ ] `GET /api/v1/system/health` کد `200` می‌دهد (با هدر Bearer اگر توکن فعال است).
- [ ] در حالت LAN/VPS، `XIONA_API_TOKEN` قوی تنظیم شده و پورت `8420` مستقیم در اینترنت باز نیست.
- [ ] یک نوبت چت انگلیسی (`What is 17 * 6?`) و یک فرمان حافظه فارسی (`یادت باشه که پاسخ‌های کوتاه ترجیح می‌دهم`) تست شده‌اند.
- [ ] از `$XIONA_DATA_DIR` به‌ویژه **`.xiona_personal.key`** و از `.env` بکاپ امن گرفته شده است.

### مرجع سریع دستورها
```bash
# اجرا / توقف / وضعیت (VPS)
sudo systemctl start xiona
sudo systemctl stop xiona
sudo systemctl restart xiona
sudo journalctl -u xiona -f

# داخل venv از ریشه پروژه (ثبت/دانلود مدل و مشاهده وضعیت)
xiona status
xiona models list
xiona models register /path/to/model.gguf
xiona serve --host 127.0.0.1 --port 8420

# Load / Unload روی سرورِ در حال اجرا (همان کاری که دکمه‌های پنل Models می‌کنند):
curl -X POST -H "Authorization: Bearer $XIONA_API_TOKEN" \
  http://127.0.0.1:8420/api/v1/models/load/qwen2.5-0.5b-instruct-q4_k_m
curl -X POST -H "Authorization: Bearer $XIONA_API_TOKEN" \
  http://127.0.0.1:8420/api/v1/models/unload

# دستورهای مستقل CLI (وقتی سرور متوقف است یا مدلش unload شده تا RAM دوباره مصرف نشود):
xiona models load qwen2.5-0.5b-instruct-q4_k_m
xiona models unload
xiona chat "What is 17 * 6?" --temp 0
xiona chat --repl --lang fa
xiona learn ingest /path/to/document.pdf               # پیش‌فرض: pending تا تأیید شود
xiona learn ingest /path/to/trusted.pdf --verified     # فقط برای اسناد مورد اعتماد خودتان
```

مستندات تکمیلی:
- [`README.md`](../README.md) — شروع سریع انگلیسی و نمای کلی معماری؛
- [`API.md`](API.md) — مرجع کامل REST و SSE و کدهای خطا؛
- [`ARCHITECTURE.md`](ARCHITECTURE.md) — چرخه عمر درخواست، قراردادها و ساختار داده؛
- [`TESTING.md`](TESTING.md) — اجرای ۴۶ تست خودکار و تست‌های مرورگری UI/Responsive؛
- [`UI_BRANDING.md`](UI_BRANDING.md) — توکن‌های Glisse، RTL، بریک‌پوینت‌ها و تولید دارایی‌های برند.
