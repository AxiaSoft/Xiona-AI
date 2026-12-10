# 13 — Security and Privacy Layer

**Source:** `src/xiona/security/{crypto,paths,pii,auth,audit}.py`
**Primary classes:** `SecretBox`, `PathGuard`, `PIIRedactor`, `Authenticator`, `AuditLog`
**Status:** ✅ Available

## Responsibility
Protects local user data at rest, confines filesystem access, prevents PII leakage into training artifacts, authenticates remote API callers when configured, enforces offline mode, and records security-relevant actions in an append-only audit trail.

## 1. Authenticated Encryption at Rest (`SecretBox` — `crypto.py`)
- Construction: **Fernet** (`cryptography.fernet`) = AES-128-CBC + HMAC-SHA256 (encrypt-then-MAC), prefixed `enc:v1:`.
- Key lifecycle: auto-generated at `data/keys/personal_memory.key` with `os.open(..., O_WRONLY | O_CREAT | O_EXCL, 0o600)`.
- Scope: personal memory content in SQLite (and encrypted FAISS/NumPy vector snapshots in `data/vectors/memory.index`).
- Tamper/wrong-key handling: `InvalidToken` raises `ValueError("Personal memory decryption failed: wrong or rotated local key.")` rather than returning corrupted plaintext.
- Controlled by `XIONA_ENCRYPT_PERSONAL_MEMORY=true` (default).

## 2. Filesystem Confinement (`PathGuard` — `paths.py`)
- Roots: `XIONA_ALLOWED_ROOTS` (defaults to `./data`, `~/.cache/xiona/models`, `./configs`, `./tests/fixtures`).
- `resolve(path, must_exist=True)` calls `Path.resolve(strict=...)`, resolving symlinks, and requires the resolved path to be inside an allowed root (not merely a string prefix, so `/data_evil` and symlink escapes are rejected).
- Raises `PathViolationError(PermissionError)` → HTTP **403**.
- Applied to document ingestion (`ingest-path`), external model registration/loading, ONNX export paths, image `init_image` / `mask_image` / `model_dir`, STT audio, and vision images.

## 3. PII Redaction (`PIIRedactor` — `pii.py`)
Applied before approved samples are written into training datasets (`XIONA_REDACT_PII_IN_DATASETS=true`):
- Emails → `[REDACTED_EMAIL]`
- International/local phone numbers → `[REDACTED_PHONE]`
- IPv4 addresses → `[REDACTED_IPV4]`
- **Luhn-validated** payment card numbers (spaces/dashes normalized) → `[REDACTED_CARD]`, while non-Luhn 16-digit order/serial IDs (e.g. `1234567812345678`) are preserved to avoid corrupting technical data.
- Common API key shapes (`sk-...`, bearer-like secrets) → `[REDACTED_API_KEY]`
Returns `RedactionResult(text, counts)`; counts are stored in dataset manifests.

## 4. API Authentication (`Authenticator` — `auth.py`)
- Disabled by default for single-user local usage; set `XIONA_API_TOKEN=<secret>` to enable.
- FastAPI dependency `require_auth` checks `Authorization: Bearer <token>` using `hmac.compare_digest` (constant-time) on all `/api/v1/*` routes → **401** on mismatch.
- The SPA reads an optional token from `sessionStorage.getItem('xiona_token')` (never persisted to `localStorage` by XIONA code) and prompts on 401.

## 5. Network Mode (`XIONA_NETWORK_MODE`)
- `strict` (default): XIONA code paths perform no outbound downloads. Model downloads are rejected with **403** even if a caller passes `confirm_online=true`.
- `allow_updates`: permits **explicit user-consented** catalog downloads only, each requiring `confirm_online=True` and a pinned SHA-256 digest. Chat, memory, evaluation, and training never make network calls in either mode.

## 6. Append-Only Audit Log (`AuditLog` — `audit.py`)
- SQLite `audit_log` table recording timestamp, action, and JSON details for model loads/unloads/downloads/hash mismatches, memory status changes/deletions, document verification, dataset builds, and training jobs.
- Exposed read-only via `GET /api/v1/system/audit?limit=12` and shown in the System panel.

## 7. Web UI & HTTP Hardening
- **XSS-safe rendering:** `SafeRichText` parses fenced code blocks and bold spans into React elements; **zero** `dangerouslySetInnerHTML` anywhere in `apps/web`.
- **Prompt-injection isolation:** retrieved memories are wrapped as untrusted data in the system prompt.
- **CORS & framing:** CORS restricted to local Vite dev origin and the sandbox preview host pattern; no permissive `*` credentials; `referrer` meta set to `no-referrer`; upload size/type limits enforced (audio ≤ 50 MB, images ≤ 20 MB).

## Tests
`tests/test_security.py` (3 tests) + encryption-at-rest assertions in `tests/test_memory.py` + auth / 403 network-gate / 403 traversal tests in `tests/test_api.py`.
