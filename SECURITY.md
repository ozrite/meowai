# Security Policy

MeowAI runs models locally and can expose an HTTP API and agent tools on your machine, so we take security reports seriously.

## Supported versions
The latest `0.1.x` release on `main` receives security fixes.

## Reporting a vulnerability
**Please do not open a public issue for vulnerabilities.**

- Preferred: GitHub private vulnerability reporting — https://github.com/ozrite/meowai/security/advisories/new
- Or email **asad.ra@gmail.com** with `MeowAI security` in the subject.

Include: affected version, platform, reproduction steps or proof of concept, impact, and any suggested fix. We aim to acknowledge reports within a few days and will credit researchers who want credit. Please give us reasonable time to ship a fix before public disclosure.

## Security model & defaults (what to know)
- **Loopback by default.** `meowd` binds `127.0.0.1:18787`. Do not expose it to untrusted networks without a reverse proxy, TLS, and strong API keys.
- **API keys** are stored Argon2id-hashed with a short lookup prefix; scopes (`chat`, `models:read`, `models:download`, `extensions`, `admin`) limit what each key can do. The desktop session key lives in `MEOWAI_HOME/run/local-api-key` (mode `0600`) and cannot be revoked from the UI; rotate it by deleting the file and restarting MeowAI.
- **`/api/bootstrap`** only answers loopback clients and returns the desktop key so the local UI can connect. Disable it with `MEOWAI_LOCAL_BOOTSTRAP=0` if you bind to LAN (`MEOWAI_BIND=0.0.0.0:...`).
- **CORS** only allows `localhost` / `127.0.0.1` / Tauri origins.
- **Agent tools** run only when a model call is authorized and only for tools enabled in Extensions:
  - Read/list tools are confined to your home directory with traversal/symlink checks; `write_file` and `run_command` are **disabled by default** and are capabilities of the server process when enabled (use with care, especially with untrusted prompts/models).
  - Browser tools fetch web content on your behalf — treat fetched pages as untrusted input to the model.
  - MCP servers are local commands **you** configure in an extension record; MeowAI does not ship remote code.
  - Tool output fed back to the model is truncated; the agent loop is capped at 4 tool rounds.
- **Model downloads** come from Hugging Face over HTTPS; SHA-256 is verified when the Hub publishes it. Models are third-party data — check their licenses and trust before running.
- **No telemetry.** MeowAI phones home to nobody. Web searches/fetches are user-triggered tool calls.

## Hardening checklist for shared machines
- Keep the daemon on `127.0.0.1`; use per-client API keys with least privilege.
- Leave `run_command` / `write_file` disabled unless you need them; keep an eye on enabled MCP servers.
- Rotate `run/local-api-key` if it may have been exposed; revoke unused keys in **API Keys**.
- Treat model files as untrusted input; there is no sandbox around llama.cpp itself — run MeowAI under your normal OS account.
- macOS builds are ad-hoc signed (not notarized yet): verify the DMG's SHA-256 against `SHA256SUMS.txt` from the official GitHub release before installing, and don't run copies from other sources.
