# HTTP API

Default base: `http://127.0.0.1:18787`. All `/api/*` and `/v1/*` requests need
`Authorization: Bearer <key>` or `x-api-key: <key>`. `/health` and
`/api/bootstrap` are unauthenticated; bootstrap is loopback-only.

## Public

| Method | Path | Notes |
| --- | --- | --- |
| GET | `/health` | `status`, `version`, `home`, `llamaServer`, `llamaVersion`, `loaded`, `name`, `uptimeSeconds` |
| GET | `/api/bootstrap` | loopback only: `apiKey`, `baseUrl`, `openaiBaseUrl`, `home`, `version` |

## Admin

| Method | Path | Scope | Body / result |
| --- | --- | --- | --- |
| GET | `/api/overview` | any | hardware, ledger stats, loaded model, active downloads |
| GET | `/api/hardware` | any | live hardware snapshot |
| GET | `/api/models` | any | `{models: ModelGroupView[]}` |
| POST | `/api/models/load` | admin | `{groupId, contextSize?}` → `{loaded}` |
| POST | `/api/models/unload` | admin | `{loaded: null}` |
| POST | `/api/models/resume` | models:download | `{groupId?}` → `{started: string[]}` |
| POST | `/api/models/draft` | models:download | `{groupId, filename?}` → `{filename, started}` — download/attach the best (or a specific) MTP/DFlash draft head for a Hub model |
| POST | `/api/models/draft/remove` | admin | `{groupId}` → `{removed}` — remove the attached draft head (artifact + file) |
| POST | `/api/models/projector` | `models:download` | `{groupId, filename?}` → `{filename, started}` — download/attach a multimodal `mmproj` projector for images & video frames |
| POST | `/api/models/projector/remove` | `admin` | `{groupId}` → `{removed}` — remove the attached projector artifact and file (refused while loaded) |
| GET | `/api/context/sessions` | `chat` | list disk-backed chat sessions → `{sessions:[{id,title,createdAt,updatedAt,messages,bytes}], dir, files, bytes}` |
| GET | `/api/context/sessions/{id}` | `chat` | full stored chat session → `{session}` |
| PUT | `/api/context/sessions/{id}` | `chat` | store/replace a chat session `{id?,title,createdAt,updatedAt,messages}` → `{session}` |
| DELETE | `/api/context/sessions/{id}` | `chat` | delete a stored chat session → `{removed, id}` |
| POST | `/api/context/graph/{id}` | `chat` | store/replace the chat's memory-graph JSON (≤ 2 MB) → `{stored, id, bytes}` |
| GET | `/api/voice/voices` | `chat` | → `{tts, voices: [{name, locale, sample}], speakChars: 5000, whisper: {installed, cli, model, hint}}` |
| POST | `/api/voice/speak` | `chat` | `{text, voice?, rate?}` (text ≤ 5000 chars) → `audio/wav` PCM 16-bit mono 22.05 kHz (local macOS `say`; browser speechSynthesis fallback in UI) |
| POST | `/api/voice/transcribe` | `chat` | `{audio: base64, language?}` → `{text}` — local `afconvert` + `whisper-cli`; 400 with install hint if whisper is not installed |
| POST | `/api/models/delete` | admin | `{groupId}` → `{removed: true}` |
| GET | `/api/hub/presets` | models:read | curated repos (`HubPreset[]`) |
| GET | `/api/hub/search?q=&limit=&uncensoredOnly=&recommended=&sortByFit=` | models:read | `{items, query, recommendedCount, machine}` — each item carries machine `fit`, best variant, `recommended`, `suitability`, `recommendation` |
| GET | `/api/hub/model?repoId=&refresh=` | models:read | quant variants with per-machine `fit`, `recommendedVariantKey`, `draftHeads` |
| POST | `/api/hub/download` | models:download | `{repoId, variantKey, withDraft?, withProjector?}` → `{groupId, started}` |
| POST | `/api/hub/cancel` | models:download | `{groupId}` → `{cancelled}` (partial data kept) |
| GET | `/api/inventory` | any | artifacts, stats, orphan partials, incomplete groups |
| GET | `/api/doctor` | any | checks, reconcile summary, stats |
| POST | `/api/repair` | models:download | reconcile, drop orphan partials, resume all |
| GET | `/api/keys` | admin | `{keys, availableScopes}` |
| POST | `/api/keys` | admin | `{name, scopes[]}` → `{key, record, notice}` (key shown once) |
| DELETE | `/api/keys/{id}` | admin | `{revoked}` |
| GET | `/api/extensions` | extensions | `{extensions}` |
| POST | `/api/extensions` | extensions | `{kind, name, description?, config?, enabled?, source?, version?}` → `{extension}` |
| PATCH | `/api/extensions/{id}` | extensions | `{enabled}` → `{extension}` |
| DELETE | `/api/extensions/{id}` | extensions | `{removed}` (built-in tools can be toggled, not removed) |
| GET | `/api/tools` | chat | enabled agent tools (built-in + MCP) as OpenAI-style function definitions |
| POST | `/api/tools/call` | extensions | `{name, arguments}` → `{ok, name, result}` or `{ok:false, name, error}` |
| GET | `/api/settings` | admin | daemon configuration summary |

## OpenAI-compatible

| Method | Path | Scope | Notes |
| --- | --- | --- | --- |
| GET | `/v1/models` | models:read | ready models as OpenAI model objects |
| GET | `/v1/models/{id}` | models:read | one ready model |
| POST | `/v1/chat/completions` | chat | `stream: true` yields SSE pass-through |
| POST | `/v1/completions` | chat | legacy completions |
| POST | `/v1/embeddings` | chat | proxied when the model supports embeddings |
| POST | `/v1/responses` | chat | proxied for compatible models |

`model` accepts a group id (`mdl_…`), repo id (`unsloth/Qwen3.5-0.8B-GGUF`),
filename, variant label, `auto`, or any value when exactly one model is ready.
The proxy loads the model on demand; swapping models unloads the previous one.

### Example

```bash
curl http://127.0.0.1:18787/v1/chat/completions \
  -H "Authorization: Bearer $MEOWAI_KEY" \
  -H "Content-Type: application/json" \
  -d '{"model":"auto","stream":true,
       "messages":[{"role":"user","content":"Say hi in five words."}]}'
```

## Errors

Admin/API errors use `{"error":{"code":<http status>,"message":"…","type":"…"}}`.
The OpenAI gateway mirrors OpenAI's error envelope.

## Environment

| Variable | Default | Purpose |
| --- | --- | --- |
| `MEOWAI_HOME` | `~/.meowai` (`./.meowai` dev) | single root folder |
| `MEOWAI_BIND` | `127.0.0.1:18787` | daemon bind address |
| `MEOWAI_LLAMA_SERVER` | auto | explicit llama-server path |
| `MEOWAI_WEB_DIR` | built-in finder | override UI `dist/` |
| `MEOWAI_HF_ENDPOINT` | `https://huggingface.co` | Hugging Face mirror |
| `HF_TOKEN` | — | read token for gated repos |
| `MEOWAI_IDLE_UNLOAD_SECS` | `900` | auto-unload idle model (`0` off) |
| `MEOWAI_RESERVE_RAM_MIB` | `2048` | memory kept free for the OS/apps |
| `MEOWAI_STARTUP_TIMEOUT_SECS` | `300` | model load timeout |
| `MEOWAI_LOCAL_BOOTSTRAP` | `1` | allow loopback bootstrap key |
