# Voice & dictation

MeowAI v0.6 adds a full voice loop to Chat: **read replies aloud** and **dictate prompts** — with local-first paths, honest fallbacks and clear settings. Everything is available from **Chat settings** or the composer pills and is stored in your browser profile (`meowai.chatSettings`).

## Read aloud (text-to-speech)

- **Per message:** every finished assistant reply has a **Read aloud** button in its footer; click again (**Stop**) to stop. Works on replies loaded from history too.
- **Auto-read:** turn on **Auto-read replies** in Chat settings — each new final reply starts speaking automatically (reasoning-only or stopped replies are skipped).
- **Voices & rate:** pick any macOS **system voice** (`say -v '?'` — typically 150–200+ including `Samantha`, `Daniel`, `Albert`, `Aman`, `Piya`, `Montse`, …) and a **Speaking rate** slider (110–280, default 185). Voices are listed as `Name · locale`.
- **How it works (streaming):** the web UI calls `POST /api/voice/stream` with a `fetch` body reader; the daemon runs the macOS `say` voice to a temporary WAV, watches the growing file, and streams 16-bit mono 22.05 kHz PCM over chunked HTTP as soon as the `data` chunk exists. Chat decodes Int16 chunks and schedules them gaplessly through a Web Audio `AudioContext`, so a long reply starts in **~1.3 s** instead of after full synthesis (a 1260-char reply previously took ~13 s before the first sound). `POST /api/voice/speak` still returns a complete WAV (`audio/wav`) for API callers. Nothing leaves your machine; temp files are deleted on completion/cancel and the child `say` process is killed.
- **Fallback:** on non-macOS daemons or if playback fails, Chat falls back to the browser's built-in `speechSynthesis` (rate scaled from your slider, default language `en-US`). The Voice box shows `System voices (say) + browser fallback` or `Browser speech synthesis`.
- **Limits:** text is capped at **20,000 characters** per request (Chat sends up to 14,000 plain-text chars, browser fallback up to 12,000); `voice` must be 1–60 chars of letters/digits/spaces and `._-()`; `rate` is clamped to 90–320 on the server. TTS is currently macOS-only (`say`); other platforms use browser speech synthesis. Streaming is raw PCM with `x-meowai-sample-rate`, `x-meowai-channels`, `x-meowai-bits` headers.

### API

| Method & path | Scope | Body → response |
| --- | --- | --- |
| `GET /api/voice/voices` | `chat` | → `{tts, voices: [{name, locale, sample}], speakChars: 20000, whisper: {installed, cli, model, hint}}` |
| `POST /api/voice/stream` | `chat` | `{text, voice?, rate?}` → chunked raw PCM (LEI16 mono 22050 Hz; headers `x-meowai-sample-rate`, `-channels`, `-bits`) |
| `POST /api/voice/speak` | `chat` | `{text, voice?, rate?}` → `audio/wav` bytes (JSON error on failure) |
| `POST /api/voice/transcribe` | `chat` | `{audio: base64, language?}` → `{text}` (or 400 with installation hint when whisper-cli is missing) |

## Dictation (speech to text)

- **Mic pill:** click **Dictate** in the composer toolbar. While listening the pill shows a pulsing red dot and `Listening…`; the footer says *“Listening… speak now. Press the mic again to stop.”* Click again (or send the message) to stop. Spoken text is appended to whatever you already typed; interim words are shown live in the composer.
- **Primary path — browser speech recognition:** uses `SpeechRecognition` / `webkitSpeechRecognition` with your chosen **Dictation language** (`en-US`, `en-GB`, `en-IN`, `ur-PK`, `hi-IN`, `ar-SA`, `es-ES`, `fr-FR`, `de-DE`, `pt-BR`, `zh-CN`, `ja-JP`). Works in Chromium-based browsers (Chrome, Edge, and browsers built on them) and in macOS WebKit/webviews where the system speech service is available. **Privacy note:** the browser's own recognizer may send audio to its speech provider (e.g. Google/Apple); MeowAI never sees or uploads the audio in this path.
- **Offline fallback — recording → local whisper:** if live recognition is unavailable or fails to start and `whisper-cli` is installed, Chat records with `MediaRecorder` until you press the mic again, base64-encodes the clip and calls `POST /api/voice/transcribe`. The daemon converts it to 16 kHz mono WAV with macOS `afconvert` and runs `whisper-cli -m <model> -f <wav> -nt -l <lang>`, returning `{text}` which is inserted into the composer. Nothing leaves your machine.
- **Installing the local recognizer (optional):** `GET /api/voice/voices` reports `whisper.{installed, cli, model, hint}`. Put `whisper-cli` and a model file (recommended `ggml-base.bin`, 147 MB) in `~/.meowai/bin/whisper/`, or point `MEOWAI_WHISPER_CLI` at a `whisper-cli` binary. The Voice box shows `· whisper ready` once found. See [whisper.cpp](https://github.com/ggml-org/whisper.cpp) for building `whisper-cli` and downloading `ggml-base.bin` from `ggerganov/whisper.cpp` on Hugging Face. (whisper.cpp does not publish a macOS prebuilt archive, so this is not bundled by default.)
- **Permissions:** the desktop app's `Info.plist` includes `NSMicrophoneUsageDescription` and `NSSpeechRecognitionUsageDescription`. On first use macOS/browser will ask for microphone (and speech recognition) permission — allow it. If permission is denied or no microphone is present, Chat shows a clear message explaining how to fix it instead of failing silently.

## All chat options

Chat settings (sliders pill in the composer) exposes the full set of generation and behavior controls:

| Group | Options |
| --- | --- |
| Sampling | **Temperature** (0–2), **Top P** (0.05–1), **Top K** (off / 10 / 20 / 40 / 64 / 100), **Repeat penalty** (1.0–1.5), **Seed** (`-1` = random each reply, or a fixed integer), **Max reply tokens** (256–4096), **System prompt** + 6 one-click **Prompt presets** |
| Behavior | **Thinking** (composer pill), **Agent tools** (composer pill), **Vision** (allow images & video frames — requires a projector via Model Hub → Add vision) |
| Voice | **Read-aloud voice**, **Speaking rate**, **Auto-read replies**, **Dictation language** |

All options are validated on load, persisted in `localStorage` under `meowai.chatSettings`, sent with each request (`temperature`, `max_tokens`, `top_p`, `top_k`, `repeat_penalty`, `seed`, `chat_template_kwargs.enable_thinking`, `tools`), and restored by **Reset**.

## Privacy summary

- Read-aloud via `say`: fully on-device (macOS system voices); audio is generated and played locally.
- Offline dictation via whisper: fully on-device; only the local daemon sees your audio bytes.
- Browser speech recognition (live dictation): handled by your browser/system speech service — may use the network depending on the browser; disable it by not using the mic pill or use a whisper install without browser live recognition.
- Chat text, attachments and replies are never sent to MeowAI servers — there are none.
