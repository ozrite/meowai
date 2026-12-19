# Extending MeowAI

MeowAI keeps a registry of installable capabilities in the same ledger as
models, so features, MCP servers, skills, and tools are added, toggled, and
removed from one place — the **Extensions** page or `/api/extensions`.

## Kinds

| Kind | What it stores today | Direction |
| --- | --- | --- |
| `skill` | name, description, source, version, JSON config | Loaded as system-prompt fragments / instructions for chat |
| `mcp` | connection config (command, args, env or URL) | Managed MCP servers the agent loop can call |
| `feature` | flag-style capability record | First-class product toggles |
| `tool` | HTTP/tool definition | Callable tools exposed to the chat loop |

An extension record looks like:

```json
{
  "id": "ext_…",
  "kind": "mcp",
  "name": "filesystem",
  "description": "Read files from an allowed directory",
  "config": { "command": "npx", "args": ["-y", "@modelcontextprotocol/server-filesystem", "/Users/me/notes"] },
  "enabled": true,
  "source": "manual",
  "version": "1.0.0",
  "installedAt": 1797691564,
  "updatedAt": 1797691564
}
```

## Using it

- **UI:** Extensions → “Add extension”, pick the kind, paste JSON config, save.
  Toggle with the switch; remove with Delete. Disabling keeps the record so it
  can be re-enabled without re-entering config.
- **REST:** `GET/POST /api/extensions`, `PATCH/DELETE /api/extensions/{id}`.
  Scope required: `extensions`.
- **CLI:** `meowai keys create …` for API access; extension management is
  available through the API and the UI.

## Configuration stays accountable

Extension records live in `MEOWAI_HOME/db/meowai.db` (table `extensions`) — no
files are written outside the home. Removing an extension removes only its
ledger row. If a future extension kind materializes files, it must register
them as artifacts with a `kind` prefix so `inventory::reconcile` and
`remove_model_group` can account for them the same way models are today.

## Adding a model rather than an extension

Any GGUF can be used:

1. Search the Hub in **Model Hub** or `meowai search <query>`.
2. Open a repo, pick a quant (MeowAI shows split-shard groups as one choice),
   then **Download**. It appears in your library immediately with live progress
   and can be paused/resumed at any byte.
3. Or drop a `.gguf` into `MEOWAI_HOME/models/`; the ledger adopts it on the
   next reconcile (`meowai doctor` / `meowai repair`).

## Contributing code

- `crates/meow-core`: pure logic; add unit tests next to the module. Fit math
  and GGUF parsing are dependency-light on purpose.
- `crates/meowd`: daemon binary (`serve`, `doctor`, `key`, `presets`).
- `apps/web`: React + TS; `npm run typecheck && npm run build`.
- `apps/desktop`: Tauri 2 shell.

Run everything before a PR:

```bash
cargo test --workspace
cargo clippy --workspace --all-targets -- -D warnings
npm run typecheck
npm run build
```

New dependencies should be MIT/Apache-2.0/BSD-compatible and must compile on
macOS, Linux, and Windows.
