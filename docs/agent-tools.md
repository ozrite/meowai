# Agent tools — internet, browsers, computer & MCP

MeowAI's models are not limited to chatting. A built-in **agent loop** lets them
call tools during a conversation: search the web, open pages, drive a real
headless Chrome, read and write files inside your home folder, run shell
commands (off by default), and call tools exposed by **MCP servers**.

Everything is local-first and accountable:

- Tool definitions live in the same ledger as every other extension
  (`db/meowai.db` rows `builtin.*` / MCP definitions).
- The **Agent tools** pill in the chat composer (on by default) controls whether
  the model receives tool schemas. It sits next to Thinking and Chat settings.
- Tool steps render inline in the chat as compact cards (name, arguments,
  duration, ✓/error, expandable JSON output) and persist with the history.

## Built-in tools

All eight are registered automatically in the Extensions page (`kind: tool`,
`source: builtin`). They cannot be deleted, only toggled — their definitions are
code, not user data.

| Extension id | Tool name | Group | Default | What it does |
| --- | --- | --- | --- | --- |
| `builtin.web_search` | `web_search` | Internet | **on** | Async multi-provider search. **News intent**: Google News RSS — for broad asks like "top 100 news" both the topic WORLD and top-stories feeds are fetched in parallel and merged (100 unique items in ~1.5 s); specific asks use `search?q=<q> when:2d` — plus up to 2 on-topic direct Bing News RSS URLs; DuckDuckGo fills if Google fails. Google News items are compact `{title, source?, via:"google_news"}` (redirect URLs and snippets omitted so 100-item lists fit). **General**: DuckDuckGo HTML POST (`html.duckduckgo.com/html/`, lite POST fallback) first, then Bing RSS, then optional `MEOWAI_SEARX_URL` (SearXNG JSON). Setting `TINYFISH_API_KEY` switches to the TinyFish TinySearch API. Returns `{provider, query, results:[{title,url?,snippet?,source?,date?,via?}], note?}`. Inputs `query`, `maxResults` (1–100, default 8). Timeout `MEOWAI_SEARCH_TIMEOUT_SECS` (default 8). |
| `builtin.web_fetch` | `web_fetch` | Internet | **on** | Fetch a public URL with a **streaming 2 MB cap** (oversized bodies stop early), strip HTML/scripts, collapse whitespace, return up to 12 000 chars of readable text, plus a `note` on HTTP 4xx/5xx or empty pages. Timeout `MEOWAI_FETCH_TIMEOUT_SECS` (default 15). |
| `builtin.browser` | `browser` | Browser | **on** | Drive a real headless Chrome/Chromium/Edge/Brave (`--headless=new --dump-dom`): `action: "read"` → rendered text, `"html"` → capped HTML, `"screenshot"` → PNG saved under `<home>/cache/browser/`. Override the binary with `MEOWAI_BROWSER`. |
| `builtin.browser_open` | `browser_open` | Browser | **on** | Open an `http(s)` URL in the user's normal desktop browser (`open`, `xdg-open`, `cmd /C start`). |
| `builtin.read_file` | `read_file` | Computer | **on** | Read a UTF-8 text file inside your home folder (max 16 000 chars; 64 KB read cap). |
| `builtin.list_dir` | `list_dir` | Computer | **on** | List a folder inside your home folder (max 250 entries, sorted). |
| `builtin.write_file` | `write_file` | Computer | **off** | Create/overwrite a file inside your home folder (max 100 000 chars). Manual toggle required. |
| `builtin.run_command` | `run_command` | Computer | **off** | Run a shell command with `/bin/sh -c` in your home folder, timeout 1–60 s (default 20 s). Manual toggle required. |

### Safety boundaries

- **Home-only paths**: `read_file`, `list_dir`, `write_file` expand `~` and
  relative paths against your home folder, then reject anything outside it and
  a deny-list: `~/.ssh`, `~/.gnupg`, `~/.aws`, `~/.kube`, `~/.netrc`,
  `~/.config/gcloud`, `~/.password-store`, `~/Library/Keychains`,
  `~/Library/Cookies`, `~/.meowai/db`, `~/.meowai/run`, `~/.meowai/bin`.
- **Deny-by-default risky tools**: `write_file` and `run_command` start
  disabled and must be enabled explicitly in Extensions.
- **API scope**: `POST /api/tools/call` requires the `extensions` scope (a
  chat-only API key cannot execute tools). `GET /api/tools` requires `chat`.
  The desktop session key has both, so the UI works out of the box.
- **Bounded loop**: at most **5 tool rounds** per reply, followed by a forced no-tools wrap-up round that turns gathered results into a final answer. Up to 4 calls run per round; duplicate calls (same tool + same arguments) are answered with a reuse note instead of running twice. Each tool result sent
  back to the model is truncated at 40 000 characters, and agent-mode replies get at least 6144 max tokens. For large list asks ("top 100 news") the prompt tells the model to call web_search once with maxResults equal to the requested count (up to 100) and list every returned item one per line as `Outlet — Headline` — if fewer are available it lists all and says so. If the tool budget runs out, the model gets a forced no-tools wrap-up round; it only shows an error if that wrap-up is empty. If the SSE connection drops (engine killed or restarted), the Chat UI reloads the model and retries the turn once automatically.
- **Safe unload**: `/api/models/unload` and model switches wait for in-flight generations to drain (up to 30 s for unload, up to 180 s for switches) before stopping `llama-server`, returning `busy` instead of killing a live reply. The idle reaper never unloads while a request is active.
- **Abort**: Stop interrupts the stream; a running tool call is marked stopped
  and its result is not awaited after abort.

## How the chat loop works

1. Chat collects enabled tools from `GET /api/tools` and converts them to
   OpenAI `tools: [{type:"function", function:{name, description, parameters}}]`.
2. The request goes to `/v1/chat/completions` with `tool_choice: "auto"` and a
   short agent system prompt appended to yours. Tools are sent only when the
   Agent tools pill is on and at least one tool is enabled.
3. The model streams `tool_calls` deltas (id/name/arguments are accumulated per
   index). When a round ends with tool calls, each is executed in order through
   `POST /api/tools/call` with the parsed JSON arguments.
4. Results are appended as OpenAI `tool` messages (`role: "tool",
   tool_call_id`) plus the assistant's `tool_calls` message, then the model is
   called again to continue. History is persisted in the browser and rebuilt
   into valid `assistant(tool_calls) → tool → assistant` messages on later
   turns (and exported to API clients in the same shape).
5. The loop stops on a final answer, abort, error, or after 5 tool rounds (then a forced wrap-up round produces the final answer).

## MCP servers

Add a `kind: "mcp"` extension (Extensions → **Add extension**, or
`POST /api/extensions`) with a stdio server config:

```json
{
  "kind": "mcp",
  "name": "Demo Calc",
  "description": "Example MCP server",
  "enabled": true,
  "config": {
    "command": "node",
    "args": ["/absolute/path/to/scripts/mcp-demo-server.mjs"],
    "env": { "OPTIONAL": "value" },
    "cwd": "/optional/working/dir"
  }
}
```

- MeowAI speaks MCP over **stdio** (JSON-RPC: `initialize` →
  `notifications/initialized` → `tools/list` / `tools/call`), protocol
  `2025-06-18`, with a 30 s timeout per session.
- Tools appear as `mcp__<server_slug>__<tool_name>` (sanitized, ≤64 chars) with
  the server name attached and the MCP `inputSchema` mapped to function
  parameters.
- The tool list is cached per server and invalidated whenever its definition is
  saved, toggled, or deleted. Relative `args` resolve against the daemon's
  working directory (`$HOME` when launched as a service), so prefer absolute
  paths or `command: "npx"`-style lookups on `PATH`.
- A small working server ships in [`scripts/mcp-demo-server.mjs`](../scripts/mcp-demo-server.mjs)
  exposing `add_numbers {a, b}`.
- `kind: "feature"`, `"skill"`, and `"tool"` rows remain declarative ledger
  records (not executed). URL/SSE MCP transports are not implemented yet.

## REST endpoints

| Method | Path | Scope | Body → result |
| --- | --- | --- | --- |
| GET | `/api/tools` | `chat` | → `{tools:[{name,title,description,parameters,kind:"builtin"\|"mcp",server,extensionId,group}]}` |
| POST | `/api/tools/call` | `extensions` | `{name, arguments:{…}}` → `{ok:true, name, result}` or `{ok:false, name, error}` (HTTP 200 for tool-level failures) |

```bash
curl -s http://127.0.0.1:18787/api/tools/call \
  -H "Authorization: Bearer $MEOWAI_KEY" -H "Content-Type: application/json" \
  -d '{"name":"web_search","arguments":{"query":"llama.cpp MoE cache","maxResults":3}}'
```

## Examples

- *"Search the web for the latest llama.cpp release and summarize the top three results."*
- *"Open https://example.com in Chrome and tell me its heading."* (`browser`, `action: "read"`)
- *"List the files in Documents/projects and read README.md."*
- *"Call the Demo Calc tool to add 19 and 23."* (after adding the MCP server)
- *"Run `git status` in my code folder."* (after enabling **Run shell command**)

## Limits & notes

- Headless Chrome needs Google Chrome (or Chromium/Edge/Brave) installed; the
  tool reports a clear error if none is found.
- The headless browser uses MeowAI's own profile under `<home>/cache/chrome-headless`
  and never touches your normal browser profile.
- `web_search` is keyless by default, the same pattern desktop studios use: DuckDuckGo HTML **POST** (GET is challenged with HTTP 202, POST still returns 10 clean direct results in ~1.0–1.4 s) for general queries, Google News RSS for news intent (~0.35–1.5 s, fresh headlines with source names; broad asks merge the WORLD + top-stories feeds in parallel up to 100 compact headline+source items) merged with on-topic Bing News RSS direct URLs, an optional SearXNG instance (`MEOWAI_SEARX_URL`), and optional TinyFish TinySearch (`TINYFISH_API_KEY`). There is no shared vendor key embedded in the binary; each user can add their own key, or rely on the keyless fallbacks. Every result includes its `provider`, and Google News redirect links carry a note telling the model to cite title + source instead of fetching `news.google.com` links.
- Tool output is untrusted text. The agent system prompt tells the model to
  report facts from results, not invent them; still review actions like writes
  or shell commands, which is why those two tools are off by default.
- MCP `tools.call` result objects are passed to the model as compact JSON
  (truncated in the UI preview).
