# Context Streaming Engine 2.0 — faster, tighter, graph-indexed

MeowAI chats are not limited by the model's active context window. The full
conversation lives in `~/.meowai/context/sessions/<id>.json` (on disk) and a
compact **Graph Memory** snapshot lives next to it in
`~/.meowai/context/graph/<id>.json`. On every request the **Context Streaming
Engine** assembles a bounded working set for the model:

1. **Recent turns** verbatim — 58% of the prompt budget.
2. **Graph recall** — 24% of the prompt budget: the question seeds entities and
   terms in the temporal graph; a 2-hop walk (entity → co-occurring entity →
   their turns) selects the strongest passages.
3. **Archive digest** — at most 5% of the budget: a compact index note about
   the nearest paged turns.

Nothing is deleted: the conversation memory limit is configurable up to
1,048,576 tokens, and the active window remains bounded by what the hardware
can run fast (e.g. 32K tokens for Qwen4-35B-A3B on a 16 GB M3).

## v0.10.0 tuning

| Change | What it does |
| --- | --- |
| Inverted index (`termTurns`) + `entityIndex` | Direct term hits and entity seeds are hash lookups over postings/vocabulary instead of scanning every message and re-splitting every entity key. |
| Incremental graph updates | Appending messages extends the cached graph in O(new messages). Edited/rewound history still triggers a full rebuild. |
| Tighter budget shares | Recent 62% → 58%, recall 36% → 24%, digest ≤10% → ≤5% of the prompt budget. |
| Precision gate | Only passages scoring above `max(0.7, top × 0.28)` are recalled (max 8) — weak keyword noise no longer fills the recall budget. |
| Stats | Reply meta shows the recall latency (`ctx … tok · … paged · … recalled · graph … ent · 2-hop · 0.7 ms · indexed|incremental`) and the composer footer shows the same stream line. |

## Before / after benchmark

Synthetic corpus: **4,000 messages (~646K tokens)** with 8 planted facts (multi-hop
entity bridges, codes, names) and 8 questions (7 answerable + 1 unrelated);
budgets are prompt-token budgets (`5,632` = 8K window, `13,824` = 16K window,
`30,208` = 32K window), temperature-independent client-side pager. Run it
yourself: `node --experimental-strip-types scripts/ctx-bench/bench.mjs`
(results are saved to `scripts/ctx-bench/results.json`).

| Metric | v0.9.0 (before) | v0.10.0 (after) | Change |
| --- | --- | --- | --- |
| Active prompt tokens, 16K budget | 13,680 | **8,049** | **−41.2%** |
| Active prompt tokens, 8K budget | 5,580 | **3,293** | −41.0% |
| Active prompt tokens, 32K budget | 30,047 | **17,433** | −42.0% |
| Recall accuracy (answerable) | 7 / 7 | **7 / 7** | unchanged |
| Unrelated question → spurious recalls | 1 message | **0** | better |
| Avg recalled passages / question | 31.6 msgs (4,953 tok) | **1.13 msgs (29 tok)** | 28× fewer noise passages |
| Warm query (cached graph, 8 queries) | 4.86 ms | **0.75 ms** | **6.5× faster** |
| Append 1 message & page (incremental) | ~60 ms (full rebuild) | **~2.6 ms** (1st build 62 ms, then 2.9 / 1.9 / 1.1 / 1.0 ms) | **~23× faster** |
| Cold build + first page (4,000 msgs) | 67.5 ms | 72.2 ms | +7% (one-time index cost) |

Real-model validation (v0.9.0 path, same algorithm family): a 116-message /
101 KB chat at an 8,192-token window answered *"What is the secret code Maya
Chen's team uses?"* with **APRICOT-42** — a fact split across two old turns
bridged by the graph (`graph 10 ent · 2-hop`, 22.8 tok/s). v0.10.0 keeps the
same recall quality with far less prompt overhead, so first-token latency on
long chats improves with every request.
