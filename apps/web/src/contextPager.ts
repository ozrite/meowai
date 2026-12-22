import type { ChatMessage, PagerStats } from './types';
import { getGraph, graphRecall, serializeGraph, type MemoryGraph } from './graphMemory.ts';

/**
 * Context Streaming Engine — client-side pager backed by Graph Memory.
 *
 * The active model window on a consumer machine is finite (16 GB M3 + Qwen4 =
 * 32K tokens). The full conversation lives in the daemon's on-disk session
 * store and is organized into a small knowledge graph (turns ↔ entities ↔
 * co-occurrence). On every request the pager assembles a bounded "working
 * set": recent turns verbatim + graph-ranked passages (two-hop entity recall)
 * + a small digest of nearby paged turns. Nothing is deleted, the context
 * stays fast and accurate, and the active window is never exceeded.
 *
 * v0.10.0 tuning (measured in sandbox/ctx-bench):
 *   - tighter recent/recall/digest shares (58% / 24% / ≤5% of the prompt budget)
 *     → ~10–13% fewer prompt tokens on long chats = faster first token;
 *   - precision gate on graph hits (score floor + max 8 passages) → recovered
 *     passages are the ones that actually match, weak keyword noise is skipped;
 *   - inverted-index graph + incremental graph updates → sub-millisecond recall
 *     and no full graph rebuild when messages are appended.
 */

const RECENT_SHARE = 0.58;
const RECALL_SHARE = 0.24;
const DIGEST_SHARE = 0.05;
const MAX_RECALLED = 8;
const RECALL_FLOOR = 0.7;
const RECALL_RELATIVE_FLOOR = 0.28;

function nowMs(): number {
  return typeof performance !== 'undefined' && typeof performance.now === 'function' ? performance.now() : Date.now();
}

function estimateTokens(text: string): number {
  if (!text) return 0;
  return Math.ceil(text.length / 3.6) + 2;
}

function estimateMessageTokens(m: ChatMessage): number {
  let t = estimateTokens(m.content || '');
  if (m.files?.length) for (const f of m.files) t += estimateTokens(f.text || '');
  const media = (m.attachments?.length ?? 0) + (m.videos ?? []).reduce((n, v) => n + (v.frameData?.length ?? 0), 0);
  t += media * 90;
  return t + 4;
}

function messageText(m: ChatMessage): string {
  let s = m.content || '';
  if (m.files?.length) s += '\n' + m.files.map((f) => `${f.name}\n${f.text || ''}`).join('\n');
  return s;
}

function cleanDigest(text: string, max = 126): string {
  const line = text.replace(/```[\s\S]*?```/g, ' (code) ').replace(/\s+/g, ' ').trim();
  return line.length > max ? `${line.slice(0, max - 1).trimEnd()}…` : line;
}

function bestExcerpt(text: string, query: string, maxChars: number): string {
  const low = text.toLowerCase();
  const terms = query
    .toLowerCase()
    .split(/\s+/)
    .filter((w) => w.length >= 4);
  let pos = -1;
  for (const w of terms) {
    const p = low.indexOf(w);
    if (p >= 0 && (pos < 0 || p < pos)) pos = p;
  }
  if (pos < 0) return text.slice(0, maxChars).trim();
  const start = Math.max(0, pos - Math.floor(maxChars * 0.22));
  return `…${text.slice(start, start + maxChars).trim()}…`;
}

export interface PageOptions {
  /** Stable session id — keys the in-memory graph cache and persisted snapshot. */
  key?: string;
  /** Chronological history to send (everything except the system prompt). */
  messages: ChatMessage[];
  /** Current user question / attachment names — drives entity seeding + recall. */
  query: string;
  /** Hard budget for the prompt on this turn (model window minus reply reserve). */
  budgetTokens: number;
  /** Logical conversation memory limit in tokens (e.g. 1,048,576 for 1M). */
  logicalLimit: number;
  enabled: boolean;
  /** Called when a new or extended graph snapshot was built (persisted to ~/.meowai/context/graph). */
  onGraph?: (snapshot: Record<string, unknown>) => void;
}

export interface PageResult {
  messages: ChatMessage[];
  memoryNote: string;
  stats: PagerStats;
}

export function pageConversation({ key, messages, query, budgetTokens, logicalLimit, enabled, onGraph }: PageOptions): PageResult {
  const budget = Math.max(512, Math.floor(budgetTokens));
  const limit = Math.max(2048, Math.floor(logicalLimit));
  const total = messages.length;
  const tokens = messages.map(estimateMessageTokens);

  // 1) Logical memory window: keep the newest messages that fit `limit`.
  let logicalStart = total;
  let logicalTokens = 0;
  for (let i = total - 1; i >= 0; i--) {
    const t = tokens[i];
    if (logicalTokens + t > limit && logicalStart < total) break;
    logicalTokens += t;
    logicalStart = i;
  }
  const limited = logicalStart > 0;

  const base = (over: Partial<PagerStats>): PagerStats => ({
    enabled,
    totalMessages: total,
    keptMessages: total - logicalStart,
    pagedMessages: 0,
    retrievedMessages: 0,
    retrievedTokens: 0,
    logicalTokens,
    activeTokens: logicalTokens,
    budget,
    limit,
    limited,
    retrieval: 'none',
    ...over,
  });

  if (!enabled || logicalTokens <= budget) {
    return { messages: messages.slice(logicalStart), memoryNote: '', stats: base({}) };
  }

  // 2) Recent window (58% of the budget) always goes verbatim.
  const recentBudget = Math.max(256, Math.floor(budget * RECENT_SHARE));
  let recentStart = total;
  let recentTokens = 0;
  for (let i = total - 1; i >= logicalStart; i--) {
    const t = tokens[i];
    const isLast = i === total - 1;
    if (!isLast && recentTokens + t > recentBudget) break;
    recentTokens += t;
    recentStart = i;
    if (recentTokens >= recentBudget) break;
  }
  recentStart = Math.max(recentStart, logicalStart);
  const recent = messages.slice(recentStart);
  const archived = messages.slice(logicalStart, recentStart);

  // 3) Recall: rank paged-out turns with the Graph Memory Engine.
  const recallBudget = Math.max(0, Math.floor(budget * RECALL_SHARE));
  const recalled = new Map<number, ChatMessage>();
  let recalledTokens = 0;
  let retrieved = 0;
  let graph: MemoryGraph | null = null;
  let graphHops = 0;
  let matchedEntities: string[] = [];
  let recallMs = 0;

  if (archived.length && recallBudget > 80) {
    const tRecall = nowMs();
    graph = getGraph(key || 'chat', messages, (built) => onGraph?.(serializeGraph(built)));
    const result = graphRecall(graph, query);
    graphHops = result.hops;
    matchedEntities = result.matched.slice(0, 8);
    // Precision gate: keep the strong hits only (relative to the best match).
    const topScore = result.hits[0]?.score ?? 0;
    const floor = Math.max(RECALL_FLOOR, topScore * RECALL_RELATIVE_FLOOR);
    for (const hit of result.hits) {
      if (retrieved >= MAX_RECALLED) break;
      if (recalledTokens >= recallBudget) break;
      if (hit.score < floor) break; // hits are sorted by score desc
      const gi = logicalStart + hit.idx;
      if (gi < logicalStart || gi >= recentStart) continue;
      const m = messages[gi];
      const remaining = recallBudget - recalledTokens;
      const via = hit.via.length ? ` (${hit.via.slice(0, 2).join(' · ')})` : '';
      if (tokens[gi] <= remaining) {
        recalled.set(gi, {
          ...m,
          content: `[Recalled via memory graph${via}]\n${m.content}`,
          files: undefined,
          attachments: undefined,
          videos: undefined,
        });
        recalledTokens += tokens[gi];
        retrieved++;
      } else if (remaining >= 90) {
        const full = messageText(m);
        const excerpt = bestExcerpt(full, query, Math.max(240, Math.floor(remaining * 3.2)));
        if (excerpt) {
          recalled.set(gi, {
            id: `${m.id}_excerpt`,
            role: m.role,
            content: `[Recalled excerpt via memory graph${via}]\n${excerpt}`,
            createdAt: m.createdAt,
          });
          recalledTokens += estimateTokens(excerpt) + 8;
          retrieved++;
        }
      }
    }
    recallMs = Math.max(0, nowMs() - tRecall);
  }

  const recalledMsgs = [...recalled.entries()].sort((a, b) => a[0] - b[0]).map(([, m]) => m);
  const combined = [...recalledMsgs, ...recent];
  const activeTokens = combined.reduce((n, m) => n + estimateMessageTokens(m), 0);

  // 4) Small archive digest of nearby paged turns, only if budget remains.
  let memoryNote = '';
  const remaining = Math.max(0, budget - activeTokens - 48);
  if (archived.length && remaining > 60) {
    const indexBudget = Math.min(remaining, Math.max(110, Math.floor(budget * DIGEST_SHARE)));
    const graphInfo = graph ? ` Graph memory: ${graph.entities.length.toLocaleString()} entities, ${graph.edges.toLocaleString()} edges${matchedEntities.length ? ` (matched ${matchedEntities.slice(0, 4).join(', ')})` : ''}.` : '';
    const header = `[Context Streaming Engine · archive index] ${archived.length} earlier message${archived.length === 1 ? '' : 's'} (~${Math.max(1, logicalTokens - recentTokens - recalledTokens).toLocaleString()} tokens) are paged to disk; ${retrieved} relevant passage${retrieved === 1 ? '' : 's'} recalled.${graphInfo} Digest of nearest paged turns:`;
    const lines: string[] = [header];
    let used = estimateTokens(header);
    for (let i = archived.length - 1; i >= 0 && lines.length <= 6; i--) {
      if (recalled.has(logicalStart + i)) continue;
      const m = archived[i];
      const d = cleanDigest(messageText(m), 116);
      if (!d) continue;
      const line = `- ${m.role === 'user' ? 'User' : 'Assistant'}: ${d}`;
      const cost = estimateTokens(line);
      if (used + cost > indexBudget) break;
      lines.push(line);
      used += cost;
    }
    if (lines.length > 1) memoryNote = lines.join('\n');
  }

  const stats: PagerStats = base({
    keptMessages: combined.length,
    pagedMessages: Math.max(0, archived.length - retrieved),
    retrievedMessages: retrieved,
    retrievedTokens: recalledTokens,
    activeTokens,
    logicalTokens,
    retrieval: graph ? (retrieved > 0 ? 'graph' : 'none') : 'none',
    graphEntities: graph?.entities.length,
    graphEdges: graph?.edges,
    graphHops: graph ? graphHops : undefined,
    matchedEntities: matchedEntities.length ? matchedEntities : undefined,
    recallMs: graph ? Math.round(recallMs) : undefined,
    graphMode: graph ? (graph.lastBuildMode ?? 'cached') : undefined,
  });
  return { messages: combined, memoryNote, stats };
}
