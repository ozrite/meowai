import type { ChatMessage, PagerStats } from './types';

/**
 * Context Streaming Engine — client-side pager.
 *
 * The active model window on a consumer machine is small compared with a long
 * chat (16 GB M3 + Qwen4 = 32K tokens). Instead of rejecting the request, the
 * conversation flows through a bounded "working set": the most recent turns
 * always stay, older turns are paged to the on-disk session store, and the
 * passages that matter for the current question are recalled by a lightweight
 * BM25-style keyword ranker. The full conversation is never deleted or
 * truncated — only what is sent to llama.cpp on this turn is bounded.
 */

const STOP_WORDS = new Set([
  'the', 'and', 'for', 'are', 'but', 'not', 'you', 'all', 'any', 'can', 'had', 'her', 'was', 'one', 'our', 'out', 'has',
  'his', 'how', 'its', 'may', 'new', 'now', 'old', 'see', 'two', 'way', 'who', 'did', 'get', 'let', 'put', 'say', 'she',
  'too', 'use', 'with', 'this', 'that', 'from', 'they', 'what', 'when', 'where', 'which', 'while', 'about', 'above', 'after',
  'again', 'also', 'been', 'before', 'being', 'below', 'between', 'both', 'could', 'does', 'doing', 'down', 'during', 'each',
  'few', 'further', 'have', 'having', 'here', 'into', 'just', 'more', 'most', 'only', 'other', 'over', 'same', 'should',
  'some', 'such', 'than', 'their', 'them', 'then', 'there', 'these', 'those', 'through', 'under', 'until', 'very', 'were',
  'will', 'would', 'your', 'please', 'tell', 'about', 'like', 'make', 'want', 'need', 'into', 'then', 'them',
]);

/** Cheap, dependency-free token estimate (~3.6 characters per token). */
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

function terms(text: string): string[] {
  const out: string[] = [];
  const re = /[A-Za-z0-9][A-Za-z0-9_-]{2,}/g;
  let m: RegExpExecArray | null;
  while ((m = re.exec(text))) {
    const w = m[0].toLowerCase();
    if (w.length >= 3 && !STOP_WORDS.has(w)) out.push(w);
  }
  return out;
}

function messageText(m: ChatMessage): string {
  let s = m.content || '';
  if (m.files?.length) s += '\n' + m.files.map((f) => `${f.name}\n${f.text || ''}`).join('\n');
  return s;
}

function cleanDigest(text: string, max = 130): string {
  const line = text.replace(/```[\s\S]*?```/g, ' (code) ').replace(/\s+/g, ' ').trim();
  return line.length > max ? `${line.slice(0, max - 1).trimEnd()}…` : line;
}

export interface PageOptions {
  /** Chronological history to send (everything except the system prompt). */
  messages: ChatMessage[];
  /** Current user question / attachment names — drives passage recall. */
  query: string;
  /** Hard budget for the prompt on this turn (model window minus reply reserve). */
  budgetTokens: number;
  /** Logical conversation memory limit in tokens (e.g. 1,048,576 for 1M). */
  logicalLimit: number;
  enabled: boolean;
}

export interface PageResult {
  messages: ChatMessage[];
  memoryNote: string;
  stats: PagerStats;
}

export function pageConversation({ messages, query, budgetTokens, logicalLimit, enabled }: PageOptions): PageResult {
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
    ...over,
  });

  if (!enabled || logicalTokens <= budget) {
    return { messages: messages.slice(logicalStart), memoryNote: '', stats: base({}) };
  }

  // 2) Recent window (~64% of the budget) always goes verbatim.
  const recentBudget = Math.max(256, Math.floor(budget * 0.64));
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

  // 3) Recall: rank paged-out turns against the question + recent context.
  const recallBudget = Math.max(0, Math.floor(budget * 0.30));
  const selected = new Map<number, ChatMessage>();
  let recalledTokens = 0;
  let retrieved = 0;

  if (archived.length && recallBudget > 80) {
    const recentText = recent.slice(-6).map((m) => m.content || '').join(' ');
    const qTerms = [...new Set([...terms(query), ...terms(recentText)])];
    const qRaw = query
      .toLowerCase()
      .split(/\s+/)
      .filter((w) => w.length >= 4 && /[0-9_-]/.test(w));
    const docs = archived.map((m) => messageText(m));
    const docToks = docs.map((d) => new Set(terms(d)));
    const df = new Map<string, number>();
    for (const set of docToks) for (const w of qTerms) if (set.has(w)) df.set(w, (df.get(w) || 0) + 1);
    const N = archived.length;
    const scored: { idx: number; score: number }[] = [];
    for (let i = 0; i < archived.length; i++) {
      const set = docToks[i];
      const low = docs[i].toLowerCase();
      let score = 0;
      for (const w of qTerms) if (set.has(w)) score += Math.log(1 + N / (1 + (df.get(w) || 0)));
      for (const r of qRaw) if (low.includes(r)) score += 4;
      score += 0.4 * (i / Math.max(1, archived.length)); // slight recency nudge
      if (score > 0.25) scored.push({ idx: i, score });
    }
    scored.sort((a, b) => b.score - a.score);
    for (const { idx } of scored) {
      if (recalledTokens >= recallBudget) break;
      const gi = logicalStart + idx;
      const m = archived[idx];
      const mt = tokens[gi];
      const remaining = recallBudget - recalledTokens;
      if (mt <= remaining) {
        selected.set(gi, {
          ...m,
          content: `[Recalled from disk archive]\n${m.content}`,
          files: undefined,
          attachments: undefined,
          videos: undefined,
        });
        recalledTokens += mt;
        retrieved++;
      } else if (remaining >= 90) {
        const text = messageText(m);
        const low = text.toLowerCase();
        let pos = -1;
        for (const w of [...qRaw, ...qTerms]) {
          pos = low.indexOf(w);
          if (pos >= 0) break;
        }
        const chars = Math.max(240, Math.floor(remaining * 3.2));
        const start = Math.max(0, (pos >= 0 ? pos : 0) - Math.floor(chars * 0.25));
        const excerpt = text.slice(start, start + chars).trim();
        if (excerpt) {
          selected.set(gi, {
            id: `${m.id}_excerpt`,
            role: m.role,
            content: `[Recalled excerpt from disk archive]\n…${excerpt}…`,
            createdAt: m.createdAt,
          });
          recalledTokens += estimateTokens(excerpt) + 6;
          retrieved++;
        }
      }
    }
  }

  const recalledMsgs = [...selected.entries()].sort((a, b) => a[0] - b[0]).map(([, m]) => m);
  const combined = [...recalledMsgs, ...recent];
  const activeTokens = combined.reduce((n, m) => n + estimateMessageTokens(m), 0);

  // 4) Digest of nearby paged turns, only if budget remains after recall.
  let memoryNote = '';
  const remaining = Math.max(0, budget - activeTokens - 48);
  if (archived.length && remaining > 60) {
    const indexBudget = Math.min(remaining, Math.max(120, Math.floor(budget * 0.10)));
    const header = `[Context Streaming Engine] ${archived.length} earlier message${archived.length === 1 ? '' : 's'} (~${Math.max(1, logicalTokens - recentTokens - recalledTokens).toLocaleString()} tokens) are paged to disk; ${retrieved} relevant passage${retrieved === 1 ? '' : 's'} recalled. Digest of nearest paged turns:`;
    const lines: string[] = [header];
    let used = estimateTokens(header);
    for (let i = archived.length - 1; i >= 0 && lines.length <= 9; i--) {
      const m = archived[i];
      const d = cleanDigest(messageText(m), 120);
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
  });
  return { messages: combined, memoryNote, stats };
}
