import type { ChatMessage } from './types.ts';

/**
 * Graph Memory Engine (v0.10.0) — a small, disk-persistable knowledge graph over
 * a chat archive that the Context Streaming Engine queries when it pages older
 * turns out of RAM.
 *
 * Nodes: turns (one per message) and entities (names, projects, codes,
 * identifiers, numbers). Edges: turn↔entity mentions, entity↔entity
 * co-occurrence inside a turn, and turn↔turn temporal order. A question seeds
 * matching entities and turns, then expands two hops so facts stored in
 * different messages (e.g. "Project Orion is led by Maya Chen" + "Orion's
 * launch code is APRICOT-42") are pulled back into the active window together.
 *
 * v0.10.0 performance work:
 *   - inverted index `termTurns` (term → message positions) makes direct term
 *     scoring proportional to postings instead of scanning every message;
 *   - `entityIndex` (key → entity id) makes entity seeding a hash lookup plus a
 *     single vocabulary pass, instead of re-splitting every entity key;
 *   - `getGraph` extends the cached graph **incrementally** when new messages
 *     are appended (O(new tokens) instead of re-indexing the whole chat).
 *
 * Everything here is synchronous, dependency-free, deterministic and cheap so
 * it can run on every request without hurting latency — even for 1M-token
 * histories.
 */

const STOP_WORDS = new Set([
  'the', 'and', 'for', 'are', 'but', 'not', 'you', 'all', 'any', 'can', 'had', 'her', 'was', 'one', 'our', 'out', 'has',
  'his', 'how', 'its', 'may', 'new', 'now', 'old', 'see', 'two', 'way', 'who', 'did', 'get', 'let', 'put', 'say', 'she',
  'too', 'use', 'with', 'this', 'that', 'from', 'they', 'what', 'when', 'where', 'which', 'while', 'about', 'above', 'after',
  'again', 'also', 'been', 'before', 'being', 'below', 'between', 'both', 'could', 'does', 'doing', 'down', 'during', 'each',
  'few', 'further', 'have', 'having', 'here', 'into', 'just', 'more', 'most', 'only', 'other', 'over', 'same', 'should',
  'some', 'such', 'than', 'their', 'them', 'then', 'there', 'these', 'those', 'through', 'under', 'until', 'very', 'were',
  'will', 'would', 'your', 'please', 'tell', 'like', 'make', 'want', 'need', 'yeah', 'yes', 'hello', 'thanks', 'thank',
  'why', 'whose', 'whom', 'done', 'within', 'without', 'upon', 'across', 'along', 'among', 'around',
]);

export interface MemoryGraph {
  key: string;
  msgCount: number;
  firstId: string;
  lastId: string;
  lastLen: number;
  /** Display labels (original casing) and normalized keys per entity id. */
  entities: string[];
  entityKeys: string[];
  /** Entity id → message positions where it is mentioned. */
  entityTurns: number[][];
  /** Undirected co-occurrence neighbours per entity (entity mentioned in the same turn). */
  cooc: { b: number; w: number }[][];
  /** Message position → entity ids mentioned. */
  msgEntities: number[][];
  /** Message position → unique normalized terms (including entity keys/parts). */
  msgTerms: string[][];
  /** Term → messages containing it (inverted index; kept live, not serialized). */
  termTurns: Map<string, number[]>;
  /** Entity normalized key → entity id (kept live, not serialized). */
  entityIndex: Map<string, number>;
  termDf: Map<string, number>;
  /** Total links: turn↔entity mentions + entity↔entity co-occurrence pairs + temporal links. */
  edges: number;
  builtAt: number;
  /** Incremental build telemetry (set by getGraph). */
  lastBuildMode?: 'full' | 'incremental' | 'cached';
  lastBuildMs?: number;
  /** Messages folded in by incremental updates since the last full build. */
  appendedCount?: number;
}

export interface GraphRecallHit {
  idx: number;
  score: number;
  via: string[];
}

export interface GraphRecallResult {
  hits: GraphRecallHit[];
  entities: number;
  edges: number;
  hops: number;
  matched: string[];
}

/** Light stemming so "codes" / "code" and "projects" / "project" meet. */
function stem(w: string): string {
  let x = w.toLowerCase();
  if (x.length > 4 && x.endsWith('ies')) x = `${x.slice(0, -3)}y`;
  else if (x.length > 4 && x.endsWith('es') && !x.endsWith('ses')) x = x.slice(0, -1);
  else if (x.length > 3 && x.endsWith('s') && !x.endsWith('ss')) x = x.slice(0, -1);
  return x;
}

function tokenize(text: string): string[] {
  const out: string[] = [];
  const re = /[A-Za-z0-9][A-Za-z0-9_-]{1,}/g;
  let m: RegExpExecArray | null;
  while ((m = re.exec(text))) {
    const raw = m[0].toLowerCase();
    if (raw.length < 3 || STOP_WORDS.has(raw)) continue;
    const s = stem(raw);
    if (s.length >= 2 && !STOP_WORDS.has(s)) out.push(s);
  }
  return out;
}

function nowMs(): number {
  return typeof performance !== 'undefined' && typeof performance.now === 'function' ? performance.now() : Date.now();
}

/** Proper-noun-like names, codes and identifiers: MANGO-77, Qwen4, Orion, user_id, 2026. */
function entityLabels(text: string): string[] {
  const out: string[] = [];
  const seen = new Set<string>();
  const re = /\b[A-Z][A-Za-z0-9]*(?:[-_.][A-Za-z0-9]+)*\b|\b[A-Za-z]{2,}[-_][A-Za-z0-9_-]{1,}\b|\b\d{3,}\b/g;
  let m: RegExpExecArray | null;
  while ((m = re.exec(text))) {
    const raw = m[0].replace(/[._-]+$/, '');
    if (raw.length < 2 || raw.length > 48) continue;
    const lower = raw.toLowerCase();
    if (STOP_WORDS.has(lower) || STOP_WORDS.has(stem(lower))) continue;
    const hasCodeShape = /[-_]/.test(raw) || /\d/.test(raw) || /^[A-Z]{2,}$/.test(raw);
    if (!hasCodeShape && raw.length < 3) continue;
    if (!hasCodeShape && /^(What|When|Where|Which|Who|Why|How|Please|Tell|Explain|Write|Give|List|Show|Describe|Summarize|Remember|Noted|Hello|Thanks|Sure|Okay|OK|The|This|That|These|Those|There|Here|And|But|Also|Then|Now|My|Our|Your|Its|If|So|Yes|No|Not|Can|Could|Would|Should|Will|Do|Does|Did|Is|Are|Was|Were|Be|Been|Let)$/.test(raw)) {
      continue;
    }
    if (seen.has(lower)) continue;
    seen.add(lower);
    out.push(raw);
    if (out.length >= 16) break;
  }
  return out;
}

function msgText(m: ChatMessage): string {
  let s = m.content || '';
  if (m.files?.length) {
    for (const f of m.files) s += `\n${f.name}\n${(f.text || '').slice(0, 6000)}`;
  }
  return s;
}

function entityKeyOf(label: string): string {
  return label.toLowerCase().replace(/[._-]+$/, '');
}

function entityStemKey(k: string): string {
  return k.includes('-') || k.includes('_') || /\d/.test(k) ? k : stem(k);
}

function incCooc(list: { b: number; w: number }[], other: number): boolean {
  for (const e of list) {
    if (e.b === other) {
      e.w += 1;
      return false;
    }
  }
  list.push({ b: other, w: 1 });
  return true;
}

export function buildGraph(key: string, messages: ChatMessage[]): MemoryGraph {
  const entities: string[] = [];
  const entityKeys: string[] = [];
  const entityTurns: number[][] = [];
  const entityIndex = new Map<string, number>();
  const cooc: { b: number; w: number }[][] = [];
  const termTurns = new Map<string, number[]>();
  const msgEntities: number[][] = [];
  const msgTerms: string[][] = [];
  const termDf = new Map<string, number>();
  let edges = 0;

  for (let i = 0; i < messages.length; i++) {
    const text = msgText(messages[i]);
    const tokens = tokenize(text);
    const docTokens = new Set<string>(tokens);
    for (const t of docTokens) termDf.set(t, (termDf.get(t) ?? 0) + 1);
    const uniq = new Set<string>(docTokens);
    const labels = entityLabels(text);
    const ids: number[] = [];
    for (const label of labels) {
      const kStem = entityStemKey(entityKeyOf(label));
      let id = entityIndex.get(kStem);
      if (id === undefined) {
        id = entities.length;
        entityIndex.set(kStem, id);
        entities.push(label);
        entityKeys.push(kStem);
        entityTurns.push([]);
        cooc.push([]);
      }
      if (!ids.includes(id)) ids.push(id);
      entityTurns[id].push(i);
      edges++; // turn ↔ entity mention
      uniq.add(kStem);
      for (const part of kStem.split(/[-_]/)) {
        const p = stem(part);
        if (p.length >= 3 && !STOP_WORDS.has(p)) uniq.add(p);
      }
    }
    // Entity ↔ entity co-occurrence inside this turn.
    for (let a = 0; a < ids.length; a++) {
      for (let b = a + 1; b < ids.length; b++) {
        const ia = ids[a];
        const ib = ids[b];
        const created = incCooc(cooc[ia], ib);
        incCooc(cooc[ib], ia);
        if (created) edges++; // undirected co-occurrence pair
      }
    }
    for (const t of uniq) {
      const list = termTurns.get(t);
      if (list) list.push(i);
      else termTurns.set(t, [i]);
    }
    msgEntities.push(ids);
    msgTerms.push([...uniq]);
  }
  edges += Math.max(0, messages.length - 1); // temporal turn↔turn links

  return {
    key,
    msgCount: messages.length,
    firstId: messages[0]?.id ?? '',
    lastId: messages[messages.length - 1]?.id ?? '',
    lastLen: (messages[messages.length - 1]?.content || '').length,
    entities,
    entityKeys,
    entityTurns,
    cooc,
    msgEntities,
    msgTerms,
    termTurns,
    entityIndex,
    termDf,
    edges,
    builtAt: Date.now(),
    appendedCount: 0,
  };
}

/**
 * Fold newly appended messages into an existing graph in place — only the new
 * messages are tokenized/indexed, so a one-message append stays sub-millisecond
 * even when the chat already holds thousands of turns.
 */
function appendToGraph(g: MemoryGraph, messages: ChatMessage[], start: number): number {
  const added = messages.length - start;
  if (added <= 0) return 0;
  const { entities, entityKeys, entityTurns, entityIndex, cooc, termTurns, msgEntities, msgTerms, termDf } = g;
  for (let i = start; i < messages.length; i++) {
    const text = msgText(messages[i]);
    const tokens = tokenize(text);
    const docTokens = new Set<string>(tokens);
    for (const t of docTokens) termDf.set(t, (termDf.get(t) ?? 0) + 1);
    const uniq = new Set<string>(docTokens);
    const labels = entityLabels(text);
    const ids: number[] = [];
    for (const label of labels) {
      const kStem = entityStemKey(entityKeyOf(label));
      let id = entityIndex.get(kStem);
      if (id === undefined) {
        id = entities.length;
        entityIndex.set(kStem, id);
        entities.push(label);
        entityKeys.push(kStem);
        entityTurns.push([]);
        cooc.push([]);
      }
      if (!ids.includes(id)) ids.push(id);
      entityTurns[id].push(i);
      g.edges++; // turn ↔ entity mention
      uniq.add(kStem);
      for (const part of kStem.split(/[-_]/)) {
        const p = stem(part);
        if (p.length >= 3 && !STOP_WORDS.has(p)) uniq.add(p);
      }
    }
    for (let a = 0; a < ids.length; a++) {
      for (let b = a + 1; b < ids.length; b++) {
        const ia = ids[a];
        const ib = ids[b];
        const created = incCooc(cooc[ia], ib);
        incCooc(cooc[ib], ia);
        if (created) g.edges++; // undirected co-occurrence pair
      }
    }
    for (const t of uniq) {
      const list = termTurns.get(t);
      if (list) list.push(i);
      else termTurns.set(t, [i]);
    }
    msgEntities.push(ids);
    msgTerms.push([...uniq]);
  }
  g.msgCount = messages.length;
  g.lastId = messages[messages.length - 1]?.id ?? '';
  g.lastLen = (messages[messages.length - 1]?.content || '').length;
  g.edges += start === 0 ? Math.max(0, added - 1) : added; // temporal links
  g.appendedCount = (g.appendedCount ?? 0) + added;
  return added;
}

const cache = new Map<string, MemoryGraph>();

function sameTail(g: MemoryGraph, messages: ChatMessage[]): boolean {
  const last = messages[messages.length - 1];
  return (
    g.msgCount === messages.length &&
    g.firstId === (messages[0]?.id ?? '') &&
    g.lastId === (last?.id ?? '') &&
    g.lastLen === (last?.content || '').length
  );
}

/**
 * Cached graph getter.
 *  - identical messages → cached graph (no work);
 *  - messages appended to the same tail → incremental O(new messages) update;
 *  - edited / rewritten history → full rebuild.
 * `onBuilt` fires on full and incremental updates (not on cache hits) so the
 * caller can persist the refreshed snapshot.
 */
export function getGraph(
  key: string,
  messages: ChatMessage[],
  onBuilt?: (g: MemoryGraph) => void,
): MemoryGraph {
  const hit = cache.get(key);
  const firstId = messages[0]?.id ?? '';
  if (hit && sameTail(hit, messages)) {
    hit.lastBuildMode = 'cached';
    hit.lastBuildMs = 0;
    return hit;
  }
  const t0 = nowMs();
  const tip = messages[hit ? hit.msgCount - 1 : -1];
  const canAppend =
    !!hit &&
    hit.msgCount > 0 &&
    hit.msgCount < messages.length &&
    hit.firstId === firstId &&
    !!tip &&
    tip.id === hit.lastId &&
    (tip.content || '').length === hit.lastLen;
  let g: MemoryGraph;
  if (canAppend && hit) {
    appendToGraph(hit, messages, hit.msgCount);
    hit.lastBuildMode = 'incremental';
    g = hit;
  } else {
    g = buildGraph(key, messages);
    g.lastBuildMode = 'full';
    cache.delete(key);
    cache.set(key, g);
    if (cache.size > 6) {
      for (const k of cache.keys()) {
        if (k !== key) {
          cache.delete(k);
          break;
        }
      }
    }
  }
  g.lastBuildMs = Math.max(0, nowMs() - t0);
  onBuilt?.(g);
  return g;
}

/**
 * Rank archived turns for a question using the graph:
 *   1. direct term hits (idf-weighted, via the postings list + prefix scan),
 *   2. entity seeds matched against the question (hash lookup + one key pass),
 *   3. two-hop expansion through co-occurring entities,
 *   4. slight recency nudge.
 */
export function graphRecall(graph: MemoryGraph, query: string, limit?: number): GraphRecallResult {
  const n = graph.msgCount;
  const qRaw = tokenize(query);
  const qSet = new Set(qRaw);
  const empty: GraphRecallResult = { hits: [], entities: graph.entities.length, edges: graph.edges, hops: 0, matched: [] };
  if (!n || qSet.size === 0) return empty;

  const scores = new Float64Array(n);
  const via: Set<string>[] = Array.from({ length: n }, () => new Set<string>());
  const idf = (t: string) => Math.log(1 + n / (1 + (graph.termDf.get(t) ?? 0)));
  const qLong = qRaw.filter((q) => q.length >= 5);

  // 1) Direct term hits through the inverted index (postings, not a full scan).
  const scoredTerms = new Set<string>();
  for (const q of qSet) {
    const list = graph.termTurns.get(q);
    if (!list) continue;
    scoredTerms.add(q);
    const w = idf(q);
    for (const i of list) scores[i] += w;
  }
  if (qLong.length) {
    for (const [t, list] of graph.termTurns) {
      if (t.length < 4 || scoredTerms.has(t)) continue;
      let matched = false;
      for (const q of qLong) {
        if (t.startsWith(q) || q.startsWith(t)) {
          matched = true;
          break;
        }
      }
      if (!matched) continue;
      scoredTerms.add(t);
      const w = 0.6 * idf(t);
      for (const i of list) scores[i] += w;
    }
  }

  // 2) Entity seeds from the question via the entity index.
  const seedSet = new Set<number>();
  for (const q of qSet) {
    const e = graph.entityIndex.get(q);
    if (e !== undefined) seedSet.add(e);
  }
  if (qLong.length || graph.entityIndex.size) {
    for (const [key, e] of graph.entityIndex) {
      if (seedSet.has(e) || key.length < 2) continue;
      let hit = false;
      if (key.length >= 5) {
        for (const q of qLong) {
          if (key.startsWith(q) || q.startsWith(key)) {
            hit = true;
            break;
          }
        }
      }
      if (!hit) {
        const parts = key.split(/[-_]/).filter((p) => p.length >= 3);
        if (parts.length > 1) hit = parts.some((p) => qSet.has(stem(p)) || qSet.has(p));
      }
      if (hit) seedSet.add(e);
    }
  }
  const seeds = [...seedSet]
    .sort((a, b) => a - b)
    .map((id) => ({ id, strength: 1.3 + 0.7 * idf(graph.entityKeys[id]) }));
  const matched: string[] = seeds.slice(0, 12).map((s) => graph.entities[s.id]);
  for (const seed of seeds) {
    for (const turn of graph.entityTurns[seed.id]) {
      scores[turn] += seed.strength;
      if (via[turn].size < 4) via[turn].add(graph.entities[seed.id]);
    }
  }

  // 3) Two-hop expansion through entity co-occurrence.
  let hops = 0;
  for (const seed of seeds.slice(0, 24)) {
    for (const nb of graph.cooc[seed.id] ?? []) {
      const strength = 0.55 * Math.min(1.5, nb.w) * Math.min(2, seed.strength / 1.3);
      for (const turn of graph.entityTurns[nb.b]) {
        scores[turn] += strength;
        hops = Math.max(hops, 2);
        if (via[turn].size < 4) via[turn].add(`${graph.entities[seed.id]} → ${graph.entities[nb.b]}`);
      }
    }
  }

  // 4) Slight recency nudge + collect.
  const hits: GraphRecallHit[] = [];
  const maxScore = n > 1 ? n - 1 : 1;
  for (let i = 0; i < n; i++) {
    const s = scores[i] + 0.35 * (i / maxScore);
    if (s > 0.25) hits.push({ idx: i, score: s, via: [...via[i]] });
  }
  hits.sort((a, b) => b.score - a.score);
  return { hits: typeof limit === 'number' ? hits.slice(0, limit) : hits, entities: graph.entities.length, edges: graph.edges, hops, matched };
}

/** JSON-friendly snapshot persisted to `~/.meowai/context/graph/<id>.json`. */
export function serializeGraph(g: MemoryGraph): Record<string, unknown> {
  const cap = 4000;
  return {
    version: 2,
    builtAt: g.builtAt,
    msgCount: g.msgCount,
    nodes: g.msgCount + g.entities.length,
    edges: g.edges,
    entities: g.entities.slice(0, cap),
    entityKeys: g.entityKeys.slice(0, cap),
    entityTurns: g.entityTurns.slice(0, cap),
    cooc: g.cooc.slice(0, cap),
    termDf: Object.fromEntries([...g.termDf.entries()].slice(0, 20000)),
  };
}
