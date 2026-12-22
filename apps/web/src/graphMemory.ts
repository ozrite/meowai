import type { ChatMessage } from './types.ts';

/**
 * Graph Memory Engine (v0.9.0) — a small, disk-persistable knowledge graph over
 * a chat archive that the Context Streaming Engine queries when it pages older
 * turns out of RAM.
 *
 * Nodes: turns (one per message) and entities (names, projects, codes,
 * identifiers, numbers). Edges: turn↔entity mentions, entity↔entity
 * co-occurrence inside a turn, and turn↔turn temporal order. A question seeds
 * matching entities and turns, then expands two hops so facts stored in
 * different messages (e.g. "Project Orion is led by Maya" + "Orion's launch
 * code is MANGO-77") are pulled back into the active window together.
 *
 * Everything here is synchronous, dependency-free, deterministic and cheap
 * (O(tokens) build, O(matches + neighbours) query) so it can run on every
 * request without hurting latency — even for 1M-token histories.
 */

const STOP_WORDS = new Set([
  'the', 'and', 'for', 'are', 'but', 'not', 'you', 'all', 'any', 'can', 'had', 'her', 'was', 'one', 'our', 'out', 'has',
  'his', 'how', 'its', 'may', 'new', 'now', 'old', 'see', 'two', 'way', 'who', 'did', 'get', 'let', 'put', 'say', 'she',
  'too', 'use', 'with', 'this', 'that', 'from', 'they', 'what', 'when', 'where', 'which', 'while', 'about', 'above', 'after',
  'again', 'also', 'been', 'before', 'being', 'below', 'between', 'both', 'could', 'does', 'doing', 'down', 'during', 'each',
  'few', 'further', 'have', 'having', 'here', 'into', 'just', 'more', 'most', 'only', 'other', 'over', 'same', 'should',
  'some', 'such', 'than', 'their', 'them', 'then', 'there', 'these', 'those', 'through', 'under', 'until', 'very', 'were',
  'will', 'would', 'your', 'please', 'tell', 'like', 'make', 'want', 'need', 'yeah', 'yes', 'hello', 'thanks', 'thank',
  'why', 'whose', 'whom', 'done', 'being', 'having', 'within', 'without', 'upon', 'across', 'along', 'among', 'around',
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
  termDf: Map<string, number>;
  /** Total links: turn↔entity mentions + entity↔entity co-occurrence pairs + temporal links. */
  edges: number;
  builtAt: number;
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
    // Plain capitalized sentence-starters that are ordinary English words add noise;
    // keep proper nouns, codes (digits), multi-part identifiers and all-caps acronyms.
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

export function buildGraph(key: string, messages: ChatMessage[]): MemoryGraph {
  const entities: string[] = [];
  const entityKeys: string[] = [];
  const entityTurns: number[][] = [];
  const index = new Map<string, number>();
  const coocMaps: Map<number, number>[] = [];
  const msgEntities: number[][] = [];
  const msgTerms: string[][] = [];
  const termDf = new Map<string, number>();
  let edges = 0;

  for (let i = 0; i < messages.length; i++) {
    const text = msgText(messages[i]);
    const tokens = tokenize(text);
    const uniq = new Set<string>(tokens);
    for (const t of uniq) termDf.set(t, (termDf.get(t) ?? 0) + 1);
    const labels = entityLabels(text);
    const ids: number[] = [];
    for (const label of labels) {
      const k = label.toLowerCase().replace(/[._-]+$/, '');
      const kStem = k.includes('-') || k.includes('_') || /\d/.test(k) ? k : stem(k);
      let id = index.get(kStem);
      if (id === undefined) {
        id = entities.length;
        index.set(kStem, id);
        entities.push(label);
        entityKeys.push(kStem);
        entityTurns.push([]);
        coocMaps.push(new Map());
      }
      if (!ids.includes(id)) ids.push(id);
      entityTurns[id].push(i);
      edges++; // turn ↔ entity mention
      uniq.add(kStem);
      for (const part of k.split(/[-_]/)) {
        const p = stem(part);
        if (p.length >= 3 && !STOP_WORDS.has(p)) uniq.add(p);
      }
    }
    // Entity ↔ entity co-occurrence inside this turn.
    for (let a = 0; a < ids.length; a++) {
      for (let b = a + 1; b < ids.length; b++) {
        const ia = ids[a];
        const ib = ids[b];
        const m = coocMaps[ia];
        const prev = m.get(ib) ?? 0;
        m.set(ib, prev + 1);
        if (prev === 0) {
          coocMaps[ib].set(ia, 0);
          edges++; // undirected co-occurrence pair
        }
        coocMaps[ib].set(ia, (coocMaps[ib].get(ia) ?? 0) + 1);
      }
    }
    msgEntities.push(ids);
    msgTerms.push([...uniq]);
  }
  edges += Math.max(0, messages.length - 1); // temporal turn↔turn links

  const cooc: { b: number; w: number }[][] = coocMaps.map((m) =>
    [...m.entries()].sort((x, y) => y[1] - x[1]).map(([b, w]) => ({ b, w })),
  );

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
    termDf,
    edges,
    builtAt: Date.now(),
  };
}

const cache = new Map<string, MemoryGraph>();

/** Cached graph getter — rebuilds when messages were appended or edited. */
export function getGraph(
  key: string,
  messages: ChatMessage[],
  onBuilt?: (g: MemoryGraph) => void,
): MemoryGraph {
  const hit = cache.get(key);
  const last = messages[messages.length - 1];
  if (
    hit &&
    hit.msgCount === messages.length &&
    hit.firstId === (messages[0]?.id ?? '') &&
    hit.lastId === (last?.id ?? '') &&
    hit.lastLen === (last?.content || '').length
  ) {
    return hit;
  }
  const g = buildGraph(key, messages);
  cache.delete(key);
  cache.set(key, g);
  if (cache.size > 6) {
    const oldest = cache.keys().next().value;
    if (oldest !== undefined) cache.delete(oldest);
  }
  onBuilt?.(g);
  return g;
}

/**
 * Rank archived turns for a question using the graph:
 *   1. direct term hits (idf-weighted),
 *   2. entity seeds matched against the question,
 *   3. two-hop expansion through co-occurring entities, 4. slight recency nudge.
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

  // 1) Direct term hits.
  for (let i = 0; i < n; i++) {
    for (const t of graph.msgTerms[i]) {
      if (qSet.has(t)) {
        scores[i] += idf(t);
        continue;
      }
      if (t.length >= 4) {
        for (const q of qLong) {
          if (t.startsWith(q) || q.startsWith(t)) {
            scores[i] += 0.6 * idf(t);
            break;
          }
        }
      }
    }
  }

  // 2) Entity seeds from the question.
  const matched: string[] = [];
  const seeds: { id: number; strength: number }[] = [];
  for (let e = 0; e < graph.entities.length; e++) {
    const key = graph.entityKeys[e];
    const parts = key.split(/[-_]/).filter((p) => p.length >= 3);
    let hit = qSet.has(key);
    if (!hit && parts.length > 1) hit = parts.some((p) => qSet.has(stem(p)) || qSet.has(p));
    if (!hit && key.length >= 5) hit = qRaw.some((q) => q.length >= 5 && (key.startsWith(q) || q.startsWith(key)));
    if (!hit) continue;
    const strength = 1.3 + 0.7 * idf(key);
    seeds.push({ id: e, strength });
    if (matched.length < 12) matched.push(graph.entities[e]);
    for (const turn of graph.entityTurns[e]) {
      scores[turn] += strength;
      if (via[turn].size < 4) via[turn].add(graph.entities[e]);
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
    version: 1,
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
