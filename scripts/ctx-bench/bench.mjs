// Before/after benchmark for the Context Streaming Engine tweaks (v0.9.0 vs v0.10.0).
// Run with: node --experimental-strip-types sandbox/ctx-bench/bench.mjs
import { writeFileSync } from 'node:fs';
import { pageConversation as pageBefore } from './before/contextPager.ts';
import { pageConversation as pageAfter } from '../../apps/web/src/contextPager.ts';

// ---------- deterministic synthetic chat corpus ----------
function mulberry32(a) {
  return function () {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
const rnd = mulberry32(42);
const WORDS = (
  'amber basket candle drift ember forest garden harbor island jungle kettle ladder meadow nectar orchard pebble quartz ribbon saddle timber velvet willow ' +
  'yellow zenith acorn bridge cloud desert engine feather glacier hammer ivory jacket lantern marble needle olive pencil quiet river shadow temple umbrella ' +
  'violet window yarn zebra anchor bottle cabin dolphin eagle falcon guitar helmet insect jigsaw kitten lemon muffin noodle oyster puzzle rabbit socket ' +
  'tunnel violin wagon yonder zipper almond butter carpet dough elbow fabric garlic honey inch jelly ketchup lily mint nutmeg onion pepper quilt '
)
  .split(/\s+/)
  .filter(Boolean);
const VERBS = 'discussed reviewed planned compared adjusted organized sketched weighed gathered arranged polished delivered counted measured sorted packed'.split(' ');
const FILLER_PREFIX = ['Quarterly planning note', 'Design review feedback', 'Weekly status update', 'Team retro summary', 'Customer call recap'];

function filler(i) {
  const parts = [];
  const sents = 5 + Math.floor(rnd() * 4);
  parts.push(`${FILLER_PREFIX[i % FILLER_PREFIX.length]} ${i}:`);
  for (let s = 0; s < sents; s++) {
    const w = () => WORDS[Math.floor(rnd() * WORDS.length)];
    const v = VERBS[Math.floor(rnd() * VERBS.length)];
    parts.push(`We ${v} the ${w()} ${w()} and the ${w()} before the ${w()} ${w()} near the ${w()}.`);
  }
  return parts.join(' ');
}

const FACTS = [
  { idx: 23, text: 'Kickoff note: Project Orion is led by Maya Chen, who reports to the platform group.', code: 'APRICOT-42' },
  { idx: 37, text: "Noted. Orion's launch code is APRICOT-42 and it should stay in the vault.", code: 'APRICOT-42' },
  { idx: 400, text: 'The lighthouse renovation budget was approved at 4.2 million credits.', code: '4.2 million' },
  { idx: 1100, text: 'Priya Nair manages the Helios cluster for the research group.', code: 'Priya Nair' },
  { idx: 1104, text: 'The Helios cluster runs on 16 nodes with 512 GB of memory.', code: '16 nodes' },
  { idx: 2000, text: 'Remember this: the vendor contract renewal code is ZEBRA-91 for this year.', code: 'ZEBRA-91' },
  { idx: 2800, text: 'The Berlin data migration was completed by Lukas Weber on March 14.', code: 'Lukas Weber' },
  { idx: 3200, text: 'Atlas Bank uses account identifier ATLAS-8821 for settlement processing.', code: 'ATLAS-8821' },
];
const QUERIES = [
  { q: 'What is the launch code for the project led by Maya Chen?', expect: 'APRICOT-42' },
  { q: 'What budget was approved for the lighthouse renovation?', expect: '4.2 million credits' },
  { q: 'How many nodes does the Helios cluster run on?', expect: '16 nodes' },
  { q: 'What is the vendor contract renewal code?', expect: 'ZEBRA-91' },
  { q: 'Who completed the Berlin data migration?', expect: 'Lukas Weber' },
  { q: 'What account identifier does Atlas Bank use for settlement?', expect: 'ATLAS-8821' },
  { q: 'What did Priya Nair say about the research group?', expect: 'Priya Nair manages the Helios cluster' },
  { q: 'What is the weather in Tokyo on Friday?', expect: null },
];
const N = 4000;
const base = [];
for (let i = 0; i < N; i++) {
  const fact = FACTS.find((f) => f.idx === i);
  base.push({
    id: `m${i}`,
    role: i % 2 === 0 ? 'user' : 'assistant',
    content: fact ? fact.text : filler(i),
    createdAt: 1_770_000_000_000 + i * 1000,
  });
}

function runSuite(name, page, budgets) {
  const out = { name, budgets: {}, accuracy: {}, warm: {} };
  const key = `${name}-bench`;
  // warm build on the full corpus
  const t0 = performance.now();
  const warm = page({
    key,
    messages: base,
    query: QUERIES[0].q,
    budgetTokens: budgets[0],
    logicalLimit: 1_048_576,
    enabled: true,
  });
  out.firstCallMs = +(performance.now() - t0).toFixed(2);
  out.graphMode = warm.stats.graphMode ?? 'n/a';
  return { out, key, firstCallMs: out.firstCallMs };
}

const BUDGETS = [5632, 13824, 30208];

function measure(name, page) {
  const res = { name, budgets: {} };
  // Build cache once per name (use a fresh key to time cold build)
  const key = `${name}-suite`;
  const coldStart = performance.now();
  const first = page({
    key,
    messages: base,
    query: QUERIES[0].q,
    budgetTokens: BUDGETS[0],
    logicalLimit: 1_048_576,
    enabled: true,
  });
  res.coldFirstCallMs = +(performance.now() - coldStart).toFixed(2);
  res.coldMode = first.stats.graphMode ?? 'n/a';
  res.coldGraphEntities = first.stats.graphEntities ?? 0;
  res.coldGraphEdges = first.stats.graphEdges ?? 0;

  for (const budget of BUDGETS) {
    let activeSum = 0;
    let retrievedSum = 0;
    let retrievedTokSum = 0;
    let pagedSum = 0;
    let hits = 0;
    let spurious = 0;
    const per = [];
    for (const q of QUERIES) {
      const msgs = [...base, { id: 'q-last', role: 'user', content: q.q, createdAt: 1_780_000_000_000 }];
      const r = page({ key: `${name}-q-${budget}-${q.q.slice(0, 12)}`, messages: msgs, query: q.q, budgetTokens: budget, logicalLimit: 1_048_576, enabled: true });
      const text = r.messages.map((m) => m.content).join('\n') + '\n' + r.memoryNote;
      const hit = q.expect ? text.includes(q.expect) : false;
      if (q.expect && hit) hits++;
      if (!q.expect && r.stats.retrievedMessages > 0) spurious++;
      activeSum += r.stats.activeTokens;
      retrievedSum += r.stats.retrievedMessages;
      retrievedTokSum += r.stats.retrievedTokens;
      pagedSum += r.stats.pagedMessages;
      per.push({ q: q.q, hit, got: r.stats.retrievedMessages, active: r.stats.activeTokens, retrievedTok: r.stats.retrievedTokens });
    }
    res.budgets[budget] = {
      avgActiveTokens: Math.round(activeSum / QUERIES.length),
      avgRetrieved: +(retrievedSum / QUERIES.length).toFixed(2),
      avgRetrievedTokens: Math.round(retrievedTokSum / QUERIES.length),
      avgPaged: Math.round(pagedSum / QUERIES.length),
      accuracyHits: hits,
      answerable: QUERIES.filter((q) => q.expect).length,
      spuriousUnrelated: spurious,
      per,
    };
  }

  // Warm query latency on a cached graph (same key, same messages; repeat 12x cycling through queries)
  const msgsWarm = [...base];
  page({ key: `${name}-warm`, messages: msgsWarm, query: 'warmup', budgetTokens: 13824, logicalLimit: 1_048_576, enabled: true });
  const N_REP = 12;
  const tQ = performance.now();
  for (let r = 0; r < N_REP; r++) {
    for (const q of QUERIES) {
      page({ key: `${name}-warm`, messages: msgsWarm, query: q.q, budgetTokens: 13824, logicalLimit: 1_048_576, enabled: true });
    }
  }
  res.warmQueryMsAvg = +((performance.now() - tQ) / (N_REP * QUERIES.length)).toFixed(3);

  // Append benchmark: add 5 messages one by one and page after each (budget 13824)
  const appendMs = [];
  let msgList = [...base];
  for (let i = 0; i < 5; i++) {
    msgList = [...msgList, { id: `app${i}`, role: i % 2 ? 'assistant' : 'user', content: `Update ${i}: we reviewed the lantern sketch and the harbor garden plan.`, createdAt: 1_790_000_000_000 + i }];
    const tA = performance.now();
    const r = page({ key: `${name}-append`, messages: msgList, query: 'What did we review?', budgetTokens: 13824, logicalLimit: 1_048_576, enabled: true });
    appendMs.push({ ms: +(performance.now() - tA).toFixed(3), mode: r.stats.graphMode ?? 'n/a' });
  }
  res.appendMs = appendMs;
  res.appendAvgMs = +(appendMs.reduce((n, a) => n + a.ms, 0) / appendMs.length).toFixed(3);
  return res;
}

const before = measure('v0.9.0-before', pageBefore);
const after = measure('v0.10.0-after', pageAfter);
const report = { when: new Date().toISOString(), messages: N, budgets: BUDGETS, before, after };
writeFileSync(new URL('./results.json', import.meta.url), JSON.stringify(report, null, 2));

console.log('=== Corpus:', N, 'messages (~', Math.round(base.reduce((n, m) => n + m.content.length, 0) / 3.6), 'tokens) ===');
for (const r of [before, after]) {
  console.log(`\n--- ${r.name} ---`);
  console.log(`cold build+first call: ${r.coldFirstCallMs} ms (mode ${r.coldMode}) · graph: ${r.coldGraphEntities} entities / ${r.coldGraphEdges} edges`);
  for (const b of BUDGETS) {
    const x = r.budgets[b];
    console.log(
      `budget ${b}: avg active ${x.avgActiveTokens} tok · avg retrieved ${x.avgRetrieved} msgs/${x.avgRetrievedTokens} tok · avg paged ${x.avgPaged} · accuracy ${x.accuracyHits}/${x.answerable} · spurious(unrelated) ${x.spuriousUnrelated}`,
    );
  }
  console.log(`warm query avg: ${r.warmQueryMsAvg} ms · append avg: ${r.appendAvgMs} ms (modes: ${r.appendMs.map((a) => a.mode).join(', ')})`);
}
console.log('\n=== AFTER vs BEFORE ===');
for (const b of BUDGETS) {
  const a = after.budgets[b], b0 = before.budgets[b];
  const tokDelta = ((a.avgActiveTokens - b0.avgActiveTokens) / b0.avgActiveTokens) * 100;
  console.log(
    `budget ${b}: active tokens ${b0.avgActiveTokens} → ${a.avgActiveTokens} (${tokDelta.toFixed(1)}%) · accuracy ${b0.accuracyHits} → ${a.accuracyHits}/${a.answerable} · retrieved ${b0.avgRetrieved} → ${a.avgRetrieved} msgs · spurious ${b0.spuriousUnrelated} → ${a.spuriousUnrelated}`,
  );
}
console.log(`cold build: ${before.coldFirstCallMs} → ${after.coldFirstCallMs} ms · warm query: ${before.warmQueryMsAvg} → ${after.warmQueryMsAvg} ms · append: ${before.appendAvgMs} → ${after.appendAvgMs} ms`);
