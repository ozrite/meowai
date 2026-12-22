//! Qwen4-35B-A3B (`qwen4exp`) streaming MoE model runner.
//!
//! Architecture: 40 layers (32 gated-delta-net recurrent + 8 dense GQA with
//! QSA lightning-indexer block selection), hyper-connection residual streams
//! (`hc=4`) with low-rank mixers, PLE n-gram hash embeddings on layer 1, and
//! 256-expert top-8 MoE layers with a sigmoid-gated shared expert.

use std::collections::{BTreeMap, HashMap};
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;
use std::sync::{Arc, Mutex};

use anyhow::{anyhow, bail, Context, Result};
use rayon::prelude::*;

use crate::gguf::{GgufFile, TensorInfo, WeightData};
use crate::ops;
use crate::quant::dequant_row;
use crate::tokenizer::Tokenizer;

#[derive(Clone, Debug)]
pub struct Qwen4Config {
    pub arch: String,
    pub n_layer: usize,
    pub n_embd: usize,
    pub n_ff_exp: usize,
    pub n_ff_shexp: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub head_dim: usize,
    pub rope_dim: usize,
    pub rope_base: f32,
    pub eps: f32,
    // gated delta net
    pub n_k_heads: usize,
    pub n_v_heads: usize,
    pub ssm_state: usize,
    pub conv_kernel: usize,
    pub d_inner: usize,
    // MoE
    pub n_expert: usize,
    pub n_expert_used: usize,
    // hyper-connections
    pub hc: usize,
    pub hc_low_rank: usize,
    // QSA indexer
    pub indexer_heads: usize,
    pub indexer_head_dim: usize,
    pub indexer_top_k: usize,
    pub kpool: usize,
    // PLE
    pub ple_layers: Vec<bool>,
    pub n_gram: usize,
    pub per_gram_heads: usize,
    pub ple_conv_kernel: usize,
    pub ple_eos: u32,
    pub ple_head_offsets: Vec<u64>,
    pub ple_head_vocab_sizes: Vec<u64>,
    pub ple_layer_multipliers: Vec<u64>,
    pub n_embd_per_layer: usize,
    // layer pattern
    pub recurrent: Vec<bool>,
}

fn meta_u64_arr(g: &GgufFile, key: &str) -> Option<Vec<u64>> {
    let arr = g.meta(key)?.as_array()?;
    arr.iter().map(|v| v.as_u64()).collect()
}

fn meta_bool_arr(g: &GgufFile, key: &str) -> Option<Vec<bool>> {
    let arr = g.meta(key)?.as_array()?;
    arr.iter().map(|v| v.as_bool()).collect()
}

impl Qwen4Config {
    fn from_gguf(g: &GgufFile) -> Result<Self> {
        let arch = g
            .meta_str("general.architecture")
            .unwrap_or("qwen4exp")
            .to_string();
        if arch != "qwen4exp" {
            bail!("qwen4 runner expects qwen4exp, got {arch}");
        }
        let k = |s: &str| format!("{arch}.{s}");
        let u = |s: &str| -> Result<usize> {
            g.meta_u64(&k(s))
                .ok_or_else(|| anyhow!("missing GGUF key {}", k(s)))
                .map(|v| v as usize)
        };
        let n_layer = u("block_count")?;
        let n_embd = u("embedding_length")?;
        let n_ff_exp = g.meta_u64(&k("expert_feed_forward_length")).unwrap_or(512) as usize;
        let n_ff_shexp = g
            .meta_u64(&k("expert_shared_feed_forward_length"))
            .unwrap_or(n_ff_exp as u64) as usize;
        let n_head = u("attention.head_count")?;
        let n_head_kv = g
            .meta_u64(&k("attention.head_count_kv"))
            .unwrap_or(2) as usize;
        let head_dim = g
            .meta_u64(&k("attention.key_length"))
            .unwrap_or((n_embd / n_head) as u64) as usize;
        let rope_dim = g.meta_u64(&k("rope.dimension_count")).unwrap_or(64) as usize;
        let rope_base = g.meta_f32(&k("rope.freq_base")).unwrap_or(1e7);
        let eps = g
            .meta_f32(&k("attention.layer_norm_rms_epsilon"))
            .unwrap_or(1e-6);
        let n_k_heads = u("ssm.group_count")?;
        let n_v_heads = u("ssm.time_step_rank")?;
        let ssm_state = u("ssm.state_size")?;
        let conv_kernel = u("ssm.conv_kernel")?;
        let d_inner = u("ssm.inner_size")?;
        let n_expert = u("expert_count")?;
        let n_expert_used = u("expert_used_count")?;
        let hc = g
            .meta_u64(&k("hyper_connection.count"))
            .ok_or_else(|| anyhow!("missing qwen4exp.hyper_connection.count"))? as usize;
        let hc_low_rank = g.meta_u64(&k("hyper_connection.low_rank")).unwrap_or(256) as usize;
        let indexer_heads = u("attention.indexer.head_count")?;
        let indexer_head_dim = u("attention.indexer.key_length")?;
        let indexer_top_k = u("attention.indexer.top_k")?;
        let compress = meta_u64_arr(g, &k("attention.compress_ratios")).unwrap_or_default();
        let kpool = compress.iter().copied().find(|&r| r > 0).unwrap_or(4) as usize;

        let recurrent = meta_bool_arr(g, &k("attention.recurrent_layers")).unwrap_or_else(|| {
            let interval = g.meta_u64(&k("full_attention_interval")).unwrap_or(4) as usize;
            (0..n_layer).map(|i| (i + 1) % interval != 0).collect()
        });

        let n_gram_raw = g.meta_u64(&k("ple.ngram_size")).unwrap_or(0) as usize;
        let per_gram_heads = g.meta_u64(&k("ple.heads_per_ngram")).unwrap_or(8) as usize;
        let ple_layers = g
            .meta_u64(&k("ple.layers"))
            .or_else(|| meta_u64_arr(g, &k("ple.layers")).and_then(|v| v.first().copied()))
            .map(|first| {
                let mut v = vec![false; n_layer];
                if (first as usize) < n_layer {
                    v[first as usize] = true;
                }
                // handle multiple entries defensively
                if let Some(list) = meta_u64_arr(g, &k("ple.layers")) {
                    for l in list {
                        if (l as usize) < n_layer {
                            v[l as usize] = true;
                        }
                    }
                }
                v
            })
            .unwrap_or_else(|| vec![false; n_layer]);
        let ple_conv_kernel = g.meta_u64(&k("ple.conv_kernel")).unwrap_or(4) as usize;
        let ple_eos = g.meta_u64(&k("ple.eos_token_id")).unwrap_or(248044) as u32;
        let ple_head_offsets = meta_u64_arr(g, &k("ple.head_offsets")).unwrap_or_default();
        let ple_head_vocab_sizes = meta_u64_arr(g, &k("ple.head_vocab_sizes")).unwrap_or_default();
        let ple_layer_multipliers = meta_u64_arr(g, &k("ple.layer_multipliers")).unwrap_or_default();
        let n_embd_per_layer = g
            .meta_u64(&k("embedding_length_per_layer_input"))
            .unwrap_or(128) as usize;

        Ok(Self {
            arch,
            n_layer,
            n_embd,
            n_ff_exp,
            n_ff_shexp,
            n_head,
            n_head_kv,
            head_dim,
            rope_dim,
            rope_base,
            eps,
            n_k_heads,
            n_v_heads,
            ssm_state,
            conv_kernel,
            d_inner,
            n_expert,
            n_expert_used,
            hc,
            hc_low_rank,
            indexer_heads,
            indexer_head_dim,
            indexer_top_k,
            kpool,
            ple_layers,
            n_gram: n_gram_raw,
            per_gram_heads,
            ple_conv_kernel,
            ple_eos,
            ple_head_offsets,
            ple_head_vocab_sizes,
            ple_layer_multipliers,
            n_embd_per_layer,
            recurrent,
        })
    }
}

pub struct HcWeights {
    norm: Vec<f32>,
    /// Q8_0 blocks for the up projection [hc*embd, low_rank].
    up: Vec<u8>,
    up_rows: usize,
    up_blocks: usize,
    /// Q8_0 blocks for the first blocks*256 columns of down_inject.
    down: Vec<u8>,
    down_rows: usize,
    down_blocks: usize,
    /// f32 tail columns (e.g. the 4 per-stream inject logits in the 260-col down).
    down_tail: Option<Vec<f32>>,
    down_tail_cols: usize,
}

pub struct PleWeights {
    key: TensorInfo,
    value: TensorInfo,
    norm_key: Vec<f32>,
    norm_query: Vec<f32>,
    norm_conv: Vec<f32>,
    conv1d: Vec<f32>,
}

pub struct MoeWeights {
    gate_inp: TensorInfo,
    gate_exps: TensorInfo,
    up_exps: TensorInfo,
    down_exps: TensorInfo,
    gate_shexp: TensorInfo,
    up_shexp: TensorInfo,
    down_shexp: TensorInfo,
    gate_inp_shexp: Vec<f32>,
}

pub struct RecWeights {
    qkv_gate: TensorInfo,
    ssm_a: Vec<f32>,
    ssm_beta_alpha: TensorInfo,
    ssm_conv1d: Vec<f32>,
    ssm_dt: Vec<f32>,
    ssm_norm: Vec<f32>,
    ssm_out: TensorInfo,
}

pub struct AttnWeights {
    wq: TensorInfo,
    wk: TensorInfo,
    wv: TensorInfo,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    wo: TensorInfo,
    idx_q_proj: TensorInfo,
    idx_k_proj: TensorInfo,
    idx_q_norm: Vec<f32>,
    idx_k_norm: Vec<f32>,
}

pub enum Mixer {
    Recurrent(RecWeights),
    Full(AttnWeights),
}

pub struct Layer4 {
    mixer: Mixer,
    hc_attn: HcWeights,
    hc_ffn: HcWeights,
    ple: Option<PleWeights>,
    moe: MoeWeights,
}

struct CachedExpert {
    gate: Vec<u8>,
    up: Vec<u8>,
    down: Vec<u8>,
    bytes: usize,
}

struct CacheEntry {
    expert: Arc<CachedExpert>,
    freq: u32,
    last: u64,
}

struct ExpertCache {
    entries: HashMap<(usize, usize), CacheEntry>,
    /// Ordered by (frequency, last_use): the first entry is the LFU eviction victim.
    lfu: BTreeMap<(u32, u64), (usize, usize)>,
    /// Learned per-(layer, expert) access counts, persisted across model loads.
    freq_counts: Vec<u32>,
    n_expert: usize,
    bytes: usize,
    max_bytes: usize,
    clock: u64,
    hits: u64,
    misses: u64,
}

pub struct Qwen4Model {
    pub config: Qwen4Config,
    pub tokenizer: Tokenizer,
    pub wd: WeightData,
    layers: Vec<Layer4>,
    token_embd: TensorInfo,
    output: TensorInfo,
    per_layer_embd: Option<TensorInfo>,
    output_hc: HcWeights,
    expert_cache: Mutex<ExpertCache>,
    freq_file: Option<std::path::PathBuf>,
    pub tensor_count: usize,
    pub file_bytes: u64,
}

fn need_tensor(g: &GgufFile, name: &str) -> Result<TensorInfo> {
    g.tensor(name)
        .cloned()
        .ok_or_else(|| anyhow!("missing tensor {name}"))
}

fn need_f32(g: &GgufFile, wd: &WeightData, name: &str) -> Result<Vec<f32>> {
    let t = need_tensor(g, name)?;
    ops::tensor_to_f32(wd, &t).with_context(|| format!("load {name}"))
}


impl Qwen4Model {
    pub fn load(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let g = GgufFile::open(path)?;
        let config = Qwen4Config::from_gguf(&g)?;
        let wd = WeightData::open(path, g.data_offset)?;
        let tokenizer = Tokenizer::from_gguf(&g)?;
        let file_bytes = std::fs::metadata(path)?.len();
        let token_embd = need_tensor(&g, "token_embd.weight")?;
        let output = g
            .tensor("output.weight")
            .cloned()
            .unwrap_or_else(|| token_embd.clone());
        let per_layer_embd = g.tensor("per_layer_token_embd.weight").cloned();
        let load_hc = |prefix: &str| -> Result<HcWeights> {
            let norm = need_f32(&g, &wd, &format!("{prefix}_norm.weight"))?;
            let up_t = need_tensor(&g, &format!("{prefix}_up.weight"))?;
            let dn_t = g
                .tensor(&format!("{prefix}_down_inject.weight"))
                .or_else(|| g.tensor(&format!("{prefix}_down.weight")))
                .cloned()
                .ok_or_else(|| anyhow!("missing {prefix}_down[_inject].weight"))?;
            if up_t.ty != crate::quant::GgmlType::BF16 || dn_t.ty != crate::quant::GgmlType::BF16 {
                bail!("HC weights must be BF16, got {:?} / {:?}", up_t.ty, dn_t.ty);
            }
            let up_cols = up_t.dims[0] as usize;
            let up_rows = up_t.dims[1] as usize;
            if up_cols % 256 != 0 {
                bail!("HC up cols {up_cols} must be a multiple of 256");
            }
            let up_blocks = up_cols / 256;
            let up_raw = wd.tensor_bytes(&up_t)?;
            let up = crate::quant::bf16_rows_to_q4_0_custom(&up_raw, up_cols, up_rows, up_blocks);
            let dn_cols = dn_t.dims[0] as usize;
            let dn_rows = dn_t.dims[1] as usize;
            let dn_raw = wd.tensor_bytes(&dn_t)?;
            let down_blocks = dn_cols / 256;
            let down_tail_cols = dn_cols % 256;
            let down = crate::quant::bf16_rows_to_q4_0_custom(&dn_raw, dn_cols, dn_rows, down_blocks);
            let tail_vals = if down_tail_cols > 0 {
                let mut t = vec![0.0f32; dn_rows * down_tail_cols];
                for r in 0..dn_rows {
                    for j in 0..down_tail_cols {
                        let idx = r * dn_cols + down_blocks * 256 + j;
                        let bits = u16::from_le_bytes([dn_raw[idx * 2], dn_raw[idx * 2 + 1]]) as u32;
                        t[r * down_tail_cols + j] = f32::from_bits(bits << 16);
                    }
                }
                Some(t)
            } else {
                None
            };
            Ok(HcWeights {
                norm,
                up,
                up_rows,
                up_blocks,
                down,
                down_rows: dn_rows,
                down_blocks,
                down_tail: tail_vals,
                down_tail_cols,
            })
        };
        let output_hc = load_hc("output_hc")?;

        let mut layers = Vec::with_capacity(config.n_layer);
        for i in 0..config.n_layer {
            let p = format!("blk.{i}");
            let hc_attn = load_hc(&format!("{p}.hc_attn"))?;
            let hc_ffn = load_hc(&format!("{p}.hc_ffn"))?;
            let mixer = if config.recurrent[i] {
                let qkv_gate = need_tensor(&g, &format!("{p}.attn_qkv_gate.weight"))?;
                Mixer::Recurrent(RecWeights {
                    qkv_gate,
                    ssm_a: need_f32(&g, &wd, &format!("{p}.ssm_a"))?,
                    ssm_beta_alpha: need_tensor(&g, &format!("{p}.ssm_beta_alpha.weight"))?,
                    ssm_conv1d: need_f32(&g, &wd, &format!("{p}.ssm_conv1d.weight"))?,
                    ssm_dt: need_f32(&g, &wd, &format!("{p}.ssm_dt.bias"))?,
                    ssm_norm: need_f32(&g, &wd, &format!("{p}.ssm_norm.weight"))?,
                    ssm_out: need_tensor(&g, &format!("{p}.ssm_out.weight"))?,
                })
            } else {
                let wq = need_tensor(&g, &format!("{p}.attn_q.weight"))?;
                Mixer::Full(AttnWeights {
                    wq,
                    wk: need_tensor(&g, &format!("{p}.attn_k.weight"))?,
                    wv: need_tensor(&g, &format!("{p}.attn_v.weight"))?,
                    q_norm: need_f32(&g, &wd, &format!("{p}.attn_q_norm.weight"))?,
                    k_norm: need_f32(&g, &wd, &format!("{p}.attn_k_norm.weight"))?,
                    wo: need_tensor(&g, &format!("{p}.attn_output.weight"))?,
                    idx_q_proj: need_tensor(&g, &format!("{p}.indexer.q_proj.weight"))?,
                    idx_k_proj: need_tensor(&g, &format!("{p}.indexer.k_proj.weight"))?,
                    idx_q_norm: need_f32(&g, &wd, &format!("{p}.indexer.q_norm.weight"))?,
                    idx_k_norm: need_f32(&g, &wd, &format!("{p}.indexer.k_norm.weight"))?,
                })
            };
            let ple = if config.ple_layers[i] {
                Some(PleWeights {
                    key: need_tensor(&g, &format!("{p}.ple_key.weight"))?,
                    value: need_tensor(&g, &format!("{p}.ple_value.weight"))?,
                    norm_key: need_f32(&g, &wd, &format!("{p}.ple_norm_key.weight"))?,
                    norm_query: need_f32(&g, &wd, &format!("{p}.ple_norm_query.weight"))?,
                    norm_conv: need_f32(&g, &wd, &format!("{p}.ple_norm_conv.weight"))?,
                    conv1d: need_f32(&g, &wd, &format!("{p}.ple_conv1d.weight"))?,
                })
            } else {
                None
            };
            let gate_exps = need_tensor(&g, &format!("{p}.ffn_gate_exps.weight"))?;
            let moe = MoeWeights {
                gate_inp: need_tensor(&g, &format!("{p}.ffn_gate_inp.weight"))?,
                gate_exps,
                up_exps: need_tensor(&g, &format!("{p}.ffn_up_exps.weight"))?,
                down_exps: need_tensor(&g, &format!("{p}.ffn_down_exps.weight"))?,
                gate_shexp: need_tensor(&g, &format!("{p}.ffn_gate_shexp.weight"))?,
                up_shexp: need_tensor(&g, &format!("{p}.ffn_up_shexp.weight"))?,
                down_shexp: need_tensor(&g, &format!("{p}.ffn_down_shexp.weight"))?,
                gate_inp_shexp: need_f32(&g, &wd, &format!("{p}.ffn_gate_inp_shexp.weight"))?,
            };
            layers.push(Layer4 {
                mixer,
                hc_attn,
                hc_ffn,
                ple,
                moe,
            });
        }
        let tensor_count = g.tensors.len();
        let cache_mib: usize = std::env::var("MEOWAI_EXPERT_CACHE_MIB")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(6144);
        let freq_file = std::env::var("MEOWAI_EXPERT_FREQ_FILE")
            .ok()
            .map(std::path::PathBuf::from)
            .or_else(|| {
                std::env::var("HOME").ok().map(|h| {
                    std::path::PathBuf::from(h)
                        .join(".meowai/cache/qwen4exp_expert_freq.bin")
                })
            });
        let n_layer = config.n_layer;
        let n_expert = config.n_expert;
        let model = Self {
            config,
            tokenizer,
            wd,
            layers,
            token_embd,
            output,
            per_layer_embd,
            output_hc,
            expert_cache: Mutex::new(ExpertCache {
                entries: HashMap::new(),
                lfu: BTreeMap::new(),
                freq_counts: vec![0u32; n_layer * n_expert],
                n_expert,
                bytes: 0,
                max_bytes: cache_mib.saturating_mul(1024 * 1024),
                clock: 0,
                hits: 0,
                misses: 0,
            }),
            freq_file,
            tensor_count,
            file_bytes,
        };
        model.load_expert_freq();
        if std::env::var("MEOWAI_EXPERT_PRELOAD").ok().as_deref() != Some("0") {
            model.preload_hot_experts()?;
        }
        Ok(model)
    }

    fn load_expert_freq(&self) {
        let Some(path) = &self.freq_file else { return };
        let Ok(bytes) = std::fs::read(path) else { return };
        let mut cache = self.expert_cache.lock().unwrap();
        let n = cache.freq_counts.len();
        if bytes.len() == n * 4 {
            for (i, slot) in cache.freq_counts.iter_mut().enumerate() {
                *slot = u32::from_le_bytes(bytes[i * 4..i * 4 + 4].try_into().unwrap());
            }
        }
    }

    /// Persist learned per-expert access counts so subsequent processes can
    /// preload the true hot set instead of relearning it from scratch.
    pub fn save_expert_freq(&self) {
        let Some(path) = &self.freq_file else { return };
        let bytes: Vec<u8> = {
            let cache = self.expert_cache.lock().unwrap();
            cache.freq_counts.iter().flat_map(|v| v.to_le_bytes()).collect()
        };
        if let Some(parent) = path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        let tmp = path.with_extension("bin.tmp");
        if std::fs::write(&tmp, &bytes).is_ok() {
            let _ = std::fs::rename(&tmp, path);
        }
    }

    fn expert_tensor_bytes(&self, layer: usize) -> usize {
        let moe = &self.layers[layer].moe;
        let one = |t: &TensorInfo| -> usize {
            let cols = t.dims[0] as usize;
            let rows = if t.dims.len() >= 2 { t.dims[1] as usize } else { 1 };
            t.ty.row_bytes(cols).unwrap_or(0) * rows
        };
        one(&moe.gate_exps) + one(&moe.up_exps) + one(&moe.down_exps)
    }

    /// Preload the highest-frequency learned experts up to the cache budget
    /// (reserving a small margin for misses). Skipped on a cold start (no
    /// learned counts yet).
    fn preload_hot_experts(&self) -> Result<usize> {
        let (max_bytes, counts, n_expert) = {
            let cache = self.expert_cache.lock().unwrap();
            (cache.max_bytes, cache.freq_counts.clone(), cache.n_expert)
        };
        if max_bytes == 0 {
            return Ok(0);
        }
        let mut candidates: Vec<(u32, usize, usize, usize)> = Vec::new();
        for layer in 0..self.layers.len() {
            for e in 0..n_expert {
                let c = counts[layer * n_expert + e];
                if c == 0 {
                    continue;
                }
                let bytes = self.expert_tensor_bytes(layer);
                candidates.push((c, layer, e, bytes));
            }
        }
        if candidates.is_empty() {
            return Ok(0);
        }
        candidates.sort_by(|a, b| b.0.cmp(&a.0));
        let budget = max_bytes.saturating_sub(16 * 1024 * 1024);
        let mut chosen = Vec::new();
        let mut total = 0usize;
        for (c, layer, e, bytes) in candidates {
            if total + bytes > budget {
                continue;
            }
            total += bytes;
            chosen.push((c, layer, e));
            if total >= budget {
                break;
            }
        }
        if chosen.is_empty() {
            return Ok(0);
        }
        let loaded: Vec<(u32, usize, usize, Arc<CachedExpert>)> = chosen
            .par_iter()
            .map(|&(c, layer, e)| {
                let ce = self.load_expert(layer, e)?;
                Ok((c, layer, e, Arc::new(ce)))
            })
            .collect::<Result<Vec<_>>>()?;
        let mut cache = self.expert_cache.lock().unwrap();
        let mut n = 0usize;
        for (c, layer, e, arc) in loaded {
            if cache.bytes + arc.bytes > cache.max_bytes {
                continue;
            }
            cache.clock += 1;
            let last = cache.clock;
            cache.bytes += arc.bytes;
            cache.entries.insert(
                (layer, e),
                CacheEntry {
                    expert: arc,
                    freq: c,
                    last,
                },
            );
            cache.lfu.insert((c, last), (layer, e));
            n += 1;
        }
        Ok(n)
    }

    pub fn new_state(&self, max_seq: usize) -> Result<Qwen4State> {
        let c = &self.config;
        let hc = c.hc;
        let mut conv = Vec::with_capacity(c.n_layer);
        let mut ssm = Vec::with_capacity(c.n_layer);
        let mut k_cache = Vec::with_capacity(c.n_layer);
        let mut v_cache = Vec::with_capacity(c.n_layer);
        let mut pooled_k = Vec::with_capacity(c.n_layer);
        let ple_hist = (c.ple_conv_kernel - 1) * c.n_gram;
        let mut ple_conv = Vec::with_capacity(c.n_layer);
        let mut pending_k = Vec::with_capacity(c.n_layer);
        let kv_dim = c.n_head_kv * c.head_dim;
        let conv_dim = c.n_k_heads * c.ssm_state * 2 + c.d_inner;
        for (i, layer) in self.layers.iter().enumerate() {
            if c.recurrent[i] {
                conv.push(vec![0.0f32; (c.conv_kernel - 1) * conv_dim]);
                ssm.push(vec![0.0f32; c.n_v_heads * c.ssm_state * c.ssm_state]);
                k_cache.push(Vec::new());
                v_cache.push(Vec::new());
                pooled_k.push(Vec::new());
                pending_k.push(Vec::new());
            } else {
                conv.push(Vec::new());
                ssm.push(Vec::new());
                k_cache.push(vec![0.0f32; max_seq * kv_dim]);
                v_cache.push(vec![0.0f32; max_seq * kv_dim]);
                let n_blocks = max_seq.div_ceil(c.kpool);
                pooled_k.push(vec![0.0f32; n_blocks * c.indexer_head_dim]);
                pending_k.push(vec![0.0f32; c.kpool * c.indexer_head_dim]);
            }
            if layer.ple.is_some() {
                ple_conv.push(vec![0.0f32; ple_hist * hc * c.n_embd]);
            } else {
                ple_conv.push(Vec::new());
            }
        }
        Ok(Qwen4State {
            pos: 0,
            max_seq,
            hc: vec![0.0f32; hc * c.n_embd],
            conv,
            ssm,
            k_cache,
            v_cache,
            pooled_k,
            pooled_count: vec![0usize; c.n_layer],
            pending_count: vec![0usize; c.n_layer],
            pending_k,
            ple_conv,
            prev1: None,
            prev2: None,
        })
    }

    pub fn cache_stats(&self) -> (u64, u64, usize, usize) {
        let c = self.expert_cache.lock().unwrap();
        (c.hits, c.misses, c.bytes, c.max_bytes)
    }

    fn load_expert(&self, layer: usize, e: usize) -> Result<CachedExpert> {
        let moe = &self.layers[layer].moe;
        let view = |t: &TensorInfo| -> Result<TensorInfo> {
            let cols = t.dims[0];
            let rows = if t.dims.len() >= 2 { t.dims[1] } else { 1 };
            let mat_bytes = t.ty.row_bytes(cols as usize)? * rows as usize;
            let mut v = t.clone();
            v.offset += (e * mat_bytes) as u64;
            v.dims = vec![cols, rows];
            Ok(v)
        };
        let gt = view(&moe.gate_exps)?;
        let ut = view(&moe.up_exps)?;
        let dt = view(&moe.down_exps)?;
        let gate = self.wd.read_range(gt.offset, gt.nbytes()?)?;
        let up = self.wd.read_range(ut.offset, ut.nbytes()?)?;
        let down = self.wd.read_range(dt.offset, dt.nbytes()?)?;
        let bytes = gate.len() + up.len() + down.len();
        Ok(CachedExpert { gate, up, down, bytes })
    }

    fn get_experts(&self, layer: usize, selected: &[usize]) -> Result<Vec<Arc<CachedExpert>>> {
        let mut cache = self.expert_cache.lock().unwrap();
        let max_bytes = cache.max_bytes;
        let n_expert = cache.n_expert;
        let base = layer * n_expert;
        for &e in selected {
            let slot = &mut cache.freq_counts[base + e];
            *slot = slot.saturating_add(1);
        }
        let mut result: Vec<Option<Arc<CachedExpert>>> = vec![None; selected.len()];
        let mut missing_pos: Vec<(usize, usize)> = Vec::new();
        for (pos, &e) in selected.iter().enumerate() {
            if max_bytes > 0 {
                let new_last = cache.clock + 1;
                if let Some(entry) = cache.entries.get_mut(&(layer, e)) {
                    let old_key = (entry.freq, entry.last);
                    entry.freq = entry.freq.saturating_add(1);
                    entry.last = new_last;
                    let arc = entry.expert.clone();
                    let new_freq = entry.freq;
                    cache.clock = new_last;
                    cache.lfu.remove(&old_key);
                    cache.lfu.insert((new_freq, new_last), (layer, e));
                    cache.hits += 1;
                    result[pos] = Some(arc);
                    continue;
                }
            }
            missing_pos.push((pos, e));
        }
        if !missing_pos.is_empty() {
            let loaded: Vec<Result<CachedExpert>> = missing_pos
                .par_iter()
                .map(|&(_, e)| self.load_expert(layer, e))
                .collect();
            for ((pos, e), res) in missing_pos.into_iter().zip(loaded) {
                let ce = Arc::new(res?);
                cache.misses += 1;
                if max_bytes >= ce.bytes {
                    let new_freq = cache.freq_counts[base + e].max(1);
                    let mut admit = true;
                    if cache.bytes + ce.bytes > max_bytes {
                        // Select victims first, then commit. A failed admission must not
                        // evict entries, and a cold expert must not evict a hotter one.
                        let need = cache.bytes + ce.bytes - max_bytes;
                        let mut saved = 0usize;
                        let mut victims = Vec::new();
                        for (&(freq, _), victim_key) in cache.lfu.iter() {
                            if freq > new_freq {
                                break;
                            }
                            if let Some(old) = cache.entries.get(victim_key) {
                                saved += old.expert.bytes;
                                victims.push(*victim_key);
                                if saved >= need {
                                    break;
                                }
                            }
                        }
                        if saved < need {
                            admit = false;
                        } else {
                            for victim_key in victims {
                                if let Some(old) = cache.entries.remove(&victim_key) {
                                    cache.lfu.remove(&(old.freq, old.last));
                                    cache.bytes -= old.expert.bytes;
                                }
                            }
                        }
                    }
                    if admit {
                        cache.clock += 1;
                        let last = cache.clock;
                        cache.bytes += ce.bytes;
                        cache.entries.insert(
                            (layer, e),
                            CacheEntry {
                                expert: ce.clone(),
                                freq: new_freq,
                                last,
                            },
                        );
                        cache.lfu.insert((new_freq, last), (layer, e));
                    }
                }
                result[pos] = Some(ce);
            }
        }
        Ok(result.into_iter().map(|v| v.unwrap()).collect())
    }

    fn embedding_row(&self, id: u32) -> Result<Vec<f32>> {
        let t = &self.token_embd;
        let cols = t.cols();
        let rows = t.rows();
        if id as usize >= rows {
            bail!("token id {id} out of range ({rows})");
        }
        let row_bytes = t.ty.row_bytes(cols)?;
        let bytes = self.wd.tensor_bytes(t)?;
        let start = id as usize * row_bytes;
        let mut out = vec![0.0f32; cols];
        dequant_row(t.ty, &bytes[start..start + row_bytes], &mut out)?;
        Ok(out)
    }

    fn ple_embedding(&self, token: u32, prev1: Option<u32>, prev2: Option<u32>) -> Result<Vec<f32>> {
        let c = &self.config;
        if c.n_gram > 3 {
            bail!(
                "PLE n_gram_size {} is not supported by the two-token history state (maximum 3)",
                c.n_gram
            );
        }
        let table = self
            .per_layer_embd
            .as_ref()
            .ok_or_else(|| anyhow!("missing per_layer_token_embd.weight"))?;
        let eos = c.ple_eos;
        let mut ctx = [0u64; 3];
        ctx[0] = token as u64;
        let mut cut = false;
        for s in 1..c.n_gram.min(3) {
            let t = if s == 1 { prev1 } else { prev2 };
            let missing_or_eos = match t {
                None => true,
                Some(v) => v == eos,
            };
            if !cut && !missing_or_eos {
                ctx[s] = t.unwrap() as u64;
            } else {
                cut = true;
                ctx[s] = eos as u64;
            }
        }
        let n_heads = (c.n_gram - 1) * c.per_gram_heads;
        let head_dim = c.n_embd_per_layer;
        let mut out = vec![0.0f32; n_heads * head_dim];
        let row_bytes = table.ty.row_bytes(head_dim)?;
        let mut jobs: Vec<(usize, usize)> = Vec::with_capacity(n_heads);
        for n in 2..=c.n_gram {
            let mut mixed = 0u64;
            for j in 0..n {
                mixed ^= ctx[j].wrapping_mul(c.ple_layer_multipliers[j]);
            }
            let base = (n - 2) * c.per_gram_heads;
            for g in 0..c.per_gram_heads {
                let h = base + g;
                let row = (mixed % c.ple_head_vocab_sizes[h] + c.ple_head_offsets[h]) as usize;
                jobs.push((h, row));
            }
        }
        let ty = table.ty;
        let base_off = table.offset;
        let vals: Vec<Result<Vec<f32>>> = jobs
            .par_iter()
            .map(|&(_h, row)| {
                let off = base_off + (row * row_bytes) as u64;
                let raw = self.wd.read_range(off, row_bytes)?;
                let mut v = vec![0.0f32; head_dim];
                dequant_row(ty, &raw, &mut v)?;
                Ok(v)
            })
            .collect();
        for ((h, _row), v) in jobs.iter().zip(vals) {
            let v = v?;
            out[*h * head_dim..(*h + 1) * head_dim].copy_from_slice(&v);
        }
        Ok(out)
    }

    fn grouped_rms_norm(x: &[f32], gamma: &[f32], n_embd: usize, eps: f32) -> Vec<f32> {
        let mut out = vec![0.0f32; x.len()];
        for (chunk_i, (chunk, ochunk)) in x.chunks(n_embd).zip(out.chunks_mut(n_embd)).enumerate() {
            let normed = ops::rms_norm(chunk, None, eps);
            let g = &gamma[chunk_i * n_embd..(chunk_i + 1) * n_embd];
            for i in 0..n_embd {
                ochunk[i] = normed[i] * g[i];
            }
        }
        out
    }

    fn apply_ple(
        &self,
        w: &PleWeights,
        res: &mut [f32],
        ple_conv_state: &mut [f32],
        emb: &[f32],
    ) -> Result<()> {
        let c = &self.config;
        let hc = c.hc;
        let n_embd = c.n_embd;
        let hc_dim = hc * n_embd;
        let key = ops::matvec(&self.wd, &w.key, emb)?;
        let value = ops::matvec(&self.wd, &w.value, emb)?;
        if key.len() != hc_dim || value.len() != n_embd {
            bail!("PLE projection size mismatch: key {} value {}", key.len(), value.len());
        }
        let key = Self::grouped_rms_norm(&key, &w.norm_key, n_embd, c.eps);
        let query = Self::grouped_rms_norm(res, &w.norm_query, n_embd, c.eps);
        let mut gate = vec![0.0f32; hc];
        let scale = 1.0f32 / (n_embd as f32).sqrt();
        for s in 0..hc {
            let a = &key[s * n_embd..(s + 1) * n_embd];
            let b = &query[s * n_embd..(s + 1) * n_embd];
            let dot = ops::dot(a, b) * scale;
            let mag = dot.abs().max(1e-6).sqrt();
            let signed = if dot > 0.0 {
                mag
            } else if dot < 0.0 {
                -mag
            } else {
                0.0
            };
            gate[s] = ops::sigmoid(signed);
        }
        let mut gated = vec![0.0f32; hc_dim];
        for s in 0..hc {
            for e in 0..n_embd {
                gated[s * n_embd + e] = value[e] * gate[s];
            }
        }
        let normed = Self::grouped_rms_norm(&gated, &w.norm_conv, n_embd, c.eps);
        let kern = c.ple_conv_kernel;
        let dil = c.n_gram;
        let hist = (kern - 1) * dil;
        // state layout: hist rows of hc_dim; append current normed row, compute, shift.
        let mut buf = vec![0.0f32; (hist + 1) * hc_dim];
        buf[..hist * hc_dim].copy_from_slice(ple_conv_state);
        buf[hist * hc_dim..].copy_from_slice(&normed);
        let mut conv_out = vec![0.0f32; hc_dim];
        for ch in 0..hc_dim {
            let mut acc = 0.0f32;
            for k in 0..kern {
                let t = hist + k * 0 - (kern - 1 - k) * dil;
                acc += buf[t * hc_dim + ch] * w.conv1d[ch * kern + k];
            }
            conv_out[ch] = ops::silu(acc);
        }
        // shift history: drop first token row, keep last hist rows including current
        ple_conv_state.copy_from_slice(&buf[hc_dim..(hist + 1) * hc_dim]);
        for i in 0..hc_dim {
            res[i] += gated[i] + conv_out[i];
        }
        Ok(())
    }

    fn hc_mix(&self, w: &HcWeights, res: &[f32], with_inject: bool) -> Result<(Vec<f32>, Vec<f32>)> {
        let c = &self.config;
        let hc = c.hc;
        let n_embd = c.n_embd;
        let hc_dim = hc * n_embd;
        let mut xn = vec![0.0f32; hc_dim];
        for s in 0..hc {
            let n = ops::rms_norm(&res[s * n_embd..(s + 1) * n_embd], None, c.eps);
            let g = &w.norm[s * n_embd..(s + 1) * n_embd];
            for e in 0..n_embd {
                xn[s * n_embd + e] = n[e] * g[e];
            }
        }
        let lo_inject = ops::matvec_q4_0_rows(
            &w.down,
            w.down_rows,
            w.down_blocks,
            &xn,
            w.down_tail.as_deref().map(|t| (t, w.down_tail_cols)),
        )?;
        let inv_hc = 1.0f32 / hc as f32;
        let n_lo = c.hc_low_rank;
        let expected = if with_inject { n_lo + hc } else { n_lo };
        if lo_inject.len() < expected {
            bail!(
                "HC projection produced {} values, expected at least {} (separate down/inject tensors are not supported)",
                lo_inject.len(),
                expected
            );
        }
        let mut lo = vec![0.0f32; n_lo];
        for i in 0..n_lo {
            lo[i] = ops::silu(lo_inject[i] * inv_hc);
        }
        let inject = if with_inject {
            (0..hc).map(|s| lo_inject[n_lo + s] * inv_hc).collect()
        } else {
            vec![0.0f32; hc]
        };
        let gate = ops::matvec_q4_0_rows(&w.up, w.up_rows, w.up_blocks, &lo, None)?;
        if gate.len() != hc_dim {
            bail!("hc gate size mismatch {} != {}", gate.len(), hc_dim);
        }
        let mut mixed = vec![0.0f32; n_embd];
        for s in 0..hc {
            for e in 0..n_embd {
                let idx = s * n_embd + e;
                mixed[e] += xn[idx] * ops::sigmoid(gate[idx]);
            }
        }
        for v in mixed.iter_mut() {
            *v *= inv_hc;
        }
        Ok((mixed, inject))
    }

    fn hc_combine(&self, res: &mut [f32], block_out: &[f32], inject: &[f32]) {
        let c = &self.config;
        let hc = c.hc;
        let n_embd = c.n_embd;
        for s in 0..hc {
            let w = 2.0 * ops::sigmoid(inject[s]);
            for e in 0..n_embd {
                res[s * n_embd + e] += block_out[e] * w;
            }
        }
    }

    fn recurrent_attn(
        &self,
        w: &RecWeights,
        x: &[f32],
        conv_state: &mut [f32],
        ssm_state: &mut [f32],
    ) -> Result<Vec<f32>> {
        let c = &self.config;
        let eps = c.eps;
        let qkv_bytes = self.wd.tensor_bytes(&w.qkv_gate)?;
        let ba_bytes = self.wd.tensor_bytes(&w.ssm_beta_alpha)?;
        let proj = ops::matvec_multi(&[
            ops::RawSpec {
                name: &w.qkv_gate.name,
                ty: w.qkv_gate.ty,
                cols: w.qkv_gate.cols(),
                rows: w.qkv_gate.rows(),
                bytes: qkv_bytes,
                x,
            },
            ops::RawSpec {
                name: &w.ssm_beta_alpha.name,
                ty: w.ssm_beta_alpha.ty,
                cols: w.ssm_beta_alpha.cols(),
                rows: w.ssm_beta_alpha.rows(),
                bytes: ba_bytes,
                x,
            },
        ])?;
        let mut proj_it = proj.into_iter();
        let qkvz = proj_it.next().context("missing qkv_gate output")?;
        let ba = proj_it.next().context("missing beta_alpha output")?;
        let n_q = c.n_k_heads * c.ssm_state;
        let n_v = c.n_v_heads * c.ssm_state;
        let qkv_dim = 2 * n_q + n_v;
        if qkvz.len() != qkv_dim + n_v {
            bail!("qwen4 qkv_gate output {} != {}", qkvz.len(), qkv_dim + n_v);
        }
        let qkv = &qkvz[..qkv_dim];
        let z = &qkvz[qkv_dim..];
        if ba.len() != 2 * c.n_v_heads {
            bail!("qwen4 beta_alpha output {} != {}", ba.len(), 2 * c.n_v_heads);
        }
        let mut beta = vec![0.0f32; c.n_v_heads];
        let mut decay = vec![0.0f32; c.n_v_heads];
        for i in 0..c.n_v_heads {
            beta[i] = ops::sigmoid(ba[i]);
            let a = ba[c.n_v_heads + i] + w.ssm_dt.get(i).copied().unwrap_or(0.0);
            decay[i] = (ops::softplus(a) * w.ssm_a.get(i).copied().unwrap_or(1.0)).exp();
        }
        let k = c.conv_kernel;
        let hist = k - 1;
        let mut y = vec![0.0f32; qkv_dim];
        for ch in 0..qkv_dim {
            let kb = ch * k;
            let mut acc = 0.0f32;
            for r in 0..hist {
                acc += conv_state[r * qkv_dim + ch] * w.ssm_conv1d[kb + r];
            }
            acc += qkv[ch] * w.ssm_conv1d[kb + hist];
            y[ch] = ops::silu(acc);
        }
        if hist > 0 {
            conv_state.copy_within(qkv_dim..hist * qkv_dim, 0);
            let base = (hist - 1) * qkv_dim;
            conv_state[base..base + qkv_dim].copy_from_slice(qkv);
        }
        let hdim = c.ssm_state;
        let mut q = y[..n_q].to_vec();
        let mut kk = y[n_q..2 * n_q].to_vec();
        let v = &y[2 * n_q..];
        for h in 0..c.n_k_heads {
            ops::gdn_l2_norm(&mut q[h * hdim..(h + 1) * hdim], hdim, eps);
            ops::gdn_l2_norm(&mut kk[h * hdim..(h + 1) * hdim], hdim, eps);
        }
        let mut out = vec![0.0f32; n_v];
        let scale = 1.0f32 / (hdim as f32).sqrt();
        if cfg!(target_arch = "aarch64") && hdim % 8 == 0 {
            use rayon::prelude::*;
            let n_k_heads = c.n_k_heads;
            let hd = hdim;
            ssm_state
                .par_chunks_mut(hd * hd)
                .zip(out.par_chunks_mut(hd))
                .enumerate()
                .for_each(|(h, (st, och))| {
                    let kh = h % n_k_heads;
                    let qh = &q[kh * hd..(kh + 1) * hd];
                    let khv = &kk[kh * hd..(kh + 1) * hd];
                    let vh = &v[h * hd..(h + 1) * hd];
                    #[cfg(target_arch = "aarch64")]
                    unsafe {
                        gdn_head_step_neon(st, qh, khv, vh, och, decay[h], beta[h], scale, hd);
                    }
                    #[cfg(not(target_arch = "aarch64"))]
                    {
                        let _ = (st, qh, khv, vh, och);
                        unreachable!();
                    }
                });
        } else {
            for h in 0..c.n_v_heads {
                let kh = h % c.n_k_heads;
                let qh = &q[kh * hdim..(kh + 1) * hdim];
                let khv = &kk[kh * hdim..(kh + 1) * hdim];
                let vh = &v[h * hdim..(h + 1) * hdim];
                let d = decay[h];
                let b = beta[h];
                let base = h * hdim * hdim;
                for j in 0..hdim {
                    let row = &mut ssm_state[base + j * hdim..base + (j + 1) * hdim];
                    let mut pred = 0.0f32;
                    for i in 0..hdim {
                        let s = row[i] * d;
                        row[i] = s;
                        pred += s * khv[i];
                    }
                    let delta = (vh[j] - pred) * b;
                    let mut att = 0.0f32;
                    for i in 0..hdim {
                        let s = row[i] + delta * khv[i];
                        row[i] = s;
                        att += s * qh[i];
                    }
                    out[h * hdim + j] = att * scale;
                }
            }
        }
        // Qwen4 gated RMSNorm uses a sigmoid gate (qwen3.5 uses silu).
        for h in 0..c.n_v_heads {
            let sl = &mut out[h * hdim..(h + 1) * hdim];
            ops::rms_norm_in_place(sl, Some(&w.ssm_norm), eps);
            for d in 0..hdim {
                sl[d] *= ops::sigmoid(z[h * hdim + d]);
            }
        }
        let res = ops::matvec(&self.wd, &w.ssm_out, &out)?;
        Ok(res)
    }

    fn full_attn(
        &self,
        w: &AttnWeights,
        x: &[f32],
        pos: usize,
        k_cache: &mut [f32],
        v_cache: &mut [f32],
        pending_k: &mut [f32],
        pending_count: &mut usize,
        pooled_k: &mut [f32],
        pooled_count: &mut usize,
    ) -> Result<Vec<f32>> {
        let c = &self.config;
        let n_head = c.n_head;
        let n_kv = c.n_head_kv;
        let hd = c.head_dim;
        let idx_h = c.indexer_heads;
        let idx_d = c.indexer_head_dim;
        let kpool = c.kpool;

        // All five projections read the same input: run them in one row-parallel
        // pool so activations are quantized once and Rayon barriers are amortized.
        let proj_bytes = [
            self.wd.tensor_bytes(&w.idx_k_proj)?,
            self.wd.tensor_bytes(&w.idx_q_proj)?,
            self.wd.tensor_bytes(&w.wq)?,
            self.wd.tensor_bytes(&w.wk)?,
            self.wd.tensor_bytes(&w.wv)?,
        ];
        let proj_tensors = [&w.idx_k_proj, &w.idx_q_proj, &w.wq, &w.wk, &w.wv];
        let proj_specs: Vec<ops::RawSpec> = proj_tensors
            .iter()
            .zip(proj_bytes.iter())
            .map(|(t, bytes)| ops::RawSpec {
                name: &t.name,
                ty: t.ty,
                cols: t.cols(),
                rows: t.rows(),
                bytes,
                x,
            })
            .collect();
        let mut proj_out = ops::matvec_multi(&proj_specs)?.into_iter();
        let k_raw = proj_out.next().context("missing indexer k_proj")?;
        let qidx = proj_out.next().context("missing indexer q_proj")?;
        let qg = proj_out.next().context("missing attn_q")?;
        let k = proj_out.next().context("missing attn_k")?;
        let v = proj_out.next().context("missing attn_v")?;

        // --- QSA lightning indexer ---
        if k_raw.len() != idx_d {
            bail!("indexer k_proj output {} != {}", k_raw.len(), idx_d);
        }
        let slot = *pending_count;
        if slot >= kpool {
            bail!("indexer pending overflow");
        }
        pending_k[slot * idx_d..(slot + 1) * idx_d].copy_from_slice(&k_raw);
        *pending_count = slot + 1;
        if *pending_count == kpool {
            let block = *pooled_count;
            let mut pooled = vec![0.0f32; idx_d];
            for j in 0..kpool {
                for d in 0..idx_d {
                    pooled[d] += pending_k[j * idx_d + d];
                }
            }
            for d in 0..idx_d {
                pooled[d] /= kpool as f32;
            }
            ops::rms_norm_in_place(&mut pooled, Some(&w.idx_k_norm), c.eps);
            ops::rope_imrope_text(&mut pooled, block * kpool, c.rope_dim, c.rope_base);
            pooled_k[block * idx_d..(block + 1) * idx_d].copy_from_slice(&pooled);
            *pooled_count = block + 1;
            *pending_count = 0;
        }
        let n_pool = *pooled_count;

        if qidx.len() != idx_h * idx_d {
            bail!("indexer q_proj output {} != {}", qidx.len(), idx_h * idx_d);
        }
        let mut q_heads = qidx;
        for h in 0..idx_h {
            let sl = &mut q_heads[h * idx_d..(h + 1) * idx_d];
            ops::rms_norm_in_place(sl, Some(&w.idx_q_norm), c.eps);
            ops::rope_imrope_text(sl, pos, c.rope_dim, c.rope_base);
        }
        let max_blocks = c.indexer_top_k / kpool;
        let mut keep = vec![false; pos + 1];
        let n_sel_blocks = n_pool.min(max_blocks);
        if n_pool <= max_blocks {
            for b in 0..n_pool {
                for j in 0..kpool {
                    keep[b * kpool + j] = true;
                }
            }
        } else {
            let scale = 1.0f32 / (idx_d as f32).sqrt();
            let mut scores = Vec::with_capacity(n_pool);
            for b in 0..n_pool {
                let kb = &pooled_k[b * idx_d..(b + 1) * idx_d];
                let mut score = 0.0f32;
                for h in 0..idx_h {
                    let qh = &q_heads[h * idx_d..(h + 1) * idx_d];
                    let dot = ops::dot(qh, kb);
                    if dot > 0.0 {
                        score += dot * scale;
                    }
                }
                scores.push((score, b));
            }
            scores.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
            for &(_s, b) in scores.iter().take(n_sel_blocks) {
                for j in 0..kpool {
                    keep[b * kpool + j] = true;
                }
            }
        }
        // incomplete tail is always kept
        for t in n_pool * kpool..=pos {
            if let Some(v) = keep.get_mut(t) {
                *v = true;
            }
        }

        // --- dense GQA attention over selected cells ---
        if qg.len() != n_head * 2 * hd {
            bail!("qwen4 attn_q output {} != {}", qg.len(), n_head * 2 * hd);
        }
        let mut q = vec![0.0f32; n_head * hd];
        let mut gate = vec![0.0f32; n_head * hd];
        for h in 0..n_head {
            let base = h * 2 * hd;
            q[h * hd..(h + 1) * hd].copy_from_slice(&qg[base..base + hd]);
            gate[h * hd..(h + 1) * hd].copy_from_slice(&qg[base + hd..base + 2 * hd]);
            ops::rms_norm_in_place(&mut q[h * hd..(h + 1) * hd], Some(&w.q_norm), c.eps);
            ops::rope_imrope_text(&mut q[h * hd..(h + 1) * hd], pos, c.rope_dim, c.rope_base);
        }
        let mut kk = k;
        for h in 0..n_kv {
            ops::rms_norm_in_place(&mut kk[h * hd..(h + 1) * hd], Some(&w.k_norm), c.eps);
            ops::rope_imrope_text(&mut kk[h * hd..(h + 1) * hd], pos, c.rope_dim, c.rope_base);
        }
        let kv_dim = n_kv * hd;
        let dst = pos * kv_dim;
        if dst + kv_dim > k_cache.len() || dst + kv_dim > v_cache.len() {
            bail!("KV cache overflow at pos {pos}");
        }
        k_cache[dst..dst + kv_dim].copy_from_slice(&kk[..kv_dim]);
        v_cache[dst..dst + kv_dim].copy_from_slice(&v[..kv_dim]);

        let group = n_head / n_kv;
        let scale = 1.0f32 / (hd as f32).sqrt();
        let mut attn_out = vec![0.0f32; n_head * hd];
        let mut scores = vec![0.0f32; pos + 1];
        let sel_count = keep.iter().filter(|&&k| k).count();
        for h in 0..n_head {
            let hk = h / group;
            let qh = &q[h * hd..(h + 1) * hd];
            let mut idx = 0usize;
            for t in 0..=pos {
                if keep[t] {
                    let kb = t * kv_dim + hk * hd;
                    scores[idx] = ops::dot(qh, &k_cache[kb..kb + hd]) * scale;
                    idx += 1;
                }
            }
            ops::softmax(&mut scores[..sel_count]);
            let ob = h * hd;
            let mut pos_idx = 0usize;
            for t in 0..=pos {
                if keep[t] {
                    let wgt = scores[pos_idx];
                    pos_idx += 1;
                    let vb = t * kv_dim + hk * hd;
                    for d in 0..hd {
                        attn_out[ob + d] += wgt * v_cache[vb + d];
                    }
                }
            }
            for d in 0..hd {
                attn_out[ob + d] *= ops::sigmoid(gate[ob + d]);
            }
        }
        ops::matvec(&self.wd, &w.wo, &attn_out)
    }

    fn moe(&self, layer: usize, w: &MoeWeights, x: &[f32]) -> Result<Vec<f32>> {
        let t_moe = std::env::var_os("MEOWAI_QWEN4_TIME").is_some().then(Instant::now);
        let c = &self.config;
        let n_embd = c.n_embd;
        let router = ops::matvec(&self.wd, &w.gate_inp, x)?;
        if let Some(t) = t_moe { q4_moe_add(0, t); }
        if router.len() != c.n_expert {
            bail!("router output {} != {}", router.len(), c.n_expert);
        }
        let mut probs = router;
        ops::softmax(&mut probs);
        let mut idx: Vec<usize> = (0..c.n_expert).collect();
        idx.sort_by(|&a, &b| probs[b].partial_cmp(&probs[a]).unwrap_or(std::cmp::Ordering::Equal));
        let selected = &idx[..c.n_expert_used];
        if let Ok(path) = std::env::var("MEOWAI_EXPERT_LOG") {
            use std::io::Write;
            if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(path) {
                let line: Vec<String> = selected.iter().map(|e| e.to_string()).collect();
                let _ = writeln!(f, "{layer} {}", line.join(","));
            }
        }
        let mut wsum = 0.0f32;
        for &e in selected {
            wsum += probs[e];
        }
        let wsum = wsum.max(6.103515625e-5);

        let t_get = Instant::now();
        let cached = self.get_experts(layer, selected)?;
        if t_moe.is_some() { q4_moe_add(1, t_get); }
        let gate_cols = w.gate_exps.cols();
        let gate_rows = w.gate_exps.rows();
        let up_cols = w.up_exps.cols();
        let up_rows = w.up_exps.rows();
        let down_cols = w.down_exps.cols();
        let down_rows = w.down_exps.rows();
        let sh_gate_cols = w.gate_shexp.cols();
        let sh_gate_rows = w.gate_shexp.rows();
        let sh_up_cols = w.up_shexp.cols();
        let sh_up_rows = w.up_shexp.rows();
        let sh_down_cols = w.down_shexp.cols();
        let sh_down_rows = w.down_shexp.rows();
        let sh_gate_bytes = self.wd.tensor_bytes(&w.gate_shexp)?;
        let sh_up_bytes = self.wd.tensor_bytes(&w.up_shexp)?;
        let sh_down_bytes = self.wd.tensor_bytes(&w.down_shexp)?;
        let mut gu_specs: Vec<ops::RawSpec> = Vec::with_capacity(cached.len() * 2 + 2);
        for ce in &cached {
            gu_specs.push(ops::RawSpec {
                name: &w.gate_exps.name,
                ty: w.gate_exps.ty,
                cols: gate_cols,
                rows: gate_rows,
                bytes: &ce.gate,
                x,
            });
            gu_specs.push(ops::RawSpec {
                name: &w.up_exps.name,
                ty: w.up_exps.ty,
                cols: up_cols,
                rows: up_rows,
                bytes: &ce.up,
                x,
            });
        }
        gu_specs.push(ops::RawSpec {
            name: &w.gate_shexp.name,
            ty: w.gate_shexp.ty,
            cols: sh_gate_cols,
            rows: sh_gate_rows,
            bytes: sh_gate_bytes,
            x,
        });
        gu_specs.push(ops::RawSpec {
            name: &w.up_shexp.name,
            ty: w.up_shexp.ty,
            cols: sh_up_cols,
            rows: sh_up_rows,
            bytes: sh_up_bytes,
            x,
        });
        let t_gu = Instant::now();
        let gu_out = ops::matvec_multi(&gu_specs)?;
        if t_moe.is_some() { q4_moe_add(2, t_gu); }
        let mut mids: Vec<Vec<f32>> = Vec::with_capacity(cached.len());
        let mut gu_iter = gu_out.into_iter();
        for _ in 0..cached.len() {
            let g = gu_iter.next().context("missing gate output")?;
            let u = gu_iter.next().context("missing up output")?;
            let mut mid = g;
            for (m, uu) in mid.iter_mut().zip(u.iter()) {
                *m = ops::silu(*m) * *uu;
            }
            mids.push(mid);
        }
        let sh_g = gu_iter.next().context("missing shared gate output")?;
        let sh_u = gu_iter.next().context("missing shared up output")?;
        let mut sh_mid = sh_g;
        for (m, uu) in sh_mid.iter_mut().zip(sh_u.iter()) {
            *m = ops::silu(*m) * *uu;
        }
        let mut down_specs: Vec<ops::RawSpec> = Vec::with_capacity(cached.len() + 1);
        for (ce, mid) in cached.iter().zip(mids.iter()) {
            down_specs.push(ops::RawSpec {
                name: &w.down_exps.name,
                ty: w.down_exps.ty,
                cols: down_cols,
                rows: down_rows,
                bytes: &ce.down,
                x: mid,
            });
        }
        down_specs.push(ops::RawSpec {
            name: &w.down_shexp.name,
            ty: w.down_shexp.ty,
            cols: sh_down_cols,
            rows: sh_down_rows,
            bytes: sh_down_bytes,
            x: &sh_mid,
        });
        let t_down = Instant::now();
        let down_out = ops::matvec_multi(&down_specs)?;
        if t_moe.is_some() { q4_moe_add(3, t_down); }
        let mut out = vec![0.0f32; n_embd];
        for (&e, down) in selected.iter().zip(down_out.iter()) {
            let weight = probs[e] / wsum;
            for (o, d) in out.iter_mut().zip(down.iter()) {
                *o += weight * *d;
            }
        }
        // shared expert with its own scalar sigmoid gate
        let sgate = ops::sigmoid(ops::dot(&w.gate_inp_shexp, x));
        let sh = &down_out[cached.len()];
        for (o, s) in out.iter_mut().zip(sh.iter()) {
            *o += sgate * *s;
        }
        Ok(out)
    }

    /// Run one token through the trunk and return the raw hyper-connection
    /// state (4 × 2048, before the output mixer / LM head).
    pub fn forward_hidden(&self, st: &mut Qwen4State, token: u32) -> Result<Vec<f32>> {
        if st.pos >= st.max_seq {
            bail!("context full at {} tokens", st.max_seq);
        }
        let pos = st.pos;
        let c = &self.config;
        let n_embd = c.n_embd;
        let hc = c.hc;
        let t_fwd = Instant::now();
        let t = Instant::now();
        let emb = self.embedding_row(token)?;
        for s in 0..hc {
            st.hc[s * n_embd..(s + 1) * n_embd].copy_from_slice(&emb);
        }
        q4_add(7, t);
        let t = Instant::now();
        let ple_emb = if c.ple_layers.iter().any(|&v| v) {
            Some(self.ple_embedding(token, st.prev1, st.prev2)?)
        } else {
            None
        };
        q4_add(0, t);

        for (i, layer) in self.layers.iter().enumerate() {
            if let Some(ple) = &layer.ple {
                let t = Instant::now();
                let e = ple_emb.as_ref().context("PLE layer without embedding")?;
                self.apply_ple(ple, &mut st.hc, &mut st.ple_conv[i], e)?;
                q4_add(0, t);
            }
            // ---- attention block ----
            let t = Instant::now();
            let (attn_mix, attn_inject) = self.hc_mix(&layer.hc_attn, &st.hc, true)?;
            q4_add(1, t);
            let attn_out = match &layer.mixer {
                Mixer::Recurrent(w) => {
                    let t = Instant::now();
                    let o = self.recurrent_attn(w, &attn_mix, &mut st.conv[i], &mut st.ssm[i])?;
                    q4_add(2, t);
                    o
                }
                Mixer::Full(w) => {
                    let t = Instant::now();
                    let o = self.full_attn(
                        w,
                        &attn_mix,
                        pos,
                        &mut st.k_cache[i],
                        &mut st.v_cache[i],
                        &mut st.pending_k[i],
                        &mut st.pending_count[i],
                        &mut st.pooled_k[i],
                        &mut st.pooled_count[i],
                    )?;
                    q4_add(3, t);
                    o
                }
            };
            self.hc_combine(&mut st.hc, &attn_out, &attn_inject);

            // ---- MoE FFN block ----
            let t = Instant::now();
            let (ffn_mix, ffn_inject) = self.hc_mix(&layer.hc_ffn, &st.hc, true)?;
            q4_add(1, t);
            let t = Instant::now();
            let ffn_out = self.moe(i, &layer.moe, &ffn_mix)?;
            q4_add(4, t);
            self.hc_combine(&mut st.hc, &ffn_out, &ffn_inject);
        }

        let hidden = st.hc.clone();
        q4_add(6, t_fwd);
        st.prev2 = st.prev1;
        st.prev1 = Some(token);
        st.pos += 1;
        Ok(hidden)
    }

    /// Output-mixer + LM head for a previously computed raw HC state.
    pub fn logits_from_hidden(&self, hidden: &[f32]) -> Result<Vec<f32>> {
        let c = &self.config;
        let hc_dim = c.hc * c.n_embd;
        if hidden.len() != hc_dim {
            bail!("hidden size mismatch: {} != {hc_dim}", hidden.len());
        }
        let t = Instant::now();
        let (flat, _) = self.hc_mix(&self.output_hc, hidden, false)?;
        q4_add(1, t);
        if flat.len() != c.n_embd {
            bail!("output hc mix size mismatch: {} != {}", flat.len(), c.n_embd);
        }
        let t = Instant::now();
        let logits = ops::matvec(&self.wd, &self.output, &flat)?;
        q4_add(5, t);
        Ok(logits)
    }

    /// Run one token through the model, returning vocab logits.
    pub fn forward(&self, st: &mut Qwen4State, token: u32) -> Result<Vec<f32>> {
        let h = self.forward_hidden(st, token)?;
        self.logits_from_hidden(&h)
    }
}


#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn gdn_head_step_neon(
    state: &mut [f32],
    q: &[f32],
    k: &[f32],
    v: &[f32],
    out: &mut [f32],
    decay: f32,
    beta: f32,
    scale: f32,
    hd: usize,
) {
    use std::arch::aarch64::*;
    let dv = vdupq_n_f32(decay);
    let sp = state.as_mut_ptr();
    let qp = q.as_ptr();
    let kp = k.as_ptr();
    for j in 0..hd {
        let row = sp.add(j * hd);
        let mut pred0 = vdupq_n_f32(0.0);
        let mut pred1 = vdupq_n_f32(0.0);
        let mut i = 0usize;
        while i + 8 <= hd {
            let r0 = vmulq_f32(vld1q_f32(row.add(i)), dv);
            let r1 = vmulq_f32(vld1q_f32(row.add(i + 4)), dv);
            vst1q_f32(row.add(i), r0);
            vst1q_f32(row.add(i + 4), r1);
            pred0 = vfmaq_f32(pred0, r0, vld1q_f32(kp.add(i)));
            pred1 = vfmaq_f32(pred1, r1, vld1q_f32(kp.add(i + 4)));
            i += 8;
        }
        let pred = vaddvq_f32(vaddq_f32(pred0, pred1));
        let delta = vdupq_n_f32((*v.get_unchecked(j) - pred) * beta);
        let mut att0 = vdupq_n_f32(0.0);
        let mut att1 = vdupq_n_f32(0.0);
        i = 0;
        while i + 8 <= hd {
            let r0 = vfmaq_f32(vld1q_f32(row.add(i)), delta, vld1q_f32(kp.add(i)));
            let r1 = vfmaq_f32(vld1q_f32(row.add(i + 4)), delta, vld1q_f32(kp.add(i + 4)));
            vst1q_f32(row.add(i), r0);
            vst1q_f32(row.add(i + 4), r1);
            att0 = vfmaq_f32(att0, r0, vld1q_f32(qp.add(i)));
            att1 = vfmaq_f32(att1, r1, vld1q_f32(qp.add(i + 4)));
            i += 8;
        }
        *out.get_unchecked_mut(j) = vaddvq_f32(vaddq_f32(att0, att1)) * scale;
    }
}

pub struct Qwen4State {
    pub pos: usize,
    pub max_seq: usize,
    hc: Vec<f32>,
    conv: Vec<Vec<f32>>,
    ssm: Vec<Vec<f32>>,
    k_cache: Vec<Vec<f32>>,
    v_cache: Vec<Vec<f32>>,
    pending_k: Vec<Vec<f32>>,
    pending_count: Vec<usize>,
    pooled_k: Vec<Vec<f32>>,
    pooled_count: Vec<usize>,
    ple_conv: Vec<Vec<f32>>,
    prev1: Option<u32>,
    prev2: Option<u32>,
}

/// Compact point-in-time copy of a `Qwen4State` (only used KV/indexer
/// prefixes) used for prompt prefix-cache snapshots.
pub struct Qwen4Snapshot {
    pub pos: usize,
    hc: Vec<f32>,
    conv: Vec<Vec<f32>>,
    ssm: Vec<Vec<f32>>,
    k_cache: Vec<Vec<f32>>,
    v_cache: Vec<Vec<f32>>,
    pending_k: Vec<Vec<f32>>,
    pending_count: Vec<usize>,
    pooled_k: Vec<Vec<f32>>,
    pooled_count: Vec<usize>,
    ple_conv: Vec<Vec<f32>>,
    prev1: Option<u32>,
    prev2: Option<u32>,
}

impl Qwen4Snapshot {
    /// Approximate retained bytes of this snapshot (for prefix-cache limits).
    pub fn bytes(&self) -> usize {
        let mut n = self
            .hc
            .len()
            .saturating_add(self.pending_count.len())
            .saturating_add(self.pooled_count.len());
        let vecs = |v: &Vec<Vec<f32>>| -> usize {
            v.iter().fold(0usize, |n, x| n.saturating_add(x.len()))
        };
        for values in [
            &self.conv,
            &self.ssm,
            &self.k_cache,
            &self.v_cache,
            &self.pending_k,
            &self.pooled_k,
            &self.ple_conv,
        ] {
            n = n.saturating_add(vecs(values));
        }
        n.saturating_mul(std::mem::size_of::<f32>())
    }

    #[cfg(test)]
    pub(crate) fn empty_snapshot_for_test() -> Self {
        Self {
            pos: 0,
            hc: Vec::new(),
            conv: Vec::new(),
            ssm: Vec::new(),
            k_cache: Vec::new(),
            v_cache: Vec::new(),
            pending_k: Vec::new(),
            pending_count: Vec::new(),
            pooled_k: Vec::new(),
            pooled_count: Vec::new(),
            ple_conv: Vec::new(),
            prev1: None,
            prev2: None,
        }
    }
}

impl Qwen4Model {
    /// Capture the current recurrent/KV/indexer state at `st.pos` without
    /// allocating full `max_seq` KV capacity for every snapshot.
    pub fn snapshot_state(&self, st: &Qwen4State) -> Qwen4Snapshot {
        let c = &self.config;
        let kv_dim = c.n_head_kv * c.head_dim;
        let n_blocks = c.kpool;
        let mut k_cache = Vec::with_capacity(c.n_layer);
        let mut v_cache = Vec::with_capacity(c.n_layer);
        let mut pending_k = Vec::with_capacity(c.n_layer);
        let mut pooled_k = Vec::with_capacity(c.n_layer);
        for i in 0..c.n_layer {
            if c.recurrent[i] {
                k_cache.push(Vec::new());
                v_cache.push(Vec::new());
                pooled_k.push(Vec::new());
            } else {
                let used = st.pos * kv_dim;
                k_cache.push(st.k_cache[i][..used.min(st.k_cache[i].len())].to_vec());
                v_cache.push(st.v_cache[i][..used.min(st.v_cache[i].len())].to_vec());
                let used_pooled = st.pooled_count[i] * c.indexer_head_dim;
                pooled_k.push(st.pooled_k[i][..used_pooled.min(st.pooled_k[i].len())].to_vec());
            }
            pending_k.push(st.pending_k[i].clone());
        }
        let _ = n_blocks;
        Qwen4Snapshot {
            pos: st.pos,
            hc: st.hc.clone(),
            conv: st.conv.clone(),
            ssm: st.ssm.clone(),
            k_cache,
            v_cache,
            pending_k,
            pending_count: st.pending_count.clone(),
            pooled_k,
            pooled_count: st.pooled_count.clone(),
            ple_conv: st.ple_conv.clone(),
            prev1: st.prev1,
            prev2: st.prev2,
        }
    }

    /// Restore a fresh state from a snapshot (allocates `max_seq` capacity).
    pub fn restore_state(&self, snap: &Qwen4Snapshot, max_seq: usize) -> Result<Qwen4State> {
        let c = &self.config;
        if snap.pos > max_seq {
            bail!("snapshot pos {} exceeds max_seq {max_seq}", snap.pos);
        }
        let mut st = self.new_state(max_seq)?;
        let kv_dim = c.n_head_kv * c.head_dim;
        let idx_d = c.indexer_head_dim;
        for i in 0..c.n_layer {
            if !c.recurrent[i] {
                let used = snap.pos * kv_dim;
                if snap.k_cache[i].len() < used || snap.v_cache[i].len() < used {
                    bail!("snapshot KV cache truncated for layer {i}");
                }
                st.k_cache[i][..used].copy_from_slice(&snap.k_cache[i][..used]);
                st.v_cache[i][..used].copy_from_slice(&snap.v_cache[i][..used]);
                let used_pooled = snap.pooled_count[i] * idx_d;
                if snap.pooled_k[i].len() < used_pooled {
                    bail!("snapshot indexer pool truncated for layer {i}");
                }
                st.pooled_k[i][..used_pooled].copy_from_slice(&snap.pooled_k[i][..used_pooled]);
            }
            if snap.pending_k[i].len() == st.pending_k[i].len() {
                st.pending_k[i].copy_from_slice(&snap.pending_k[i]);
            }
        }
        st.hc.copy_from_slice(&snap.hc);
        for i in 0..c.n_layer {
            if snap.conv[i].len() == st.conv[i].len() {
                st.conv[i].copy_from_slice(&snap.conv[i]);
            }
            if snap.ssm[i].len() == st.ssm[i].len() {
                st.ssm[i].copy_from_slice(&snap.ssm[i]);
            }
            if snap.ple_conv[i].len() == st.ple_conv[i].len() {
                st.ple_conv[i].copy_from_slice(&snap.ple_conv[i]);
            }
        }
        st.pending_count = snap.pending_count.clone();
        st.pooled_count = snap.pooled_count.clone();
        st.prev1 = snap.prev1;
        st.prev2 = snap.prev2;
        st.pos = snap.pos;
        Ok(st)
    }
}

pub static Q4_MOE_TIME: [AtomicU64; 5] = [
    AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0),
];
pub const Q4_MOE_NAMES: [&str; 5] = ["router", "experts_get", "gu", "down", "shared"];
#[inline]
fn q4_moe_add(i: usize, t: Instant) {
    Q4_MOE_TIME[i].fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
}
pub static Q4_TIME: [AtomicU64; 8] = [
    AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0),
    AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0),
];
pub const Q4_TIME_NAMES: [&str; 8] = ["ple", "hc_mix", "recurrent", "full_attn", "moe", "output", "forward", "embed"];
#[inline]
fn q4_add(i: usize, t: Instant) {
    Q4_TIME[i].fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
}
pub fn q4_reset_timings() {
    for a in Q4_TIME.iter() { a.store(0, Ordering::Relaxed); }
    for a in Q4_MOE_TIME.iter() { a.store(0, Ordering::Relaxed); }
}
pub fn q4_dump_timings(calls: usize) {
    if std::env::var_os("MEOWAI_QWEN4_TIME").is_none() { return; }
    let total = Q4_TIME[6].load(Ordering::Relaxed) as f64 / 1e6;
    eprintln!("qwen4 timings over {calls} tokens (total forward {total:.0} ms, {:.2} tok/s):", calls as f64 / (total / 1000.0).max(1e-9));
    for (i, name) in Q4_TIME_NAMES.iter().enumerate() {
        if i == 6 { continue; }
        let ms = Q4_TIME[i].load(Ordering::Relaxed) as f64 / 1e6;
        eprintln!("  {name:10} {ms:8.1} ms  ({:5.1}%)", 100.0 * ms / total.max(1e-9));
    }
    for (i, name) in Q4_MOE_NAMES.iter().enumerate() {
        let ms = Q4_MOE_TIME[i].load(Ordering::Relaxed) as f64 / 1e6;
        eprintln!("  moe/{name:11} {ms:8.1} ms ({:5.1}%)", 100.0 * ms / total.max(1e-9));
    }
    if let Some(stats) = Q4_CACHE_STATS.get() {
        let (h, m, bytes, maxb) = *stats;
        eprintln!("  expert cache: {h} hits / {m} misses ({:.1}% hit), {:.0}/{:.0} MiB", 100.0 * h as f64 / (h + m).max(1) as f64, bytes as f64 / 1048576.0, maxb as f64 / 1048576.0);
    }
}
pub static Q4_CACHE_STATS: std::sync::OnceLock<(u64, u64, usize, usize)> = std::sync::OnceLock::new();
