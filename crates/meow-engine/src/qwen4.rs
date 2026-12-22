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
    up: TensorInfo,
    down_inject: TensorInfo,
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

struct ExpertCache {
    entries: HashMap<(usize, usize), (Arc<CachedExpert>, u64)>,
    lru: BTreeMap<u64, (usize, usize)>,
    bytes: usize,
    max_bytes: usize,
    tick: u64,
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
            Ok(HcWeights {
                norm: need_f32(&g, &wd, &format!("{prefix}_norm.weight"))?,
                up: need_tensor(&g, &format!("{prefix}_up.weight"))?,
                down_inject: need_tensor(&g, &format!("{prefix}_down_inject.weight"))?,
            })
        };
        let output_hc = HcWeights {
            norm: need_f32(&g, &wd, "output_hc_norm.weight")?,
            down_inject: need_tensor(&g, "output_hc_down.weight")?,
            up: need_tensor(&g, "output_hc_up.weight")?,
        };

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
            .unwrap_or_else(|| {
                // Sensible default for a 16 GB Apple-silicon host; override
                // with MEOWAI_EXPERT_CACHE_MIB (0 disables the cache).
                std::env::var("MEOWAI_EXPERT_CACHE_MIB")
                    .ok()
                    .and_then(|v| v.parse().ok())
                    .unwrap_or(4096)
            });
        Ok(Self {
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
                lru: BTreeMap::new(),
                bytes: 0,
                max_bytes: cache_mib.saturating_mul(1024 * 1024),
                tick: 0,
                hits: 0,
                misses: 0,
            }),
            tensor_count,
            file_bytes,
        })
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
        let mut result: Vec<Option<Arc<CachedExpert>>> = Vec::with_capacity(selected.len());
        let mut missing_pos: Vec<(usize, usize)> = Vec::new();
        for (pos, &e) in selected.iter().enumerate() {
            if max_bytes > 0 {
                let new_ts = cache.tick + 1;
                let hit = if let Some((arc, ts)) = cache.entries.get_mut(&(layer, e)) {
                    let old_ts = *ts;
                    *ts = new_ts;
                    Some((old_ts, arc.clone()))
                } else {
                    None
                };
                if let Some((old_ts, arc)) = hit {
                    cache.tick = new_ts;
                    cache.lru.remove(&old_ts);
                    cache.lru.insert(new_ts, (layer, e));
                    cache.hits += 1;
                    result.push(Some(arc));
                    continue;
                }
            }
            result.push(None);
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
                    while cache.bytes + ce.bytes > max_bytes && !cache.entries.is_empty() {
                        let victim = cache.lru.pop_first().map(|(_, key)| key);
                        if let Some(k) = victim {
                            if let Some((old, _)) = cache.entries.remove(&k) {
                                cache.bytes -= old.bytes;
                            }
                        } else {
                            break;
                        }
                    }
                    if cache.bytes + ce.bytes <= max_bytes {
                        cache.tick += 1;
                        let ts = cache.tick;
                        cache.bytes += ce.bytes;
                        cache.entries.insert((layer, e), (ce.clone(), ts));
                        cache.lru.insert(ts, (layer, e));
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
        let all_bytes = self.wd.tensor_bytes(table)?;
        for n in 2..=c.n_gram {
            let mut mixed = 0u64;
            for j in 0..n {
                mixed ^= ctx[j].wrapping_mul(c.ple_layer_multipliers[j]);
            }
            let base = (n - 2) * c.per_gram_heads;
            for g in 0..c.per_gram_heads {
                let h = base + g;
                let row = (mixed % c.ple_head_vocab_sizes[h] + c.ple_head_offsets[h]) as usize;
                let start = row * row_bytes;
                if start + row_bytes > all_bytes.len() {
                    bail!("PLE table row {row} out of bounds");
                }
                let slice = &all_bytes[start..start + row_bytes];
                dequant_row(
                    table.ty,
                    slice,
                    &mut out[h * head_dim..(h + 1) * head_dim],
                )?;
            }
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
        let lo_inject = ops::matvec(&self.wd, &w.down_inject, &xn)?;
        let inv_hc = 1.0f32 / hc as f32;
        let n_lo = c.hc_low_rank;
        let mut lo = vec![0.0f32; n_lo];
        for i in 0..n_lo {
            lo[i] = ops::silu(lo_inject[i] * inv_hc);
        }
        let inject = if with_inject {
            (0..hc).map(|s| lo_inject[n_lo + s] * inv_hc).collect()
        } else {
            vec![0.0f32; hc]
        };
        let gate = ops::matvec(&self.wd, &w.up, &lo)?;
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
        let qkvz = ops::matvec(&self.wd, &w.qkv_gate, x)?;
        let n_q = c.n_k_heads * c.ssm_state;
        let n_v = c.n_v_heads * c.ssm_state;
        let qkv_dim = 2 * n_q + n_v;
        if qkvz.len() != qkv_dim + n_v {
            bail!("qwen4 qkv_gate output {} != {}", qkvz.len(), qkv_dim + n_v);
        }
        let qkv = &qkvz[..qkv_dim];
        let z = &qkvz[qkv_dim..];
        let ba = ops::matvec(&self.wd, &w.ssm_beta_alpha, x)?;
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

        // --- QSA lightning indexer ---
        let k_raw = ops::matvec(&self.wd, &w.idx_k_proj, x)?;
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

        let qidx = ops::matvec(&self.wd, &w.idx_q_proj, x)?;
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
        let qg = ops::matvec(&self.wd, &w.wq, x)?;
        let k = ops::matvec(&self.wd, &w.wk, x)?;
        let v = ops::matvec(&self.wd, &w.wv, x)?;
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

    fn ffn_shared(&self, w: &MoeWeights, x: &[f32]) -> Result<Vec<f32>> {
        let g = ops::matvec(&self.wd, &w.gate_shexp, x)?;
        let u = ops::matvec(&self.wd, &w.up_shexp, x)?;
        let mut mid = g;
        for (m, uu) in mid.iter_mut().zip(u.iter()) {
            *m = ops::silu(*m) * *uu;
        }
        ops::matvec(&self.wd, &w.down_shexp, &mid)
    }

    fn moe(&self, layer: usize, w: &MoeWeights, x: &[f32]) -> Result<Vec<f32>> {
        let c = &self.config;
        let n_embd = c.n_embd;
        let router = ops::matvec(&self.wd, &w.gate_inp, x)?;
        if router.len() != c.n_expert {
            bail!("router output {} != {}", router.len(), c.n_expert);
        }
        let mut probs = router;
        ops::softmax(&mut probs);
        let mut idx: Vec<usize> = (0..c.n_expert).collect();
        idx.sort_by(|&a, &b| probs[b].partial_cmp(&probs[a]).unwrap_or(std::cmp::Ordering::Equal));
        let selected = &idx[..c.n_expert_used];
        let mut wsum = 0.0f32;
        for &e in selected {
            wsum += probs[e];
        }
        let wsum = wsum.max(6.103515625e-5);

        let cached = self.get_experts(layer, selected)?;
        let gate_cols = w.gate_exps.cols();
        let gate_rows = w.gate_exps.rows();
        let up_cols = w.up_exps.cols();
        let up_rows = w.up_exps.rows();
        let down_cols = w.down_exps.cols();
        let down_rows = w.down_exps.rows();
        let mut gu_specs: Vec<ops::RawSpec> = Vec::with_capacity(cached.len() * 2);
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
        let gu_out = ops::matvec_multi(&gu_specs)?;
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
        let mut down_specs: Vec<ops::RawSpec> = Vec::with_capacity(cached.len());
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
        let down_out = ops::matvec_multi(&down_specs)?;
        let mut out = vec![0.0f32; n_embd];
        for ((&e, down), _) in selected
            .iter()
            .zip(down_out.iter())
            .zip(cached.iter())
        {
            let weight = probs[e] / wsum;
            for (o, d) in out.iter_mut().zip(down.iter()) {
                *o += weight * *d;
            }
        }
        // shared expert with its own scalar sigmoid gate
        let sh = self.ffn_shared(w, x)?;
        let sgate = ops::sigmoid(ops::dot(&w.gate_inp_shexp, x));
        for (o, s) in out.iter_mut().zip(sh.iter()) {
            *o += sgate * *s;
        }
        Ok(out)
    }

    /// Run one token through the model, returning vocab logits.
    pub fn forward(&self, st: &mut Qwen4State, token: u32) -> Result<Vec<f32>> {
        if st.pos >= st.max_seq {
            bail!("context full at {} tokens", st.max_seq);
        }
        let pos = st.pos;
        let c = &self.config;
        let n_embd = c.n_embd;
        let hc = c.hc;
        let hc_dim = hc * n_embd;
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

        let t = Instant::now();
        let (flat, _) = self.hc_mix(&self.output_hc, &st.hc, false)?;
        q4_add(1, t);
        if flat.len() != n_embd || hc_dim != st.hc.len() {
            bail!("output hc mix size mismatch");
        }
        let t = Instant::now();
        let logits = ops::matvec(&self.wd, &self.output, &flat)?;
        q4_add(5, t);
        q4_add(6, t_fwd);
        st.prev2 = st.prev1;
        st.prev1 = Some(token);
        st.pos += 1;
        Ok(logits)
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

pub static Q4_TIME: [AtomicU64; 8] = [
    AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0),
    AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0),
];
pub const Q4_TIME_NAMES: [&str; 8] = ["ple", "hc_mix", "recurrent", "full_attn", "moe", "output", "forward", "embed"];
#[inline]
fn q4_add(i: usize, t: Instant) {
    Q4_TIME[i].fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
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
    if let Some(stats) = Q4_CACHE_STATS.get() {
        let (h, m, bytes, maxb) = *stats;
        eprintln!("  expert cache: {h} hits / {m} misses ({:.1}% hit), {:.0}/{:.0} MiB", 100.0 * h as f64 / (h + m).max(1) as f64, bytes as f64 / 1048576.0, maxb as f64 / 1048576.0);
    }
}
pub static Q4_CACHE_STATS: std::sync::OnceLock<(u64, u64, usize, usize)> = std::sync::OnceLock::new();
