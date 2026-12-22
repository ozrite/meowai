//! Qwen3.5 hybrid (gated-delta-net + full attention) model runner.
//!
//! Layers marked recurrent in the GGUF run a gated delta net over a linear
//! recurrence with a depthwise conv1d front-end; every 4th layer is standard
//! GQA attention with interleaved M-RoPE (which reduces to NEOX rotation for
//! text). The MTP / nextn block (blk.32) is excluded from the main pass.

use std::path::Path;

use anyhow::{anyhow, bail, Context, Result};

use crate::gguf::{GgufFile, TensorInfo, WeightData};
use crate::ops;
use crate::quant::dequant_row;
use crate::tokenizer::Tokenizer;

#[derive(Clone, Debug)]
pub struct Config {
    pub arch: String,
    pub n_layer: usize,
    pub n_embd: usize,
    pub n_ff: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub head_dim: usize,
    pub rope_dim: usize,
    pub rope_base: f32,
    pub eps: f32,
    // linear-attention (gated delta net) parameters
    pub n_k_heads: usize,
    pub n_v_heads: usize,
    pub ssm_state: usize,
    pub conv_kernel: usize,
    pub d_inner: usize,
}

impl Config {
    fn from_gguf(g: &GgufFile) -> Result<Self> {
        let arch = g
            .meta_str("general.architecture")
            .unwrap_or("qwen35")
            .to_string();
        let k = |s: &str| format!("{arch}.{s}");
        let u = |s: &str| -> Result<usize> {
            g.meta_u64(&k(s))
                .ok_or_else(|| anyhow!("missing GGUF key {}", k(s)))
                .map(|v| v as usize)
        };
        let block_all = u("block_count")?;
        let nextn = g.meta_u64(&k("nextn_predict_layers")).unwrap_or(0) as usize;
        let n_layer = block_all.saturating_sub(nextn);
        let n_embd = u("embedding_length")?;
        let n_ff = u("feed_forward_length")?;
        let n_head = u("attention.head_count")?;
        let n_head_kv = g
            .meta_u64(&k("attention.head_count_kv"))
            .unwrap_or(n_head as u64) as usize;
        let head_dim = g
            .meta_u64(&k("attention.key_length"))
            .unwrap_or((n_embd / n_head) as u64) as usize;
        let rope_dim = g
            .meta_u64(&k("rope.dimension_count"))
            .unwrap_or((head_dim / 2) as u64) as usize;
        let rope_base = g.meta_f32(&k("rope.freq_base")).unwrap_or(10_000.0);
        let eps = g
            .meta_f32(&k("attention.layer_norm_rms_epsilon"))
            .unwrap_or(1e-6);
        let n_k_heads = g.meta_u64(&k("ssm.group_count")).unwrap_or(16) as usize;
        let n_v_heads = g.meta_u64(&k("ssm.time_step_rank")).unwrap_or(32) as usize;
        let ssm_state = g.meta_u64(&k("ssm.state_size")).unwrap_or(128) as usize;
        let conv_kernel = g.meta_u64(&k("ssm.conv_kernel")).unwrap_or(4) as usize;
        let d_inner = g
            .meta_u64(&k("ssm.inner_size"))
            .unwrap_or((n_v_heads * ssm_state) as u64) as usize;
        Ok(Self {
            arch,
            n_layer,
            n_embd,
            n_ff,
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
        })
    }
}

pub struct RecurrentWeights {
    attn_norm: Vec<f32>,
    wqkv: TensorInfo,
    wgate: TensorInfo,
    wbeta: TensorInfo,
    walpha: TensorInfo,
    ssm_a: Vec<f32>,
    ssm_dt: Vec<f32>,
    ssm_conv1d: Vec<f32>,
    ssm_norm: Vec<f32>,
    wssm_out: TensorInfo,
    post_attn_norm: Vec<f32>,
    wffn_gate: TensorInfo,
    wffn_up: TensorInfo,
    wffn_down: TensorInfo,
}

pub struct FullAttnWeights {
    attn_norm: Vec<f32>,
    wq: TensorInfo,
    wk: TensorInfo,
    wv: TensorInfo,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    wo: TensorInfo,
    post_attn_norm: Vec<f32>,
    wffn_gate: TensorInfo,
    wffn_up: TensorInfo,
    wffn_down: TensorInfo,
}

pub enum Layer {
    Recurrent(RecurrentWeights),
    FullAttn(FullAttnWeights),
}

pub struct Qwen35Model {
    pub config: Config,
    pub tokenizer: Tokenizer,
    pub wd: WeightData,
    layers: Vec<Layer>,
    token_embd: TensorInfo,
    output: TensorInfo,
    output_norm: Vec<f32>,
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

impl Qwen35Model {
    pub fn load(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let g = GgufFile::open(path)?;
        let config = Config::from_gguf(&g)?;
        if config.arch != "qwen35" && config.arch != "qwen35moe" {
            bail!(
                "unsupported architecture '{}' (qwen35 expected)",
                config.arch
            );
        }
        if config.arch == "qwen35moe" {
            bail!("qwen35moe needs the MoE stream engine (not in P1 dense core)");
        }
        let wd = WeightData::open(path, g.data_offset)?;
        let tokenizer = Tokenizer::from_gguf(&g)?;
        let file_bytes = std::fs::metadata(path)?.len();

        let token_embd = need_tensor(&g, "token_embd.weight")?;
        let output = g
            .tensor("output.weight")
            .cloned()
            .unwrap_or_else(|| token_embd.clone());
        let output_norm = need_f32(&g, &wd, "output_norm.weight")?;

        let mut layers = Vec::with_capacity(config.n_layer);
        let mut n_rec = 0usize;
        for i in 0..config.n_layer {
            let p = format!("blk.{i}");
            let is_recurrent = g.tensor(&format!("{p}.ssm_a")).is_some();
            if is_recurrent {
                n_rec += 1;
                layers.push(Layer::Recurrent(RecurrentWeights {
                    attn_norm: need_f32(&g, &wd, &format!("{p}.attn_norm.weight"))?,
                    wqkv: need_tensor(&g, &format!("{p}.attn_qkv.weight"))?,
                    wgate: need_tensor(&g, &format!("{p}.attn_gate.weight"))?,
                    wbeta: need_tensor(&g, &format!("{p}.ssm_beta.weight"))?,
                    walpha: need_tensor(&g, &format!("{p}.ssm_alpha.weight"))?,
                    ssm_a: need_f32(&g, &wd, &format!("{p}.ssm_a"))?,
                    ssm_dt: need_f32(&g, &wd, &format!("{p}.ssm_dt.bias"))?,
                    ssm_conv1d: need_f32(&g, &wd, &format!("{p}.ssm_conv1d.weight"))?,
                    ssm_norm: need_f32(&g, &wd, &format!("{p}.ssm_norm.weight"))?,
                    wssm_out: need_tensor(&g, &format!("{p}.ssm_out.weight"))?,
                    post_attn_norm: need_f32(&g, &wd, &format!("{p}.post_attention_norm.weight"))?,
                    wffn_gate: need_tensor(&g, &format!("{p}.ffn_gate.weight"))?,
                    wffn_up: need_tensor(&g, &format!("{p}.ffn_up.weight"))?,
                    wffn_down: need_tensor(&g, &format!("{p}.ffn_down.weight"))?,
                }));
            } else {
                layers.push(Layer::FullAttn(FullAttnWeights {
                    attn_norm: need_f32(&g, &wd, &format!("{p}.attn_norm.weight"))?,
                    wq: need_tensor(&g, &format!("{p}.attn_q.weight"))?,
                    wk: need_tensor(&g, &format!("{p}.attn_k.weight"))?,
                    wv: need_tensor(&g, &format!("{p}.attn_v.weight"))?,
                    q_norm: need_f32(&g, &wd, &format!("{p}.attn_q_norm.weight"))?,
                    k_norm: need_f32(&g, &wd, &format!("{p}.attn_k_norm.weight"))?,
                    wo: need_tensor(&g, &format!("{p}.attn_output.weight"))?,
                    post_attn_norm: need_f32(&g, &wd, &format!("{p}.post_attention_norm.weight"))?,
                    wffn_gate: need_tensor(&g, &format!("{p}.ffn_gate.weight"))?,
                    wffn_up: need_tensor(&g, &format!("{p}.ffn_up.weight"))?,
                    wffn_down: need_tensor(&g, &format!("{p}.ffn_down.weight"))?,
                }));
            }
        }
        if n_rec == 0 || n_rec == config.n_layer {
            bail!(
                "unexpected layer mix: {n_rec} recurrent of {}",
                config.n_layer
            );
        }
        let tensor_count = g.tensors.len();
        Ok(Self {
            config,
            tokenizer,
            wd,
            layers,
            token_embd,
            output,
            output_norm,
            tensor_count,
            file_bytes,
        })
    }

    pub fn new_state(&self, max_seq: usize) -> Result<Qwen35State> {
        let c = &self.config;
        let kv_dim = c.n_head_kv * c.head_dim;
        let mut conv = Vec::with_capacity(c.n_layer);
        let mut ssm = Vec::with_capacity(c.n_layer);
        let mut k_cache = Vec::with_capacity(c.n_layer);
        let mut v_cache = Vec::with_capacity(c.n_layer);
        for layer in &self.layers {
            match layer {
                Layer::Recurrent(_) => {
                    let qkv_dim = 2 * c.n_k_heads * c.ssm_state + c.d_inner;
                    conv.push(vec![0.0f32; (c.conv_kernel - 1) * qkv_dim]);
                    ssm.push(vec![0.0f32; c.n_v_heads * c.ssm_state * c.ssm_state]);
                    k_cache.push(Vec::new());
                    v_cache.push(Vec::new());
                }
                Layer::FullAttn(_) => {
                    conv.push(Vec::new());
                    ssm.push(Vec::new());
                    k_cache.push(vec![0.0f32; max_seq * kv_dim]);
                    v_cache.push(vec![0.0f32; max_seq * kv_dim]);
                }
            }
        }
        Ok(Qwen35State {
            pos: 0,
            max_seq,
            conv,
            ssm,
            k_cache,
            v_cache,
        })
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

    fn ffn(
        &self,
        x: &[f32],
        gate: &TensorInfo,
        up: &TensorInfo,
        down: &TensorInfo,
    ) -> Result<Vec<f32>> {
        let g = ops::matvec(&self.wd, gate, x)?;
        let u = ops::matvec(&self.wd, up, x)?;
        let mut mid = g;
        for (m, uu) in mid.iter_mut().zip(u.iter()) {
            *m = ops::silu(*m) * *uu;
        }
        ops::matvec(&self.wd, down, &mid)
    }

    fn recurrent_attn(
        &self,
        w: &RecurrentWeights,
        x: &[f32],
        conv_state: &mut [f32],
        ssm_state: &mut [f32],
    ) -> Result<Vec<f32>> {
        let c = &self.config;
        let eps = c.eps;
        let qkv = ops::matvec(&self.wd, &w.wqkv, x)?;
        let z = ops::matvec(&self.wd, &w.wgate, x)?;
        let beta_raw = ops::matvec(&self.wd, &w.wbeta, x)?;
        let alpha_raw = ops::matvec(&self.wd, &w.walpha, x)?;
        let n_v = c.n_v_heads;
        let n_k = c.n_k_heads;
        let hdim = c.ssm_state;
        let k = c.conv_kernel;
        let q_dim = n_k * hdim;
        let v_dim = n_v * hdim;
        if qkv.len() != 2 * q_dim + v_dim {
            bail!(
                "unexpected qkv size {} (want {})",
                qkv.len(),
                2 * q_dim + v_dim
            );
        }
        let beta: Vec<f32> = beta_raw.iter().map(|v| ops::sigmoid(*v)).collect();
        let mut gate = vec![0.0f32; n_v];
        for i in 0..n_v {
            let a =
                alpha_raw.get(i).copied().unwrap_or(0.0) + w.ssm_dt.get(i).copied().unwrap_or(0.0);
            gate[i] = ops::softplus(a) * w.ssm_a.get(i).copied().unwrap_or(1.0);
        }

        // Depthwise causal conv1d over the mixed qkv channels, then SiLU.
        let hist = k - 1;
        let mut y = vec![0.0f32; qkv.len()];
        for ch in 0..qkv.len() {
            let kb = ch * k;
            let mut acc = 0.0f32;
            // oldest .. newest history then the current token
            for r in 0..hist {
                acc += conv_state[r * qkv.len() + ch] * w.ssm_conv1d[kb + r];
            }
            acc += qkv[ch] * w.ssm_conv1d[kb + hist];
            y[ch] = ops::silu(acc);
        }
        // Shift history: drop oldest, append current token.
        if hist > 0 {
            conv_state.copy_within(qkv.len()..hist * qkv.len(), 0);
            let base = (hist - 1) * qkv.len();
            conv_state[base..base + qkv.len()].copy_from_slice(&qkv);
        }

        let mut q = y[..q_dim].to_vec();
        let mut kk = y[q_dim..2 * q_dim].to_vec();
        let v = &y[2 * q_dim..];
        for h in 0..n_k {
            ops::gdn_l2_norm(&mut q[h * hdim..(h + 1) * hdim], hdim, eps);
            ops::gdn_l2_norm(&mut kk[h * hdim..(h + 1) * hdim], hdim, eps);
        }

        // Gated delta net recurrence. State layout: [h][j][i] where row j is
        // contiguous over the key dimension i.
        let mut out = vec![0.0f32; v_dim];
        let scale = 1.0f32 / (hdim as f32).sqrt();
        for h in 0..n_v {
            let kh = h % n_k;
            let qh = &q[kh * hdim..(kh + 1) * hdim];
            let khv = &kk[kh * hdim..(kh + 1) * hdim];
            let vh = &v[h * hdim..(h + 1) * hdim];
            let decay = gate[h].exp();
            let b = beta[h];
            let base = h * hdim * hdim;
            for j in 0..hdim {
                let row = &mut ssm_state[base + j * hdim..base + (j + 1) * hdim];
                let mut pred = 0.0f32;
                for i in 0..hdim {
                    let s = row[i] * decay;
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
        // Gated RMSNorm per v-head, then output projection.
        for h in 0..n_v {
            let sl = &mut out[h * hdim..(h + 1) * hdim];
            ops::rms_norm_in_place(sl, Some(&w.ssm_norm), eps);
            for d in 0..hdim {
                sl[d] *= ops::silu(z[h * hdim + d]);
            }
        }
        ops::matvec(&self.wd, &w.wssm_out, &out)
    }

    fn full_attn(
        &self,
        w: &FullAttnWeights,
        x: &[f32],
        pos: usize,
        k_cache: &mut [f32],
        v_cache: &mut [f32],
    ) -> Result<Vec<f32>> {
        let c = &self.config;
        let n_head = c.n_head;
        let n_kv = c.n_head_kv;
        let hd = c.head_dim;
        let qg = ops::matvec(&self.wd, &w.wq, x)?;
        let k = ops::matvec(&self.wd, &w.wk, x)?;
        let v = ops::matvec(&self.wd, &w.wv, x)?;
        if qg.len() != n_head * 2 * hd {
            bail!("unexpected attn_q output size {}", qg.len());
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
            bail!(
                "KV cache overflow at pos {pos} (capacity {})",
                k_cache.len() / kv_dim
            );
        }
        k_cache[dst..dst + kv_dim].copy_from_slice(&kk[..kv_dim]);
        v_cache[dst..dst + kv_dim].copy_from_slice(&v[..kv_dim]);

        let group = n_head / n_kv;
        let scale = 1.0f32 / (hd as f32).sqrt();
        let mut attn_out = vec![0.0f32; n_head * hd];
        let mut scores = vec![0.0f32; pos + 1];
        for h in 0..n_head {
            let hk = h / group;
            let qh = &q[h * hd..(h + 1) * hd];
            for t in 0..=pos {
                let kb = t * kv_dim + hk * hd;
                scores[t] = ops::dot(qh, &k_cache[kb..kb + hd]) * scale;
            }
            ops::softmax(&mut scores);
            let ob = h * hd;
            for d in 0..hd {
                let mut acc = 0.0f32;
                for t in 0..=pos {
                    let vb = t * kv_dim + hk * hd;
                    acc += scores[t] * v_cache[vb + d];
                }
                attn_out[ob + d] = acc * ops::sigmoid(gate[ob + d]);
            }
        }
        ops::matvec(&self.wd, &w.wo, &attn_out)
    }

    /// Run one token through the trunk and return the logits (vocab-sized).
    pub fn forward(&self, st: &mut Qwen35State, token: u32) -> Result<Vec<f32>> {
        if st.pos >= st.max_seq {
            bail!("context full at {} tokens", st.max_seq);
        }
        let pos = st.pos;
        let c = &self.config;
        let mut cur = self.embedding_row(token)?;
        for (i, layer) in self.layers.iter().enumerate() {
            match layer {
                Layer::Recurrent(w) => {
                    let x = ops::rms_norm(&cur, Some(&w.attn_norm), c.eps);
                    let a = self.recurrent_attn(w, &x, &mut st.conv[i], &mut st.ssm[i])?;
                    for (h, aa) in cur.iter_mut().zip(a.iter()) {
                        *h += *aa;
                    }
                    let ffn_in = cur.clone();
                    let norm = ops::rms_norm(&cur, Some(&w.post_attn_norm), c.eps);
                    let out = self.ffn(&norm, &w.wffn_gate, &w.wffn_up, &w.wffn_down)?;
                    let mut updated = ffn_in;
                    for (h, oo) in updated.iter_mut().zip(out.iter()) {
                        *h += *oo;
                    }
                    cur = updated;
                }
                Layer::FullAttn(w) => {
                    let x = ops::rms_norm(&cur, Some(&w.attn_norm), c.eps);
                    let a = self.full_attn(w, &x, pos, &mut st.k_cache[i], &mut st.v_cache[i])?;
                    for (h, aa) in cur.iter_mut().zip(a.iter()) {
                        *h += *aa;
                    }
                    let ffn_in = cur.clone();
                    let norm = ops::rms_norm(&cur, Some(&w.post_attn_norm), c.eps);
                    let out = self.ffn(&norm, &w.wffn_gate, &w.wffn_up, &w.wffn_down)?;
                    let mut updated = ffn_in;
                    for (h, oo) in updated.iter_mut().zip(out.iter()) {
                        *h += *oo;
                    }
                    cur = updated;
                }
            }
        }
        st.pos += 1;
        let norm = ops::rms_norm(&cur, Some(&self.output_norm), c.eps);
        ops::matvec(&self.wd, &self.output, &norm)
    }
}

pub struct Qwen35State {
    pub pos: usize,
    pub max_seq: usize,
    conv: Vec<Vec<f32>>,
    ssm: Vec<Vec<f32>>,
    k_cache: Vec<Vec<f32>>,
    v_cache: Vec<Vec<f32>>,
}
