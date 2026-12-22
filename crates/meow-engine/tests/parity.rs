//! Correctness gate against llama.cpp (Qwen3.5-4B Q4_K_M).
//!
//! Runs when the model is present on this machine (set `MEOWAI_ENGINE_MODEL`
//! or have the standard `~/.meowai` model installed); otherwise it skips with
//! a note so CI without the model still passes.

use meow_engine::gguf::GgufFile;
use meow_engine::model::Qwen35Model;
use meow_engine::ops::argmax;
use meow_engine::tokenizer::Tokenizer;

fn model_path() -> Option<String> {
    if let Ok(p) = std::env::var("MEOWAI_ENGINE_MODEL") {
        if std::path::Path::new(&p).is_file() {
            return Some(p);
        }
    }
    let home = std::env::var("HOME").ok()?;
    let p = format!(
        "{home}/.meowai/models/mradermacher/DeepSeek-V4-Pro-Qwen3.5-4B-UNCENSORED-heretic-GGUF/DeepSeek-V4-Pro-Qwen3.5-4B-UNCENSORED-heretic.Q4_K_M.gguf"
    );
    std::path::Path::new(&p).is_file().then_some(p)
}

#[test]
fn qwen35_tokenizer_matches_llama_tokenize() {
    let Some(path) = model_path() else {
        eprintln!("skipping tokenizer parity: model not installed");
        return;
    };
    let g = GgufFile::open(std::path::Path::new(&path)).unwrap();
    let tok = Tokenizer::from_gguf(&g).unwrap();
    let text = "Hello, world!\nThe quick brown fox — café 123.";
    let expected = [
        9419u32, 11, 1814, 0, 198, 760, 3841, 13477, 37550, 1892, 50203, 220, 16, 17, 18, 13,
    ];
    assert_eq!(tok.encode(text).unwrap(), expected);
    assert_eq!(tok.decode(&expected), text);
}

#[test]
fn qwen35_greedy_matches_llama_completion() {
    let Some(path) = model_path() else {
        eprintln!("skipping generation parity: model not installed");
        return;
    };
    let model = Qwen35Model::load(&path).unwrap();
    let mut st = model.new_state(64).unwrap();
    let prompt = model.tokenizer.encode("Hello").unwrap();
    assert_eq!(prompt, vec![9419]);
    let mut logits = Vec::new();
    for id in prompt {
        logits = model.forward(&mut st, id).unwrap();
    }
    let mut generated = Vec::new();
    for _ in 0..12 {
        let id = argmax(&logits);
        generated.push(id);
        logits = model.forward(&mut st, id).unwrap();
    }
    // Reference: llama-completion 3e3b48794, -p Hello -n 12 --temp 0 --top-k 1 --seed 42 -no-cnv
    // Output: ", here is a question about the 2024"
    assert_eq!(
        generated,
        vec![11, 1532, 369, 264, 3296, 883, 279, 220, 17, 15, 17, 19]
    );
    let text = model.tokenizer.decode(&generated);
    assert_eq!(text, ", here is a question about the 2024");
}

#[test]
fn q8k_dot_agrees_with_f32_dot_on_real_weights() {
    use meow_engine::gguf::WeightData;
    use meow_engine::quant::{dot_row, dot_row_q8a, q8k_supported, quantize_q8a_row, GgmlType};
    if !q8k_supported() {
        return;
    }
    let Some(path) = model_path() else { return };
    let g = GgufFile::open(std::path::Path::new(&path)).unwrap();
    let wd = WeightData::open(std::path::Path::new(&path), g.data_offset).unwrap();
    for name in [
        "blk.0.ffn_gate.weight",
        "blk.3.attn_k.weight",
        "token_embd.weight",
        "blk.0.attn_qkv.weight",
    ] {
        let t = g.tensor(name).unwrap();
        let cols = t.cols() as usize;
        let mut x = vec![0.0f32; cols];
        let mut s = 12345u32;
        for v in x.iter_mut() {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            *v = ((s >> 8) as f32 / 16777216.0 - 0.5) * 2.0;
        }
        let q = quantize_q8a_row(&x);
        let rb = t.ty.row_bytes(cols).unwrap();
        let rows = t.rows() as usize;
        // Single row dot products can be tiny due to cancellation; check mean
        // relative error over several rows so quantization noise is meaningful.
        let mut sum_abs = 0.0f32;
        let mut max_abs = 0.0f32;
        let mut sum_mag = 0.0f32;
        let mut cnt = 0usize;
        for r in 0..rows.min(16) {
            let row = &wd.tensor_bytes(t).unwrap()[r * rb..(r + 1) * rb];
            let d_ref = dot_row(t.ty, row, &x).unwrap();
            let d_q8 = dot_row_q8a(t.ty, row, &q);
            let err = (d_ref - d_q8).abs();
            eprintln!(
                "{name}[{r}] ty={:?} f32={d_ref:.5} q8={d_q8:.5} err={err:.5}",
                t.ty
            );
            sum_abs += err;
            max_abs = max_abs.max(err);
            sum_mag += d_ref.abs();
            cnt += 1;
        }
        let mean_abs = sum_abs / cnt.max(1) as f32;
        let mean_mag = sum_mag / cnt.max(1) as f32;
        // Int8 activation noise averages out across rows; check it is small
        // relative to the typical dot magnitude and bounded absolutely.
        let ratio = mean_abs / mean_mag.max(1e-3);
        assert!(
            ratio < 0.02 && max_abs < 0.05,
            "{name}: mean_abs={mean_abs} max_abs={max_abs} ratio={ratio}"
        );
    }
    let _ = GgmlType::Q4_K;
}
