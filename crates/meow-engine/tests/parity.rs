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
