//! MeowAI native Rust inference engine (P1: GGUF + verified Qwen3.5 core).

pub mod gguf;
pub mod model;
pub mod ops;
pub mod quant;
pub mod tokenizer;

pub use model::{Config, Qwen35Model, Qwen35State};
