//! MeowAI core: MIT-licensed local inference control plane.
//!
//! Modules are intentionally independent: `MeowAI` owns the durable ledger,
//! the Fit Engine, the Hugging Face hub client, the OpenAI-compatible gateway,
//! API-key auth, and the llama.cpp engine supervisor.

pub mod config;
pub mod context;
pub mod db;
pub mod engine;
pub mod fit;
pub mod gguf;
pub mod hardware;
pub mod hub;
pub mod inventory;
pub mod keys;
pub mod server;
pub mod tools;
pub mod voice;
pub mod stream;

pub const VERSION: &str = env!("CARGO_PKG_VERSION");
