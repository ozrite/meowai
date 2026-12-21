use anyhow::Result;
use meow_core::{
    config::Config,
    hub::presets,
    inventory,
    keys::KeyManager,
    server::{self, AppState},
    VERSION,
};

#[tokio::main]
async fn main() -> Result<()> {
    let filter =
        std::env::var("RUST_LOG").unwrap_or_else(|_| "info,meow_core=info,meowd=info".into());
    tracing_subscriber::fmt()
        .with_env_filter(tracing_subscriber::EnvFilter::new(filter))
        .with_target(false)
        .compact()
        .init();

    let mut args = std::env::args().skip(1);
    match args.next().as_deref() {
        None | Some("serve") => serve_cmd().await,
        Some("doctor") => doctor_cmd(),
        Some("key") => key_cmd(args.collect()),
        Some("watchdog") => watchdog_cmd(args.collect()),
        Some("presets") => {
            println!("{}", serde_json::to_string_pretty(&presets())?);
            Ok(())
        }
        Some("--version") | Some("-V") => {
            println!("meowd {VERSION}");
            Ok(())
        }
        Some("--help") | Some("-h") | Some("help") => {
            print_help();
            Ok(())
        }
        Some(other) => {
            eprintln!("unknown command: {other}");
            print_help();
            std::process::exit(2);
        }
    }
}

async fn serve_cmd() -> Result<()> {
    let config = Config::from_env();
    config.ensure_dirs()?;
    let state = AppState::new(config)?;
    server::serve(state).await
}

fn print_help() {
    println!(
        "MeowAI daemon {VERSION}\n\nUSAGE:\n  meowd [serve]                 start the local daemon\n  meowd doctor                  reconcile the ledger and print health\n  meowd key local               print the local desktop API key (if bootstrap enabled)\n  meowd presets                 print curated model hub presets\n  meowd --version\n\nENVIRONMENT:\n  MEOWAI_HOME                   single MeowAI root (default ~/.meowai)\n  MEOWAI_BIND                   listen address (default 127.0.0.1:18787)\n  MEOWAI_LLAMA_SERVER           explicit llama-server binary\n  MEOWAI_LLAMA                 deprecated alias handled by scripts\n  HF_TOKEN                      optional Hugging Face token for gated repos\n  MEOWAI_IDLE_UNLOAD_SECS       unload after idle (default 900, 0 disables)\n"
    );
}

/// Internal safety companion: `meowd watchdog --parent <pid> --target <pid>`.
/// Kills the model's process group if the daemon parent disappears, so no
/// llama-server is ever orphaned (crash, SIGKILL, force quit).
fn watchdog_cmd(args: Vec<String>) -> Result<()> {
    let mut parent: Option<u32> = None;
    let mut target: Option<u32> = None;
    let mut it = args.into_iter();
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "--parent" => parent = it.next().and_then(|v| v.parse().ok()),
            "--target" => target = it.next().and_then(|v| v.parse().ok()),
            _ => {}
        }
    }
    match (parent, target) {
        (Some(p), Some(t)) => {
            meow_core::engine::run_watchdog(p, t);
            Ok(())
        }
        _ => anyhow::bail!("usage: meowd watchdog --parent <pid> --target <pid>"),
    }
}

fn doctor_cmd() -> Result<()> {
    let config = Config::from_env();
    config.ensure_dirs()?;
    let db = meow_core::db::Db::open(&config.db_path())?;
    let report = inventory::doctor(&config, &db)?;
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}

fn key_cmd(args: Vec<String>) -> Result<()> {
    let config = Config::from_env();
    let db = std::sync::Arc::new(meow_core::db::Db::open(&config.db_path())?);
    let keys = KeyManager::new(config.clone(), db);
    match args.first().map(String::as_str) {
        None | Some("local") => {
            println!("{}", keys.local_key()?);
            Ok(())
        }
        Some("list") => {
            println!("{}", serde_json::to_string_pretty(&keys.list_keys()?)?);
            Ok(())
        }
        Some("revoke") => {
            let id = args
                .get(1)
                .ok_or_else(|| anyhow::anyhow!("usage: meowd key revoke <key-id>"))?;
            if keys.revoke(id)? {
                println!("revoked {id}");
                Ok(())
            } else {
                anyhow::bail!("key not found or already revoked")
            }
        }
        Some(other) => anyhow::bail!("unknown key subcommand: {other}"),
    }
}
