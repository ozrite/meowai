//! Developer CLI for the native Rust engine: inspect / tokenize / generate.

use std::io::Read;
use std::time::Instant;

use anyhow::{bail, Context, Result};
use meow_engine::gguf::GgufFile;
use meow_engine::model::Qwen35Model;
use meow_engine::qwen4::Qwen4Model;
use meow_engine::ops::argmax;
use meow_engine::tokenizer::Tokenizer;

fn usage() -> ! {
    eprintln!(
        "usage:\n  meow-engine inspect <model.gguf>\n  meow-engine tokenize <model.gguf> (--text <s> | --stdin)\n  meow-engine generate <model.gguf> --prompt <s> [--max-tokens 32] [--context 512] [--show-logits N]\n  meow-engine serve <model.gguf> [--host 127.0.0.1] [--port 8080] [--context 8192] [--quiet]\n  meow-engine probe [model.gguf]   (hardware + F_NOCACHE disk read speed)"
    );
    std::process::exit(2);
}

fn init_thread_pool() {
    #[cfg(target_os = "macos")]
    if std::env::var_os("RAYON_NUM_THREADS").is_none() {
        let logical = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(8);
        if logical >= 8 {
            // Apple Silicon: 4 performance + 4 efficiency cores. Six workers
            // (4 P + 2 E) measured fastest; 8 workers stall on E-core latency.
            let _ = rayon::ThreadPoolBuilder::new()
                .num_threads(6)
                .build_global();
        }
    }
}

fn main() {
    init_thread_pool();
    if let Err(e) = run() {
        eprintln!("error: {e:#}");
        std::process::exit(1);
    }
}

fn run() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() {
        usage();
    }
    let cmd = args[0].as_str();
    if cmd == "probe" {
        return probe(args.get(1).map(|s| s.as_str()));
    }
    if args.len() < 2 {
        usage();
    }
    let model_path = &args[1];
    match cmd {
        "inspect" => inspect(model_path),
        "tokenize" => tokenize(model_path, &args[2..]),
        "generate" => generate(model_path, &args[2..]),
        "serve" => serve_engine(model_path, &args[2..]),
        _ => usage(),
    }
}

fn flag<'a>(args: &'a [String], name: &str) -> Option<&'a str> {
    args.iter()
        .position(|a| a == name)
        .and_then(|i| args.get(i + 1))
        .map(|s| s.as_str())
}

fn inspect(path: &str) -> Result<()> {
    let t0 = Instant::now();
    let g = GgufFile::open(std::path::Path::new(path))?;
    println!(
        "gguf v{} · {} tensors · {} metadata keys · data@{:#x} align {} · file {} B",
        g.version,
        g.tensors.len(),
        g.metadata.len(),
        g.data_offset,
        g.alignment,
        std::fs::metadata(path)?.len()
    );
    let arch = g.meta_str("general.architecture").unwrap_or("?");
    println!("architecture: {}", arch);
    for k in [
        "block_count",
        "embedding_length",
        "feed_forward_length",
        "attention.head_count",
        "attention.head_count_kv",
        "attention.key_length",
        "attention.value_length",
        "rope.dimension_count",
        "rope.freq_base",
        "ssm.conv_kernel",
        "ssm.state_size",
        "ssm.group_count",
        "ssm.time_step_rank",
        "ssm.inner_size",
        "nextn_predict_layers",
    ] {
        let key = format!("{arch}.{k}");
        if let Some(v) = g.metadata.get(&key) {
            let s = format!("{:?}", v);
            let s: String = s.chars().take(80).collect();
            println!("  {key} = {s}");
        }
    }
    let mut by_ty = std::collections::BTreeMap::new();
    for t in &g.tensors {
        *by_ty.entry(t.ty.name()).or_insert(0usize) += 1;
    }
    println!("tensor types: {:?}", by_ty);
    let mut tensors: Vec<_> = g.tensors.iter().collect();
    tensors.sort_by_key(|t| std::cmp::Reverse(t.dims.iter().product::<u64>()));
    for t in tensors.into_iter().take(6) {
        println!("  largest: {} {:?} {}", t.name, t.dims, t.ty.name());
    }
    println!(
        "inspect parsed in {:.1} ms",
        t0.elapsed().as_secs_f64() * 1000.0
    );
    Ok(())
}

fn read_text(args: &[String]) -> Result<String> {
    if let Some(t) = flag(args, "--text") {
        return Ok(t.to_string());
    }
    if args.iter().any(|a| a == "--stdin") {
        let mut s = String::new();
        std::io::stdin().read_to_string(&mut s)?;
        return Ok(s);
    }
    bail!("provide --text <string> or --stdin");
}

fn tokenize(path: &str, args: &[String]) -> Result<()> {
    let g = GgufFile::open(std::path::Path::new(path))?;
    let tok = Tokenizer::from_gguf(&g)?;
    let text = read_text(args)?;
    let ids = tok.encode(&text)?;
    println!("tokens: {}", ids.len());
    println!("ids: {:?}", ids);
    let pieces: Vec<String> = ids
        .iter()
        .map(|&id| tok.token_text(id).unwrap_or("?").to_string())
        .collect();
    println!("pieces: {:?}", pieces);
    println!("decoded: {:?}", tok.decode(&ids));
    Ok(())
}

fn serve_engine(path: &str, args: &[String]) -> Result<()> {
    let host = flag(args, "--host").unwrap_or("127.0.0.1").to_string();
    let port: u16 = flag(args, "--port")
        .unwrap_or("8080")
        .parse()
        .context("bad --port")?;
    let context: usize = flag(args, "--context")
        .unwrap_or("8192")
        .parse()
        .context("bad --context")?;
    let log_requests = !args.iter().any(|a| a == "--quiet");
    meow_engine::serve::serve(
        path,
        meow_engine::serve::ServeOptions {
            host,
            port,
            context,
            log_requests,
        },
    )
}

fn generate(path: &str, args: &[String]) -> Result<()> {
    let g = GgufFile::open(std::path::Path::new(path))?;
    if g.meta_str("general.architecture") == Some("qwen4exp") {
        return generate_qwen4(path, args);
    }
    let prompt = flag(args, "--prompt").context("--prompt <text> is required")?;
    let max_tokens: usize = flag(args, "--max-tokens")
        .unwrap_or("32")
        .parse()
        .context("bad --max-tokens")?;
    let t0 = Instant::now();
    let model = Qwen35Model::load(path)?;
    let load_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let prompt_ids = model.tokenizer.encode(prompt)?;
    if prompt_ids.is_empty() {
        bail!("prompt produced zero tokens");
    }
    let context: usize = flag(args, "--context")
        .unwrap_or("0")
        .parse()
        .context("bad --context")?;
    let max_seq = if context == 0 {
        prompt_ids.len() + max_tokens + 8
    } else {
        context
    };
    if prompt_ids.len() + max_tokens > max_seq {
        bail!("prompt + max tokens exceeds --context {max_seq}");
    }
    println!(
        "loaded {} layers · vocab {} · {} tensors · file {:.2} GB in {:.0} ms",
        model.config.n_layer,
        model.tokenizer.vocab_size(),
        model.tensor_count,
        model.file_bytes as f64 / 1e9,
        load_ms
    );
    println!("prompt tokens: {:?}", prompt_ids);

    let show_logits: Option<usize> = flag(args, "--show-logits").and_then(|s| s.parse().ok());
    let mut st = model.new_state(max_seq)?;
    let t1 = Instant::now();
    let mut last_logits: Option<Vec<f32>> = None;
    for &tok in &prompt_ids {
        last_logits = Some(model.forward(&mut st, tok)?);
    }
    let prompt_ms = t1.elapsed().as_secs_f64() * 1000.0;
    println!(
        "prompt: {} tokens in {:.0} ms ({:.2} tok/s)",
        prompt_ids.len(),
        prompt_ms,
        prompt_ids.len() as f64 / (prompt_ms / 1000.0).max(1e-6)
    );
    meow_engine::qwen4::q4_reset_timings();
    let mut logits = last_logits.context("no logits")?;
    if let Ok(outp) = std::env::var("MEOWAI_LOGITS_OUT") {
        let bytes: Vec<u8> = logits.iter().flat_map(|f| f.to_le_bytes()).collect();
        std::fs::write(outp, bytes)?;
    }
    let mut generated: Vec<u32> = Vec::new();
    let t3 = Instant::now();
    for _ in 0..max_tokens {
        let id = argmax(&logits);
        if let Some(n) = show_logits {
            let mut order: Vec<usize> = (0..logits.len()).collect();
            order.sort_by(|&a, &b| {
                logits[b]
                    .partial_cmp(&logits[a])
                    .unwrap_or(std::cmp::Ordering::Equal)
            });
            let top: Vec<String> = order
                .iter()
                .take(n)
                .map(|&i| {
                    let t = model.tokenizer.token_text(i as u32).unwrap_or("?");
                    let dbg = format!("{:?}", t.chars().take(16).collect::<String>());
                    format!("{i}:{dbg}:{:.4}", logits[i])
                })
                .collect();
            println!("logits: {}", top.join("  "));
        }
        if Some(id) == model.tokenizer.eos {
            break;
        }
        generated.push(id);
        logits = model.forward(&mut st, id)?;
    }
    let gen_ms = t3.elapsed().as_secs_f64() * 1000.0;
    println!(
        "decode: {} tokens in {:.0} ms ({:.2} tok/s)",
        generated.len(),
        gen_ms,
        generated.len() as f64 / (gen_ms / 1000.0).max(1e-6)
    );
    println!("generated ids: {:?}", generated);
    let out = model.tokenizer.decode(&generated);
    meow_engine::ops::profile_dump();
    println!("---");
    print!("{out}");
    if !out.ends_with('\n') {
        println!();
    }
    Ok(())
}

fn generate_qwen4(path: &str, args: &[String]) -> Result<()> {
    let prompt = flag(args, "--prompt").context("--prompt <text> is required")?;
    let max_tokens: usize = flag(args, "--max-tokens")
        .unwrap_or("32")
        .parse()
        .context("bad --max-tokens")?;
    let t0 = Instant::now();
    let model = Qwen4Model::load(path)?;
    let load_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let prompt_ids = model.tokenizer.encode(prompt)?;
    if prompt_ids.is_empty() {
        bail!("prompt produced zero tokens");
    }
    let context: usize = flag(args, "--context")
        .unwrap_or("0")
        .parse()
        .context("bad --context")?;
    let max_seq = if context == 0 {
        prompt_ids.len() + max_tokens + 8
    } else {
        context
    };
    if prompt_ids.len() + max_tokens > max_seq {
        bail!("prompt + max tokens exceeds --context {max_seq}");
    }
    println!(
        "loaded {} layers · vocab {} · {} tensors · file {:.2} GB in {:.0} ms",
        model.config.n_layer,
        model.tokenizer.vocab_size(),
        model.tensor_count,
        model.file_bytes as f64 / 1e9,
        load_ms
    );
    println!("prompt tokens: {:?}", prompt_ids);
    let show_logits: Option<usize> = flag(args, "--show-logits").and_then(|s| s.parse().ok());
    let mut st = model.new_state(max_seq)?;
    let t1 = Instant::now();
    let mut last_logits: Option<Vec<f32>> = None;
    for &tok in &prompt_ids {
        last_logits = Some(model.forward(&mut st, tok)?);
    }
    let prompt_ms = t1.elapsed().as_secs_f64() * 1000.0;
    println!(
        "prompt: {} tokens in {:.0} ms ({:.2} tok/s)",
        prompt_ids.len(),
        prompt_ms,
        prompt_ids.len() as f64 / (prompt_ms / 1000.0).max(1e-6)
    );
    meow_engine::qwen4::q4_reset_timings();
    let mut logits = last_logits.context("no logits")?;
    if let Ok(outp) = std::env::var("MEOWAI_LOGITS_OUT") {
        let bytes: Vec<u8> = logits.iter().flat_map(|f| f.to_le_bytes()).collect();
        std::fs::write(outp, bytes)?;
    }
    let mut generated: Vec<u32> = Vec::new();
    let t3 = Instant::now();
    for _ in 0..max_tokens {
        let id = argmax(&logits);
        if let Some(n) = show_logits {
            let mut order: Vec<usize> = (0..logits.len()).collect();
            order.sort_by(|&a, &b| {
                logits[b]
                    .partial_cmp(&logits[a])
                    .unwrap_or(std::cmp::Ordering::Equal)
            });
            let top: Vec<String> = order
                .iter()
                .take(n)
                .map(|&i| {
                    let t = model.tokenizer.token_text(i as u32).unwrap_or("?");
                    let dbg = format!("{:?}", t.chars().take(16).collect::<String>());
                    format!("{i}:{dbg}:{:.4}", logits[i])
                })
                .collect();
            println!("logits: {}", top.join("  "));
        }
        if Some(id) == model.tokenizer.eos || id == model.config.ple_eos {
            break;
        }
        generated.push(id);
        logits = model.forward(&mut st, id)?;
    }
    let gen_ms = t3.elapsed().as_secs_f64() * 1000.0;
    println!(
        "decode: {} tokens in {:.0} ms ({:.2} tok/s)",
        generated.len(),
        gen_ms,
        generated.len() as f64 / (gen_ms / 1000.0).max(1e-6)
    );
    println!("generated ids: {:?}", generated);
    let out = model.tokenizer.decode(&generated);
    model.save_expert_freq();
    let _ = meow_engine::qwen4::Q4_CACHE_STATS.set(model.cache_stats());
    meow_engine::qwen4::q4_dump_timings(st.pos);
    meow_engine::ops::profile_dump();
    println!("---");
    print!("{out}");
    if !out.ends_with('\n') {
        println!();
    }
    Ok(())
}

fn probe(path: Option<&str>) -> Result<()> {
    println!(
        "host: {} {} · {} logical CPUs",
        std::env::consts::OS,
        std::env::consts::ARCH,
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
    );
    #[cfg(target_os = "macos")]
    {
        unsafe {
            let mut mem: u64 = 0;
            let mut len = std::mem::size_of::<u64>() as libc::size_t;
            let key = b"hw.memsize\0";
            if libc::sysctlbyname(
                key.as_ptr() as *const _,
                &mut mem as *mut _ as *mut _,
                &mut len,
                std::ptr::null_mut(),
                0,
            ) == 0
            {
                println!("ram: {:.1} GiB", mem as f64 / (1024.0 * 1024.0 * 1024.0));
            }
        }
    }
    if let Some(path) = path {
        let file = std::fs::File::open(path).with_context(|| format!("open {path}"))?;
        let len = file.metadata()?.len();
        println!(
            "model: {} ({:.2} GiB)",
            path,
            len as f64 / (1024.0 * 1024.0 * 1024.0)
        );
        #[cfg(unix)]
        {
            use std::os::unix::io::AsRawFd;
            #[cfg(target_os = "macos")]
            {
                const F_NOCACHE: libc::c_int = 48;
                let _ = unsafe { libc::fcntl(file.as_raw_fd(), F_NOCACHE, 1) };
            }
        }
        use std::io::Read;
        let chunk = 1usize << 20;
        let mut buf = vec![0u8; chunk];
        let to_read = len.min(256 * 1024 * 1024) as usize;
        let mut f = file;
        let t0 = Instant::now();
        let mut read = 0usize;
        while read < to_read {
            let n = f.read(&mut buf[..(to_read - read).min(chunk)])?;
            if n == 0 {
                break;
            }
            read += n;
        }
        let secs = t0.elapsed().as_secs_f64().max(1e-6);
        println!(
            "disk read: {:.1} MiB in {:.2}s = {:.2} GiB/s (F_NOCACHE where available)",
            read as f64 / (1024.0 * 1024.0),
            secs,
            read as f64 / (1024.0 * 1024.0 * 1024.0) / secs
        );
    }
    Ok(())
}
