//! Minimal OpenAI-compatible HTTP server for the native Rust engine.
//!
//! Endpoints: `GET /health`, `GET /v1/models`, `POST /v1/chat/completions`
//! (streaming SSE + non-streaming) and `GET /props`. Inference is serialized
//! through a single mutex; model weights stay resident across requests.

use std::{
    io::{Read, Write},
    net::{TcpListener, TcpStream},
    sync::{Arc, Mutex},
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

use anyhow::{anyhow, bail, Context, Result};
use serde_json::{json, Value};

use crate::gguf::GgufFile;
use crate::model::{Qwen35Model, Qwen35State};
use crate::ops::argmax;
use crate::qwen4::{q4_dump_timings, q4_reset_timings, Qwen4Model, Qwen4State};
use crate::tokenizer::Tokenizer;

pub struct ServeOptions {
    pub host: String,
    pub port: u16,
    pub context: usize,
    pub log_requests: bool,
}

impl Default for ServeOptions {
    fn default() -> Self {
        Self {
            host: "127.0.0.1".to_string(),
            port: 8080,
            context: 8192,
            log_requests: true,
        }
    }
}

enum Engine {
    Q4(Qwen4Model),
    Q35(Qwen35Model),
}

enum EngineState {
    Q4(Qwen4State),
    Q35(Qwen35State),
}

impl Engine {
    fn load(path: &str) -> Result<Self> {
        let g = GgufFile::open(std::path::Path::new(path))?;
        let arch = g.meta_str("general.architecture").unwrap_or("").to_string();
        drop(g);
        match arch.as_str() {
            "qwen4exp" => Ok(Engine::Q4(Qwen4Model::load(path)?)),
            "qwen35" => Ok(Engine::Q35(Qwen35Model::load(path)?)),
            other => bail!("serve: unsupported architecture '{other}'"),
        }
    }

    fn tokenizer(&self) -> &Tokenizer {
        match self {
            Engine::Q4(m) => &m.tokenizer,
            Engine::Q35(m) => &m.tokenizer,
        }
    }

    fn arch(&self) -> &'static str {
        match self {
            Engine::Q4(_) => "qwen4exp",
            Engine::Q35(_) => "qwen35",
        }
    }

    fn new_state(&self, max_seq: usize) -> Result<EngineState> {
        match self {
            Engine::Q4(m) => Ok(EngineState::Q4(m.new_state(max_seq)?)),
            Engine::Q35(m) => Ok(EngineState::Q35(m.new_state(max_seq)?)),
        }
    }

    fn forward(&self, st: &mut EngineState, token: u32) -> Result<Vec<f32>> {
        match (self, st) {
            (Engine::Q4(m), EngineState::Q4(s)) => m.forward(s, token),
            (Engine::Q35(m), EngineState::Q35(s)) => m.forward(s, token),
            _ => bail!("engine/state mismatch"),
        }
    }

    fn eos(&self) -> Option<u32> {
        self.tokenizer().eos
    }
}

pub fn serve(path: &str, opts: ServeOptions) -> Result<()> {
    let t0 = Instant::now();
    let engine = Engine::load(path).with_context(|| format!("loading {path}"))?;
    let tokenizer = engine.tokenizer();
    let arch = engine.arch();
    let n_ctx = opts.context.max(64);
    eprintln!(
        "meow-engine serve: loaded {arch} model in {:.0} ms · vocab {} · ctx {}",
        t0.elapsed().as_secs_f64() * 1000.0,
        tokenizer.vocab_size(),
        n_ctx
    );
    let model_name = format!("meow-{arch}");
    let engine = Arc::new(engine);
    let infer_lock = Arc::new(Mutex::new(()));
    let addr = format!("{}:{}", opts.host, opts.port);
    let listener = TcpListener::bind(&addr).with_context(|| format!("binding {addr}"))?;
    println!("meow-engine listening on http://{addr} (ctx {n_ctx})");
    let _ = std::io::stdout().flush();
    let opts = Arc::new(opts);
    for conn in listener.incoming() {
        let Ok(stream) = conn else { continue };
        let engine = engine.clone();
        let lock = infer_lock.clone();
        let opts = opts.clone();
        let model_name = model_name.clone();
        std::thread::spawn(move || {
            if let Err(e) = handle_connection(stream, &engine, &lock, &model_name, &opts, n_ctx) {
                eprintln!("meow-engine serve: connection error: {e:#}");
            }
        });
    }
    Ok(())
}

fn handle_connection(
    mut stream: TcpStream,
    engine: &Arc<Engine>,
    lock: &Arc<Mutex<()>>,
    model_name: &str,
    opts: &ServeOptions,
    n_ctx: usize,
) -> Result<()> {
    let _ = stream.set_read_timeout(Some(Duration::from_secs(60)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(120)));
    let (method, path, body) = read_request(&mut stream)?;
    let path_only = path.split('?').next().unwrap_or(&path).to_string();
    match (method.as_str(), path_only.as_str()) {
        ("GET", "/health") => {
            write_json(&mut stream, 200, &json!({
                "status": "ok",
                "engine": "rust",
                "architecture": engine.arch(),
                "context": n_ctx
            }))?;
        }
        ("GET", "/props") => {
            write_json(&mut stream, 200, &json!({
                "model_path": "",
                "n_ctx": n_ctx,
                "default_generation_settings": {"n_ctx": n_ctx},
                "engine": "rust",
                "architecture": engine.arch(),
                "total_slots": 1
            }))?;
        }
        ("GET", "/v1/models") => {
            let created = now_secs();
            write_json(&mut stream, 200, &json!({
                "object": "list",
                "data": [{
                    "id": model_name,
                    "object": "model",
                    "created": created,
                    "owned_by": "meowai",
                    "context_length": n_ctx,
                    "architecture": engine.arch()
                }]
            }))?;
        }
        ("POST", "/v1/chat/completions") => {
            let body_val: Value = match serde_json::from_slice(&body) {
                Ok(v) => v,
                Err(e) => {
                    write_error(&mut stream, 400, &format!("invalid JSON body: {e}"))?;
                    return Ok(());
                }
            };
            let _guard = lock.lock().unwrap_or_else(|e| e.into_inner());
            if let Err(e) = handle_chat(&mut stream, engine, &body_val, model_name, opts, n_ctx) {
                eprintln!("meow-engine serve: chat error: {e:#}");
                // If headers were not sent, report a JSON error. If streaming
                // already started this write will fail harmlessly.
                let _ = write_error(&mut stream, 500, &format!("{e:#}"));
            }
        }
        ("OPTIONS", _) => {
            let head = "HTTP/1.1 204 No Content\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\nAccess-Control-Allow-Headers: Content-Type, Authorization\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
            let _ = stream.write_all(head.as_bytes());
            let _ = stream.flush();
        }
        _ => {
            write_error(&mut stream, 404, &format!("not found: {method} {path_only}"))?;
        }
    }
    Ok(())
}

fn now_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn read_request(stream: &mut TcpStream) -> Result<(String, String, Vec<u8>)> {
    let mut buf = Vec::with_capacity(8192);
    let mut tmp = [0u8; 4096];
    let header_end;
    loop {
        let n = stream.read(&mut tmp).context("reading request")?;
        if n == 0 {
            bail!("connection closed before request headers");
        }
        buf.extend_from_slice(&tmp[..n]);
        if let Some(pos) = find_subslice(&buf, b"\r\n\r\n") {
            header_end = pos + 4;
            break;
        }
        if buf.len() > 1024 * 1024 {
            bail!("request headers too large");
        }
    }
    let header_str = std::str::from_utf8(&buf[..header_end])
        .context("request headers are not UTF-8")?
        .to_string();
    let mut lines = header_str.split("\r\n");
    let req_line = lines.next().unwrap_or("");
    let mut parts = req_line.split_whitespace();
    let method = parts.next().unwrap_or("").to_string();
    let path = parts.next().unwrap_or("").to_string();
    let mut content_length = 0usize;
    for line in lines {
        if line.is_empty() {
            break;
        }
        if let Some((k, v)) = line.split_once(':') {
            if k.eq_ignore_ascii_case("content-length") {
                content_length = v.trim().parse().unwrap_or(0);
            }
        }
    }
    if content_length > 32 * 1024 * 1024 {
        bail!("request body too large");
    }
    let mut body = buf[header_end..].to_vec();
    while body.len() < content_length {
        let need = content_length - body.len();
        let to_read = need.min(tmp.len());
        let n = stream.read(&mut tmp[..to_read]).context("reading request body")?;
        if n == 0 {
            break;
        }
        body.extend_from_slice(&tmp[..n]);
    }
    body.truncate(content_length);
    Ok((method, path, body))
}

fn find_subslice(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() || haystack.len() < needle.len() {
        return None;
    }
    haystack.windows(needle.len()).position(|w| w == needle)
}

fn status_text(code: u16) -> &'static str {
    match code {
        200 => "OK",
        204 => "No Content",
        400 => "Bad Request",
        404 => "Not Found",
        405 => "Method Not Allowed",
        413 => "Payload Too Large",
        500 => "Internal Server Error",
        503 => "Service Unavailable",
        _ => "OK",
    }
}

fn write_json(stream: &mut TcpStream, code: u16, value: &Value) -> Result<()> {
    let body = serde_json::to_vec(value)?;
    let head = format!(
        "HTTP/1.1 {code} {}\r\nContent-Type: application/json; charset=utf-8\r\nContent-Length: {}\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n",
        status_text(code),
        body.len()
    );
    stream.write_all(head.as_bytes())?;
    stream.write_all(&body)?;
    stream.flush()?;
    Ok(())
}

fn write_error(stream: &mut TcpStream, code: u16, message: &str) -> Result<()> {
    write_json(
        stream,
        code,
        &json!({"error": {"message": message, "type": "invalid_request_error", "code": code}}),
    )
}

fn write_stream_headers(stream: &mut TcpStream) -> Result<()> {
    let head = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream; charset=utf-8\r\nCache-Control: no-cache\r\nConnection: close\r\nTransfer-Encoding: chunked\r\nAccess-Control-Allow-Origin: *\r\n\r\n";
    stream.write_all(head.as_bytes())?;
    stream.flush()?;
    Ok(())
}

fn write_chunk(stream: &mut TcpStream, data: &str) -> Result<()> {
    stream.write_all(format!("{:x}\r\n", data.len()).as_bytes())?;
    stream.write_all(data.as_bytes())?;
    stream.write_all(b"\r\n")?;
    stream.flush()?;
    Ok(())
}

fn write_chunk_end(stream: &mut TcpStream) -> Result<()> {
    stream.write_all(b"0\r\n\r\n")?;
    stream.flush()?;
    Ok(())
}

#[derive(Clone)]
struct GenParams {
    max_tokens: usize,
    temperature: f32,
    top_p: f32,
    top_k: usize,
    seed: u64,
    stops: Vec<String>,
}

struct Message {
    role: String,
    content: String,
    reasoning: String,
    tool_calls: Option<Value>,
}

struct ChatRequest {
    messages: Vec<Message>,
    stream: bool,
    params: GenParams,
    effort: String,
    thinking: bool,
    tools: Option<Value>,
}

fn content_to_text(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        Value::Array(parts) => {
            let mut out = String::new();
            for p in parts {
                if let Some(s) = p.as_str() {
                    out.push_str(s);
                } else if let Some(t) = p.get("text").and_then(Value::as_str) {
                    out.push_str(t);
                }
            }
            out
        }
        Value::Null => String::new(),
        other => other.to_string(),
    }
}

fn parse_chat_request(v: &Value) -> Result<ChatRequest> {
    let messages_val = v
        .get("messages")
        .and_then(Value::as_array)
        .ok_or_else(|| anyhow!("messages must be an array"))?;
    let mut messages = Vec::with_capacity(messages_val.len());
    for m in messages_val {
        let role = m
            .get("role")
            .and_then(Value::as_str)
            .unwrap_or("user")
            .to_string();
        let content = content_to_text(m.get("content").unwrap_or(&Value::Null));
        let reasoning = m
            .get("reasoning_content")
            .or_else(|| m.get("reasoning"))
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        let tool_calls = m.get("tool_calls").filter(|x| !x.is_null()).cloned();
        messages.push(Message {
            role,
            content,
            reasoning,
            tool_calls,
        });
    }
    if messages.is_empty() {
        bail!("messages must not be empty");
    }
    let stream = v.get("stream").and_then(Value::as_bool).unwrap_or(false);
    let max_tokens = v
        .get("max_tokens")
        .or_else(|| v.get("max_completion_tokens"))
        .and_then(Value::as_u64)
        .unwrap_or(512) as usize;
    if max_tokens == 0 {
        bail!("max_tokens must be positive");
    }
    let temperature = v
        .get("temperature")
        .and_then(Value::as_f64)
        .map(|x| x as f32)
        .unwrap_or(0.7);
    let top_p = v
        .get("top_p")
        .and_then(Value::as_f64)
        .map(|x| x as f32)
        .unwrap_or(0.9);
    let top_k = v
        .get("top_k")
        .and_then(Value::as_u64)
        .unwrap_or(40) as usize;
    let seed = v
        .get("seed")
        .and_then(Value::as_u64)
        .unwrap_or_else(|| {
            let t = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_nanos() as u64)
                .unwrap_or(0);
            t ^ ((std::process::id() as u64) << 32)
        });
    let mut stops = Vec::new();
    match v.get("stop") {
        Some(Value::String(s)) if !s.is_empty() => stops.push(s.clone()),
        Some(Value::Array(arr)) => {
            for x in arr {
                if let Some(s) = x.as_str() {
                    if !s.is_empty() {
                        stops.push(s.to_string());
                    }
                }
            }
        }
        _ => {}
    }
    if stops.len() > 8 {
        stops.truncate(8);
    }
    let ctk = v.get("chat_template_kwargs").cloned().unwrap_or(Value::Null);
    let mut thinking = ctk
        .get("enable_thinking")
        .or_else(|| v.get("enable_thinking"))
        .and_then(Value::as_bool)
        .unwrap_or(true);
    let mut effort = ctk
        .get("reasoning_effort")
        .or_else(|| v.get("reasoning_effort"))
        .or_else(|| ctk.get("effort"))
        .and_then(Value::as_str)
        .unwrap_or("high")
        .to_string();
    if !thinking {
        effort = "off".to_string();
        thinking = false;
    }
    if effort.eq_ignore_ascii_case("off") || effort.eq_ignore_ascii_case("none") {
        effort = "off".to_string();
        thinking = false;
    }
    let tools = v
        .get("tools")
        .filter(|x| x.as_array().map(|a| !a.is_empty()).unwrap_or(false))
        .cloned();
    Ok(ChatRequest {
        messages,
        stream,
        params: GenParams {
            max_tokens,
            temperature,
            top_p,
            top_k,
            seed,
            stops,
        },
        effort,
        thinking,
        tools,
    })
}

fn build_qwen4_prompt(req: &ChatRequest) -> Result<String> {
    let mut p = format!(
        "<|im_start|>system\nReasoning effort is set to {}.",
        req.effort
    );
    if let Some(tools) = &req.tools {
        p.push_str("\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\n");
        p.push_str(
            "You are provided with function signatures within <tools></tools> XML tags:\n<tools>",
        );
        for t in tools.as_array().into_iter().flatten() {
            p.push('\n');
            p.push_str(&serde_json::to_string(t)?);
        }
        p.push_str("\n</tools>\n\nFor each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n<tool_call>\n{\"name\": <function-name>, \"arguments\": <args-json-object>}\n</tool_call>");
    }
    p.push_str("<|im_end|>\n");
    for m in &req.messages {
        match m.role.as_str() {
            "assistant" => {
                p.push_str("<|im_start|>assistant\n<think>");
                let r = m.reasoning.trim();
                if !r.is_empty() {
                    p.push_str(r);
                    p.push_str("</think>");
                }
                p.push_str(&m.content);
                if let Some(tc) = &m.tool_calls {
                    if let Some(arr) = tc.as_array() {
                        for call in arr {
                            p.push_str("\n<tool_call>\n");
                            p.push_str(&serde_json::to_string(call)?);
                            p.push_str("\n</tool_call>");
                        }
                    }
                }
                p.push_str("<|im_end|>\n");
            }
            "tool" => {
                p.push_str("<|im_start|>tool\n");
                p.push_str(&m.content);
                p.push_str("\n<|im_end|>\n");
            }
            role => {
                let role = if role == "developer" { "system" } else { role };
                p.push_str("<|im_start|>");
                p.push_str(role);
                p.push('\n');
                p.push_str(&m.content);
                p.push_str("<|im_end|>\n");
            }
        }
    }
    p.push_str("<|im_start|>assistant\n<think>");
    if !req.thinking {
        p.push_str("</think>");
    }
    Ok(p)
}

fn build_qwen35_prompt(req: &ChatRequest) -> Result<String> {
    let mut p = String::new();
    for m in &req.messages {
        match m.role.as_str() {
            "assistant" => {
                p.push_str("<|im_start|>assistant\n");
                let r = m.reasoning.trim();
                if !r.is_empty() {
                    p.push_str("<think>\n");
                    p.push_str(r);
                    p.push_str("\n</think>\n");
                }
                p.push_str(&m.content);
                p.push_str("<|im_end|>\n");
            }
            "tool" => {
                p.push_str("<|im_start|>user\n<tool_response>\n");
                p.push_str(&m.content);
                p.push_str("\n</tool_response><|im_end|>\n");
            }
            role => {
                let role = if role == "developer" { "system" } else { role };
                p.push_str("<|im_start|>");
                p.push_str(role);
                p.push('\n');
                p.push_str(&m.content);
                p.push_str("<|im_end|>\n");
            }
        }
    }
    p.push_str("<|im_start|>assistant\n");
    if req.thinking {
        p.push_str("<think>\n");
    } else {
        p.push_str("<think>\n\n</think>\n\n");
    }
    Ok(p)
}

fn handle_chat(
    stream: &mut TcpStream,
    engine: &Arc<Engine>,
    body: &Value,
    model_name: &str,
    opts: &ServeOptions,
    n_ctx: usize,
) -> Result<()> {
    let req = match parse_chat_request(body) {
        Ok(r) => r,
        Err(e) => {
            write_error(stream, 400, &format!("{e:#}"))?;
            return Ok(());
        }
    };
    let prompt = match engine.arch() {
        "qwen4exp" => build_qwen4_prompt(&req)?,
        _ => build_qwen35_prompt(&req)?,
    };
    let tokenizer = engine.tokenizer();
    let prompt_ids = tokenizer.encode_with_special(&prompt)?;
    if prompt_ids.is_empty() {
        write_error(stream, 400, "prompt produced zero tokens")?;
        return Ok(());
    }
    if prompt_ids.len() + 1 > n_ctx {
        write_error(
            stream,
            400,
            &format!(
                "prompt is {} tokens but context is {}; raise --context",
                prompt_ids.len(),
                n_ctx
            ),
        )?;
        return Ok(());
    }
    let max_tokens = req.params.max_tokens.min(n_ctx - prompt_ids.len());
    let thinking = req.thinking;
    let stops = req.params.stops.clone();

    if req.stream {
        write_stream_headers(stream)?;
    }
    let mut emitter = Emitter::new(
        if req.stream { Some(stream) } else { None },
        model_name,
        if req.stream { Some(now_secs()) } else { None },
    );
    if req.stream {
        emitter.send_role_for_stream()?;
    }

    let t_start = Instant::now();
    let mut st = engine.new_state(n_ctx)?;
    let mut logits = Vec::new();
    let prompt_start = Instant::now();
    for &tok in &prompt_ids {
        logits = engine.forward(&mut st, tok)?;
    }
    let prompt_ms = prompt_start.elapsed().as_secs_f64() * 1000.0;
    if matches!(engine.as_ref(), Engine::Q4(_)) { q4_reset_timings(); }

    let decode_start = Instant::now();
    let mut rng = Rng::new(req.params.seed);
    let mut splitter = TextSplitter::new(thinking, stops);
    let mut carry: Vec<u8> = Vec::new();
    let mut generated = 0usize;
    let mut finish_reason = "length";
    let mut logits_ready = true;
    if max_tokens == 0 {
        finish_reason = "length";
        logits_ready = false;
    }
    while logits_ready && generated < max_tokens {
        let id = sample_token(&logits, &req.params, &mut rng);
        if Some(id) == engine.eos() {
            finish_reason = "stop";
            break;
        }
        generated += 1;
        let bytes = tokenizer.token_bytes(id);
        let text = push_utf8(&mut carry, &bytes);
        if !text.is_empty() {
            splitter.feed(&text, &mut emitter)?;
            if splitter.stopped {
                finish_reason = "stop";
                break;
            }
        }
        if generated >= max_tokens {
            finish_reason = "length";
            break;
        }
        logits = engine.forward(&mut st, id)?;
    }
    splitter.finish(&mut emitter)?;
    let decode_ms = decode_start.elapsed().as_secs_f64() * 1000.0;
    let total_ms = t_start.elapsed().as_secs_f64() * 1000.0;
    let prompt_n = prompt_ids.len();
    let tps = if decode_ms > 0.0 {
        generated as f64 / (decode_ms / 1000.0)
    } else {
        0.0
    };
    if opts.log_requests {
        eprintln!(
            "meow-engine serve: chat prompt={prompt_n} tok ({prompt_ms:.0} ms) gen={generated} tok ({decode_ms:.0} ms, {tps:.2} tok/s) total={total_ms:.0} ms finish={finish_reason}"
        );
        if let Engine::Q4(m) = engine.as_ref() {
            let _ = crate::qwen4::Q4_CACHE_STATS.set(m.cache_stats());
            q4_dump_timings(generated.max(1));
        }
    }
    if let Engine::Q4(m) = engine.as_ref() {
        m.save_expert_freq();
    }
    if req.stream {
        emitter.finish_stream(finish_reason)?;
    } else {
        let usage = json!({
            "prompt_tokens": prompt_n,
            "completion_tokens": generated,
            "total_tokens": prompt_n + generated
        });
        let mut message = json!({
            "role": "assistant",
            "content": emitter.content,
        });
        if !emitter.reasoning.is_empty() {
            message["reasoning_content"] = Value::String(emitter.reasoning);
        }
        let resp = json!({
            "id": emitter.id,
            "object": "chat.completion",
            "created": emitter.created,
            "model": emitter.model,
            "choices": [{
                "index": 0,
                "message": message,
                "finish_reason": finish_reason
            }],
            "usage": usage,
            "timings": {
                "prompt_ms": prompt_ms,
                "decode_ms": decode_ms,
                "prompt_per_second": prompt_n as f64 / (prompt_ms / 1000.0).max(1e-9),
                "predicted_per_second": tps
            }
        });
        write_json(stream, 200, &resp)?;
    }
    Ok(())
}

struct Emitter<'a> {
    stream: Option<&'a mut TcpStream>,
    id: String,
    model: String,
    created: u64,
    content: String,
    reasoning: String,
}

impl<'a> Emitter<'a> {
    fn new(stream: Option<&'a mut TcpStream>, model: &str, created: Option<u64>) -> Self {
        let created = created.unwrap_or_else(now_secs);
        let id = format!("chatcmpl-{created}-{}", std::process::id());
        Self {
            stream,
            id,
            model: model.to_string(),
            created,
            content: String::new(),
            reasoning: String::new(),
        }
    }

    fn send_role_for_stream(&mut self) -> Result<()> {
        if let Some(stream) = self.stream.as_deref_mut() {
            let chunk = json!({
                "id": self.id,
                "object": "chat.completion.chunk",
                "created": self.created,
                "model": self.model,
                "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": null}]
            });
            write_chunk(stream, &format!("data: {}\n\n", serde_json::to_string(&chunk)?))?;
        }
        Ok(())
    }

    fn send_reasoning(&mut self, text: &str) -> Result<()> {
        if text.is_empty() {
            return Ok(());
        }
        self.reasoning.push_str(text);
        if self.stream.is_some() {
            let chunk = json!({
                "id": self.id,
                "object": "chat.completion.chunk",
                "created": self.created,
                "model": self.model,
                "choices": [{"index": 0, "delta": {"reasoning_content": text}, "finish_reason": null}]
            });
            let payload = format!("data: {}\n\n", serde_json::to_string(&chunk)?);
            write_chunk(self.stream.as_deref_mut().unwrap(), &payload)?;
        }
        Ok(())
    }

    fn send_content(&mut self, text: &str) -> Result<()> {
        if text.is_empty() {
            return Ok(());
        }
        self.content.push_str(text);
        if self.stream.is_some() {
            let chunk = json!({
                "id": self.id,
                "object": "chat.completion.chunk",
                "created": self.created,
                "model": self.model,
                "choices": [{"index": 0, "delta": {"content": text}, "finish_reason": null}]
            });
            let payload = format!("data: {}\n\n", serde_json::to_string(&chunk)?);
            write_chunk(self.stream.as_deref_mut().unwrap(), &payload)?;
        }
        Ok(())
    }

    fn finish_stream(&mut self, finish_reason: &str) -> Result<()> {
        if let Some(stream) = self.stream.as_deref_mut() {
            let chunk = json!({
                "id": self.id,
                "object": "chat.completion.chunk",
                "created": self.created,
                "model": self.model,
                "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}]
            });
            write_chunk(stream, &format!("data: {}\n\n", serde_json::to_string(&chunk)?))?;
            write_chunk(stream, "data: [DONE]\n\n")?;
            write_chunk_end(stream)?;
        }
        Ok(())
    }
}

struct TextSplitter {
    thinking: bool,
    pending: String,
    stops: Vec<String>,
    max_stop: usize,
    stopped: bool,
}

fn safe_hold(s: &str, hold_chars: usize) -> usize {
    if hold_chars == 0 {
        return s.len();
    }
    let total = s.chars().count();
    if total <= hold_chars {
        return 0;
    }
    let cut_chars = total - hold_chars;
    s.char_indices()
        .nth(cut_chars)
        .map(|(i, _)| i)
        .unwrap_or(s.len())
}

impl TextSplitter {
    fn new(thinking: bool, stops: Vec<String>) -> Self {
        let max_stop = stops.iter().map(|s| s.chars().count()).max().unwrap_or(0);
        Self {
            thinking,
            pending: String::new(),
            stops,
            max_stop,
            stopped: false,
        }
    }

    fn find_stop(&self) -> Option<usize> {
        let mut best: Option<usize> = None;
        for stop in &self.stops {
            if let Some(idx) = self.pending.find(stop.as_str()) {
                best = Some(best.map(|b| b.min(idx)).unwrap_or(idx));
            }
        }
        best
    }

    fn feed(&mut self, chunk: &str, emit: &mut Emitter) -> Result<()> {
        if self.stopped {
            return Ok(());
        }
        self.pending.push_str(chunk);
        if !self.stops.is_empty() {
            if let Some(cut) = self.find_stop() {
                self.pending.truncate(cut);
                self.stopped = true;
            }
        }
        loop {
            if self.thinking {
                if let Some(idx) = self.pending.find("</think>") {
                    let r = self.pending[..idx].to_string();
                    if !r.is_empty() {
                        emit.send_reasoning(&r)?;
                    }
                    let rest = self.pending[idx + "</think>".len()..]
                        .trim_start_matches(['\n', '\r'])
                        .to_string();
                    self.pending = rest;
                    self.thinking = false;
                    continue;
                }
                let hold = if self.stopped { 0 } else { "</think>".len() - 1 };
                let emit_len = safe_hold(&self.pending, hold);
                if emit_len > 0 {
                    let s: String = self.pending.drain(..emit_len).collect();
                    emit.send_reasoning(&s)?;
                }
                return Ok(());
            } else {
                let hold = if self.stopped {
                    0
                } else {
                    self.max_stop.saturating_sub(1)
                };
                let emit_len = safe_hold(&self.pending, hold);
                if emit_len > 0 {
                    let s: String = self.pending.drain(..emit_len).collect();
                    emit.send_content(&s)?;
                }
                return Ok(());
            }
        }
    }

    fn finish(&mut self, emit: &mut Emitter) -> Result<()> {
        if !self.stopped && !self.stops.is_empty() {
            if let Some(cut) = self.find_stop() {
                self.pending.truncate(cut);
                self.stopped = true;
            }
        }
        if self.pending.is_empty() {
            return Ok(());
        }
        let rest = std::mem::take(&mut self.pending);
        if self.thinking {
            emit.send_reasoning(&rest)?;
        } else {
            emit.send_content(&rest)?;
        }
        Ok(())
    }
}

struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407) | 1)
    }

    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    fn next_f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) / ((1u64 << 24) as f32)
    }
}

fn sample_token(logits: &[f32], p: &GenParams, rng: &mut Rng) -> u32 {
    if p.temperature <= 0.0 || p.top_k == 1 {
        return argmax(logits);
    }
    let temp = p.temperature.max(1e-4) as f32;
    let mut scored: Vec<(f32, u32)> = logits
        .iter()
        .enumerate()
        .map(|(i, &v)| (if v.is_finite() { v / temp } else { f32::NEG_INFINITY }, i as u32))
        .collect();
    let k = p.top_k.max(1).min(scored.len());
    if k < scored.len() {
        scored.select_nth_unstable_by(k - 1, |a, b| {
            b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal)
        });
        scored.truncate(k);
    }
    scored.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
    let max = scored[0].0;
    let mut probs: Vec<f32> = scored.iter().map(|(s, _)| (s - max).exp()).collect();
    let sum: f32 = probs.iter().sum();
    for pr in probs.iter_mut() {
        *pr /= sum.max(1e-9);
    }
    let top_p = p.top_p.clamp(1e-4, 1.0);
    let mut cum = 0.0f32;
    let mut keep = probs.len();
    for (i, &pr) in probs.iter().enumerate() {
        cum += pr;
        if cum >= top_p {
            keep = i + 1;
            break;
        }
    }
    let renorm: f32 = probs[..keep].iter().sum();
    let r = rng.next_f32() * renorm.max(1e-9);
    let mut acc = 0.0f32;
    for i in 0..keep {
        acc += probs[i];
        if r <= acc {
            return scored[i].1;
        }
    }
    scored[keep - 1].1
}

fn push_utf8(carry: &mut Vec<u8>, bytes: &[u8]) -> String {
    carry.extend_from_slice(bytes);
    let mut out = String::new();
    loop {
        match std::str::from_utf8(carry) {
            Ok(s) => {
                out.push_str(s);
                carry.clear();
                break;
            }
            Err(e) => {
                let valid = e.valid_up_to();
                if valid > 0 {
                    let prefix = std::str::from_utf8(&carry[..valid]).unwrap();
                    out.push_str(prefix);
                }
                match e.error_len() {
                    Some(bad) => {
                        out.push('\u{FFFD}');
                        carry.drain(..valid + bad);
                    }
                    None => {
                        if valid > 0 {
                            carry.drain(..valid);
                        }
                        break;
                    }
                }
            }
        }
    }
    out
}
