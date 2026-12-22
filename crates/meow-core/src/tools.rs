//! Agent tools for MeowAI.
//!
//! Built-in tools let a local model search the web, read pages through a real
//! headless Chrome, open links, read/write files under the user's home and
//! (explicitly opt-in) run shell commands. Stdio MCP servers registered as
//! extensions are spawned on demand and their tools are merged into the tool
//! list exposed to the model.
//!
//! Every tool is individually toggleable in the Extensions page (each builtin
//! is stored as an extension row with source = "builtin"). Dangerous tools
//! (shell, write_file) are disabled by default and must be enabled by the user.

use anyhow::{anyhow, bail, Context, Result};
use futures_util::StreamExt;
use parking_lot::Mutex;
use regex::Regex;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::HashMap;
use std::path::{Component, Path, PathBuf};
use std::process::Stdio;
use std::sync::OnceLock;
use std::time::Duration;
use tokio::io::{AsyncBufRead, AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::process::Command;

use crate::config::Config;
use crate::db::{now_secs, Db, Extension};

const UA: &str = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0 Safari/537.36 MeowAI/0.1";
const MAX_FETCH_CHARS: usize = 12_000;
const MAX_FILE_CHARS: usize = 16_000;
const MAX_TOOL_CHARS: usize = 20_000;

// ---- builtin definitions ------------------------------------------------

pub struct BuiltinDef {
    pub id: &'static str,
    pub name: &'static str,
    pub title: &'static str,
    pub description: &'static str,
    pub group: &'static str,
    pub default_enabled: bool,
    pub parameters: fn() -> Value,
}

fn obj(props: Value, required: &[&str]) -> Value {
    let mut v = json!({ "type": "object", "properties": props });
    if !required.is_empty() {
        v["required"] = json!(required);
    }
    v
}

pub fn builtin_defs() -> Vec<BuiltinDef> {
    vec![
        BuiltinDef {
            id: "builtin.web_search",
            name: "web_search",
            title: "Web search",
            description: "Search the public web and return ranked titles, URLs and snippets. General queries use DuckDuckGo (POST HTML, clean direct URLs) with Bing RSS fallback; current-events/news queries use Google News RSS (world + top-stories feeds merged for broad asks, up to 100 items) merged with on-topic Bing publisher links; optional SearXNG fallback. Uses TinyFish TinySearch when TINYFISH_API_KEY is configured. Use this for current events, prices, releases and documentation lookups — anything that needs fresh internet information.",
            group: "Internet",
            default_enabled: true,
            parameters: || {
                obj(
                    json!({
                        "query": { "type": "string", "description": "Search query, e.g. 'Qwen4 35B uncensored GGUF'" },
                        "maxResults": { "type": "integer", "minimum": 1, "maximum": 100, "description": "How many results to return (default 8, max 100). For list asks like 'top 100 news', pass the requested count (up to 100)." }
                    }),
                    &["query"],
                )
            },
        },
        BuiltinDef {
            id: "builtin.web_fetch",
            name: "web_fetch",
            title: "Web fetch",
            description: "Download a web page over HTTP(S) and return its readable text (HTML stripped). Use after web_search, or when the user gives a URL to read.",
            group: "Internet",
            default_enabled: true,
            parameters: || obj(json!({ "url": { "type": "string", "description": "Absolute http:// or https:// URL" } }), &["url"]),
        },
        BuiltinDef {
            id: "builtin.browser",
            name: "browser",
            title: "Browser (Chrome headless)",
            description: "Open a page in a real headless Chrome browser, execute its JavaScript and return the rendered page text (action='read'), rendered HTML (action='html'), or save a PNG screenshot inside the MeowAI home (action='screenshot').",
            group: "Browser",
            default_enabled: true,
            parameters: || {
                obj(
                    json!({
                        "url": { "type": "string", "description": "Absolute http:// or https:// URL to open" },
                        "action": { "type": "string", "enum": ["read", "html", "screenshot"], "description": "read = rendered text (default), html = rendered DOM, screenshot = PNG file path" }
                    }),
                    &["url"],
                )
            },
        },
        BuiltinDef {
            id: "builtin.browser_open",
            name: "browser_open",
            title: "Open link in your browser",
            description: "Open a URL in the computer's default web browser (e.g. to show the user a page you found or built).",
            group: "Browser",
            default_enabled: true,
            parameters: || obj(json!({ "url": { "type": "string", "description": "Absolute http:// or https:// URL" } }), &["url"]),
        },
        BuiltinDef {
            id: "builtin.read_file",
            name: "read_file",
            title: "Read file",
            description: "Read a UTF-8 text file on this computer (home folder and below only). Relative paths resolve against your home folder.",
            group: "Computer",
            default_enabled: true,
            parameters: || obj(json!({ "path": { "type": "string", "description": "File path, absolute or relative to your home folder" } }), &["path"]),
        },
        BuiltinDef {
            id: "builtin.list_dir",
            name: "list_dir",
            title: "List folder",
            description: "List files and folders inside a directory on this computer (home folder and below only).",
            group: "Computer",
            default_enabled: true,
            parameters: || obj(json!({ "path": { "type": "string", "description": "Directory path (defaults to your home folder)" } }), &[]),
        },
        BuiltinDef {
            id: "builtin.write_file",
            name: "write_file",
            title: "Write file",
            description: "Create or overwrite a text file on this computer (home folder and below only; sensitive folders like ~/.ssh are blocked). Off by default — enable in Extensions when you want the model to edit files.",
            group: "Computer",
            default_enabled: false,
            parameters: || {
                obj(
                    json!({
                        "path": { "type": "string", "description": "File path, absolute or relative to your home folder" },
                        "content": { "type": "string", "description": "Full text content to write" }
                    }),
                    &["path", "content"],
                )
            },
        },
        BuiltinDef {
            id: "builtin.run_command",
            name: "run_command",
            title: "Run shell command",
            description: "Run a shell command on this computer (/bin/sh -c) with a timeout and return stdout, stderr and exit code. Powerful — disabled by default; enable in Extensions to let the model work on the computer itself.",
            group: "Computer",
            default_enabled: false,
            parameters: || {
                obj(
                    json!({
                        "command": { "type": "string", "description": "Shell command to run" },
                        "timeoutSeconds": { "type": "integer", "minimum": 1, "maximum": 60, "description": "Timeout in seconds (default 20, max 60)" }
                    }),
                    &["command"],
                )
            },
        },
    ]
}

fn builtin_by_id(id: &str) -> Option<BuiltinDef> {
    builtin_defs().into_iter().find(|d| d.id == id)
}

// ---- listing / registration ---------------------------------------------

#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ToolListing {
    pub name: String,
    pub title: String,
    pub description: String,
    pub parameters: Value,
    /// "builtin" | "mcp"
    pub kind: String,
    pub server: Option<String>,
    pub extension_id: String,
    pub group: String,
}

/// Make sure every builtin tool has a row in the extensions table so the user
/// can toggle it in the UI. Existing rows are left untouched (keeps toggles).
pub fn ensure_builtins(db: &Db) -> Result<usize> {
    let now = now_secs();
    let mut created = 0;
    for def in builtin_defs() {
        if db.get_extension(def.id)?.is_none() {
            let ext = Extension {
                id: def.id.to_string(),
                kind: "tool".to_string(),
                name: def.title.to_string(),
                description: def.description.to_string(),
                config: json!({ "tool": def.name, "group": def.group, "builtin": true }),
                enabled: def.default_enabled,
                source: "builtin".to_string(),
                version: Some(crate::VERSION.to_string()),
                installed_at: now,
                updated_at: now,
            };
            db.save_extension(&ext)?;
            created += 1;
        }
    }
    Ok(created)
}

/// All currently enabled tools: builtin + tools discovered from enabled MCP servers.
pub async fn all_tools(db: &Db) -> Vec<ToolListing> {
    if let Err(e) = ensure_builtins(db) {
        tracing::warn!("could not register builtin tools: {e:#}");
    }
    let exts = db.list_extensions().unwrap_or_default();
    let mut out = Vec::new();
    for def in builtin_defs() {
        let enabled = exts
            .iter()
            .find(|e| e.id == def.id)
            .map(|e| e.enabled)
            .unwrap_or(def.default_enabled);
        if enabled {
            out.push(ToolListing {
                name: def.name.to_string(),
                title: def.title.to_string(),
                description: def.description.to_string(),
                parameters: (def.parameters)(),
                kind: "builtin".to_string(),
                server: None,
                extension_id: def.id.to_string(),
                group: def.group.to_string(),
            });
        }
    }
    for ext in exts.iter().filter(|e| e.kind == "mcp" && e.enabled) {
        match list_mcp_tools(ext).await {
            Ok(tools) => {
                for t in tools {
                    out.push(ToolListing {
                        name: mcp_function_name(&ext.name, &t.name),
                        title: t.name.clone(),
                        description: format!("[MCP: {}] {}", ext.name, t.description),
                        parameters: t.input_schema.clone(),
                        kind: "mcp".to_string(),
                        server: Some(ext.name.clone()),
                        extension_id: ext.id.clone(),
                        group: "MCP".to_string(),
                    });
                }
            }
            Err(e) => {
                tracing::warn!("MCP server '{}' is unavailable: {e:#}", ext.name);
            }
        }
    }
    out
}

// ---- execution ----------------------------------------------------------

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ToolCall {
    pub name: String,
    #[serde(default)]
    pub arguments: Value,
}

pub async fn execute_tool(cfg: &Config, db: &Db, name: &str, arguments: Value) -> Result<Value> {
    let args: Value = match arguments {
        Value::String(s) if !s.trim().is_empty() => serde_json::from_str(&s).unwrap_or(json!({})),
        Value::Null => json!({}),
        other => other,
    };
    let name = name.trim();
    if name.is_empty() {
        bail!("tool name is empty");
    }
    if name.starts_with("mcp__") {
        return execute_mcp_tool(db, name, args).await;
    }
    let def = builtin_defs()
        .into_iter()
        .find(|d| d.name == name)
        .ok_or_else(|| anyhow!("unknown tool '{}'", name))?;
    let enabled = db
        .get_extension(def.id)?
        .map(|e| e.enabled)
        .unwrap_or(def.default_enabled);
    if !enabled {
        bail!(
            "The '{}' tool is currently disabled. Enable it in the Extensions page (or ask the user to).",
            def.title
        );
    }
    match def.id {
        "builtin.web_search" => {
            let q = args.get("query").and_then(|v| v.as_str()).unwrap_or("").trim();
            let max = args
                .get("maxResults")
                .and_then(|v| v.as_u64())
                .unwrap_or(8)
                .clamp(1, MAX_SEARCH_RESULTS as u64) as usize;
            web_search(q, max).await
        }
        "builtin.web_fetch" => web_fetch(args.get("url").and_then(|v| v.as_str()).unwrap_or("")).await,
        "builtin.browser" => {
            let url = args.get("url").and_then(|v| v.as_str()).unwrap_or("");
            let action = args.get("action").and_then(|v| v.as_str()).unwrap_or("read");
            browser(cfg, url, action).await
        }
        "builtin.browser_open" => browser_open(args.get("url").and_then(|v| v.as_str()).unwrap_or("")).await,
        "builtin.read_file" => read_file(args.get("path").and_then(|v| v.as_str()).unwrap_or("")),
        "builtin.list_dir" => list_dir(args.get("path").and_then(|v| v.as_str()).unwrap_or("")),
        "builtin.write_file" => write_file(
            args.get("path").and_then(|v| v.as_str()).unwrap_or(""),
            args.get("content").and_then(|v| v.as_str()).unwrap_or(""),
        ),
        "builtin.run_command" => {
            let cmd = args.get("command").and_then(|v| v.as_str()).unwrap_or("").trim();
            let timeout = args.get("timeoutSeconds").and_then(|v| v.as_u64()).unwrap_or(20).clamp(1, 60);
            run_command(cmd, timeout).await
        }
        other => bail!("tool '{}' is not implemented", other),
    }
}

// ---- HTTP helper --------------------------------------------------------

fn http_client() -> Result<reqwest::Client> {
    reqwest::Client::builder()
        .timeout(Duration::from_secs(25))
        .connect_timeout(Duration::from_secs(10))
        .redirect(reqwest::redirect::Policy::limited(8))
        .user_agent(UA)
        .build()
        .context("could not create HTTP client")
}

fn normalize_url(input: &str) -> Result<String> {
    let raw = input.trim();
    if raw.is_empty() {
        bail!("url is required");
    }
    if !raw.starts_with("http://") && !raw.starts_with("https://") {
        bail!("url must start with http:// or https:// (got '{}')", raw);
    }
    Ok(raw.to_string())
}

// ---- web_search ---------------------------------------------------------

const MAX_SEARCH_RESULTS: usize = 100;

fn html_decode(s: &str) -> String {
    let mut out = s
        .replace("&amp;", "&")
        .replace("&quot;", "\"")
        .replace("&#x27;", "'")
        .replace("&#39;", "'")
        .replace("&apos;", "'")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&nbsp;", " ")
        .replace("&#x2F;", "/")
        .replace("&#47;", "/");
    if let Ok(re) = Regex::new(r"&#(x?[0-9A-Fa-f]+);") {
        out = re
            .replace_all(&out, |c: &regex::Captures| {
                let raw = c.get(1).map(|m| m.as_str()).unwrap_or("");
                let code = if let Some(hex) = raw.strip_prefix('x').or_else(|| raw.strip_prefix('X')) {
                    u32::from_str_radix(hex, 16).ok()
                } else {
                    raw.parse::<u32>().ok()
                };
                code.and_then(char::from_u32).map(|ch| ch.to_string()).unwrap_or_default()
            })
            .into_owned();
    }
    out
}

fn strip_tags(html: &str) -> String {
    let mut s = html.to_string();
    for pat in [
        r"(?is)<script[^>]*>.*?</script>",
        r"(?is)<style[^>]*>.*?</style>",
        r"(?is)<noscript[^>]*>.*?</noscript>",
        r"(?is)<svg[^>]*>.*?</svg>",
        r"(?is)<template[^>]*>.*?</template>",
    ] {
        if let Ok(re) = Regex::new(pat) {
            s = re.replace_all(&s, " ").into_owned();
        }
    }
    if let Ok(re) = Regex::new(r"(?s)<[^>]+>") {
        s = re.replace_all(&s, " ").into_owned();
    }
    let decoded = html_decode(&s);
    if let Ok(ws) = Regex::new(r"\s+") {
        ws.replace_all(&decoded, " ").trim().to_string()
    } else {
        decoded.trim().to_string()
    }
}

fn truncate_chars(s: &str, max: usize) -> (String, bool) {
    let count = s.chars().count();
    if count <= max {
        (s.to_string(), false)
    } else {
        (s.chars().take(max).collect(), true)
    }
}

fn decode_redirect(href: &str) -> String {
    let href = html_decode(href.trim());
    let url = if let Some(rest) = href.strip_prefix("//") {
        format!("https://{}", rest)
    } else {
        href.clone()
    };
    if let Some(pos) = url.find("uddg=") {
        let after = &url[pos + 5..];
        let enc = after.split('&').next().unwrap_or(after);
        if let Ok(dec) = urlencoding::decode(enc) {
            return dec.into_owned();
        }
    }
    if url.starts_with('/') {
        format!("https://duckduckgo.com{}", url)
    } else {
        url
    }
}

fn search_timeout() -> Duration {
    let secs = std::env::var("MEOWAI_SEARCH_TIMEOUT_SECS")
        .ok()
        .and_then(|v| v.parse::<u64>().ok())
        .unwrap_or(8)
        .clamp(3, 25);
    Duration::from_secs(secs)
}

/// Strip HTML/CDATA/entities and collapse whitespace for a readable snippet.
fn clean_text(text: &str, max: usize) -> String {
    let no_cdata = text.replace("<![CDATA[", " ").replace("]]>", " ");
    let decoded = html_decode(&no_cdata);
    let stripped = strip_tags(&decoded);
    truncate_chars(stripped.trim(), max).0
}

fn snippet_field(text: &str, max: usize) -> Value {
    let clean = clean_text(text, max);
    if clean.is_empty() {
        Value::Null
    } else {
        Value::String(clean)
    }
}

// -- provider: Google News RSS (reliable keyless headlines for news asks) ---

/// True when the query is asking about current events / news.
fn news_intent(query: &str) -> bool {
    let q = query.to_lowercase();
    const STRONG: &[&str] = &[
        "news",
        "headline",
        "headlines",
        "breaking",
        "top stories",
        "current events",
        "what's happening",
        "whats happening",
        "what is happening",
        "what's going on",
        "whats going on",
        "what is going on",
        "world events",
        "current affairs",
    ];
    if STRONG.iter().any(|k| q.contains(k)) {
        return true;
    }
    let fresh = ["latest", "today", "tonight", "this week", "current", "right now", "just happened"];
    let subject = ["world", "global", "top ", "happening", "going on", "events", "stories"];
    fresh.iter().any(|k| q.contains(k)) && subject.iter().any(|k| q.contains(k))
}

/// Generic asks like "top world news today" map to Google News topic feeds;
/// specific asks ("latest AI release news") use the search feed with a date window.
fn is_generic_news_query(query: &str) -> bool {
    let l = query.to_lowercase();
    const GENERIC: &[&str] = &[
        "world news",
        "global news",
        "international news",
        "top news",
        "latest news",
        "breaking news",
        "news today",
        "today's news",
        "todays news",
        "top stories",
        "top headlines",
        "latest headlines",
        "world headlines",
        "news headlines",
        "headlines today",
        "current news",
        "news worldwide",
        "headlines worldwide",
        "all over the world",
        "around the world",
        "what's going on",
        "whats going on",
        "what is going on",
        "current events",
        "happening today",
        "happening now",
    ];
    GENERIC.iter().any(|t| l.contains(t))
}

fn google_news_feed_urls(query: &str) -> Vec<String> {
    if is_generic_news_query(query) {
        let l = query.to_lowercase();
        let world = ["world", "global", "international", "worldwide", "all over", "around the"]
            .iter()
            .any(|k| l.contains(k));
        let world_url = "https://news.google.com/rss/headlines/section/topic/WORLD?hl=en-US&gl=US&ceid=US:en";
        let top_url = "https://news.google.com/rss?hl=en-US&gl=US&ceid=US:en";
        // Merge both feeds so broad asks ("top 100 news") can fill a large list.
        // Order puts the most relevant feed first (WORLD for world/global asks).
        if world {
            vec![world_url.to_string(), top_url.to_string()]
        } else {
            vec![top_url.to_string(), world_url.to_string()]
        }
    } else {
        let q = format!("{} when:2d", query.trim());
        vec![format!(
            "https://news.google.com/rss/search?q={}&hl=en-US&gl=US&ceid=US:en",
            urlencoding::encode(&q)
        )]
    }
}

fn parse_google_news_rss(xml: &str, max: usize) -> Vec<Value> {
    let mut out = Vec::new();
    if max == 0 {
        return out;
    }
    let Ok(item_re) = Regex::new(r"(?is)<item\b[^>]*>(.*?)</item>") else {
        return out;
    };
    let tag_re = |name: &str| Regex::new(&format!(r"(?is)<{name}\b[^>]*>(.*?)</{name}>")).ok();
    let title_re = tag_re("title");
    let link_re = tag_re("link");
    let source_re = tag_re("source");
    for caps in item_re.captures_iter(xml) {
        let block = &caps[1];
        let raw_title = title_re
            .as_ref()
            .and_then(|re| re.captures(block))
            .map(|c| clean_text(&c[1], 240))
            .unwrap_or_default();
        let link = link_re
            .as_ref()
            .and_then(|re| re.captures(block))
            .map(|c| html_decode(c[1].trim()))
            .unwrap_or_default();
        if raw_title.is_empty() || !link.starts_with("https://news.google.com/") {
            continue;
        }
        let source = source_re
            .as_ref()
            .and_then(|re| re.captures(block))
            .map(|c| clean_text(&c[1], 60))
            .unwrap_or_default();
        // Google titles usually end with " - Publisher"; drop the redundant tail.
        let mut title = raw_title;
        if !source.is_empty() {
            let suffix = format!(" - {}", source);
            if title.ends_with(&suffix) {
                title.truncate(title.len() - suffix.len());
            }
        }
        let title = title.trim();
        if title.is_empty() {
            continue;
        }
        // Keep Google News items compact: redirect URLs are not fetchable and
        // are intentionally omitted so 100-item lists fit in the context window.
        let mut obj = json!({ "title": title, "via": "google_news" });
        if !source.is_empty() {
            obj["source"] = Value::String(source);
        }
        out.push(obj);
        if out.len() >= max {
            break;
        }
    }
    out
}

async fn google_news_fetch(client: &reqwest::Client, url: &str, max: usize) -> Result<Vec<Value>> {
    let resp = client
        .get(url)
        .header(reqwest::header::ACCEPT_LANGUAGE, "en-US,en;q=0.9")
        .timeout(search_timeout())
        .send()
        .await
        .context("Google News RSS request failed")?;
    let status = resp.status();
    if !status.is_success() {
        bail!("Google News RSS HTTP {}", status.as_u16());
    }
    let xml = resp.text().await.context("could not read Google News RSS")?;
    Ok(parse_google_news_rss(&xml, max))
}

async fn google_news_search(
    client: &reqwest::Client,
    query: &str,
    max: usize,
) -> Result<Vec<Value>> {
    let urls = google_news_feed_urls(query);
    let futs = urls
        .iter()
        .map(|url| google_news_fetch(client, url, max));
    let fetched = futures_util::future::join_all(futs).await;
    let mut out: Vec<Value> = Vec::new();
    let mut errors: Vec<String> = Vec::new();
    for res in fetched {
        match res {
            Ok(items) => {
                for it in items {
                    if out.len() >= max {
                        break;
                    }
                    let title = it
                        .get("title")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .trim()
                        .to_lowercase();
                    if title.is_empty()
                        || out.iter().any(|v| {
                            v.get("title")
                                .and_then(Value::as_str)
                                .map(|t| t.trim().to_lowercase() == title)
                                .unwrap_or(false)
                        })
                    {
                        continue;
                    }
                    out.push(it);
                }
            }
            Err(e) => errors.push(e.to_string()),
        }
    }
    if out.is_empty() && !errors.is_empty() {
        bail!("{}", errors.join("; "));
    }
    Ok(out)
}

// -- provider: Bing RSS (fast, keyless, clean XML) ------------------------

fn parse_bing_rss(xml: &str, max: usize) -> Vec<Value> {
    let mut out = Vec::new();
    let Ok(item_re) = Regex::new(r"(?is)<item\b[^>]*>(.*?)</item>") else {
        return out;
    };
    let tag = |block: &str, name: &str| -> String {
        let pat = format!(r"(?is)<{name}\b[^>]*>(.*?)</{name}>");
        Regex::new(&pat)
            .ok()
            .and_then(|re| re.captures(block).map(|c| c[1].to_string()))
            .unwrap_or_default()
    };
    for caps in item_re.captures_iter(xml) {
        let block = &caps[1];
        let title = clean_text(&tag(block, "title"), 220);
        let url = html_decode(tag(block, "link").trim());
        if title.is_empty() || !(url.starts_with("http://") || url.starts_with("https://")) {
            continue;
        }
        let snippet = snippet_field(&tag(block, "description"), 360);
        let mut obj = json!({ "title": title, "url": url, "snippet": snippet });
        let date = clean_text(&tag(block, "pubDate"), 48);
        if !date.is_empty() {
            obj["date"] = Value::String(date);
        }
        out.push(obj);
        if out.len() >= max {
            break;
        }
    }
    out
}

async fn bing_rss_search(client: &reqwest::Client, query: &str, max: usize) -> Result<Vec<Value>> {
    let count = max.clamp(1, 50).to_string();
    let resp = client
        .get("https://www.bing.com/search")
        .query(&[
            ("q", query),
            ("format", "rss"),
            ("count", count.as_str()),
            ("mkt", "en-US"),
        ])
        .header(reqwest::header::ACCEPT_LANGUAGE, "en-US,en;q=0.9")
        .timeout(search_timeout())
        .send()
        .await
        .context("Bing RSS request failed")?;
    let status = resp.status();
    if !status.is_success() {
        bail!("Bing RSS HTTP {}", status.as_u16());
    }
    let xml = resp.text().await.context("could not read Bing RSS")?;
    Ok(parse_bing_rss(&xml, max))
}

// -- provider: TinyFish TinySearch (structured JSON API, key optional) ----

fn parse_tinyfish(body: &Value, max: usize) -> Vec<Value> {
    let mut out = Vec::new();
    let Some(arr) = body.get("results").and_then(|v| v.as_array()) else {
        return out;
    };
    for r in arr {
        let title = r.get("title").and_then(|v| v.as_str()).unwrap_or("").trim().to_string();
        let url = r.get("url").and_then(|v| v.as_str()).unwrap_or("").trim().to_string();
        if title.is_empty() || !(url.starts_with("http://") || url.starts_with("https://")) {
            continue;
        }
        let mut obj = json!({
            "title": truncate_chars(&title, 220).0,
            "url": url,
            "snippet": r.get("snippet").and_then(|v| v.as_str()).map(|s| snippet_field(s, 360)).unwrap_or(Value::Null),
        });
        if let Some(src) = r
            .get("publisher")
            .and_then(|v| v.as_str())
            .or_else(|| r.get("site_name").and_then(|v| v.as_str()))
        {
            obj["source"] = Value::String(src.to_string());
        }
        if let Some(d) = r.get("date").and_then(|v| v.as_str()) {
            obj["date"] = Value::String(d.to_string());
        }
        out.push(obj);
        if out.len() >= max {
            break;
        }
    }
    out
}

async fn tinyfish_search(client: &reqwest::Client, query: &str, max: usize, key: &str) -> Result<Vec<Value>> {
    let location = std::env::var("MEOWAI_SEARCH_LOCATION").unwrap_or_else(|_| "US".to_string());
    let params = [
        ("query", query),
        ("location", location.as_str()),
        ("language", "en"),
        ("page", "0"),
    ];
    let resp = client
        .get("https://api.search.tinyfish.ai")
        .query(&params)
        .header("X-API-Key", key)
        .timeout(search_timeout())
        .send()
        .await
        .context("TinyFish request failed")?;
    let status = resp.status();
    let text = resp.text().await.unwrap_or_default();
    if !status.is_success() {
        let detail = serde_json::from_str::<Value>(&text)
            .ok()
            .and_then(|v| {
                v.get("message")
                    .or_else(|| v.get("error"))
                    .and_then(|e| e.as_str().map(|s| s.to_string()))
            })
            .unwrap_or_else(|| text.chars().take(120).collect());
        bail!("TinyFish HTTP {}: {}", status.as_u16(), detail);
    }
    let body: Value = serde_json::from_str(&text).context("TinyFish returned invalid JSON")?;
    Ok(parse_tinyfish(&body, max))
}

// -- provider: DuckDuckGo HTML (POST; reliable, returns direct URLs) --------

fn parse_ddg_html(html: &str, max: usize) -> Vec<Value> {
    let Ok(tag_re) = Regex::new(r#"(?is)<a\b([^>]*)>(.*?)</a>"#) else {
        return Vec::new();
    };
    let Ok(attr_re) = Regex::new(r#"(?i)([a-z0-9_-]+)\s*=\s*"([^"]*)""#) else {
        return Vec::new();
    };
    let mut results: Vec<Value> = Vec::new();
    for caps in tag_re.captures_iter(html) {
        let attrs = &caps[1];
        let inner = &caps[2];
        let mut class = String::new();
        let mut href = String::new();
        for a in attr_re.captures_iter(attrs) {
            let k = a[1].to_ascii_lowercase();
            if k == "class" {
                class = a[2].to_string();
            } else if k == "href" {
                href = a[2].to_string();
            }
        }
        if !class.split_whitespace().any(|c| c == "result__a") || href.is_empty() {
            continue;
        }
        let title = strip_tags(inner);
        if title.is_empty() {
            continue;
        }
        results.push(json!({ "title": truncate_chars(&title, 220).0, "url": decode_redirect(&href), "snippet": Value::Null }));
        if results.len() >= max {
            break;
        }
    }
    if let Ok(snippet_re) = Regex::new(r#"(?is)class="[^"]*result__snippet[^"]*"[^>]*>(.*?)</(?:a|div|span)>"#) {
        for (i, caps) in snippet_re.captures_iter(html).enumerate() {
            if i >= results.len() {
                break;
            }
            let text = strip_tags(&caps[1]);
            if !text.is_empty() {
                results[i]["snippet"] = snippet_field(&text, 320);
            }
        }
    }
    results
}

fn parse_ddg_lite(html: &str, max: usize) -> Vec<Value> {
    let Ok(tag_re) = Regex::new(r#"(?is)<a\b([^>]*)>(.*?)</a>"#) else {
        return Vec::new();
    };
    let Ok(attr_re) = Regex::new(r#"(?i)([a-z0-9_-]+)\s*=\s*"([^"]*)""#) else {
        return Vec::new();
    };
    let mut results: Vec<Value> = Vec::new();
    for caps in tag_re.captures_iter(html) {
        let attrs = &caps[1];
        let inner = &caps[2];
        if !attrs.to_ascii_lowercase().contains("result-link") {
            continue;
        }
        let mut href = String::new();
        for a in attr_re.captures_iter(attrs) {
            if a[1].eq_ignore_ascii_case("href") {
                href = a[2].to_string();
            }
        }
        let title = strip_tags(inner);
        if href.is_empty() || title.is_empty() {
            continue;
        }
        results.push(json!({ "title": truncate_chars(&title, 220).0, "url": decode_redirect(&href), "snippet": Value::Null }));
        if results.len() >= max {
            break;
        }
    }
    if let Ok(snip_re) = Regex::new(r#"(?is)class="result-snippet"[^>]*>(.*?)</td>"#) {
        for (i, caps) in snip_re.captures_iter(html).enumerate() {
            if i >= results.len() {
                break;
            }
            let text = strip_tags(&caps[1]);
            if !text.is_empty() {
                results[i]["snippet"] = snippet_field(&text, 320);
            }
        }
    }
    results
}

async fn ddg_post(client: &reqwest::Client, url: &str, q: &str, _max: usize) -> Result<String> {
    let resp = client
        .post(url)
        .header(reqwest::header::ACCEPT_LANGUAGE, "en-US,en;q=0.9")
        .header(reqwest::header::REFERER, "https://html.duckduckgo.com/")
        .header(reqwest::header::CONTENT_TYPE, "application/x-www-form-urlencoded")
        .body(format!("q={}&kl=us-en", urlencoding::encode(q)))
        .timeout(search_timeout())
        .send()
        .await
        .context("could not reach DuckDuckGo")?;
    let status = resp.status();
    if !status.is_success() {
        bail!("DuckDuckGo HTTP {}", status.as_u16());
    }
    resp.text().await.context("could not read DuckDuckGo results")
}

async fn ddg_search(client: &reqwest::Client, q: &str, max: usize) -> Result<Vec<Value>> {
    // POST (not GET) to html.duckduckgo.com/html/ — GET is challenged with HTTP
    // 202, while the same form POST returns clean HTML results and direct URLs.
    let html = ddg_post(client, "https://html.duckduckgo.com/html/", q, max).await?;
    let mut results = parse_ddg_html(&html, max);
    if results.is_empty() {
        if let Ok(lite) = ddg_post(client, "https://lite.duckduckgo.com/lite/", q, max).await {
            results = parse_ddg_lite(&lite, max);
        }
    }
    Ok(results)
}

// -- provider: self-hosted SearXNG JSON API (optional) ---------------------

fn parse_searx(body: &Value, max: usize) -> Vec<Value> {
    let mut out = Vec::new();
    let Some(arr) = body.get("results").and_then(|v| v.as_array()) else {
        return out;
    };
    for r in arr {
        let title = r.get("title").and_then(|v| v.as_str()).unwrap_or("").trim();
        let url = r.get("url").and_then(|v| v.as_str()).unwrap_or("").trim();
        if title.is_empty() || !(url.starts_with("http://") || url.starts_with("https://")) {
            continue;
        }
        let snippet = r
            .get("content")
            .or_else(|| r.get("snippet"))
            .and_then(|v| v.as_str())
            .map(|s| snippet_field(s, 360))
            .unwrap_or(Value::Null);
        out.push(json!({ "title": truncate_chars(title, 220).0, "url": url, "snippet": snippet }));
        if out.len() >= max {
            break;
        }
    }
    out
}

async fn searx_search(client: &reqwest::Client, base: &str, q: &str, max: usize) -> Result<Vec<Value>> {
    let url = format!("{}/search", base.trim_end_matches('/'));
    let resp = client
        .get(&url)
        .query(&[("q", q), ("format", "json")])
        .timeout(search_timeout())
        .send()
        .await
        .context("SearXNG request failed")?;
    let status = resp.status();
    if !status.is_success() {
        bail!("SearXNG HTTP {}", status.as_u16());
    }
    let body: Value = resp.json().await.context("SearXNG returned invalid JSON")?;
    Ok(parse_searx(&body, max))
}

fn merge_unique_results(out: &mut Vec<Value>, items: Vec<Value>, max: usize) {
    let mut seen_urls: std::collections::HashSet<String> = std::collections::HashSet::new();
    let mut seen_titles: std::collections::HashSet<String> = std::collections::HashSet::new();
    for v in out.iter() {
        let url = v.get("url").and_then(Value::as_str).unwrap_or("").to_lowercase();
        if !url.is_empty() {
            seen_urls.insert(url);
        }
        if let Some(t) = v.get("title").and_then(Value::as_str) {
            seen_titles.insert(t.trim().to_lowercase());
        }
    }
    for it in items {
        if out.len() >= max {
            break;
        }
        let url = it.get("url").and_then(Value::as_str).unwrap_or("").to_lowercase();
        let title = it.get("title").and_then(Value::as_str).unwrap_or("").trim().to_lowercase();
        if url.is_empty() && title.is_empty() {
            continue;
        }
        if !title.is_empty() && seen_titles.contains(&title) {
            continue;
        }
        if !url.is_empty() && seen_urls.contains(&url) {
            continue;
        }
        if !title.is_empty() {
            seen_titles.insert(title);
        }
        if !url.is_empty() {
            seen_urls.insert(url);
        }
        out.push(it);
    }
}

fn query_terms(q: &str) -> Vec<String> {
    // Informational words carrying no topic signal in a news-style ask.
    const STOP: &[&str] = &[
        "the", "and", "for", "with", "from", "that", "this", "what", "whats", "what's", "going", "on",
        "today", "todays", "today's", "latest", "breaking", "news", "headline", "headlines", "story",
        "stories", "top", "current", "currently", "update", "updates", "worldwide", "about", "into",
        "over", "have", "will", "when", "where", "which", "more", "most", "some", "very", "just",
        "also", "only", "much", "many", "been", "were", "they", "them", "their", "than", "then",
        "these", "those", "does", "doing", "around", "really", "please", "search", "fetch", "using",
        "use", "find", "give", "bring", "short", "point", "points", "source", "sources", "names",
        "tell", "show", "from", "all", "world", "latest", "happening", "happening", "happened",
    ];
    q.to_ascii_lowercase()
        .split(|c: char| !c.is_alphanumeric())
        .filter(|t| t.len() >= 3 && !STOP.contains(t))
        .map(|t| t.to_string())
        .collect()
}

fn filter_relevant_bing(items: Vec<Value>, q: &str) -> Vec<Value> {
    let terms = query_terms(q);
    if terms.is_empty() {
        return Vec::new();
    }
    items
        .into_iter()
        .filter(|it| {
            let hay = format!(
                "{} {} {}",
                it.get("title").and_then(Value::as_str).unwrap_or(""),
                it.get("snippet").and_then(Value::as_str).unwrap_or(""),
                it.get("url").and_then(Value::as_str).unwrap_or(""),
            )
            .to_lowercase();
            terms.iter().any(|t| hay.contains(t.as_str()))
        })
        .collect()
}

async fn web_search(query: &str, max: usize) -> Result<Value> {
    let q = query.trim();
    if q.is_empty() {
        bail!("query is required");
    }
    let max = max.clamp(1, MAX_SEARCH_RESULTS);
    let client = http_client()?;
    let mut attempts: Vec<String> = Vec::new();

    // 1) TinyFish TinySearch when an API key is configured (fast structured API).
    if let Ok(key) = std::env::var("TINYFISH_API_KEY") {
        let key = key.trim().to_string();
        if !key.is_empty() {
            match tinyfish_search(&client, q, max, &key).await {
                Ok(results) if !results.is_empty() => {
                    return Ok(json!({ "query": q, "provider": "tinyfish", "results": results }));
                }
                Ok(_) => attempts.push("tinyfish: no results".to_string()),
                Err(e) => attempts.push(format!("tinyfish: {e}")),
            }
        }
    }

    let news = news_intent(q);

    // 2) Race keyless providers in parallel. News asks get Google News RSS
    //    (fresh, reliable headlines) merged with on-topic Bing direct URLs when
    //    useful; general asks prefer DuckDuckGo (form POST returns direct URLs,
    //    ~1 s), then Bing RSS.
    let (google, bing, ddg) = tokio::join!(
        google_news_search(&client, q, max),
        bing_rss_search(&client, q, max),
        ddg_search(&client, q, max)
    );
    let mut provider: Option<String> = None;
    let mut results: Vec<Value> = Vec::new();
    let google_items = match google {
        Ok(r) => r,
        Err(e) => {
            if news {
                attempts.push(format!("google_news: {e}"));
            }
            Vec::new()
        }
    };
    let bing_items = match bing {
        Ok(r) => r,
        Err(e) => {
            attempts.push(format!("bing: {e}"));
            Vec::new()
        }
    };
    let ddg_items = match ddg {
        Ok(r) => r,
        Err(e) => {
            attempts.push(format!("duckduckgo: {e}"));
            Vec::new()
        }
    };

    if news {
        // 1) Google News RSS headlines are current and on-topic.
        let mut g = google_items;
        g.truncate(max);
        let google_used = !g.is_empty();
        if google_used {
            merge_unique_results(&mut results, g, max);
        }
        // 2) If Google is thin/empty, DuckDuckGo fills the list (direct URLs).
        if results.is_empty() && !ddg_items.is_empty() {
            merge_unique_results(&mut results, ddg_items.clone(), max);
        }
        // 3) Append a couple of on-topic direct publisher links from Bing when
        //    Google answered (they give fetchable article URLs), or fill more
        //    when Google was empty. Bing RSS quality is inconsistent on some
        //    networks, so only items matching the query's topic terms are kept.
        let before_bing = results.len();
        let bing_rel = filter_relevant_bing(bing_items, q);
        let bing_cap = if google_used && before_bing > 0 {
            (before_bing + 2).min(max)
        } else {
            max
        };
        merge_unique_results(&mut results, bing_rel, bing_cap);
        let bing_added = results.len() > before_bing;
        let ddg_filled = !google_used && before_bing > 0;
        provider = if google_used && bing_added {
            Some("google_news+bing".to_string())
        } else if google_used {
            Some("google_news".to_string())
        } else if ddg_filled && bing_added {
            Some("duckduckgo+bing".to_string())
        } else if ddg_filled {
            Some("duckduckgo".to_string())
        } else if bing_added {
            Some("bing".to_string())
        } else {
            None
        };
        if results.is_empty() {
            attempts.push("google_news/bing/duckduckgo: no news results".to_string());
        }
    } else {
        // General web search: DuckDuckGo HTML POST first, Bing RSS secondary.
        let ddg_used = !ddg_items.is_empty();
        if ddg_used {
            merge_unique_results(&mut results, ddg_items, max);
        }
        if results.is_empty() && !bing_items.is_empty() {
            merge_unique_results(&mut results, bing_items, max);
            if !results.is_empty() {
                provider = Some("bing".to_string());
            }
        }
        if results.is_empty() {
            attempts.push("duckduckgo/bing: no results".to_string());
        } else if provider.is_none() {
            provider = Some("duckduckgo".to_string());
        }
    }

    // 3) Optional self-hosted SearXNG instance (MEOWAI_SEARX_URL=https://searx.example).
    if results.is_empty() {
        if let Ok(base) = std::env::var("MEOWAI_SEARX_URL") {
            let base = base.trim().to_string();
            if !base.is_empty() {
                match searx_search(&client, &base, q, max).await {
                    Ok(r) if !r.is_empty() => {
                        merge_unique_results(&mut results, r, max);
                        if !results.is_empty() {
                            provider = Some("searxng".to_string());
                        }
                    }
                    Ok(_) => attempts.push("searxng: no results".to_string()),
                    Err(e) => attempts.push(format!("searxng: {e}")),
                }
            }
        }
    }

    if results.is_empty() {
        return Ok(json!({
            "query": q,
            "provider": Value::Null,
            "results": [],
            "note": format!("No search provider returned results ({}). Try a shorter query or fetch a known URL with web_fetch.", attempts.join("; "))
        }));
    }
    let mut out = json!({ "query": q, "provider": provider, "results": results });
    if provider.as_deref().map(|p| p.contains("google_news")).unwrap_or(false) {
        out["note"] = Value::String(
            "Items with via=google_news are headline+source pairs (redirect URLs intentionally omitted so 100-item lists stay compact). Cite title + source directly; do not web_fetch Google News links. Items with a url field are direct publisher pages you may fetch for article text.".to_string(),
        );
    }
    Ok(out)
}

// ---- web_fetch ----------------------------------------------------------

async fn web_fetch(url: &str) -> Result<Value> {
    let url = normalize_url(url)?;
    let client = http_client()?;
    let timeout_secs = std::env::var("MEOWAI_FETCH_TIMEOUT_SECS")
        .ok()
        .and_then(|v| v.parse::<u64>().ok())
        .unwrap_or(15)
        .clamp(4, 40);
    let resp = client
        .get(&url)
        .header(reqwest::header::ACCEPT_LANGUAGE, "en-US,en;q=0.9")
        .header(reqwest::header::ACCEPT, "text/html,application/xhtml+xml,application/json;q=0.9,*/*;q=0.8")
        .timeout(Duration::from_secs(timeout_secs))
        .send()
        .await
        .with_context(|| format!("could not reach {url}"))?;
    let status = resp.status().as_u16();
    let final_url = resp.url().to_string();
    let ctype = resp
        .headers()
        .get(reqwest::header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
        .to_string();
    // Stream only the first 2 MB: big homepages no longer stall the fetch.
    const MAX_FETCH_BYTES: usize = 2 * 1024 * 1024;
    let mut buf: Vec<u8> = Vec::with_capacity(64 * 1024);
    let mut bytes_truncated = false;
    let mut stream = resp.bytes_stream();
    while let Some(chunk) = stream.next().await {
        let chunk = chunk.with_context(|| format!("could not read {url}"))?;
        buf.extend_from_slice(&chunk);
        if buf.len() >= MAX_FETCH_BYTES {
            buf.truncate(MAX_FETCH_BYTES);
            bytes_truncated = true;
            break;
        }
    }
    let raw = String::from_utf8_lossy(&buf).into_owned();
    let lower = ctype.to_ascii_lowercase();
    let (text, truncated) = if lower.contains("html") || raw.trim_start().starts_with('<') {
        truncate_chars(&strip_tags(&raw), MAX_FETCH_CHARS)
    } else {
        truncate_chars(raw.trim(), MAX_FETCH_CHARS)
    };
    let mut out = json!({
        "url": final_url,
        "status": status,
        "contentType": ctype,
        "text": text,
        "truncated": truncated || bytes_truncated,
    });
    if status >= 400 {
        out["note"] = Value::String(format!(
            "The site refused or failed this request (HTTP {status}); its body is an error page, not article content. Try a different source."
        ));
    } else if text.trim().is_empty() {
        out["note"] = Value::String(
            "The page returned no readable text (likely JavaScript-rendered); try the browser tool or a different source."
                .to_string(),
        );
    }
    Ok(out)
}

// ---- browser (headless Chrome) ------------------------------------------

fn which(name: &str) -> Option<PathBuf> {
    let path = std::env::var_os("PATH")?;
    std::env::split_paths(&path).map(|d| d.join(name)).find(|p| p.is_file())
}

fn find_browser() -> Option<PathBuf> {
    if let Ok(explicit) = std::env::var("MEOWAI_BROWSER") {
        let p = PathBuf::from(explicit);
        if p.is_file() {
            return Some(p);
        }
    }
    let candidates = [
        "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
        "/Applications/Chromium.app/Contents/MacOS/Chromium",
        "/Applications/Brave Browser.app/Contents/MacOS/Brave Browser",
        "/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge",
        "/Applications/Arc.app/Contents/MacOS/Arc",
        "/usr/bin/google-chrome",
        "/usr/bin/chromium",
        "/usr/bin/chromium-browser",
        "/usr/bin/microsoft-edge",
    ];
    for c in candidates {
        let p = PathBuf::from(c);
        if p.is_file() {
            return Some(p);
        }
    }
    for n in ["google-chrome", "chromium", "chromium-browser", "brave-browser", "microsoft-edge"] {
        if let Some(p) = which(n) {
            return Some(p);
        }
    }
    None
}

async fn browser(cfg: &Config, url: &str, action: &str) -> Result<Value> {
    let url = normalize_url(url)?;
    let bin = find_browser().ok_or_else(|| {
        anyhow!("No Chrome/Chromium-based browser was found on this computer. Install Google Chrome (or set MEOWAI_BROWSER to a Chromium binary) to use the browser tool.")
    })?;
    let profile = cfg.home.join("cache").join("chrome-headless");
    tokio::fs::create_dir_all(&profile).await.ok();
    let mut cmd = Command::new(&bin);
    cmd.arg("--headless=new")
        .arg("--disable-gpu")
        .arg("--hide-scrollbars")
        .arg("--no-first-run")
        .arg("--no-default-browser-check")
        .arg("--disable-background-networking")
        .arg(format!("--user-data-dir={}", profile.display()))
        .arg("--window-size=1280,900")
        .arg("--virtual-time-budget=8000")
        .stdin(Stdio::null())
        .stderr(Stdio::null())
        .stdout(Stdio::piped())
        .kill_on_drop(true);

    let shot_path = cfg
        .home
        .join("cache")
        .join("browser")
        .join(format!("{}.png", crate::inventory::stable_id("shot_", &url)));
    match action {
        "screenshot" => {
            if let Some(parent) = shot_path.parent() {
                tokio::fs::create_dir_all(parent).await.ok();
            }
            let _ = std::fs::remove_file(&shot_path);
            cmd.arg(format!("--screenshot={}", shot_path.display())).arg(&url);
        }
        _ => {
            cmd.arg("--dump-dom").arg(&url);
        }
    }
    let fut = async {
        let child = cmd.spawn().context("could not start the browser")?;
        child.wait_with_output().await.context("browser process failed")
    };
    let output = match tokio::time::timeout(Duration::from_secs(30), fut).await {
        Ok(r) => r?,
        Err(_) => bail!("the browser timed out after 30s opening {url}"),
    };
    if action == "screenshot" {
        if shot_path.is_file() {
            let size = std::fs::metadata(&shot_path).map(|m| m.len()).unwrap_or(0);
            return Ok(json!({
                "url": url,
                "action": "screenshot",
                "path": shot_path.display().to_string(),
                "bytes": size,
                "browser": bin.display().to_string(),
            }));
        }
        // Some sites never reach network-idle; Chrome may still have written a screenshot.
        bail!("Chrome did not produce a screenshot for {url}");
    }
    let dom = String::from_utf8_lossy(&output.stdout).to_string();
    if dom.trim().is_empty() {
        bail!("the browser returned an empty page for {url} (the site may block headless browsers or need longer to load)");
    }
    if action == "html" {
        let (html, truncated) = truncate_chars(&dom, MAX_FETCH_CHARS * 2);
        return Ok(json!({
            "url": url,
            "action": "html",
            "browser": bin.display().to_string(),
            "html": html,
            "truncated": truncated,
        }));
    }
    let (text, truncated) = truncate_chars(&strip_tags(&dom), MAX_FETCH_CHARS);
    Ok(json!({
        "url": url,
        "action": "read",
        "browser": bin.display().to_string(),
        "text": text,
        "truncated": truncated,
    }))
}

async fn browser_open(url: &str) -> Result<Value> {
    let url = normalize_url(url)?;
    let mut cmd = if cfg!(target_os = "macos") {
        let mut c = Command::new("/usr/bin/open");
        c.arg(&url);
        c
    } else if cfg!(target_os = "windows") {
        let mut c = Command::new("cmd");
        c.args(["/C", "start", "", &url]);
        c
    } else {
        let mut c = Command::new("xdg-open");
        c.arg(&url);
        c
    };
    cmd.stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .context("could not open the default browser")?;
    Ok(json!({ "opened": url, "note": "Opened in the user's default web browser." }))
}

// ---- computer: files + shell -------------------------------------------

fn home_dir() -> PathBuf {
    std::env::var_os("HOME")
        .map(PathBuf::from)
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| PathBuf::from("/"))
}

/// Lexically normalize `input` (resolving `~` and relative paths against home).
fn resolve_home_path(input: &str) -> Result<PathBuf> {
    let raw = input.trim();
    let base = home_dir();
    let candidate = if raw.is_empty() {
        base.clone()
    } else if raw == "~" {
        base.clone()
    } else if let Some(rest) = raw.strip_prefix("~/") {
        base.join(rest)
    } else {
        let p = PathBuf::from(raw);
        if p.is_absolute() {
            p
        } else {
            base.join(p)
        }
    };
    let mut out = PathBuf::new();
    for comp in candidate.components() {
        match comp {
            Component::ParentDir => {
                out.pop();
            }
            Component::CurDir => {}
            other => out.push(other.as_os_str()),
        }
    }
    Ok(out)
}

fn guard_home_path(path: &Path) -> Result<()> {
    let home = home_dir();
    if !path.starts_with(&home) {
        bail!(
            "That path is outside your home folder ({}), which MeowAI's filesystem tools are not allowed to touch.",
            home.display()
        );
    }
    let s = path.to_string_lossy().to_ascii_lowercase();
    let denied = [
        "/.ssh",
        "/.gnupg",
        "/.aws",
        "/.kube",
        "/.netrc",
        "/.config/gcloud",
        "/.password-store",
        "/library/keychains",
        "/library/cookies",
        "/.meowai/db",
        "/.meowai/run",
        "/.meowai/bin",
    ];
    for d in denied {
        if s.contains(d) {
            bail!("Access to {} is blocked for safety (credentials and app internals are protected).", path.display());
        }
    }
    Ok(())
}

fn read_file(path: &str) -> Result<Value> {
    if path.trim().is_empty() {
        bail!("path is required");
    }
    let p = resolve_home_path(path)?;
    guard_home_path(&p)?;
    let meta = std::fs::metadata(&p).with_context(|| format!("could not open {}", p.display()))?;
    if meta.is_dir() {
        bail!("{} is a directory — use list_dir", p.display());
    }
    let bytes = std::fs::read(&p).with_context(|| format!("could not read {}", p.display()))?;
    let limit = 64 * 1024;
    let slice = if bytes.len() > limit { &bytes[..limit] } else { &bytes[..] };
    let text = String::from_utf8_lossy(slice);
    let (text, truncated_chars) = truncate_chars(text.trim_end(), MAX_FILE_CHARS);
    Ok(json!({
        "path": p.display().to_string(),
        "bytes": meta.len(),
        "text": text,
        "truncated": bytes.len() > limit || truncated_chars,
    }))
}

fn list_dir(path: &str) -> Result<Value> {
    let p = resolve_home_path(path)?;
    guard_home_path(&p)?;
    let mut entries: Vec<Value> = Vec::new();
    let rd = std::fs::read_dir(&p).with_context(|| format!("could not list {}", p.display()))?;
    let mut items: Vec<(String, PathBuf)> = Vec::new();
    for ent in rd.flatten() {
        let name = ent.file_name().to_string_lossy().to_string();
        items.push((name, ent.path()));
    }
    items.sort_by(|a, b| a.0.to_ascii_lowercase().cmp(&b.0.to_ascii_lowercase()));
    let total = items.len();
    for (name, full) in items.into_iter().take(250) {
        let meta = std::fs::symlink_metadata(&full).ok();
        let kind = match meta.as_ref().map(|m| m.file_type()) {
            Some(ft) if ft.is_dir() => "dir",
            Some(ft) if ft.is_symlink() => "symlink",
            _ => "file",
        };
        entries.push(json!({
            "name": name,
            "kind": kind,
            "size": meta.as_ref().map(|m| m.len()).unwrap_or(0),
        }));
    }
    Ok(json!({ "path": p.display().to_string(), "total": total, "entries": entries }))
}

fn write_file(path: &str, content: &str) -> Result<Value> {
    if path.trim().is_empty() {
        bail!("path is required");
    }
    let p = resolve_home_path(path)?;
    guard_home_path(&p)?;
    if p.is_dir() {
        bail!("{} is a directory", p.display());
    }
    if content.len() > 400_000 {
        bail!("content is too large ({} bytes, max 400000)", content.len());
    }
    if let Some(parent) = p.parent() {
        std::fs::create_dir_all(parent).with_context(|| format!("could not create {}", parent.display()))?;
    }
    std::fs::write(&p, content).with_context(|| format!("could not write {}", p.display()))?;
    Ok(json!({ "path": p.display().to_string(), "bytes": content.len(), "written": true }))
}

async fn run_command(command: &str, timeout_secs: u64) -> Result<Value> {
    if command.trim().is_empty() {
        bail!("command is required");
    }
    let mut cmd = Command::new("/bin/sh");
    cmd.arg("-c")
        .arg(command)
        .current_dir(home_dir())
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);
    let fut = async {
        let child = cmd.spawn().context("could not start /bin/sh")?;
        child.wait_with_output().await.context("command execution failed")
    };
    let output = match tokio::time::timeout(Duration::from_secs(timeout_secs), fut).await {
        Ok(r) => r?,
        Err(_) => bail!("command timed out after {}s", timeout_secs),
    };
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    let mut combined = String::new();
    if !stdout.trim().is_empty() {
        combined.push_str(stdout.trim_end());
    }
    if !stderr.trim().is_empty() {
        if !combined.is_empty() {
            combined.push_str("\n[stderr]\n");
        }
        combined.push_str(stderr.trim_end());
    }
    let (output_text, truncated) = truncate_chars(&combined, MAX_TOOL_CHARS);
    Ok(json!({
        "exitCode": output.status.code(),
        "output": output_text,
        "truncated": truncated,
    }))
}

// ---- MCP (Model Context Protocol, stdio) -------------------------------

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct McpTool {
    pub name: String,
    #[serde(default)]
    pub description: String,
    #[serde(default = "default_schema")]
    pub input_schema: Value,
}

fn default_schema() -> Value {
    json!({ "type": "object", "properties": {} })
}

#[derive(Clone, Debug)]
struct McpConfig {
    command: String,
    args: Vec<String>,
    env: HashMap<String, String>,
    cwd: Option<String>,
}

fn parse_mcp_config(ext: &Extension) -> Result<McpConfig> {
    let v = &ext.config;
    let base = v.get("server").filter(|x| x.is_object()).unwrap_or(v);
    if base.get("url").is_some() {
        bail!(
            "MCP server '{}' uses a remote URL. MeowAI currently launches stdio MCP servers — set config to {{\"command\":\"npx\",\"args\":[\"-y\",\"@modelcontextprotocol/server-filesystem\",\"/path\"]}} instead.",
            ext.name
        );
    }
    let command = base
        .get("command")
        .and_then(|c| c.as_str())
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .ok_or_else(|| {
            anyhow!(
                "MCP server '{}' has no command. Edit its config JSON to something like {{\"command\":\"npx\",\"args\":[\"-y\",\"@modelcontextprotocol/server-filesystem\",\"/path/to/folder\"]}}",
                ext.name
            )
        })?;
    let args = base
        .get("args")
        .and_then(|a| a.as_array())
        .map(|arr| {
            arr.iter()
                .map(|x| x.as_str().map(|s| s.to_string()).unwrap_or_else(|| x.to_string()))
                .collect()
        })
        .unwrap_or_default();
    let mut env = HashMap::new();
    if let Some(o) = base.get("env").and_then(|e| e.as_object()) {
        for (k, v) in o {
            env.insert(k.clone(), v.as_str().map(|s| s.to_string()).unwrap_or_else(|| v.to_string()));
        }
    }
    let cwd = base
        .get("cwd")
        .and_then(|c| c.as_str())
        .map(|s| s.to_string())
        .filter(|s| !s.trim().is_empty());
    Ok(McpConfig { command, args, env, cwd })
}

fn slug(s: &str) -> String {
    let mut out = String::new();
    for ch in s.chars() {
        if ch.is_ascii_alphanumeric() {
            out.push(ch.to_ascii_lowercase());
        } else if !out.ends_with('_') {
            out.push('_');
        }
    }
    let out = out.trim_matches('_').to_string();
    if out.is_empty() {
        "server".to_string()
    } else {
        out.chars().take(24).collect()
    }
}

/// OpenAI function names allow [a-zA-Z0-9_-], max 64 chars.
fn sanitize_fn(name: &str) -> String {
    let mut out = String::new();
    for ch in name.chars() {
        if ch.is_ascii_alphanumeric() || ch == '_' || ch == '-' {
            out.push(ch);
        } else {
            out.push('_');
        }
    }
    let out: String = out.chars().take(48).collect();
    if out.is_empty() {
        "tool".to_string()
    } else {
        out
    }
}

fn mcp_function_name(server: &str, tool: &str) -> String {
    let name = format!("mcp__{}__{}", slug(server), sanitize_fn(tool));
    name.chars().take(64).collect()
}

async fn read_mcp_response<R: AsyncBufRead + Unpin>(reader: &mut R, id: i64) -> Result<Value> {
    loop {
        let mut line = String::new();
        let n = reader.read_line(&mut line).await.context("reading from MCP server failed")?;
        if n == 0 {
            bail!("the MCP server closed its output before replying (is it installed? try a command like `npx -y ...`)");
        }
        let trimmed = line.trim();
        if trimmed.is_empty() || !trimmed.starts_with('{') {
            continue;
        }
        let v: Value = match serde_json::from_str(trimmed) {
            Ok(v) => v,
            Err(_) => continue,
        };
        if v.get("id").and_then(|x| x.as_i64()) != Some(id) {
            continue;
        }
        if let Some(err) = v.get("error") {
            let msg = err.get("message").and_then(|m| m.as_str()).unwrap_or("unknown error");
            bail!("MCP server error: {}", msg);
        }
        return Ok(v.get("result").cloned().unwrap_or(Value::Null));
    }
}

/// Spawn the MCP server, initialize it, run the given (method, params)
/// requests sequentially, then shut it down.
async fn mcp_session(cfg: &McpConfig, methods: Vec<(&str, Value)>) -> Result<Vec<Value>> {
    let fut = async {
        let mut cmd = Command::new(&cfg.command);
        cmd.args(&cfg.args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .kill_on_drop(true);
        for (k, v) in &cfg.env {
            cmd.env(k, v);
        }
        match &cfg.cwd {
            Some(cwd) => {
                cmd.current_dir(cwd);
            }
            None => {
                cmd.current_dir(home_dir());
            }
        }
        let mut child = cmd
            .spawn()
            .with_context(|| format!("could not start MCP server '{}' (command '{}')", cfg.command, cfg.command))?;
        let mut stdin = child.stdin.take().ok_or_else(|| anyhow!("MCP server has no stdin"))?;
        let stdout = child.stdout.take().ok_or_else(|| anyhow!("MCP server has no stdout"))?;
        let mut reader = BufReader::new(stdout);

        let init = json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": "2025-06-18",
                "capabilities": {},
                "clientInfo": { "name": "meowai", "version": crate::VERSION }
            }
        });
        stdin.write_all(format!("{}\n", init).as_bytes()).await?;
        stdin.flush().await?;
        let _init_reply = read_mcp_response(&mut reader, 1).await?;

        stdin
            .write_all(b"{\"jsonrpc\":\"2.0\",\"method\":\"notifications/initialized\"}\n")
            .await?;
        stdin.flush().await?;

        let mut replies = Vec::new();
        let mut id: i64 = 2;
        for (method, params) in methods {
            let msg = json!({ "jsonrpc": "2.0", "id": id, "method": method, "params": params });
            stdin.write_all(format!("{}\n", msg).as_bytes()).await?;
            stdin.flush().await?;
            replies.push(read_mcp_response(&mut reader, id).await?);
            id += 1;
        }
        let _ = child.kill().await;
        Ok::<Vec<Value>, anyhow::Error>(replies)
    };
    match tokio::time::timeout(Duration::from_secs(30), fut).await {
        Ok(r) => r,
        Err(_) => bail!("the MCP server timed out after 30s"),
    }
}

fn mcp_cache() -> &'static Mutex<HashMap<String, (i64, Vec<McpTool>)>> {
    static CACHE: OnceLock<Mutex<HashMap<String, (i64, Vec<McpTool>)>>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(HashMap::new()))
}

fn cache_get(ext: &Extension) -> Option<Vec<McpTool>> {
    let guard = mcp_cache().lock();
    guard.get(&ext.id).filter(|(t, _)| *t == ext.updated_at).map(|(_, tools)| tools.clone())
}

fn cache_put(ext: &Extension, tools: &[McpTool]) {
    mcp_cache().lock().insert(ext.id.clone(), (ext.updated_at, tools.to_vec()));
}

pub fn invalidate_mcp_cache(ext_id: &str) {
    mcp_cache().lock().remove(ext_id);
}

async fn list_mcp_tools(ext: &Extension) -> Result<Vec<McpTool>> {
    if let Some(hit) = cache_get(ext) {
        return Ok(hit);
    }
    let cfg = parse_mcp_config(ext)?;
    let replies = mcp_session(&cfg, vec![("tools/list", json!({}))]).await?;
    let raw = replies
        .first()
        .and_then(|r| r.get("tools"))
        .and_then(|t| t.as_array())
        .cloned()
        .unwrap_or_default();
    let mut tools = Vec::new();
    for t in raw {
        let name = t.get("name").and_then(|n| n.as_str()).unwrap_or("").to_string();
        if name.is_empty() {
            continue;
        }
        let description = t.get("description").and_then(|d| d.as_str()).unwrap_or("").to_string();
        let input_schema = t.get("inputSchema").cloned().unwrap_or_else(default_schema);
        tools.push(McpTool { name, description, input_schema });
    }
    cache_put(ext, &tools);
    Ok(tools)
}

async fn execute_mcp_tool(db: &Db, fname: &str, args: Value) -> Result<Value> {
    let rest = fname.strip_prefix("mcp__").unwrap_or(fname);
    let mut parts = rest.splitn(2, "__");
    let server_slug = parts.next().unwrap_or("");
    let tool_san = parts.next().unwrap_or("");
    let exts = db.list_extensions()?;
    let ext = exts
        .iter()
        .filter(|e| e.kind == "mcp")
        .find(|e| slug(&e.name) == server_slug)
        .ok_or_else(|| anyhow!("no MCP server matches '{}'", fname))?;
    if !ext.enabled {
        bail!("the MCP server '{}' is disabled. Enable it in Extensions first.", ext.name);
    }
    let tools = list_mcp_tools(ext).await?;
    let tool = tools
        .iter()
        .find(|t| sanitize_fn(&t.name) == tool_san)
        .or_else(|| tools.iter().find(|t| t.name == tool_san))
        .ok_or_else(|| anyhow!("MCP server '{}' does not expose tool '{}'", ext.name, tool_san))?;
    let cfg = parse_mcp_config(ext)?;
    let replies = mcp_session(
        &cfg,
        vec![("tools/call", json!({ "name": tool.name, "arguments": args }))],
    )
    .await?;
    Ok(replies.into_iter().next().unwrap_or(Value::Null))
}

#[cfg(test)]
mod search_tests {
    use super::*;

    #[test]
    fn ddg_html_parses_results_and_snippets() {
        let html = r#"<div class="results">
            <div class="result"><h2 class="result__title"><a rel="nofollow" class="result__a" href="https://example.com/a?x=1&amp;y=2">Example <b>Result</b></a></h2>
            <a class="result__snippet" href="https://example.com/a">A useful &amp; clean snippet</a></div>
            <div class="result"><h2 class="result__title"><a rel="nofollow" class="result__a" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.org%2Fb">Second</a></h2>
            <a class="result__snippet">Second snippet</a></div>
        </div>"#;
        let r = parse_ddg_html(html, 10);
        assert_eq!(r.len(), 2);
        assert_eq!(r[0]["title"], "Example Result");
        assert_eq!(r[0]["url"], "https://example.com/a?x=1&y=2");
        assert_eq!(r[0]["snippet"], "A useful & clean snippet");
        assert_eq!(r[1]["url"], "https://example.org/b");
        assert_eq!(r[1]["snippet"], "Second snippet");
        assert_eq!(parse_ddg_html(html, 1).len(), 1);
    }

    #[test]
    fn bing_filter_rejects_off_topic_results() {
        let items = vec![
            json!({"title":"WhatsApp status video","url":"https://example.com/status","snippet":"reddit tiktok"}),
            json!({"title":"AI release news","url":"https://example.org/ai","snippet":"new open model"}),
        ];
        let r = filter_relevant_bing(items, "latest AI release news");
        assert_eq!(r.len(), 1);
        assert_eq!(r[0]["url"], "https://example.org/ai");
        assert!(filter_relevant_bing(vec![], "top world news today").is_empty());
    }

    #[test]
    fn bing_rss_parses_titles_links_and_snippets() {
        let xml = r#"<?xml version="1.0"?><rss><channel>
            <item><title>First &amp; Best</title><link>https://example.com/a?x=1&amp;y=2</link>
            <description><![CDATA[<b>Hello</b> &amp; welcome to the <a href="x">page</a>]]></description>
            <pubDate>Mon, 22 Dec 2026 10:00:00 GMT</pubDate></item>
            <item><title>Second</title><link>https://example.com/b</link><description>Plain snippet</description></item>
            <item><title>Bad link</title><link>/relative</link><description>x</description></item>
        </channel></rss>"#;
        let r = parse_bing_rss(xml, 10);
        assert_eq!(r.len(), 2, "relative links should be skipped");
        assert_eq!(r[0]["title"], "First & Best");
        assert_eq!(r[0]["url"], "https://example.com/a?x=1&y=2");
        assert_eq!(r[0]["snippet"], "Hello & welcome to the page");
        assert_eq!(r[0]["date"], "Mon, 22 Dec 2026 10:00:00 GMT");
        assert_eq!(r[1]["title"], "Second");
        assert_eq!(r[1]["snippet"], "Plain snippet");
        assert_eq!(parse_bing_rss(xml, 1).len(), 1, "max respected");
    }

    #[test]
    fn tinyfish_json_parses_structured_results() {
        let body: Value = serde_json::from_str(r#"{
            "query": "web automation", "total_results": 3, "page": 0,
            "results": [
                {"position":1,"site_name":"tinyfish.ai","title":"TinyFish","snippet":"Automate any website","url":"https://tinyfish.ai","publisher":"TinyFish","date":"2026-12-20"},
                {"position":2,"title":"","snippet":"no title","url":"https://skip.me"},
                {"position":3,"title":"Second","snippet":"ok","url":"https://example.org/x"}
            ]}"#).unwrap();
        let r = parse_tinyfish(&body, 10);
        assert_eq!(r.len(), 2);
        assert_eq!(r[0]["title"], "TinyFish");
        assert_eq!(r[0]["snippet"], "Automate any website");
        assert_eq!(r[0]["source"], "TinyFish");
        assert_eq!(r[0]["date"], "2026-12-20");
        assert_eq!(r[1]["url"], "https://example.org/x");
        assert_eq!(parse_tinyfish(&body, 1).len(), 1);
    }

    #[test]
    fn searx_json_parses_results() {
        let body: Value = serde_json::from_str(r#"{"results":[
            {"title":"Searx hit","url":"https://searx.example/hit","content":"Snippet text"},
            {"title":"Bad","url":"ftp://no","content":"x"}
        ]}"#).unwrap();
        let r = parse_searx(&body, 5);
        assert_eq!(r.len(), 1);
        assert_eq!(r[0]["title"], "Searx hit");
        assert_eq!(r[0]["snippet"], "Snippet text");
    }

    #[test]
    fn google_news_rss_parses_source_and_strips_suffix() {
        let xml = r#"<?xml version="1.0"?><rss><channel>
            <item><title>World leaders meet on trade - Reuters</title>
            <link>https://news.google.com/rss/articles/CBMiABC?oc=5</link>
            <pubDate>Mon, 22 Dec 2026 09:00:00 GMT</pubDate>
            <source url="https://www.reuters.com">Reuters</source></item>
            <item><title>Bad link</title><link>https://example.com/direct</link></item>
        </channel></rss>"#;
        let r = parse_google_news_rss(xml, 10);
        assert_eq!(r.len(), 1, "non Google News links skipped");
        assert_eq!(r[0]["title"], "World leaders meet on trade");
        assert_eq!(r[0]["source"], "Reuters");
        assert_eq!(r[0]["via"], "google_news");
        assert!(r[0].get("url").is_none(), "compact items omit redirect URLs");
        assert!(r[0].get("snippet").is_none(), "compact items omit snippets");
        assert_eq!(parse_google_news_rss(xml, 0).len(), 0);
    }

    #[test]
    fn news_intent_and_feed_selection() {
        assert!(news_intent("top world news today"));
        assert!(news_intent("latest AI release news"));
        assert!(news_intent("what's going on today"));
        assert!(!news_intent("rust borrow checker docs"));
        assert!(is_generic_news_query("top 100 news from all over the world"));
        assert!(is_generic_news_query("breaking news today headlines worldwide"));
        assert!(!is_generic_news_query("latest AI release news"));
        let world = google_news_feed_urls("top world news today");
        assert_eq!(world.len(), 2, "broad asks merge WORLD + top stories");
        assert!(world[0].contains("/topic/WORLD?"));
        assert!(world[1].ends_with("/rss?hl=en-US&gl=US&ceid=US:en"));
        let top = google_news_feed_urls("top stories today");
        assert!(top[0].ends_with("/rss?hl=en-US&gl=US&ceid=US:en"));
        assert!(top[1].contains("/topic/WORLD?"));
        let specific = google_news_feed_urls("latest AI release news");
        assert_eq!(specific.len(), 1);
        assert!(specific[0].contains("/rss/search?q=") && specific[0].contains("when%3A2d"));
    }

    #[test]
    fn merge_unique_results_dedupes_and_caps() {
        let mut out = vec![json!({"title":"A","url":"https://a.com","snippet":null})];
        let items = vec![
            json!({"title":"A","url":"https://a.com/x","snippet":null}),
            json!({"title":"B","url":"https://b.com","snippet":null}),
            json!({"title":"C","url":"https://c.com","snippet":null}),
            json!({"title":"Compact","via":"google_news"}),
        ];
        merge_unique_results(&mut out, items, 2);
        assert_eq!(out.len(), 2);
        assert_eq!(out[1]["title"], "B");
    }

    #[test]
    fn clean_text_strips_tags_cdata_and_entities() {
        assert_eq!(clean_text("<![CDATA[Hello <b>world</b> &amp; friends]]>", 100), "Hello world & friends");
        let long = "a".repeat(50);
        assert_eq!(clean_text(&long, 10).chars().count(), 10);
    }
}
