//! MeowAI desktop shell.
//!
//! Starts the local `meowd` daemon if one is not already listening, shows the
//! bundled web UI in a native window, and stops the daemon on exit. The UI is
//! the same single-page app served by the daemon in a browser; it reaches the
//! API at `http://127.0.0.1:8787` (override with `MEOWAI_BIND`).

use std::net::{SocketAddr, TcpStream};
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::Mutex;
use std::time::Duration;

struct Daemon(Mutex<Option<Child>>);

fn exe_name() -> &'static str {
    if cfg!(windows) {
        "meowd.exe"
    } else {
        "meowd"
    }
}

fn bind_addr() -> String {
    std::env::var("MEOWAI_BIND").unwrap_or_else(|_| "127.0.0.1:8787".into())
}

fn is_listening(addr: &str) -> bool {
    let Ok(sock) = addr.parse::<SocketAddr>() else {
        return false;
    };
    TcpStream::connect_timeout(&sock, Duration::from_millis(250)).is_ok()
}

/// Find a `meowd` binary: explicit env, next to this app, inside the MeowAI
/// home, then the dev/release build trees and finally `PATH`.
fn find_meowd() -> Option<PathBuf> {
    if let Ok(p) = std::env::var("MEOWAI_DAEMON") {
        let p = PathBuf::from(p);
        if p.is_file() {
            return Some(p);
        }
    }
    let name = exe_name();
    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            candidates.push(dir.join(name));
            // target/debug or target/release -> repo root
            for up in [2usize, 3] {
                let mut root = dir.to_path_buf();
                for _ in 0..up {
                    root = root.parent().map(|p| p.to_path_buf()).unwrap_or_default();
                }
                candidates.push(root.join("target").join("release").join(name));
                candidates.push(root.join("target").join("debug").join(name));
            }
        }
    }
    if let Ok(home) = std::env::var("MEOWAI_HOME") {
        candidates.push(PathBuf::from(home).join("bin").join(name));
    }
    if let Ok(home) = std::env::var("HOME") {
        candidates.push(PathBuf::from(home).join(".meowai").join("bin").join(name));
    }
    if let Ok(cwd) = std::env::current_dir() {
        let mut dir = Some(cwd.as_path());
        while let Some(d) = dir {
            candidates.push(d.join("target").join("release").join(name));
            candidates.push(d.join("target").join("debug").join(name));
            dir = d.parent();
        }
    }
    candidates.into_iter().find(|p| p.is_file())
}

fn spawn_daemon() -> Option<Child> {
    let addr = bind_addr();
    if is_listening(&addr) {
        return None; // A daemon (or another instance) is already serving.
    }
    let bin = match find_meowd() {
        Some(b) => b,
        None => {
            eprintln!(
                "[meowai-desktop] meowd not found. Install it with `scripts/meowai setup` or set MEOWAI_DAEMON."
            );
            return None;
        }
    };
    match Command::new(&bin)
        .arg("serve")
        .env("MEOWAI_BIND", &addr)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
    {
        Ok(child) => {
            eprintln!("[meowai-desktop] started {:?} on {}", bin, addr);
            for _ in 0..60 {
                if is_listening(&addr) {
                    break;
                }
                std::thread::sleep(Duration::from_millis(100));
            }
            Some(child)
        }
        Err(err) => {
            eprintln!("[meowai-desktop] could not start {:?}: {err}", bin);
            None
        }
    }
}

fn stop_daemon(daemon: &Daemon) {
    if let Ok(mut guard) = daemon.0.lock() {
        if let Some(mut child) = guard.take() {
            let _ = child.kill();
            let _ = child.wait();
        }
    }
}

fn main() {
    let daemon = std::sync::Arc::new(Daemon(Mutex::new(spawn_daemon())));
    let cleanup = daemon.clone();
    let app = tauri::Builder::default()
        .build(tauri::generate_context!())
        .expect("error while building MeowAI");
    app.run(move |_handle, event| {
        if let tauri::RunEvent::Exit = event {
            stop_daemon(&cleanup);
        }
    });
}
