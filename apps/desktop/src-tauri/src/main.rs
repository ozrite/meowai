//! MeowAI desktop shell.
//!
//! Starts the local `meowd` daemon if one is not already listening, shows the
//! bundled web UI in a native window, and stops the daemon on exit. The UI is
//! the same single-page app served by the daemon in a browser; it reaches the
//! API at `http://127.0.0.1:18787` (override with `MEOWAI_BIND`).
//!
//! The packaged app also carries the open-source `llama-server` runtime as a
//! bundled resource. On first launch it is staged into `~/.meowai/bin/llama`
//! so the single-root home is self-contained and the `meowai` CLI can find it.

use std::fs;
use std::net::{SocketAddr, TcpStream};
use std::path::{Path, PathBuf};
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

fn llama_exe_name() -> &'static str {
    if cfg!(windows) {
        "llama-server.exe"
    } else {
        "llama-server"
    }
}

fn bind_addr() -> String {
    std::env::var("MEOWAI_BIND").unwrap_or_else(|_| "127.0.0.1:18787".into())
}

fn is_listening(addr: &str) -> bool {
    let Ok(sock) = addr.parse::<SocketAddr>() else {
        return false;
    };
    TcpStream::connect_timeout(&sock, Duration::from_millis(250)).is_ok()
}

/// The MeowAI single-root home: `MEOWAI_HOME`, otherwise `<home>/.meowai`.
fn meowai_home() -> PathBuf {
    if let Ok(h) = std::env::var("MEOWAI_HOME") {
        if !h.trim().is_empty() {
            return PathBuf::from(h);
        }
    }
    if let Ok(home) = std::env::var("HOME") {
        return PathBuf::from(home).join(".meowai");
    }
    if let Ok(profile) = std::env::var("USERPROFILE") {
        return PathBuf::from(profile).join(".meowai");
    }
    PathBuf::from(".meowai")
}

/// Find the bundled `llama-server` inside the app resources.
///
/// macOS:   MeowAI.app/Contents/MacOS/app -> Contents/Resources/llama/...
/// Windows: app.exe -> resources/llama/... (Tauri resources directory)
/// Linux:   app -> resources/llama/... or next to the binary under `llama/`
fn find_bundled_llama() -> Option<PathBuf> {
    let name = llama_exe_name();
    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            candidates.push(dir.join("../Resources/llama").join(name));
            candidates.push(dir.join("llama").join(name));
            candidates.push(dir.join("resources").join("llama").join(name));
        }
    }
    if let Ok(cwd) = std::env::current_dir() {
        candidates.push(cwd.join("resources").join("llama").join(name));
    }
    candidates.into_iter().find(|p| p.is_file())
}

fn copy_dir(src: &Path, dst: &Path) -> std::io::Result<()> {
    fs::create_dir_all(dst)?;
    for entry in fs::read_dir(src)? {
        let entry = entry?;
        let ty = entry.file_type()?;
        let to = dst.join(entry.file_name());
        if ty.is_dir() {
            copy_dir(&entry.path(), &to)?;
        } else if ty.is_file() {
            fs::copy(entry.path(), &to)?;
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                let mode = fs::metadata(entry.path())?.permissions().mode();
                fs::set_permissions(&to, fs::Permissions::from_mode(mode))?;
            }
        }
    }
    Ok(())
}

/// Stage the bundled runtime into `<home>/bin/llama` on first launch so all
/// managed files still live in one accountable folder.
fn ensure_home_runtime(llama: &Path) -> Option<PathBuf> {
    let home = meowai_home();
    let exe = llama.file_name()?;
    let dst_dir = home.join("bin").join("llama");
    let dst = dst_dir.join(exe);
    if dst.is_file() {
        return Some(dst);
    }
    let Some(src_dir) = llama.parent() else {
        return None;
    };
    match copy_dir(src_dir, &dst_dir) {
        Ok(()) => Some(dst),
        Err(err) => {
            eprintln!(
                "[meowai-desktop] could not stage runtime into {dst_dir:?}: {err}; using bundled path directly"
            );
            Some(llama.to_path_buf())
        }
    }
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
    if let Ok(path) = std::env::var("PATH") {
        for dir in std::env::split_paths(&path) {
            candidates.push(dir.join(name));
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
    let home = meowai_home();
    let mut cmd = Command::new(&bin);
    cmd.arg("serve")
        .env("MEOWAI_BIND", &addr)
        .env("MEOWAI_HOME", &home)
        .stdin(Stdio::null());
    // Keep daemon logs in the single MeowAI home so problems are diagnosable.
    let log_path = home.join("logs").join("meowd.log");
    let _ = fs::create_dir_all(log_path.parent().unwrap_or(Path::new(".")));
    match fs::OpenOptions::new().create(true).append(true).open(&log_path) {
        Ok(file) => match file.try_clone() {
            Ok(err_file) => {
                cmd.stdout(Stdio::from(file)).stderr(Stdio::from(err_file));
            }
            Err(_) => {
                cmd.stdout(Stdio::null()).stderr(Stdio::null());
            }
        },
        Err(_) => {
            cmd.stdout(Stdio::null()).stderr(Stdio::null());
        }
    }
    if std::env::var_os("MEOWAI_LLAMA_SERVER").is_none() {
        if let Some(llama) = find_bundled_llama().and_then(|l| ensure_home_runtime(&l)) {
            cmd.env("MEOWAI_LLAMA_SERVER", llama);
        }
    }
    match cmd.spawn() {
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
            // Ask the daemon to shut down gracefully so it unloads llama-server
            // and leaves no orphan process behind; escalate if it does not exit.
            #[cfg(unix)]
            {
                let _ = Command::new("kill")
                    .args(["-TERM", &child.id().to_string()])
                    .status();
                for _ in 0..50 {
                    if let Ok(Some(_)) = child.try_wait() {
                        return;
                    }
                    std::thread::sleep(Duration::from_millis(100));
                }
            }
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
