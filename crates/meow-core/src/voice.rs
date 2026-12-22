//! Local voice: spoken replies (macOS `say`) and dictation (optional whisper.cpp).
//!
//! Everything stays on-device: synthesis writes a temporary WAV under
//! `<home>/cache/voice` and returns the bytes; dictation decodes recorded audio
//! to 16 kHz mono WAV with `afconvert`/`ffmpeg` and runs a local `whisper-cli`.

use std::{io::{Read, Seek, SeekFrom}, path::PathBuf, process::Stdio, time::Duration};
use anyhow::{anyhow, bail, Context, Result};
use serde::{Deserialize, Serialize};
use bytes::Bytes;
use tokio::process::Command;

/// Upper bound on spoken characters per request (covers 100-headline lists).
pub const MAX_SPEAK_CHARS: usize = 20_000;

use crate::config::Config;

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct VoiceInfo {
    pub name: String,
    pub locale: String,
    pub sample: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct WhisperStatus {
    pub installed: bool,
    pub cli: Option<String>,
    pub model: Option<String>,
    pub hint: String,
}

fn which(bin: &str) -> bool {
    std::env::var_os("PATH")
        .map(|p| std::env::split_paths(&p).any(|d| d.join(bin).is_file()))
        .unwrap_or(false)
}

pub fn tts_available() -> bool {
    cfg!(target_os = "macos") && which("say")
}

fn is_locale(tok: &str) -> bool {
    let parts: Vec<&str> = tok.split(['_', '-']).collect();
    parts.len() == 2
        && (2..=3).contains(&parts[0].len())
        && parts[0].chars().all(|c| c.is_ascii_alphabetic())
        && parts[1].len() == 2
        && parts[1].chars().all(|c| c.is_ascii_alphanumeric())
}

/// Parse `say -v '?'` output: `Name<pad>locale<pad># Sample sentence`.
/// Novelty voices (no locale column) are skipped.
pub fn parse_voices(output: &str) -> Vec<VoiceInfo> {
    let mut out: Vec<VoiceInfo> = Vec::new();
    for line in output.lines() {
        let (left, sample) = match line.split_once('#') {
            Some((l, s)) => (l.trim(), s.trim()),
            None => (line.trim(), ""),
        };
        let Some((name, locale)) = left.rsplit_once(char::is_whitespace) else {
            continue;
        };
        let name = name.trim();
        let locale = locale.trim();
        if name.is_empty() || !is_locale(locale) {
            continue;
        }
        if out.iter().any(|v| v.name == name && v.locale == locale) {
            continue;
        }
        out.push(VoiceInfo {
            name: name.to_string(),
            locale: locale.to_string(),
            sample: sample.to_string(),
        });
    }
    out.sort_by(|a, b| a.locale.cmp(&b.locale).then_with(|| a.name.cmp(&b.name)));
    out
}

pub async fn list_voices() -> Vec<VoiceInfo> {
    if !tts_available() {
        return Vec::new();
    }
    match Command::new("say").arg("-v").arg("?").output().await {
        Ok(o) if o.status.success() => parse_voices(&String::from_utf8_lossy(&o.stdout)),
        _ => Vec::new(),
    }
}

pub fn valid_voice(v: &str) -> bool {
    !v.is_empty()
        && v.len() <= 64
        && v.chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, ' ' | '.' | '_' | '-' | '(' | ')' | '\''))
}

fn voice_dir(config: &Config) -> PathBuf {
    config.home.join("cache").join("voice")
}

/// Synthesize `text` into WAV bytes using the system voice (`say`).
pub async fn synth_wav(
    config: &Config,
    text: &str,
    voice: Option<&str>,
    rate: Option<i64>,
) -> Result<Vec<u8>> {
    if !tts_available() {
        bail!("Spoken replies via the daemon are only available on macOS (say). The web UI falls back to your browser's speech synthesis.");
    }
    let clean: String = text.trim().chars().take(MAX_SPEAK_CHARS).collect();
    if clean.is_empty() {
        bail!("nothing to speak");
    }
    let voice = voice.map(str::trim).filter(|v| !v.is_empty());
    if let Some(v) = voice {
        if !valid_voice(v) {
            bail!("invalid voice name");
        }
    }
    let rate = rate.unwrap_or(190).clamp(90, 320);
    let dir = voice_dir(config);
    std::fs::create_dir_all(&dir)?;
    let id = uuid::Uuid::new_v4();
    let txt = dir.join(format!("{id}.txt"));
    let wav = dir.join(format!("{id}.wav"));
    std::fs::write(&txt, &clean)?;
    let mut cmd = Command::new("say");
    cmd.arg("-r").arg(rate.to_string());
    if let Some(v) = voice {
        cmd.arg("-v").arg(v);
    }
    cmd.args(["--file-format=WAVE", "--data-format=LEI16@22050", "-o"])
        .arg(&wav)
        .arg("-f")
        .arg(&txt)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::piped());
    let out = cmd.output().await.context("could not run say")?;
    let bytes = std::fs::read(&wav).unwrap_or_default();
    let _ = std::fs::remove_file(&txt);
    let _ = std::fs::remove_file(&wav);
    if !out.status.success() || bytes.is_empty() {
        bail!(
            "say failed: {}",
            String::from_utf8_lossy(&out.stderr).trim()
        );
    }
    Ok(bytes)
}

/// Locate the PCM payload offset in a WAV header written so far (RIFF chunks:
/// fmt / LIST / FLLR ... then `data`). Returns None until the `data` chunk
/// header is present. `say` writes a 4 KiB header for LEI16@22050 WAV files.
pub fn wav_data_offset(buf: &[u8]) -> Option<u64> {
    if buf.len() < 12 || &buf[0..4] != b"RIFF" || &buf[8..12] != b"WAVE" {
        return None;
    }
    let mut pos = 12usize;
    while pos + 8 <= buf.len() {
        let id = &buf[pos..pos + 4];
        let size = u32::from_le_bytes([buf[pos + 4], buf[pos + 5], buf[pos + 6], buf[pos + 7]]) as usize;
        if id == b"data" {
            return Some((pos + 8) as u64);
        }
        let padded = size + (size & 1);
        let next = pos.checked_add(8)?.checked_add(padded)?;
        if next > buf.len() {
            return None;
        }
        pos = next;
    }
    None
}

fn read_range(path: &std::path::Path, start: u64, len: usize) -> std::io::Result<Vec<u8>> {
    let mut f = std::fs::File::open(path)?;
    f.seek(SeekFrom::Start(start))?;
    let mut buf = vec![0u8; len];
    let mut filled = 0usize;
    while filled < len {
        let n = f.read(&mut buf[filled..])?;
        if n == 0 {
            break;
        }
        filled += n;
    }
    buf.truncate(filled);
    Ok(buf)
}

/// Start streaming raw PCM (LEI16, mono, 22050 Hz) from `say` while it is
/// still synthesising. The returned receiver yields 16-bit-aligned chunks of
/// audio as soon as the WAV payload grows. Dropping the receiver stops the
/// child and removes the temporary files.
pub async fn spawn_pcm_stream(
    config: &Config,
    text: &str,
    voice: Option<&str>,
    rate: Option<i64>,
) -> Result<tokio::sync::mpsc::Receiver<std::io::Result<Bytes>>> {
    if !tts_available() {
        bail!("Spoken replies via the daemon are only available on macOS (say). The web UI falls back to your browser's speech synthesis.");
    }
    let clean: String = text.trim().chars().take(MAX_SPEAK_CHARS).collect();
    if clean.is_empty() {
        bail!("nothing to speak");
    }
    let voice = voice.map(str::trim).filter(|v| !v.is_empty());
    if let Some(v) = voice {
        if !valid_voice(v) {
            bail!("invalid voice name");
        }
    }
    let rate = rate.unwrap_or(190).clamp(90, 320);
    let dir = voice_dir(config);
    std::fs::create_dir_all(&dir)?;
    let id = uuid::Uuid::new_v4();
    let txt = dir.join(format!("{id}.txt"));
    let wav = dir.join(format!("{id}.wav"));
    std::fs::write(&txt, &clean)?;
    let mut cmd = Command::new("say");
    cmd.arg("-r").arg(rate.to_string());
    if let Some(v) = voice {
        cmd.arg("-v").arg(v);
    }
    cmd.args(["--file-format=WAVE", "--data-format=LEI16@22050", "-o"])
        .arg(&wav)
        .arg("-f")
        .arg(&txt)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .kill_on_drop(true);
    let mut child = match cmd.spawn() {
        Ok(c) => c,
        Err(e) => {
            let _ = std::fs::remove_file(&txt);
            bail!("could not run say: {e}");
        }
    };

    // Wait briefly until the WAV header (`data` chunk) has been written so we
    // know where PCM begins, and fail early if `say` rejected the arguments.
    let deadline = tokio::time::Instant::now() + Duration::from_millis(1500);
    let mut offset: Option<u64> = None;
    loop {
        if let Ok(buf) = std::fs::read(&wav) {
            if let Some(off) = wav_data_offset(&buf) {
                offset = Some(off);
                break;
            }
        }
        if let Ok(Some(status)) = child.try_wait() {
            let _ = std::fs::remove_file(&txt);
            let _ = std::fs::remove_file(&wav);
            bail!("say exited before producing audio ({status})");
        }
        if tokio::time::Instant::now() >= deadline {
            break;
        }
        tokio::time::sleep(Duration::from_millis(15)).await;
    }
    let Some(offset) = offset else {
        let _ = child.kill().await;
        let _ = child.wait().await;
        let _ = std::fs::remove_file(&txt);
        let _ = std::fs::remove_file(&wav);
        bail!("say did not produce an audio header in time");
    };

    let (tx, rx) = tokio::sync::mpsc::channel::<std::io::Result<Bytes>>(32);
    let wav_path = wav.clone();
    tokio::spawn(async move {
        let mut sent = offset;
        loop {
            let len = std::fs::metadata(&wav_path).map(|m| m.len()).unwrap_or(0);
            let usable = if len > sent { ((len - sent) as usize) & !1 } else { 0 };
            if usable >= 2 {
                let want = usable.min(64 * 1024);
                if let Ok(chunk) = read_range(&wav_path, sent, want) {
                    let even = chunk.len() & !1;
                    if even >= 2 {
                        sent += even as u64;
                        if tx
                            .send(Ok(Bytes::copy_from_slice(&chunk[..even])))
                            .await
                            .is_err()
                        {
                            break; // client went away / audio stopped
                        }
                        continue;
                    }
                }
            }
            match child.try_wait() {
                Ok(Some(_)) => {
                    // Drain anything written between the size check and exit.
                    loop {
                        let len = std::fs::metadata(&wav_path).map(|m| m.len()).unwrap_or(0);
                        if len <= sent + 1 {
                            break;
                        }
                        let want = (((len - sent) as usize) & !1).min(64 * 1024);
                        if want < 2 {
                            break;
                        }
                        match read_range(&wav_path, sent, want) {
                            Ok(chunk) if chunk.len() >= 2 => {
                                let even = chunk.len() & !1;
                                sent += even as u64;
                                if tx
                                    .send(Ok(Bytes::copy_from_slice(&chunk[..even])))
                                    .await
                                    .is_err()
                                {
                                    break;
                                }
                            }
                            _ => break,
                        }
                    }
                    break;
                }
                Ok(None) => {}
                Err(_) => break,
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        let _ = child.kill().await;
        let _ = child.wait().await;
        let _ = std::fs::remove_file(&txt);
        let _ = std::fs::remove_file(&wav_path);
    });
    Ok(rx)
}

pub fn whisper_bin(config: &Config) -> Option<PathBuf> {
    if let Ok(p) = std::env::var("MEOWAI_WHISPER_CLI") {
        let p = PathBuf::from(p);
        if p.is_file() {
            return Some(p);
        }
    }
    for c in ["bin/whisper/whisper-cli", "bin/whisper/main", "bin/whisper/whisper"] {
        let p = config.home.join(c);
        if p.is_file() {
            return Some(p);
        }
    }
    None
}

pub fn whisper_model(config: &Config) -> Option<PathBuf> {
    if let Ok(p) = std::env::var("MEOWAI_WHISPER_MODEL") {
        let p = PathBuf::from(p);
        if p.is_file() {
            return Some(p);
        }
    }
    let dir = config.home.join("bin").join("whisper");
    for name in [
        "ggml-base.bin",
        "ggml-base.en.bin",
        "ggml-tiny.bin",
        "ggml-tiny.en.bin",
        "ggml-small.bin",
    ] {
        let p = dir.join(name);
        if p.is_file() {
            return Some(p);
        }
    }
    None
}

pub fn whisper_status(config: &Config) -> WhisperStatus {
    let cli = whisper_bin(config);
    let model = whisper_model(config);
    let installed = cli.is_some() && model.is_some();
    let hint = if installed {
        "Local whisper.cpp dictation is ready.".to_string()
    } else if cli.is_none() && model.is_none() {
        "Whisper isn't installed yet. Dictation still uses your browser's speech recognition where available; for fully local recording-to-text, place whisper-cli and ggml-base.bin (147 MB) in ~/.meowai/bin/whisper (see docs/voice.md).".to_string()
    } else if cli.is_none() {
        "A Whisper model is present, but the whisper-cli binary is missing from ~/.meowai/bin/whisper.".to_string()
    } else {
        "whisper-cli is present, but its model is missing — download ggml-base.bin from ggerganov/whisper.cpp into ~/.meowai/bin/whisper.".to_string()
    };
    WhisperStatus {
        installed,
        cli: cli.map(|p| p.display().to_string()),
        model: model.map(|p| p.display().to_string()),
        hint,
    }
}

pub fn decode_audio_base64(input: &str) -> Result<Vec<u8>> {
    use base64::Engine as _;
    let s = input.split_once(',').map(|(_, b)| b).unwrap_or(input).trim();
    base64::engine::general_purpose::STANDARD
        .decode(s)
        .map_err(|e| anyhow!("invalid base64 audio: {e}"))
}

/// Transcribe a recorded clip (data URL or raw base64) with local whisper.cpp.
pub async fn transcribe(config: &Config, audio: &str, language: Option<&str>) -> Result<String> {
    let status = whisper_status(config);
    let (Some(cli), Some(model)) = (whisper_bin(config), whisper_model(config)) else {
        bail!("{}", status.hint);
    };
    let raw = decode_audio_base64(audio)?;
    if raw.len() < 64 {
        bail!("audio clip is empty or too short");
    }
    if raw.len() > 30 * 1024 * 1024 {
        bail!("audio clip is too large (max 30 MB)");
    }
    let dir = voice_dir(config);
    std::fs::create_dir_all(&dir)?;
    let id = uuid::Uuid::new_v4();
    let input = dir.join(format!("{id}.input"));
    let wav = dir.join(format!("{id}.wav"));
    std::fs::write(&input, &raw)?;

    // Decode any browser recording to the 16 kHz mono PCM whisper.cpp expects.
    let mut converted = false;
    if let Ok(o) = Command::new("afconvert")
        .args(["-f", "WAVE", "-d", "LEI16@16000", "-c", "1"])
        .arg(&input)
        .arg(&wav)
        .stdin(Stdio::null())
        .output()
        .await
    {
        converted = o.status.success() && wav.is_file();
    }
    if !converted {
        if let Ok(o) = Command::new("ffmpeg")
            .args(["-y", "-loglevel", "error", "-i"])
            .arg(&input)
            .args(["-ar", "16000", "-ac", "1", "-f", "wav"])
            .arg(&wav)
            .stdin(Stdio::null())
            .output()
            .await
        {
            converted = o.status.success() && wav.is_file();
        }
    }
    if !converted {
        let _ = std::fs::remove_file(&input);
        bail!("could not decode the recorded audio (need afconvert on macOS, or ffmpeg on Linux)");
    }

    let lang: String = language
        .unwrap_or("auto")
        .trim()
        .chars()
        .filter(|c| c.is_ascii_alphabetic() || *c == '-' || *c == '_')
        .take(8)
        .collect();
    let mut cmd = Command::new(&cli);
    cmd.arg("-m").arg(&model).arg("-f").arg(&wav).arg("-nt");
    if lang != "auto" && !lang.is_empty() {
        cmd.arg("-l").arg(&lang);
    }
    let out = cmd.stdin(Stdio::null()).output().await;
    let _ = std::fs::remove_file(&input);
    let _ = std::fs::remove_file(&wav);
    let out = out.context("could not run whisper-cli")?;
    if !out.status.success() {
        let err = String::from_utf8_lossy(&out.stderr);
        bail!(
            "whisper-cli failed: {}",
            err.lines().last().unwrap_or("unknown error")
        );
    }
    let text = String::from_utf8_lossy(&out.stdout);
    let clean = text
        .lines()
        .map(|l| l.trim())
        .filter(|l| !l.is_empty())
        .collect::<Vec<_>>()
        .join(" ");
    if clean.is_empty() {
        bail!("no speech was recognized in the recording");
    }
    Ok(clean)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wav_data_offset_finds_pcm_after_padding_chunk() {
        // RIFF header + fmt chunk (16 bytes) + 4-byte FLLR chunk + 2 pad bytes
        // + data chunk header => PCM starts at 12 + 24 + 12 + 8 = 56.
        let mut h = Vec::new();
        h.extend_from_slice(b"RIFF");
        h.extend_from_slice(&1000u32.to_le_bytes());
        h.extend_from_slice(b"WAVE");
        h.extend_from_slice(b"fmt ");
        h.extend_from_slice(&16u32.to_le_bytes());
        h.extend_from_slice(&[0u8; 16]);
        h.extend_from_slice(b"FLLR");
        h.extend_from_slice(&3u32.to_le_bytes()); // odd size -> 1 pad byte
        h.extend_from_slice(&[0u8; 4]);
        assert_eq!(wav_data_offset(&h), None, "data header not yet present");
        h.extend_from_slice(b"data");
        h.extend_from_slice(&0u32.to_le_bytes());
        assert_eq!(wav_data_offset(&h), Some(56));
        assert_eq!(wav_data_offset(b"not a wav"), None);
    }

    #[test]
    fn parses_say_voices_and_skips_novelty() {
        let sample = "Albert              en_US    # Hello! My name is Albert.\n\
                      Bad News                     # The truth is out there.\n\
                      Aman                en_IN    # Hello! My name is Aman.\n\
                      Samantha            en_US    # Hello! My name is Samantha.\n";
        let voices = parse_voices(sample);
        assert_eq!(voices.len(), 3);
        assert!(voices.iter().all(|v| v.locale.contains('_')));
        assert!(voices.iter().any(|v| v.name == "Samantha"));
        assert!(!voices.iter().any(|v| v.name == "Bad News"));
    }

    #[test]
    fn validates_voice_names() {
        assert!(valid_voice("Samantha"));
        assert!(valid_voice("Eddy (English (UK))"));
        assert!(!valid_voice(""));
        assert!(!valid_voice("x; rm -rf /"));
        assert!(!valid_voice(&"a".repeat(70)));
    }
}
