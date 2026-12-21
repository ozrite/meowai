//! Local voice: spoken replies (macOS `say`) and dictation (optional whisper.cpp).
//!
//! Everything stays on-device: synthesis writes a temporary WAV under
//! `<home>/cache/voice` and returns the bytes; dictation decodes recorded audio
//! to 16 kHz mono WAV with `afconvert`/`ffmpeg` and runs a local `whisper-cli`.

use std::{path::PathBuf, process::Stdio};
use anyhow::{anyhow, bail, Context, Result};
use serde::{Deserialize, Serialize};
use tokio::process::Command;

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
    let clean: String = text.trim().chars().take(5000).collect();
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
