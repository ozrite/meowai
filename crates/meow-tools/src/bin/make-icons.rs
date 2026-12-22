//! Rust replacement for `scripts/make-icons.py` (P0: no Pillow / no Python).
//!
//! Draws the amethyst→pink cat mark at 1024² supersampling, downsamples it for
//! every desktop/web target, writes the multi-size Windows `.ico`, and (on
//! macOS) calls `iconutil` to build `icon.icns` from a temporary `.iconset`.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use anyhow::{bail, Context, Result};
use png::{ColorType, Encoder};

const S: usize = 1024;
const C0: [f32; 3] = [139.0, 92.0, 246.0];
const C1: [f32; 3] = [236.0, 72.0, 153.0];

type Rgba = [u8; 4];

fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

fn blend(px: &mut [u8], i: usize, c: Rgba) {
    let a = c[3] as f32 / 255.0;
    if a <= 0.0 {
        return;
    }
    for k in 0..3 {
        let dst = px[i + k] as f32;
        px[i + k] = (c[k] as f32 * a + dst * (1.0 - a))
            .round()
            .clamp(0.0, 255.0) as u8;
    }
    let da = px[i + 3] as f32 / 255.0;
    let oa = a + da * (1.0 - a);
    px[i + 3] = (oa * 255.0).round().clamp(0.0, 255.0) as u8;
}

fn scale(v: f32) -> usize {
    (S as f32 * v) as usize
}

/// Scanline fill of a polygon (even-odd rule).
fn polygon(px: &mut [u8], pts: &[(f32, f32)], fill: Rgba) {
    let miny = pts
        .iter()
        .map(|p| p.1)
        .fold(f32::MAX, f32::min)
        .floor()
        .max(0.0) as usize;
    let maxy = pts
        .iter()
        .map(|p| p.1)
        .fold(f32::MIN, f32::max)
        .ceil()
        .min((S - 1) as f32) as usize;
    for y in miny..=maxy {
        let yc = y as f32 + 0.5;
        let mut xs: Vec<f32> = Vec::new();
        for i in 0..pts.len() {
            let a = pts[i];
            let b = pts[(i + 1) % pts.len()];
            if (a.1 <= yc && b.1 > yc) || (b.1 <= yc && a.1 > yc) {
                let t = (yc - a.1) / (b.1 - a.1);
                xs.push(a.0 + t * (b.0 - a.0));
            }
        }
        xs.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let mut k = 0;
        while k + 1 < xs.len() {
            let x0 = (xs[k] + 0.5).floor().max(0.0) as usize;
            let x1 = (xs[k + 1] - 0.5).ceil().min((S - 1) as f32) as usize;
            for x in x0..=x1.max(x0) {
                if x < S {
                    blend(px, (y * S + x) * 4, fill);
                }
            }
            k += 2;
        }
    }
}

fn ellipse(px: &mut [u8], cx: f32, cy: f32, rx: f32, ry: f32, fill: Rgba) {
    let x0 = ((cx - rx).floor().max(0.0)) as usize;
    let x1 = ((cx + rx).ceil().min((S - 1) as f32)) as usize;
    let y0 = ((cy - ry).floor().max(0.0)) as usize;
    let y1 = ((cy + ry).ceil().min((S - 1) as f32)) as usize;
    for y in y0..=y1 {
        for x in x0..=x1 {
            let dx = (x as f32 + 0.5 - cx) / rx;
            let dy = (y as f32 + 0.5 - cy) / ry;
            if dx * dx + dy * dy <= 1.0 {
                blend(px, (y * S + x) * 4, fill);
            }
        }
    }
}

fn line(px: &mut [u8], x0: f32, y0: f32, x1: f32, y1: f32, width: f32, fill: Rgba) {
    let half = width / 2.0;
    let dx = x1 - x0;
    let dy = y1 - y0;
    let len2 = dx * dx + dy * dy;
    let rx = half.ceil() as i32 + 1;
    let minx = (x0.min(x1) - half).floor().max(0.0) as usize;
    let maxx = (x0.max(x1) + half).ceil().min((S - 1) as f32) as usize;
    let miny = (y0.min(y1) - half).floor().max(0.0) as usize;
    let maxy = (y0.max(y1) + half).ceil().min((S - 1) as f32) as usize;
    let _ = rx;
    for y in miny..=maxy {
        for x in minx..=maxx {
            let px_x = x as f32 + 0.5;
            let px_y = y as f32 + 0.5;
            let t = if len2 <= 1e-9 {
                0.0
            } else {
                ((px_x - x0) * dx + (px_y - y0) * dy) / len2
            };
            let t = t.clamp(0.0, 1.0);
            let qx = x0 + t * dx;
            let qy = y0 + t * dy;
            let d2 = (px_x - qx).powi(2) + (px_y - qy).powi(2);
            if d2 <= half * half {
                blend(px, (y * S + x) * 4, fill);
            }
        }
    }
}

/// Ring segment of an axis-aligned ellipse between `start_deg..=end_deg` (PIL
/// convention: 0° at 3 o'clock, angles increase clockwise because y is down).
fn arc(
    px: &mut [u8],
    cx: f32,
    cy: f32,
    rx: f32,
    ry: f32,
    width: f32,
    start_deg: f32,
    end_deg: f32,
    fill: Rgba,
) {
    let half = width / 2.0;
    let x0 = ((cx - rx - half).floor().max(0.0)) as usize;
    let x1 = ((cx + rx + half).ceil().min((S - 1) as f32)) as usize;
    let y0 = ((cy - ry - half).floor().max(0.0)) as usize;
    let y1 = ((cy + ry + half).ceil().min((S - 1) as f32)) as usize;
    for y in y0..=y1 {
        for x in x0..=x1 {
            let dx = x as f32 + 0.5 - cx;
            let dy = y as f32 + 0.5 - cy;
            let ang = dy.atan2(dx).to_degrees().rem_euclid(360.0);
            if ang < start_deg || ang > end_deg {
                continue;
            }
            // approximate distance to ellipse by the radial projection
            let r = (dx * dx + dy * dy).sqrt();
            let th = dy.atan2(dx);
            let ex = (rx * th.cos()).hypot(0.0);
            let ey = (ry * th.sin()).hypot(0.0);
            let er = ex.hypot(ey);
            if (r - er).abs() <= half {
                blend(px, (y * S + x) * 4, fill);
            }
        }
    }
}

fn draw_icon() -> Vec<u8> {
    let mut px = vec![0u8; S * S * 4];
    let radius = (S as f32 * 0.27) as i32;
    for y in 0..S {
        for x in 0..S {
            let dx = (radius - x as i32)
                .max(x as i32 - (S as i32 - radius))
                .max(0);
            let dy = (radius - y as i32)
                .max(y as i32 - (S as i32 - radius))
                .max(0);
            if dx * dx + dy * dy <= radius * radius {
                let t = ((x as f32 / S as f32) + (y as f32 / S as f32)) / 2.0;
                let i = (y * S + x) * 4;
                px[i] = lerp(C0[0], C1[0], t).round() as u8;
                px[i + 1] = lerp(C0[1], C1[1], t).round() as u8;
                px[i + 2] = lerp(C0[2], C1[2], t).round() as u8;
                px[i + 3] = 255;
            }
        }
    }

    let white: Rgba = [255, 255, 255, 240];
    let ink: Rgba = [27, 23, 38, 255];
    let pink_inner: Rgba = [255, 210, 235, 255];
    let nose: Rgba = [244, 114, 182, 255];
    let s = S as f32;

    // ears
    polygon(
        &mut px,
        &[
            (s * 0.245, s * 0.40),
            (s * 0.20, s * 0.175),
            (s * 0.43, s * 0.335),
        ],
        white,
    );
    polygon(
        &mut px,
        &[
            (s * 0.755, s * 0.40),
            (s * 0.80, s * 0.175),
            (s * 0.57, s * 0.335),
        ],
        white,
    );
    polygon(
        &mut px,
        &[
            (s * 0.265, s * 0.37),
            (s * 0.238, s * 0.235),
            (s * 0.385, s * 0.34),
        ],
        pink_inner,
    );
    polygon(
        &mut px,
        &[
            (s * 0.735, s * 0.37),
            (s * 0.762, s * 0.235),
            (s * 0.615, s * 0.34),
        ],
        pink_inner,
    );

    // face
    let fx0 = s * 0.22;
    let fx1 = s * 0.78;
    let fy0 = s * 0.365;
    let fy1 = s * 0.855;
    ellipse(
        &mut px,
        (fx0 + fx1) / 2.0,
        (fy0 + fy1) / 2.0,
        (fx1 - fx0) / 2.0,
        (fy1 - fy0) / 2.0,
        white,
    );

    // eyes + highlights
    let head_cy = s * 0.57;
    let eye_r = s * 0.046;
    for ex in [s * 0.395, s * 0.605] {
        ellipse(&mut px, ex, head_cy - s * 0.015, eye_r, eye_r, ink);
    }
    let hi = s * 0.015;
    for ex in [s * 0.382, s * 0.592] {
        ellipse(
            &mut px,
            ex,
            head_cy - eye_r - s * 0.045 + hi,
            hi,
            hi,
            [255, 255, 255, 235],
        );
    }

    // nose
    let nx = s * 0.5;
    let ny = s * 0.635;
    polygon(
        &mut px,
        &[
            (nx - s * 0.022, ny - s * 0.012),
            (nx + s * 0.022, ny - s * 0.012),
            (nx, ny + s * 0.02),
        ],
        nose,
    );

    // mouth
    let lw = s * 0.014;
    line(&mut px, nx, ny + s * 0.018, nx, ny + s * 0.05, lw, ink);
    let arc_w = s * 0.05;
    arc(
        &mut px,
        nx - arc_w,
        ny + s * 0.045,
        arc_w,
        s * 0.04,
        lw,
        10.0,
        170.0,
        ink,
    );
    arc(
        &mut px,
        nx + arc_w,
        ny + s * 0.045,
        arc_w,
        s * 0.04,
        lw,
        10.0,
        170.0,
        ink,
    );

    // whiskers
    let wcol: Rgba = [27, 23, 38, 190];
    let ww = s * 0.011;
    for side in [-1.0f32, 1.0] {
        line(
            &mut px,
            nx + side * s * 0.085,
            ny + s * 0.028,
            nx + side * s * 0.205,
            ny + s * 0.012,
            ww,
            wcol,
        );
        line(
            &mut px,
            nx + side * s * 0.085,
            ny + s * 0.048,
            nx + side * s * 0.205,
            ny + s * 0.072,
            ww,
            wcol,
        );
    }
    px
}

/// Convert premultiplied-agnostic RGBA compositing into straight alpha after
/// `blend`, which already blends against the destination color. For the
/// downsample we average in linear premultiplied space to avoid dark fringes.
fn downsample(master: &[u8], size: usize) -> Vec<u8> {
    let mut out = vec![0u8; size * size * 4];
    let ratio = S as f32 / size as f32;
    for dy in 0..size {
        for dx in 0..size {
            let sx0 = (dx as f32 * ratio).floor() as usize;
            let sx1 = (((dx + 1) as f32 * ratio).ceil() as usize).min(S);
            let sy0 = (dy as f32 * ratio).floor() as usize;
            let sy1 = (((dy + 1) as f32 * ratio).ceil() as usize).min(S);
            let mut acc = [0.0f32; 4];
            let mut n = 0.0f32;
            for y in sy0..sy1 {
                for x in sx0..sx1 {
                    let i = (y * S + x) * 4;
                    let a = master[i + 3] as f32 / 255.0;
                    acc[0] += master[i] as f32 * a;
                    acc[1] += master[i + 1] as f32 * a;
                    acc[2] += master[i + 2] as f32 * a;
                    acc[3] += a;
                    n += 1.0;
                }
            }
            let o = (dy * size + dx) * 4;
            if acc[3] > 0.0 {
                out[o] = (acc[0] / acc[3]).round().clamp(0.0, 255.0) as u8;
                out[o + 1] = (acc[1] / acc[3]).round().clamp(0.0, 255.0) as u8;
                out[o + 2] = (acc[2] / acc[3]).round().clamp(0.0, 255.0) as u8;
                out[o + 3] = ((acc[3] / n) * 255.0).round().clamp(0.0, 255.0) as u8;
            }
        }
    }
    out
}

fn write_png(path: &Path, size: usize, rgba: &[u8]) -> Result<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let file = fs::File::create(path).with_context(|| format!("create {}", path.display()))?;
    let w = std::io::BufWriter::new(file);
    let mut enc = Encoder::new(w, size as u32, size as u32);
    enc.set_color(ColorType::Rgba);
    enc.set_depth(png::BitDepth::Eight);
    let mut writer = enc.write_header()?;
    writer.write_image_data(rgba)?;
    Ok(())
}

fn png_bytes(size: usize, rgba: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    {
        let mut enc = Encoder::new(&mut out, size as u32, size as u32);
        enc.set_color(ColorType::Rgba);
        enc.set_depth(png::BitDepth::Eight);
        let mut writer = enc.write_header()?;
        writer.write_image_data(rgba)?;
    }
    Ok(out)
}

fn write_ico(path: &Path, frames: &[(usize, Vec<u8>)]) -> Result<()> {
    let mut out = Vec::new();
    // ICONDIR
    out.extend_from_slice(&0u16.to_le_bytes()); // reserved
    out.extend_from_slice(&1u16.to_le_bytes()); // type: icon
    out.extend_from_slice(&(frames.len() as u16).to_le_bytes());
    let mut offset = 6 + 16 * frames.len() as u32;
    let mut pngs: Vec<Vec<u8>> = Vec::new();
    for (size, rgba) in frames {
        let data = png_bytes(*size, rgba)?;
        let w_byte = if *size >= 256 { 0u8 } else { *size as u8 };
        out.push(w_byte);
        out.push(w_byte);
        out.push(0u8); // palette
        out.push(0u8); // reserved
        out.extend_from_slice(&1u16.to_le_bytes()); // planes
        out.extend_from_slice(&32u16.to_le_bytes()); // bpp
        out.extend_from_slice(&(data.len() as u32).to_le_bytes());
        out.extend_from_slice(&offset.to_le_bytes());
        offset += data.len() as u32;
        pngs.push(data);
    }
    for data in pngs {
        out.extend_from_slice(&data);
    }
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::write(path, out).with_context(|| format!("write {}", path.display()))?;
    Ok(())
}

fn main() -> Result<()> {
    let root = std::env::args()
        .nth(1)
        .map(PathBuf::from)
        .unwrap_or_else(|| std::env::current_dir().unwrap_or_else(|_| PathBuf::from(".")));
    let out = root.join("apps/desktop/src-tauri/icons");
    let web_public = root.join("apps/web/public");
    fs::create_dir_all(&out)?;
    fs::create_dir_all(&web_public)?;

    let t0 = std::time::Instant::now();
    let master = draw_icon();
    let mut cache: std::collections::HashMap<usize, Vec<u8>> = std::collections::HashMap::new();
    let mut scaled = |size: usize| -> Vec<u8> {
        cache
            .entry(size)
            .or_insert_with(|| downsample(&master, size))
            .clone()
    };

    write_png(&out.join("icon.png"), S, &master)?;
    for (name, size) in [
        ("32x32.png", 32),
        ("128x128.png", 128),
        ("128x128@2x.png", 256),
        ("256x256.png", 256),
        ("512x512.png", 512),
    ] {
        write_png(&out.join(name), size, &scaled(size))?;
    }
    write_png(&web_public.join("logo.png"), 256, &scaled(256))?;

    let ico_sizes = [16, 24, 32, 48, 64, 128, 256];
    let ico_frames: Vec<(usize, Vec<u8>)> = ico_sizes.iter().map(|&s| (s, scaled(s))).collect();
    write_ico(&out.join("icon.ico"), &ico_frames)?;

    if let Ok(iconutil) = which("iconutil") {
        let iconset =
            std::env::temp_dir().join(format!("meowai-iconset-{}.iconset", std::process::id()));
        let _ = fs::remove_dir_all(&iconset);
        fs::create_dir_all(&iconset)?;
        for (size, scale) in [
            (16, 1),
            (16, 2),
            (32, 1),
            (32, 2),
            (128, 1),
            (128, 2),
            (256, 1),
            (256, 2),
            (512, 1),
            (512, 2),
        ] {
            let px = size * scale;
            let fname = if scale == 2 {
                format!("icon_{size}x{size}@2x.png")
            } else {
                format!("icon_{size}x{size}.png")
            };
            write_png(&iconset.join(fname), px, &scaled(px))?;
        }
        let dst = out.join("icon.icns");
        let status = Command::new(iconutil)
            .arg("-c")
            .arg("icns")
            .arg(&iconset)
            .arg("-o")
            .arg(&dst)
            .status();
        let _ = fs::remove_dir_all(&iconset);
        match status {
            Ok(s) if s.success() => {}
            Ok(s) => bail!("iconutil failed with status {s}"),
            Err(e) => bail!("could not run iconutil: {e}"),
        }
    } else {
        println!("iconutil not found; skipped icon.icns (only needed for macOS bundles)");
    }
    println!(
        "Icons written to {} in {:.2}s",
        out.display(),
        t0.elapsed().as_secs_f32()
    );
    Ok(())
}

fn which(name: &str) -> Result<String, ()> {
    for dir in std::env::var("PATH").unwrap_or_default().split(':') {
        let p = Path::new(dir).join(name);
        if p.is_file() {
            return Ok(p.to_string_lossy().into_owned());
        }
    }
    Err(())
}
