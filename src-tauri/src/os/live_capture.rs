//! On-demand one-shot `SCScreenshotManager` GPU capture & Speech-Onset Pre-Staging.
//!
//! - Captures a single native-resolution display frame directly into an in-memory 32-bit BGRA
//!   buffer in ~15–25ms with zero disk writes.
//! - Strictly excludes all windows owned by Chief's own PID (`SCContentFilter`) so neither
//!   Chief's HUD nor its click-through overlay ever appears in captured frames.
//! - Holds ZERO persistent `SCStream` sessions while idle (no persistent macOS menu-bar
//!   screen-recording indicator, zero idle battery/DRM impact).

use anyhow::{bail, Result};
use base64::{engine::general_purpose::STANDARD, Engine};
use image::{
    codecs::jpeg::JpegEncoder,
    imageops::{self, FilterType},
    Rgb, RgbImage,
};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

use crate::os::coords::{active_displays, primary_display, DisplayGeometry, LogicalRect};

const PRESTAGE_COOLDOWN_MS: u64 = 1200;

/// One captured display frame stored ephemerally in RAM (packed 32-bit BGRA, zero disk writes).
#[derive(Clone)]
pub struct LiveFrame {
    pub display: DisplayGeometry,
    pub width: u32,
    pub height: u32,
    pub bgra: Arc<Vec<u8>>,
    pub fingerprint: u64,
}

impl std::fmt::Debug for LiveFrame {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LiveFrame")
            .field("display_id", &self.display.display_id)
            .field("width", &self.width)
            .field("height", &self.height)
            .field("fingerprint", &self.fingerprint)
            .finish()
    }
}

/// Computes a fast, deterministic 32×32 downsampled luma fingerprint directly from a strided
/// BGRA buffer (no allocations, <0.2ms on Apple Silicon).
pub fn bgra_luma_fingerprint(
    bgra: &[u8],
    width: u32,
    height: u32,
    bytes_per_row: usize,
) -> u64 {
    if width == 0 || height == 0 || bytes_per_row < (width as usize) * 4 {
        return 0;
    }
    let required = bytes_per_row.saturating_mul(height as usize);
    if bgra.len() < required {
        return 0;
    }

    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for gy in 0..32u32 {
        let py = ((u64::from(gy) * u64::from(height)) / 32) as usize;
        let row_off = py * bytes_per_row;
        for gx in 0..32u32 {
            let px = ((u64::from(gx) * u64::from(width)) / 32) as usize;
            let off = row_off + px * 4;
            let b = u32::from(bgra[off]);
            let g = u32::from(bgra[off + 1]);
            let r = u32::from(bgra[off + 2]);
            let luma = ((r * 77 + g * 150 + b * 29) >> 8) >> 4;
            hash ^= u64::from(luma);
            hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    hash
}

/// Encodes a [`LiveFrame`] (optionally cropped to a global [`LogicalRect`]) directly from RAM into
/// a compressed base64 JPEG for on-demand multimodal inspection.
pub fn encode_frame_jpeg(
    frame: &LiveFrame,
    crop_logical: Option<LogicalRect>,
    max_dim: u32,
    quality: u8,
) -> Result<(String, u32, u32)> {
    if frame.width == 0 || frame.height == 0 {
        bail!("Captured frame is empty");
    }
    let scale_x = f64::from(frame.width) / frame.display.bounds.width.max(1.0);
    let scale_y = f64::from(frame.height) / frame.display.bounds.height.max(1.0);

    let (cx, cy, cw, ch) = if let Some(rect) = crop_logical.filter(|r| r.is_valid()) {
        let local = rect.to_display_local(&frame.display);
        let x0 = (local.x * scale_x)
            .floor()
            .clamp(0.0, f64::from(frame.width.saturating_sub(1))) as u32;
        let y0 = (local.y * scale_y)
            .floor()
            .clamp(0.0, f64::from(frame.height.saturating_sub(1))) as u32;
        let x1 = ((local.x + local.width) * scale_x)
            .ceil()
            .clamp(f64::from(x0 + 1), f64::from(frame.width)) as u32;
        let y1 = ((local.y + local.height) * scale_y)
            .ceil()
            .clamp(f64::from(y0 + 1), f64::from(frame.height)) as u32;
        (x0, y0, (x1 - x0).max(1), (y1 - y0).max(1))
    } else {
        (0, 0, frame.width, frame.height)
    };

    let mut rgb = RgbImage::new(cw, ch);
    let stride = (frame.width as usize) * 4;
    let src = frame.bgra.as_slice();
    for y in 0..ch {
        let row_off = ((cy + y) as usize) * stride;
        for x in 0..cw {
            let off = row_off + ((cx + x) as usize) * 4;
            let b = src[off];
            let g = src[off + 1];
            let r = src[off + 2];
            rgb.put_pixel(x, y, Rgb([r, g, b]));
        }
    }

    let max_d = max_dim.max(256);
    let final_img = if cw > max_d || ch > max_d {
        let scale = f64::from(max_d) / f64::from(cw.max(ch));
        let nw = ((f64::from(cw) * scale).round() as u32).max(1);
        let nh = ((f64::from(ch) * scale).round() as u32).max(1);
        imageops::resize(&rgb, nw, nh, FilterType::Triangle)
    } else {
        rgb
    };
    let (out_w, out_h) = (final_img.width(), final_img.height());
    let mut bytes = Vec::new();
    JpegEncoder::new_with_quality(&mut bytes, quality.clamp(40, 95)).encode_image(&final_img)?;
    Ok((STANDARD.encode(bytes), out_w, out_h))
}

#[cfg(target_os = "macos")]
mod macos_sc {
    use super::*;
    use std::ffi::{c_char, c_int, CStr};

    #[repr(C)]
    struct ChiefScSnapshot {
        bgra: *mut u8,
        len: usize,
        width: u32,
        height: u32,
        display_id: u32,
        backing_scale: f64,
    }

    extern "C" {
        fn chief_sc_capture_once(
            display_id: u32,
            exclude_pid: i32,
            out_snapshot: *mut ChiefScSnapshot,
            out_error: *mut *mut c_char,
        ) -> c_int;
        fn chief_sc_snapshot_free(snapshot: ChiefScSnapshot);
        fn chief_sc_free_error(err: *mut c_char);
    }

    pub fn capture_once(mut display: DisplayGeometry) -> Result<LiveFrame> {
        let mut snap = ChiefScSnapshot {
            bgra: std::ptr::null_mut(),
            len: 0,
            width: 0,
            height: 0,
            display_id: 0,
            backing_scale: 1.0,
        };
        let mut err_ptr: *mut c_char = std::ptr::null_mut();
        let exclude_pid = std::process::id() as i32;
        let rc = unsafe {
            chief_sc_capture_once(display.display_id, exclude_pid, &mut snap, &mut err_ptr)
        };
        if rc != 0 || snap.bgra.is_null() || snap.len == 0 {
            let msg = if !err_ptr.is_null() {
                let s = unsafe { CStr::from_ptr(err_ptr).to_string_lossy().into_owned() };
                unsafe { chief_sc_free_error(err_ptr) };
                s
            } else {
                "One-shot SCScreenshotManager capture failed".into()
            };
            unsafe { chief_sc_snapshot_free(snap) };
            bail!("{msg}");
        }
        if !err_ptr.is_null() {
            unsafe { chief_sc_free_error(err_ptr) };
        }

        let packed = unsafe { std::slice::from_raw_parts(snap.bgra, snap.len).to_vec() };
        let width = snap.width;
        let height = snap.height;
        display.display_id = snap.display_id;
        if snap.backing_scale.is_finite() && snap.backing_scale > 0.0 {
            display.backing_scale = snap.backing_scale;
        }
        unsafe { chief_sc_snapshot_free(snap) };

        let fp = bgra_luma_fingerprint(&packed, width, height, (width as usize) * 4);
        Ok(LiveFrame {
            display,
            width,
            height,
            bgra: Arc::new(packed),
            fingerprint: fp,
        })
    }
}

/// Captures a single native-resolution display frame on demand via `SCScreenshotManager`
/// (excluding Chief's own PID) with zero persistent stream and zero disk writes.
pub fn capture_active_display_once() -> Result<LiveFrame> {
    if !crate::tools::screen::has_screen_recording_permission() {
        bail!("Screen Recording permission is not granted");
    }
    let display = resolve_active_display();
    #[cfg(target_os = "macos")]
    {
        macos_sc::capture_once(display)
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = display;
        bail!("One-shot SCScreenshotManager capture is available on macOS")
    }
}

fn resolve_active_display() -> DisplayGeometry {
    let displays = active_displays();
    #[cfg(target_os = "macos")]
    {
        use crate::os::ax::AppAutomation;
        let os = crate::os::current();
        if let Some((pid, _)) = os.frontmost_app() {
            if pid != std::process::id() as i32 {
                if let Some(rect) = os.window_bounds_for_pid(pid) {
                    if let Some(disp) = crate::os::coords::display_for_rect(&displays, rect.into()) {
                        return disp;
                    }
                }
            }
        }
    }
    displays
        .into_iter()
        .next()
        .unwrap_or_else(primary_display)
}

#[derive(Default)]
struct PrestageThrottle {
    in_flight: AtomicBool,
    last_started_at: Mutex<Option<Instant>>,
}

fn prestage_throttle() -> &'static PrestageThrottle {
    static THROTTLE: OnceLock<PrestageThrottle> = OnceLock::new();
    THROTTLE.get_or_init(PrestageThrottle::default)
}

/// Always-on, debounced Speech-Onset Pre-Staging hook called from VAD speech start.
/// Captures a single RAM frame via `SCScreenshotManager` and builds a fresh `ScreenIndex`
/// strictly locally in RAM while the user finishes speaking — never sent to Claude unless
/// smart screen-context gating determines the finalized transcript needs screen context.
pub fn trigger_speech_onset_prestage(app: &tauri::AppHandle) {
    // Never trigger a TCC permission prompt during passive voice onset.
    if !crate::tools::screen::has_screen_recording_permission() {
        return;
    }
    let throttle = prestage_throttle();
    let now = Instant::now();
    {
        let mut last = throttle
            .last_started_at
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if last.is_some_and(|prev| {
            now.saturating_duration_since(prev) < Duration::from_millis(PRESTAGE_COOLDOWN_MS)
        }) {
            return;
        }
        if throttle.in_flight.swap(true, Ordering::AcqRel) {
            return;
        }
        *last = Some(now);
    }

    let handle = app.clone();
    tauri::async_runtime::spawn(async move {
        let res = crate::tools::screen_index::prestage_one_shot(&handle).await;
        prestage_throttle().in_flight.store(false, Ordering::Release);
        if let Err(error) = res {
            tracing::debug!(%error, "Speech-onset one-shot ScreenIndex pre-staging skipped");
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bgra_fingerprint_distinguishes_distinct_frames_and_encodes_jpeg_crop() {
        let w = 64u32;
        let h = 64u32;
        let mut bgra_a = vec![0u8; (w * h * 4) as usize];
        let mut bgra_b = vec![0u8; (w * h * 4) as usize];
        for px in bgra_a.chunks_exact_mut(4) {
            px.copy_from_slice(&[30, 60, 90, 255]);
        }
        for px in bgra_b.chunks_exact_mut(4) {
            px.copy_from_slice(&[200, 180, 160, 255]);
        }
        let fp_a = bgra_luma_fingerprint(&bgra_a, w, h, (w * 4) as usize);
        let fp_b = bgra_luma_fingerprint(&bgra_b, w, h, (w * 4) as usize);
        assert_ne!(fp_a, fp_b);

        let frame = LiveFrame {
            display: DisplayGeometry::new(1, LogicalRect::new(0.0, 0.0, 1440.0, 900.0), 2.0, 900.0),
            width: w,
            height: h,
            bgra: Arc::new(bgra_a),
            fingerprint: fp_a,
        };
        let (b64, out_w, out_h) = encode_frame_jpeg(
            &frame,
            Some(LogicalRect::new(0.0, 0.0, 720.0, 450.0)),
            1440,
            78,
        )
        .unwrap();
        assert!(!b64.is_empty());
        assert_eq!((out_w, out_h), (32, 32));
    }
}
