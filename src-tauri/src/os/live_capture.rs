//! Adaptive `ScreenCaptureKit` live capture buffer & Speech-Onset Pre-Staging.
//!
//! - Runs `SCStream` ONLY while Companion mode is active, at ~3 FPS idle with zero disk writes.
//! - Strictly excludes all windows owned by Chief's own PID (`SCContentFilter`) so neither
//!   Chief's HUD nor its click-through overlay ever appears in captured frames.
//! - Uses fast 32×32 downsampled luma fingerprinting directly on the locked `CVPixelBuffer`
//!   so static screens skip full-frame memcpy and consume near-zero CPU/RAM.
//! - Maintains a bounded RAM ring buffer of up to 8 changed keyframes covering the last ~20s.

use anyhow::{bail, Result};
use base64::{engine::general_purpose::STANDARD, Engine};
use image::{
    codecs::jpeg::JpegEncoder,
    imageops::{self, FilterType},
    Rgb, RgbImage,
};
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use crate::os::coords::{active_displays, primary_display, DisplayGeometry, LogicalRect};

pub const LIVE_CAPTURE_FPS: f64 = 3.0;
pub const MAX_RING_KEYFRAMES: usize = 8;
pub const RING_HORIZON_SECS: u64 = 20;
const STATIC_FRAME_REFRESH_MS: u64 = 1500;
const PRESTAGE_COOLDOWN_MS: u64 = 1200;

/// One captured display frame stored tightly in RAM (packed 32-bit BGRA, zero disk writes).
#[derive(Clone)]
pub struct LiveFrame {
    pub captured_at: Instant,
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
            // Quantize luma to 16 levels (top 4 bits) so sub-pixel AA/cursor flicker stays stable.
            let luma = ((r * 77 + g * 150 + b * 29) >> 8) >> 4;
            hash ^= u64::from(luma);
            hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    hash
}

/// Bounded RAM ring buffer storing the latest frame plus up to [`MAX_RING_KEYFRAMES`] changed
/// keyframes covering the last [`RING_HORIZON_SECS`] seconds.
#[derive(Default)]
pub struct VisualRingBuffer {
    latest: Option<LiveFrame>,
    keyframes: VecDeque<LiveFrame>,
}

impl VisualRingBuffer {
    /// Returns `true` if the incoming frame fingerprint should skip full BGRA copy (static screen).
    pub fn should_skip_static(&self, fingerprint: u64, now: Instant) -> bool {
        let Some(latest) = &self.latest else {
            return false;
        };
        latest.fingerprint == fingerprint
            && now.saturating_duration_since(latest.captured_at)
                < Duration::from_millis(STATIC_FRAME_REFRESH_MS)
    }

    pub fn push(&mut self, frame: LiveFrame) {
        let now = frame.captured_at;
        let changed = self
            .keyframes
            .back()
            .is_none_or(|prev| prev.fingerprint != frame.fingerprint);
        if changed {
            self.keyframes.push_back(frame.clone());
        }
        let horizon = Duration::from_secs(RING_HORIZON_SECS);
        while self.keyframes.len() > MAX_RING_KEYFRAMES
            || (self.keyframes.len() > 1
                && self
                    .keyframes
                    .front()
                    .is_some_and(|f| now.saturating_duration_since(f.captured_at) > horizon))
        {
            self.keyframes.pop_front();
        }
        self.latest = Some(frame);
    }

    pub fn clear(&mut self) {
        self.latest = None;
        self.keyframes.clear();
    }

    pub fn latest(&self) -> Option<LiveFrame> {
        self.latest.clone()
    }

    /// Returns the keyframe closest to `secs_ago` seconds before now (for "what just flashed?").
    pub fn keyframe_from_ago(&self, secs_ago: u64, now: Instant) -> Option<LiveFrame> {
        let target = Duration::from_secs(secs_ago.min(RING_HORIZON_SECS));
        self.keyframes
            .iter()
            .min_by_key(|frame| {
                let age = now.saturating_duration_since(frame.captured_at);
                age.abs_diff(target)
            })
            .cloned()
            .or_else(|| self.latest.clone())
    }

    #[cfg(test)]
    pub fn keyframe_count(&self) -> usize {
        self.keyframes.len()
    }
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
        bail!("Live capture frame is empty");
    }
    let scale_x = f64::from(frame.width) / frame.display.bounds.width.max(1.0);
    let scale_y = f64::from(frame.height) / frame.display.bounds.height.max(1.0);

    let (cx, cy, cw, ch) = if let Some(rect) = crop_logical.filter(|r| r.is_valid()) {
        let local = rect.to_display_local(&frame.display);
        let x0 = (local.x * scale_x).floor().clamp(0.0, f64::from(frame.width.saturating_sub(1))) as u32;
        let y0 = (local.y * scale_y).floor().clamp(0.0, f64::from(frame.height.saturating_sub(1))) as u32;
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
    use std::ffi::{c_char, c_void, CStr};

    type ChiefScFrameCallback = extern "C" fn(
        ctx: *mut c_void,
        bgra_base: *const u8,
        width: u32,
        height: u32,
        bytes_per_row: u32,
        display_id: u32,
        backing_scale: f64,
    );

    extern "C" {
        fn chief_sc_start(
            display_id: u32,
            exclude_pid: i32,
            fps: f64,
            callback: ChiefScFrameCallback,
            callback_ctx: *mut c_void,
            out_error: *mut *mut c_char,
        ) -> *mut c_void;
        fn chief_sc_stop(handle: *mut c_void);
        fn chief_sc_free_error(err: *mut c_char);
    }

    struct CallbackContext {
        ring: Arc<Mutex<VisualRingBuffer>>,
        display: DisplayGeometry,
    }

    extern "C" fn on_frame(
        ctx: *mut c_void,
        bgra_base: *const u8,
        width: u32,
        height: u32,
        bytes_per_row: u32,
        display_id: u32,
        backing_scale: f64,
    ) {
        if ctx.is_null() || bgra_base.is_null() || width == 0 || height == 0 {
            return;
        }
        let stride = bytes_per_row as usize;
        let row_bytes = (width as usize).saturating_mul(4);
        if stride < row_bytes {
            return;
        }
        let total = stride.saturating_mul(height as usize);
        let raw_slice = unsafe { std::slice::from_raw_parts(bgra_base, total) };
        let fp = bgra_luma_fingerprint(raw_slice, width, height, stride);
        let now = Instant::now();

        let state = unsafe { &*(ctx as *const CallbackContext) };
        {
            let guard = state.ring.lock().unwrap_or_else(|e| e.into_inner());
            if guard.should_skip_static(fp, now) {
                return;
            }
        }

        // Pack rows tightly (remove CVPixelBuffer row alignment padding) into RAM.
        let mut packed = Vec::with_capacity(row_bytes * (height as usize));
        if stride == row_bytes {
            packed.extend_from_slice(&raw_slice[..row_bytes * (height as usize)]);
        } else {
            for y in 0..(height as usize) {
                let start = y * stride;
                packed.extend_from_slice(&raw_slice[start..start + row_bytes]);
            }
        }

        let mut display = state.display;
        display.display_id = display_id;
        if backing_scale.is_finite() && backing_scale > 0.0 {
            display.backing_scale = backing_scale;
        }

        let frame = LiveFrame {
            captured_at: now,
            display,
            width,
            height,
            bgra: Arc::new(packed),
            fingerprint: fp,
        };
        state
            .ring
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(frame);
    }

    pub struct ScStreamHandle {
        raw: *mut c_void,
        ctx_ptr: *mut CallbackContext,
        pub display_id: u32,
    }

    // `chief_sc_stop` synchronizes teardown before `ctx_ptr` is reclaimed.
    unsafe impl Send for ScStreamHandle {}

    impl ScStreamHandle {
        pub fn start(
            display: DisplayGeometry,
            ring: Arc<Mutex<VisualRingBuffer>>,
            fps: f64,
        ) -> Result<Self> {
            let ctx = Box::new(CallbackContext { ring, display });
            let ctx_ptr = Box::into_raw(ctx);
            let exclude_pid = std::process::id() as i32;
            let mut err_ptr: *mut c_char = std::ptr::null_mut();
            let raw = unsafe {
                chief_sc_start(
                    display.display_id,
                    exclude_pid,
                    fps,
                    on_frame,
                    ctx_ptr.cast::<c_void>(),
                    &mut err_ptr,
                )
            };
            if raw.is_null() {
                unsafe {
                    drop(Box::from_raw(ctx_ptr));
                }
                let msg = if !err_ptr.is_null() {
                    let s = unsafe { CStr::from_ptr(err_ptr).to_string_lossy().into_owned() };
                    unsafe { chief_sc_free_error(err_ptr) };
                    s
                } else {
                    "Failed to start ScreenCaptureKit live stream".into()
                };
                bail!("{msg}");
            }
            if !err_ptr.is_null() {
                unsafe { chief_sc_free_error(err_ptr) };
            }
            Ok(Self {
                raw,
                ctx_ptr,
                display_id: display.display_id,
            })
        }
    }

    impl Drop for ScStreamHandle {
        fn drop(&mut self) {
            if !self.raw.is_null() {
                unsafe { chief_sc_stop(self.raw) };
                self.raw = std::ptr::null_mut();
            }
            if !self.ctx_ptr.is_null() {
                unsafe {
                    drop(Box::from_raw(self.ctx_ptr));
                }
                self.ctx_ptr = std::ptr::null_mut();
            }
        }
    }
}

/// Runtime service managing the adaptive `ScreenCaptureKit` live buffer and Speech-Onset Pre-Staging.
pub struct LiveCaptureService {
    enabled: AtomicBool,
    ring: Arc<Mutex<VisualRingBuffer>>,
    #[cfg(target_os = "macos")]
    stream: Mutex<Option<macos_sc::ScStreamHandle>>,
    last_prestage_at: Mutex<Option<Instant>>,
}

impl Default for LiveCaptureService {
    fn default() -> Self {
        Self::new()
    }
}

impl LiveCaptureService {
    pub fn new() -> Self {
        Self {
            enabled: AtomicBool::new(false),
            ring: Arc::new(Mutex::new(VisualRingBuffer::default())),
            #[cfg(target_os = "macos")]
            stream: Mutex::new(None),
            last_prestage_at: Mutex::new(None),
        }
    }

    pub fn is_enabled(&self) -> bool {
        self.enabled.load(Ordering::Acquire)
    }

    /// Starts or stops the adaptive `ScreenCaptureKit` live stream.
    /// When disabled, immediately tears down `SCStream` and clears the RAM ring buffer.
    pub fn set_enabled(&self, enable: bool) -> Result<bool> {
        if !enable {
            self.stop();
            return Ok(false);
        }
        if !crate::tools::screen::has_screen_recording_permission() {
            crate::os::permissions::prompt_screen_recording_once();
            bail!("Screen Recording permission is required for Companion mode");
        }
        let target_display = resolve_active_display();
        #[cfg(target_os = "macos")]
        {
            let mut slot = self.stream.lock().unwrap_or_else(|e| e.into_inner());
            if slot.as_ref().is_some_and(|s| s.display_id == target_display.display_id) {
                self.enabled.store(true, Ordering::Release);
                return Ok(true);
            }
            *slot = None;
            let handle = macos_sc::ScStreamHandle::start(
                target_display,
                self.ring.clone(),
                LIVE_CAPTURE_FPS,
            )?;
            *slot = Some(handle);
        }
        #[cfg(not(target_os = "macos"))]
        let _ = target_display;

        self.enabled.store(true, Ordering::Release);
        tracing::info!(
            display_id = target_display.display_id,
            fps = LIVE_CAPTURE_FPS,
            "Companion ScreenCaptureKit live stream started"
        );
        Ok(true)
    }

    pub fn stop(&self) {
        self.enabled.store(false, Ordering::Release);
        #[cfg(target_os = "macos")]
        {
            let _ = self.stream.lock().unwrap_or_else(|e| e.into_inner()).take();
        }
        self.ring
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clear();
        tracing::info!("Companion ScreenCaptureKit live stream stopped");
    }

    pub fn shutdown(&self) {
        self.stop();
    }

    pub fn latest_frame(&self) -> Option<LiveFrame> {
        self.ring
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .latest()
    }

    pub fn keyframe_from_ago(&self, secs_ago: u64) -> Option<LiveFrame> {
        self.ring
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .keyframe_from_ago(secs_ago, Instant::now())
    }

    /// Rate-limiting gate for VAD Speech-Onset Pre-Staging.
    pub fn should_trigger_prestage(&self) -> bool {
        if !self.is_enabled() {
            return false;
        }
        let now = Instant::now();
        let mut last = self
            .last_prestage_at
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if last.is_some_and(|prev| {
            now.saturating_duration_since(prev) < Duration::from_millis(PRESTAGE_COOLDOWN_MS)
        }) {
            return false;
        }
        *last = Some(now);
        true
    }
}

impl Drop for LiveCaptureService {
    fn drop(&mut self) {
        self.stop();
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

/// Non-blocking Speech-Onset Pre-Staging hook called from VAD speech start.
/// While the user is still speaking, builds a fresh `ScreenIndex` from the live `SCStream`
/// buffer in the background so capture/OCR latency is eliminated by the time speech ends.
pub fn trigger_speech_onset_prestage(app: &tauri::AppHandle) {
    use tauri::Manager;
    let Some(service) = app.try_state::<LiveCaptureService>() else {
        return;
    };
    if !service.should_trigger_prestage() {
        return;
    }
    let handle = app.clone();
    tauri::async_runtime::spawn(async move {
        if let Err(error) = crate::tools::screen_index::prestage_from_live_buffer(&handle).await {
            tracing::debug!(%error, "Companion speech-onset pre-staging skipped");
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    fn solid_frame(val: u8, t: Instant) -> LiveFrame {
        let w = 64u32;
        let h = 64u32;
        let mut bgra = vec![0u8; (w * h * 4) as usize];
        for px in bgra.chunks_exact_mut(4) {
            px[0] = val;
            px[1] = val;
            px[2] = val;
            px[3] = 255;
        }
        let fp = bgra_luma_fingerprint(&bgra, w, h, (w * 4) as usize);
        LiveFrame {
            captured_at: t,
            display: DisplayGeometry::new(1, LogicalRect::new(0.0, 0.0, 1440.0, 900.0), 2.0, 900.0),
            width: w,
            height: h,
            bgra: Arc::new(bgra),
            fingerprint: fp,
        }
    }

    #[test]
    fn ring_buffer_skips_static_frames_and_caps_changed_keyframes() {
        let mut ring = VisualRingBuffer::default();
        let t0 = Instant::now();

        let f0 = solid_frame(32, t0);
        assert!(!ring.should_skip_static(f0.fingerprint, t0));
        ring.push(f0.clone());
        assert_eq!(ring.keyframe_count(), 1);

        // Identical fingerprint within static refresh window is skipped with zero copy.
        assert!(ring.should_skip_static(f0.fingerprint, t0 + Duration::from_millis(400)));

        // Pushing 12 distinct frames within 12s retains at most MAX_RING_KEYFRAMES (8).
        for i in 1..=12u8 {
            let f = solid_frame(i * 20, t0 + Duration::from_secs(u64::from(i)));
            ring.push(f);
        }
        assert_eq!(ring.keyframe_count(), MAX_RING_KEYFRAMES);

        // Recall keyframe from ~5 seconds ago.
        let recalled = ring
            .keyframe_from_ago(5, t0 + Duration::from_secs(12))
            .unwrap();
        assert_eq!(recalled.captured_at, t0 + Duration::from_secs(7));
    }
}
