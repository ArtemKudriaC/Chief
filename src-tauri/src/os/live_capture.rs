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
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

use crate::os::coords::{
    active_displays, display_for_rect, primary_display, DisplayGeometry, LogicalPoint, LogicalRect,
};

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
        fn chief_sc_start_pane_stream(
            display_id: u32,
            exclude_pid: i32,
            src_x: f64,
            src_y: f64,
            src_w: f64,
            src_h: f64,
            fps: f64,
            max_edge_px: u32,
            callback: ChiefScPaneFrameCallback,
            callback_ctx: *mut std::ffi::c_void,
            out_error: *mut *mut c_char,
        ) -> *mut std::ffi::c_void;
        fn chief_sc_stop_pane_stream(handle: *mut std::ffi::c_void);
    }

    type ChiefScPaneFrameCallback = extern "C" fn(
        ctx: *mut std::ffi::c_void,
        bgra_base: *const u8,
        width: u32,
        height: u32,
        bytes_per_row: u32,
        age_ms: f64,
    );

    extern "C" fn on_pane_frame(
        ctx: *mut std::ffi::c_void,
        bgra_base: *const u8,
        width: u32,
        height: u32,
        bytes_per_row: u32,
        age_ms: f64,
    ) {
        let arrived = Instant::now();
        if ctx.is_null() {
            return;
        }
        if bgra_base.is_null() {
            // The bridge's signal that ScreenCaptureKit ended the stream.
            unsafe { &*(ctx as *const PaneStreamShared) }.mark_ended();
            return;
        }
        if width == 0 || height == 0 {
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

        let shared = unsafe { &*(ctx as *const PaneStreamShared) };
        // ScreenCaptureKit already drops idle frames. The sparse fingerprint can miss a small
        // change, so only the scroll reader (which needs "did it move at all") filters by it.
        if shared.dedupe {
            let guard = shared.latest.lock().unwrap_or_else(|e| e.into_inner());
            if guard.as_ref().is_some_and(|f| f.fingerprint == fp) {
                // Frame content unchanged — skip full-buffer memcpy.
                return;
            }
        }

        let mut packed = Vec::with_capacity(row_bytes * (height as usize));
        if stride == row_bytes {
            packed.extend_from_slice(&raw_slice[..row_bytes * (height as usize)]);
        } else {
            for y in 0..(height as usize) {
                let start = y * stride;
                packed.extend_from_slice(&raw_slice[start..start + row_bytes]);
            }
        }
        // An implausible age means an unusable clock: fall back to the arrival time.
        let age = if (0.0..1000.0).contains(&age_ms) { age_ms / 1000.0 } else { 0.0 };
        shared.publish(ScanPaneFrame {
            width,
            height,
            bgra: Arc::new(packed),
            fingerprint: fp,
            seq: 0,
            at: arrived.checked_sub(Duration::from_secs_f64(age)).unwrap_or(arrived),
        });
    }

    #[cfg(debug_assertions)]
    pub(super) static ACTIVE_PANE_STREAMS: std::sync::atomic::AtomicUsize =
        std::sync::atomic::AtomicUsize::new(0);

    pub struct NativePaneStream {
        raw: *mut std::ffi::c_void,
        shared_ptr: *const PaneStreamShared,
    }

    unsafe impl Send for NativePaneStream {}
    unsafe impl Sync for NativePaneStream {}

    impl NativePaneStream {
        pub fn start(
            display: DisplayGeometry,
            pane_logical: LogicalRect,
            fps: f64,
            max_edge_px: u32,
            shared: Arc<PaneStreamShared>,
        ) -> Result<Self> {
            let local = pane_logical.to_display_local(&display);
            let shared_ptr = Arc::into_raw(shared);
            let exclude_pid = std::process::id() as i32;
            let mut err_ptr: *mut c_char = std::ptr::null_mut();
            let raw = unsafe {
                chief_sc_start_pane_stream(
                    display.display_id,
                    exclude_pid,
                    local.x,
                    local.y,
                    local.width,
                    local.height,
                    fps,
                    max_edge_px,
                    on_pane_frame,
                    shared_ptr.cast_mut().cast::<std::ffi::c_void>(),
                    &mut err_ptr,
                )
            };
            if raw.is_null() {
                unsafe {
                    drop(Arc::from_raw(shared_ptr));
                }
                let msg = if !err_ptr.is_null() {
                    let s = unsafe { CStr::from_ptr(err_ptr).to_string_lossy().into_owned() };
                    unsafe { chief_sc_free_error(err_ptr) };
                    s
                } else {
                    "Failed to start task-scoped pane SCStream".into()
                };
                bail!("{msg}");
            }
            if !err_ptr.is_null() {
                unsafe { chief_sc_free_error(err_ptr) };
            }
            #[cfg(debug_assertions)]
            ACTIVE_PANE_STREAMS.fetch_add(1, Ordering::Relaxed);
            Ok(Self { raw, shared_ptr })
        }

        pub fn shared(&self) -> &PaneStreamShared {
            unsafe { &*self.shared_ptr }
        }
    }

    impl Drop for NativePaneStream {
        fn drop(&mut self) {
            if !self.raw.is_null() {
                unsafe { chief_sc_stop_pane_stream(self.raw) };
                self.raw = std::ptr::null_mut();
                #[cfg(debug_assertions)]
                ACTIVE_PANE_STREAMS.fetch_sub(1, Ordering::Relaxed);
            }
            if !self.shared_ptr.is_null() {
                unsafe {
                    drop(Arc::from_raw(self.shared_ptr));
                }
                self.shared_ptr = std::ptr::null();
            }
        }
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

/// One pane-cropped 32-bit BGRA frame produced by the task-scoped [`ScanPaneStream`].
#[derive(Clone)]
pub struct ScanPaneFrame {
    pub width: u32,
    pub height: u32,
    pub bgra: Arc<Vec<u8>>,
    pub fingerprint: u64,
    pub seq: u64,
    /// When the compositor produced the frame (not when it reached this process).
    pub at: Instant,
}

/// Newest frame of one running `SCStream`, shared between its sample queue and the waiting turn.
pub struct PaneStreamShared {
    latest: Mutex<Option<ScanPaneFrame>>,
    seq: AtomicU64,
    notify: tokio::sync::Notify,
    dedupe: bool,
    /// ScreenCaptureKit ended the stream itself (the user stopped sharing, the display went away):
    /// `latest` is no longer the current screen.
    ended: std::sync::atomic::AtomicBool,
}

impl PaneStreamShared {
    fn new(dedupe: bool) -> Arc<Self> {
        Arc::new(Self {
            latest: Mutex::new(None),
            seq: AtomicU64::new(0),
            notify: tokio::sync::Notify::new(),
            dedupe,
            ended: std::sync::atomic::AtomicBool::new(false),
        })
    }

    fn mark_ended(&self) {
        tracing::warn!("ScreenCaptureKit ended the capture stream");
        self.ended.store(true, Ordering::Release);
        self.notify.notify_waiters();
    }

    fn has_ended(&self) -> bool {
        self.ended.load(Ordering::Acquire)
    }

    fn publish(&self, mut frame: ScanPaneFrame) {
        frame.seq = self.seq.fetch_add(1, Ordering::AcqRel) + 1;
        *self.latest.lock().unwrap_or_else(|e| e.into_inner()) = Some(frame);
        self.notify.notify_waiters();
    }

    fn latest(&self) -> Option<ScanPaneFrame> {
        self.latest.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }
}

/// Computes the exact feed-body `sourceRect` (global logical points) for `scan_scroll_ocr`:
/// - For two-pane messaging apps (Telegram, Slack, Discord, WhatsApp):
///   * When an `AXSplitter` / rightmost wide `AXScrollArea` left edge is detected, aligns cleanly
///     to `max(detected_x, window.x + 0.45 * width) + 8pt` (excluding divider line & sidebar text).
///   * When AX exposes no splitter (e.g., Qt Telegram), safely falls back to `48%` of window width
///     so narrower windows and folder sidebars do not leak chat-list noise into message OCR.
///   * Also trims the top chat header bar (~48–68pt) and bottom composer/mute bar (~44–62pt).
/// - For general scrollable apps: crops inside the window below the ~28–46pt titlebar.
pub fn compute_scan_pane_source_rect_with_split(
    window: LogicalRect,
    is_messaging: bool,
    detected_right_pane_x: Option<f64>,
) -> LogicalRect {
    if is_messaging {
        let min_safe_x = window.x + window.width * 0.45;
        let max_safe_x = (window.right() - 140.0).max(min_safe_x);
        let pane_x = match detected_right_pane_x.filter(|x| x.is_finite()) {
            Some(edge) if edge >= window.x + window.width * 0.25 && edge <= max_safe_x => {
                (edge.max(min_safe_x) + 8.0).min(max_safe_x)
            }
            _ => (window.x + window.width * 0.48).min(max_safe_x),
        };
        let pane_w = (window.right() - pane_x).max(80.0);
        let top_trim = (window.height * 0.08).clamp(48.0, 68.0);
        let bottom_trim = (window.height * 0.07).clamp(44.0, 62.0);
        let pane_y = window.y + top_trim;
        let pane_h = (window.height - top_trim - bottom_trim).max(120.0);
        LogicalRect::new(pane_x, pane_y, pane_w, pane_h).clamp_to(window)
    } else {
        let top_trim = (window.height * 0.05).clamp(28.0, 46.0);
        LogicalRect::new(
            window.x,
            window.y + top_trim,
            window.width.max(80.0),
            (window.height - top_trim).max(120.0),
        )
        .clamp_to(window)
    }
}

#[cfg(test)]
pub fn compute_scan_pane_source_rect(window: LogicalRect, is_messaging: bool) -> LogicalRect {
    compute_scan_pane_source_rect_with_split(window, is_messaging, None)
}

/// Native pane capture handles still owned by the app after the stop bridge returns.
#[cfg(all(debug_assertions, target_os = "macos"))]
pub(crate) fn active_scan_pane_streams() -> usize {
    macos_sc::ACTIVE_PANE_STREAMS.load(std::sync::atomic::Ordering::Relaxed)
}

/// Task-scoped temporary `SCStream` opened ONLY inside `scan_scroll_ocr` at 30 FPS cropped to
/// the target message pane (`sourceRect`), excluding Chief's own PID. Unconditionally torn down
/// on drop so zero persistent menu-bar capture indicator or idle overhead remains.
pub struct ScanPaneStream {
    #[cfg(target_os = "macos")]
    inner: macos_sc::NativePaneStream,
}

impl ScanPaneStream {
    pub fn start(pane_logical: LogicalRect) -> Result<Self> {
        if !crate::tools::screen::has_screen_recording_permission() {
            bail!("Screen Recording permission is required for fast pane streaming");
        }
        let displays = active_displays();
        let display = display_for_rect(&displays, pane_logical).unwrap_or_else(primary_display);
        #[cfg(target_os = "macos")]
        {
            let inner = macos_sc::NativePaneStream::start(
                display, pane_logical, 30.0, 2400, PaneStreamShared::new(true),
            )?;
            Ok(Self { inner })
        }
        #[cfg(not(target_os = "macos"))]
        {
            let _ = display;
            bail!("Task-scoped SCStream is available on macOS")
        }
    }

    pub fn latest_frame(&self) -> Option<ScanPaneFrame> {
        #[cfg(target_os = "macos")]
        {
            self.inner.shared().latest()
        }
        #[cfg(not(target_os = "macos"))]
        {
            None
        }
    }

    /// Waits up to `timeout_ms` for the initial pane frame right after stream start (~20–40ms).
    pub async fn wait_initial_frame(&self, timeout_ms: u64) -> Option<ScanPaneFrame> {
        if let Some(frame) = self.latest_frame() {
            return Some(frame);
        }
        #[cfg(target_os = "macos")]
        {
            let deadline = Instant::now() + Duration::from_millis(timeout_ms);
            let shared = self.inner.shared();
            loop {
                let notified = shared.notify.notified();
                tokio::pin!(notified);
                notified.as_mut().enable();
                if let Some(frame) = self.latest_frame() {
                    return Some(frame);
                }
                let rem = deadline.saturating_duration_since(Instant::now());
                if rem.is_zero() {
                    return self.latest_frame();
                }
                let _ = tokio::time::timeout(rem, notified).await;
            }
        }
        #[cfg(not(target_os = "macos"))]
        {
            let _ = timeout_ms;
            None
        }
    }

    /// Event-driven scroll-settle wait:
    /// 1. Waits up to `change_timeout_ms` for the pane fingerprint to differ from `prev_fp`.
    /// 2. Once movement is seen, waits until no new frame arrives for `stable_window_ms` (~65ms),
    ///    capped at `max_settle_ms` (~180ms), returning `(settled_frame, true)`.
    /// 3. If `prev_fp` never changed within `change_timeout_ms`, returns `(latest, false)`.
    pub async fn wait_for_scroll_settle(
        &self,
        prev_fp: u64,
        change_timeout_ms: u64,
        stable_window_ms: u64,
        max_settle_ms: u64,
    ) -> Option<(ScanPaneFrame, bool)> {
        #[cfg(target_os = "macos")]
        {
            let shared = self.inner.shared();
            let change_deadline = Instant::now() + Duration::from_millis(change_timeout_ms);

            // Phase 1: wait for first frame whose fingerprint differs from `prev_fp`.
            let mut current = loop {
                let notified = shared.notify.notified();
                tokio::pin!(notified);
                notified.as_mut().enable();
                if let Some(cur) = self.latest_frame() {
                    if cur.fingerprint != prev_fp {
                        break cur;
                    }
                }
                let rem = change_deadline.saturating_duration_since(Instant::now());
                if rem.is_zero() {
                    return self.latest_frame().map(|f| {
                        let moved = f.fingerprint != prev_fp;
                        (f, moved)
                    });
                }
                let _ = tokio::time::timeout(rem, notified).await;
            };

            // Phase 2: wait for scroll animation/momentum to settle (`stable_window_ms` quiet).
            let settle_deadline = Instant::now() + Duration::from_millis(max_settle_ms);
            loop {
                let rem_total = settle_deadline.saturating_duration_since(Instant::now());
                if rem_total.is_zero() {
                    return Some((current, true));
                }
                let wait = Duration::from_millis(stable_window_ms).min(rem_total);
                let notified = shared.notify.notified();
                tokio::pin!(notified);
                notified.as_mut().enable();
                if let Some(latest) = self.latest_frame() {
                    if latest.seq != current.seq {
                        current = latest;
                        continue;
                    }
                }
                match tokio::time::timeout(wait, notified).await {
                    Ok(()) => {
                        if let Some(latest) = self.latest_frame() {
                            current = latest;
                        }
                    }
                    Err(_) => {
                        // Quiet for `stable_window_ms` — frame is sharp and settled!
                        if let Some(latest) = self.latest_frame() {
                            current = latest;
                        }
                        return Some((current, true));
                    }
                }
            }
        }
        #[cfg(not(target_os = "macos"))]
        {
            let _ = (prev_fp, change_timeout_ms, stable_window_ms, max_settle_ms);
            None
        }
    }
}

// ---------------------------------------------------------------- Burst stream (60 fps, one turn)

const BURST_FPS: f64 = 60.0;
/// Hard ceiling on waiting for a click to change the window.
pub const BURST_CHANGE_CEILING: Duration = Duration::from_millis(250);
/// Changed pixels elsewhere in the window (a clock, a caret) do not prove the click landed: such
/// a frame is accepted only this long after the action.
const BURST_WEAK_CHANGE_DELAY: Duration = Duration::from_millis(60);
/// No newer frame for this long (just over one 60 fps interval) means the repaint is complete.
const BURST_QUIET: Duration = Duration::from_millis(18);
/// A page that animates forever is never quiet: take the newest frame this long after the change.
const BURST_MAX_SETTLE: Duration = Duration::from_millis(60);

static BURSTS_RUNNING: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// `true` while any 60 fps burst stream is alive (until the native stream has really stopped).
pub fn burst_fps_active() -> bool {
    BURSTS_RUNNING.load(Ordering::Acquire) > 0
}

/// 60 fps capture of one display for the length of one active multi-step turn. Owned by the turn's
/// future, so success, error, cancellation and an aborted task all stop it through `Drop`.
pub struct BurstStream {
    shared: Arc<PaneStreamShared>,
    display: DisplayGeometry,
    started: Instant,
    stop: Option<Box<dyn FnOnce() + Send + Sync>>,
}

/// What one post-action wait saw.
pub struct BurstWait {
    pub frame: LiveFrame,
    pub wait_ms: u64,
    pub changed: bool,
    /// The spot under the last click looks different now.
    pub click_repainted: bool,
}

impl BurstStream {
    /// Blocking (~50-150 ms): run it off the async threads.
    pub fn start() -> Result<Self> {
        if !crate::tools::screen::has_screen_recording_permission() {
            bail!("Screen Recording permission is not granted");
        }
        let display = resolve_active_display();
        #[cfg(target_os = "macos")]
        {
            let shared = PaneStreamShared::new(false);
            let native = macos_sc::NativePaneStream::start(
                display, display.bounds, BURST_FPS, 3840, shared.clone(),
            )?;
            Ok(Self::with_stop(shared, display, move || drop(native)))
        }
        #[cfg(not(target_os = "macos"))]
        {
            let _ = (display, BURST_FPS);
            bail!("Burst capture is available on macOS")
        }
    }

    fn with_stop(
        shared: Arc<PaneStreamShared>,
        display: DisplayGeometry,
        stop: impl FnOnce() + Send + Sync + 'static,
    ) -> Self {
        BURSTS_RUNNING.fetch_add(1, Ordering::AcqRel);
        tracing::info!(fps = BURST_FPS, "burst_capture_started");
        Self { shared, display, started: Instant::now(), stop: Some(Box::new(stop)) }
    }

    pub fn covers(&self, window: LogicalRect) -> bool {
        !self.shared.has_ended() && self.display.bounds.contains_point(window.center())
    }

    fn live(&self, frame: ScanPaneFrame) -> LiveFrame {
        LiveFrame {
            display: self.display,
            width: frame.width,
            height: frame.height,
            bgra: frame.bgra,
            fingerprint: frame.fingerprint,
        }
    }

    /// The screen as it is now: the stream sends a frame only when something changed.
    pub fn latest_frame(&self) -> Option<LiveFrame> {
        if self.shared.has_ended() {
            return None;
        }
        self.shared.latest().map(|frame| self.live(frame))
    }

    /// Returns the first complete frame composed after `acted_at` whose `window` differs from
    /// `before`, waiting on stream events only. A change under the last click proves the click
    /// landed; a change elsewhere has to outlive `BURST_WEAK_CHANGE_DELAY`. With no change the
    /// newest frame comes back at `BURST_CHANGE_CEILING` with `changed = false`. `None` once the
    /// stream has ended: the caller then takes a one-shot capture.
    pub async fn wait_changed(
        &self,
        before: &LiveFrame,
        acted_at: Instant,
        window: LogicalRect,
        last_click: Option<LogicalPoint>,
    ) -> Option<BurstWait> {
        use crate::tools::sequence::{changed_cells, luma_grid, patch_around, WAIT_SETTLED_NOISE_THRESHOLD};
        const PATCH: u32 = 32;
        let window_grid = |frame: &LiveFrame| luma_grid(frame, window, 64, 64);
        let patch = last_click.map(|pt| patch_around(pt).clamp_to(self.display.bounds));
        let before_window = window_grid(before);
        let before_patch = patch.map(|rect| luma_grid(before, rect, PATCH, PATCH));
        let patch_noise = (f64::from(PATCH * PATCH) * WAIT_SETTLED_NOISE_THRESHOLD) as usize;

        let deadline = acted_at + BURST_CHANGE_CEILING;
        let mut seen_seq = 0u64;
        let mut changed_since: Option<Instant> = None;
        let (mut strong, mut weak) = (false, false);
        loop {
            let notified = self.shared.notify.notified();
            tokio::pin!(notified);
            notified.as_mut().enable();
            if self.shared.has_ended() {
                return None;
            }
            let newest = self.shared.latest()?;
            let now = Instant::now();
            if newest.seq != seen_seq {
                seen_seq = newest.seq;
                let live = self.live(newest.clone());
                weak = changed_cells(&before_window, &window_grid(&live)) > 0;
                strong = patch.zip(before_patch.as_ref()).is_some_and(|(rect, before)| {
                    changed_cells(before, &luma_grid(&live, rect, PATCH, PATCH)) > patch_noise
                });
                changed_since = if strong || weak { changed_since.or(Some(now)) } else { None };
            }
            let weak_ready = acted_at + BURST_WEAK_CHANGE_DELAY;
            // Nothing newer than the action after the weak delay: the screen is still this frame.
            let fresh = newest.at > acted_at || now >= weak_ready;
            let quiet_at = newest.at.max(acted_at) + BURST_QUIET;
            let settled_at = changed_since.map(|t| quiet_at.min(t + BURST_MAX_SETTLE));
            let ready_at = settled_at.map(|t| if strong && newest.at > acted_at { t } else { t.max(weak_ready) });
            let done = fresh && ready_at.is_some_and(|t| now >= t);
            if done || now >= deadline {
                return Some(BurstWait {
                    frame: self.live(newest),
                    wait_ms: now.saturating_duration_since(acted_at).as_millis() as u64,
                    changed: strong || weak,
                    click_repainted: strong,
                });
            }
            let wake = ready_at.unwrap_or(deadline).min(deadline).max(now + Duration::from_millis(1));
            let _ = tokio::time::timeout(wake - now, notified).await;
        }
    }
}

impl Drop for BurstStream {
    fn drop(&mut self) {
        let Some(stop) = self.stop.take() else { return };
        let (frames, ran_ms) = (self.shared.seq.load(Ordering::Acquire), self.started.elapsed().as_millis() as u64);
        // Counted down even if the thread cannot start: the closure is then dropped right here,
        // which still stops the native stream.
        struct Running;
        impl Drop for Running {
            fn drop(&mut self) {
                BURSTS_RUNNING.fetch_sub(1, Ordering::AcqRel);
            }
        }
        let running = Running;
        // Stopping waits for ScreenCaptureKit, so it must not block the async thread.
        let _ = std::thread::Builder::new().name("chief-burst-stop".into()).spawn(move || {
            let running = running;
            stop();
            drop(running);
            tracing::info!(frames, ran_ms, "burst_capture_stopped");
        });
    }
}

/// Captures a single native-resolution display frame on demand via `SCScreenshotManager`
/// (excluding Chief's own PID) with zero persistent stream and zero disk writes.
/// Captures a single native-resolution frame for the specified `display` (in-memory BGRA).
pub fn capture_display_once(display: DisplayGeometry) -> Result<LiveFrame> {
    #[cfg(target_os = "macos")]
    {
        macos_sc::capture_once(display)
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = display;
        bail!("Native display capture is only available on macOS")
    }
}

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
    use tauri::Manager;
    // 1. Speech-Onset Freeze: instantaneously pause any running `ui_act_sequence` BEFORE the next
    //    atomic step so zero stray clicks fire during the VAD silence tail.
    crate::brain::steer::freeze_active_sequence_on_speech_onset(app);

    // 2. Speech-Onset HTTP/2 TLS Connection Warmer: keep persistent `TCP_NODELAY` TLS pool warm.
    if let Some(brain) = app.try_state::<crate::brain::Brain>() {
        brain.warm_connection();
    }

    // 3. Never trigger a TCC permission prompt during passive voice onset.
    crate::audio::hotwords::refresh_live_hotwords();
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

    start_frame_sampler(app);
    speculative_prep();

    let handle = app.clone();
    tauri::async_runtime::spawn(async move {
        let res = crate::tools::screen_index::prestage_one_shot(&handle).await;
        prestage_throttle().in_flight.store(false, Ordering::Release);
        if let Err(error) = res {
            tracing::debug!(%error, "Speech-onset one-shot ScreenIndex pre-staging skipped");
        }
    });
}

// ---------------------------------------------------------------- Frame ring (1 slot, 2 fps)

/// A frame is served from the ring only while younger than this and newer than Chief's last
/// synthetic input; anything older takes a cold capture.
pub const RING_FRESH: Duration = Duration::from_millis(500);
const RING_INTERVAL: Duration = Duration::from_millis(500);
/// The sampler stops by itself after this long even if a turn never returns to Idle.
const RING_MAX_RUN: Duration = Duration::from_secs(120);
/// Share of 32×32 luma cells that must change before a frame counts as new (cursor blink and
/// clock ticks stay below it), so an unchanged screen reuses its JPEG.
pub const RING_DIFF_THRESHOLD: f64 = 0.005;

/// Vision image size: MEDIUM first (faster, fewer image tokens), HIGH for a retry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VisionResolution {
    Medium,
    High,
}

impl VisionResolution {
    pub fn for_attempt(previous_captures_this_turn: usize) -> Self {
        if previous_captures_this_turn == 0 { Self::Medium } else { Self::High }
    }

    pub fn max_edge(self) -> u32 {
        match self {
            Self::Medium => 1024,
            Self::High => crate::tools::screen::MAX_SCREEN_VISION_EDGE,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Medium => "medium",
            Self::High => "high",
        }
    }
}

#[derive(Debug, PartialEq, Eq)]
pub struct EncodedFrame {
    pub base64: String,
    pub width: u32,
    pub height: u32,
    pub bytes: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FrameServe {
    pub frame_age_ms: u64,
    pub frame_encode_skipped: bool,
}

type EncodeKey = (VisionResolution, [i64; 4]);

struct RingSlot {
    frame: LiveFrame,
    grid: Vec<u8>,
    at: Instant,
    encoded: Vec<(EncodeKey, Arc<EncodedFrame>)>,
}

#[derive(Default)]
pub struct FrameRing {
    slot: Mutex<Option<RingSlot>>,
    input_at: Mutex<Option<Instant>>,
}

fn encode_key(res: VisionResolution, crop: LogicalRect) -> EncodeKey {
    (res, [crop.x, crop.y, crop.width, crop.height].map(|v| v.round() as i64))
}

impl FrameRing {
    /// Stores a new frame. A frame whose pixels match the held one (below the diff threshold)
    /// only refreshes its timestamp and keeps the JPEGs already encoded from it.
    pub fn offer(&self, frame: LiveFrame, at: Instant) -> bool {
        let grid = crate::tools::sequence::luma_grid_32x32(&frame, frame.display.bounds);
        let mut slot = self.slot.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(held) = slot.as_mut() {
            let same_shape = held.frame.width == frame.width
                && held.frame.height == frame.height
                && held.frame.display.display_id == frame.display.display_id;
            if same_shape && crate::tools::sequence::grid_changed_fraction_32x32(&held.grid, &grid) <= RING_DIFF_THRESHOLD {
                held.at = at;
                return false;
            }
        }
        *slot = Some(RingSlot { frame, grid, at, encoded: Vec::new() });
        true
    }

    /// Chief is about to change the screen: nothing captured before `at` may be served.
    pub fn invalidate_at(&self, at: Instant) {
        *self.input_at.lock().unwrap_or_else(|e| e.into_inner()) = Some(at);
    }

    pub fn clear(&self) {
        *self.slot.lock().unwrap_or_else(|e| e.into_inner()) = None;
    }

    pub fn fresh_frame(&self, now: Instant) -> Option<(LiveFrame, u64)> {
        let input_at = *self.input_at.lock().unwrap_or_else(|e| e.into_inner());
        let slot = self.slot.lock().unwrap_or_else(|e| e.into_inner());
        let held = slot.as_ref()?;
        let age = now.saturating_duration_since(held.at);
        let after_input = input_at.is_none_or(|input| held.at > input);
        (age <= RING_FRESH && after_input).then(|| (held.frame.clone(), age.as_millis() as u64))
    }

    /// Returns a recently captured frame for `display_id` (up to 30 s old) strictly for local
    /// UI surface-brightness adaptation (light vs dark frosted overlay), never for LLM vision.
    pub fn recent_frame_for_surface(&self, display_id: u32, now: Instant) -> Option<LiveFrame> {
        const SURFACE_MAX_AGE: Duration = Duration::from_secs(30);
        let slot = self.slot.lock().unwrap_or_else(|e| e.into_inner());
        let held = slot.as_ref()?;
        let age = now.saturating_duration_since(held.at);
        (age <= SURFACE_MAX_AGE && held.frame.display.display_id == display_id)
            .then(|| held.frame.clone())
    }

    /// The JPEG of the fresh frame cropped to `crop`, encoding only when this frame has not been
    /// encoded at this size before. `None` means no fresh frame: take a cold capture.
    pub fn encoded(
        &self,
        crop: LogicalRect,
        res: VisionResolution,
        now: Instant,
        encode: impl FnOnce(&LiveFrame) -> Result<EncodedFrame>,
    ) -> Option<Result<(Arc<EncodedFrame>, FrameServe)>> {
        let (frame, frame_age_ms) = self.fresh_frame(now)?;
        let key = encode_key(res, crop);
        {
            let slot = self.slot.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(hit) = slot
                .as_ref()
                .filter(|held| held.frame.fingerprint == frame.fingerprint)
                .and_then(|held| held.encoded.iter().find(|(k, _)| *k == key))
            {
                return Some(Ok((hit.1.clone(), FrameServe { frame_age_ms, frame_encode_skipped: true })));
            }
        }
        let encoded = match encode(&frame) {
            Ok(encoded) => Arc::new(encoded),
            Err(error) => return Some(Err(error)),
        };
        let mut slot = self.slot.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(held) = slot.as_mut().filter(|held| Arc::ptr_eq(&held.frame.bgra, &frame.bgra)) {
            held.encoded.push((key, encoded.clone()));
        }
        Some(Ok((encoded, FrameServe { frame_age_ms, frame_encode_skipped: false })))
    }
}

pub fn frame_ring() -> &'static FrameRing {
    static RING: OnceLock<FrameRing> = OnceLock::new();
    RING.get_or_init(FrameRing::default)
}

/// A fresh ring frame, or a cold one-shot capture when the ring has none.
pub fn latest_or_capture() -> Result<LiveFrame> {
    match frame_ring().fresh_frame(Instant::now()) {
        Some((frame, frame_age_ms)) => {
            tracing::info!(frame_age_ms, source = "ring", "screen_frame_served");
            Ok(frame)
        }
        None => {
            let started = Instant::now();
            let frame = capture_active_display_once()?;
            let capture_ms = started.elapsed().as_millis() as u64;
            tracing::info!(frame_age_ms = 0u64, capture_ms, source = "cold", "screen_frame_served");
            Ok(frame)
        }
    }
}

fn sampler_sleep(capture_took: Duration) -> Duration {
    RING_INTERVAL.saturating_sub(capture_took).max(Duration::from_millis(50))
}

pub(crate) fn sampler_should_run(
    phase: crate::state::Phase,
    followup_waiting: bool,
    ran: Duration,
) -> bool {
    phase != crate::state::Phase::Idle && !followup_waiting && ran < RING_MAX_RUN
}

static SAMPLER_RUNNING: AtomicBool = AtomicBool::new(false);

/// Samples the active display at 2 fps on its own thread while a voice session is active, and
/// stops (dropping the held frame) as soon as Chief returns to Idle or enters silent follow-up
/// waiting. Nothing runs while idle or silently waiting for speech.
pub fn start_frame_sampler(app: &tauri::AppHandle) {
    use tauri::Manager;
    if app.state::<crate::state::AppState>().followup_waiting() {
        return;
    }
    if SAMPLER_RUNNING.swap(true, Ordering::AcqRel) {
        return;
    }
    let app = app.clone();
    let spawned = std::thread::Builder::new()
        .name("chief-frame-ring".into())
        .spawn(move || {
            let started = Instant::now();
            let state = app.state::<crate::state::AppState>();
            let mut first = true;
            while sampler_should_run(state.phase(), state.followup_waiting(), started.elapsed()) {
                let tick = Instant::now();
                if burst_fps_active() {
                    // The 60 fps burst already streams this display; a cold shot would only slow it.
                } else if crate::privacy::guard_frontmost().is_ok() {
                    match capture_active_display_once() {
                        Ok(frame) => {
                            frame_ring().offer(frame, Instant::now());
                            if std::mem::take(&mut first) {
                                tracing::info!(first_frame_ms = started.elapsed().as_millis() as u64, "frame_ring_started");
                            }
                        }
                        Err(error) => tracing::debug!(%error, "frame_ring capture failed"),
                    }
                } else {
                    frame_ring().clear();
                }
                // Count the interval from the start of the capture (~140 ms), or every frame is
                // older than RING_FRESH before the next one lands (live run 17:55:58).
                std::thread::sleep(sampler_sleep(tick.elapsed()));
            }
            frame_ring().clear();
            SAMPLER_RUNNING.store(false, Ordering::Release);
        });
    if spawned.is_err() {
        SAMPLER_RUNNING.store(false, Ordering::Release);
    }
}

/// What was in front while the user spoke, captured locally (no model call) on speech onset.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SpeculativeContext {
    pub pid: i32,
    pub app_name: String,
    pub window_title: String,
    pub focused_role: String,
}

static SPECULATIVE: Mutex<Option<SpeculativeContext>> = Mutex::new(None);

pub fn speculative_context() -> Option<SpeculativeContext> {
    SPECULATIVE.lock().unwrap_or_else(|e| e.into_inner()).clone()
}

fn speculative_prep() {
    let _ = std::thread::Builder::new()
        .name("chief-speculative-prep".into())
        .spawn(|| {
            use crate::os::ax::AppAutomation;
            let started = Instant::now();
            let os = crate::os::current();
            let Some((pid, app_name)) = os.frontmost_app() else { return };
            let window_title = os
                .on_screen_windows_ordered()
                .unwrap_or_default()
                .into_iter()
                .find(|w| w.pid == pid)
                .map(|w| w.title)
                .unwrap_or_default();
            let focused_role = os.focused_element_for_pid(pid).map(|f| f.role).unwrap_or_default();
            let mut frame_ready = frame_ring().fresh_frame(Instant::now()).is_some();
            if !frame_ready && crate::privacy::guard_frontmost().is_ok() {
                if let Ok(frame) = capture_active_display_once() {
                    frame_ring().offer(frame, Instant::now());
                    frame_ready = true;
                }
            }
            *SPECULATIVE.lock().unwrap_or_else(|e| e.into_inner()) = Some(SpeculativeContext {
                pid,
                app_name: app_name.clone(),
                window_title,
                focused_role: focused_role.clone(),
            });
            tracing::info!(
                speculative_prep_ms = started.elapsed().as_millis() as u64,
                app = %app_name,
                focused_role = %focused_role,
                frame_ready,
                "speculative_prep"
            );
        });
}

#[cfg(test)]
mod tests {
    use super::*;

    fn solid(value: u8) -> LiveFrame {
        let display = crate::os::coords::primary_display();
        LiveFrame {
            display,
            width: 64,
            height: 64,
            bgra: Arc::new(vec![value; 64 * 64 * 4]),
            fingerprint: u64::from(value),
        }
    }

    #[test]
    fn ring_reuses_the_jpeg_of_an_unchanged_screen_and_serves_fresh_frames_without_capture() {
        let ring = FrameRing::default();
        let t0 = Instant::now();
        let crop = crate::os::coords::primary_display().bounds;
        assert!(ring.encoded(crop, VisionResolution::Medium, t0, |_| unreachable!()).is_none(), "empty ring: cold capture");

        assert!(ring.offer(solid(40), t0));
        let encodes = std::cell::Cell::new(0);
        let encode = |_: &LiveFrame| {
            encodes.set(encodes.get() + 1);
            Ok(EncodedFrame { base64: "jpeg".into(), width: 64, height: 64, bytes: 4 })
        };
        let (_, first) = ring.encoded(crop, VisionResolution::Medium, t0, encode).unwrap().unwrap();
        assert!(!first.frame_encode_skipped);

        let t1 = t0 + Duration::from_millis(300);
        assert!(!ring.offer(solid(40), t1), "identical pixels are not a new frame");
        let (_, second) = ring.encoded(crop, VisionResolution::Medium, t1 + Duration::from_millis(100), encode).unwrap().unwrap();
        assert!(second.frame_encode_skipped, "frame_encode_skipped=true");
        assert_eq!(second.frame_age_ms, 100, "served from RAM, no cold capture");
        assert_eq!(encodes.get(), 1);

        let (_, high) = ring.encoded(crop, VisionResolution::High, t1, encode).unwrap().unwrap();
        assert!(!high.frame_encode_skipped, "another size is a new encode");

        assert!(ring.offer(solid(200), t1 + Duration::from_millis(50)), "changed pixels replace the frame");
        assert!(ring.fresh_frame(t1 + Duration::from_millis(50) + RING_FRESH + Duration::from_millis(1)).is_none(), "older than 500 ms");

        let t2 = t1 + Duration::from_millis(60);
        ring.invalidate_at(t2);
        assert!(ring.fresh_frame(t2).is_none(), "never a frame from before Chief's own input");
    }

    #[test]
    fn sampler_runs_only_during_a_session_and_resolution_steps_up_on_retry() {
        use crate::state::Phase;
        assert!(!sampler_should_run(Phase::Idle, false, Duration::ZERO));
        assert!(
            !sampler_should_run(Phase::Listening, true, Duration::from_secs(1)),
            "silent open follow-up must capture zero live_capture frames"
        );
        assert!(sampler_should_run(Phase::Listening, false, Duration::from_secs(1)));
        assert!(!sampler_should_run(Phase::Acting, false, RING_MAX_RUN));
        assert_eq!(VisionResolution::for_attempt(0), VisionResolution::Medium);
        assert_eq!(VisionResolution::for_attempt(1), VisionResolution::High);
        assert!(VisionResolution::Medium.max_edge() < VisionResolution::High.max_edge());
    }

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

    #[test]
    fn the_sampler_keeps_a_frame_younger_than_the_fresh_window() {
        // A 140 ms capture plus a fixed 500 ms sleep left every frame 640 ms old at worst.
        assert!(Duration::from_millis(140) + sampler_sleep(Duration::from_millis(140)) <= RING_FRESH);
        assert_eq!(sampler_sleep(Duration::from_secs(2)), Duration::from_millis(50), "a slow capture never spins");
    }

    fn burst_test_display() -> DisplayGeometry {
        DisplayGeometry::new(1, LogicalRect::new(0.0, 0.0, 256.0, 256.0), 1.0, 256.0)
    }

    /// A 256x256 pt screen with one dark 40x40 button at `button` and an optional ticking clock.
    fn screen(button: (usize, usize), clock: u8) -> ScanPaneFrame {
        let mut bgra = vec![255u8; 256 * 256 * 4];
        let mut fill = |x0: usize, y0: usize, size: usize, value: u8| {
            for y in y0..y0 + size {
                for x in x0..x0 + size {
                    bgra[(y * 256 + x) * 4..][..3].fill(value);
                }
            }
        };
        fill(button.0, button.1, 40, 20);
        fill(0, 0, 8, clock);
        ScanPaneFrame { width: 256, height: 256, bgra: Arc::new(bgra), fingerprint: 0, seq: 0, at: Instant::now() }
    }

    /// Burst streams share one process-wide counter, so these tests take turns.
    static BURST_TESTS: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

    async fn wait_until_idle() {
        for _ in 0..200 {
            if !burst_fps_active() {
                return;
            }
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        panic!("burst stream is still counted as running");
    }

    #[tokio::test]
    async fn burst_stops_on_success_error_and_an_aborted_turn() {
        let _serial = BURST_TESTS.lock().await;
        let stops = Arc::new(AtomicU64::new(0));
        let open = |stops: Arc<AtomicU64>| {
            BurstStream::with_stop(PaneStreamShared::new(false), burst_test_display(), move || {
                stops.fetch_add(1, Ordering::SeqCst);
            })
        };

        let turn = |fail: bool, stops: Arc<AtomicU64>| async move {
            let _burst = open(stops);
            assert!(burst_fps_active());
            if fail {
                bail!("tool error in the middle of a turn");
            }
            Ok(())
        };
        turn(false, stops.clone()).await.unwrap();
        wait_until_idle().await;
        assert_eq!(stops.load(Ordering::SeqCst), 1);

        turn(true, stops.clone()).await.unwrap_err();
        wait_until_idle().await;
        assert_eq!(stops.load(Ordering::SeqCst), 2, "an error must stop the stream");

        let burst = open(stops.clone());
        let hung = tokio::spawn(async move {
            let _burst = burst;
            std::future::pending::<()>().await;
        });
        tokio::task::yield_now().await;
        hung.abort();
        let _ = hung.await;
        wait_until_idle().await;
        assert_eq!(stops.load(Ordering::SeqCst), 3, "an aborted turn must stop the stream");
    }

    #[tokio::test]
    async fn burst_wait_returns_the_repaint_under_the_click_not_a_clock_tick_or_a_stale_frame() {
        let _serial = BURST_TESTS.lock().await;
        let shared = PaneStreamShared::new(false);
        let burst = BurstStream::with_stop(shared.clone(), burst_test_display(), || {});
        let window = burst_test_display().bounds;
        let clicked = Some(LogicalPoint::new(60.0, 60.0));

        shared.publish(screen((40, 40), 0));
        let before = burst.latest_frame().unwrap();
        let acted_at = Instant::now();
        let feed = shared.clone();
        let feeder = tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(10)).await;
            feed.publish(screen((40, 40), 200)); // only the page clock moved
            tokio::time::sleep(Duration::from_millis(20)).await;
            feed.publish(screen((160, 160), 200)); // the click took effect
        });
        let seen = burst.wait_changed(&before, acted_at, window, clicked).await.unwrap();
        feeder.await.unwrap();
        assert!(seen.changed);
        assert_eq!(seen.frame.bgra[(180 * 256 + 180) * 4], 20, "the new button is in the frame");
        assert_eq!(seen.frame.bgra[(60 * 256 + 60) * 4], 255, "the old button is gone");
        assert!((25..200).contains(&seen.wait_ms), "waited {} ms", seen.wait_ms);

        // Nothing changes: the ceiling ends the wait and says so.
        let before = burst.latest_frame().unwrap();
        let seen = burst.wait_changed(&before, Instant::now(), window, clicked).await.unwrap();
        assert!(!seen.changed);
        assert!((250..400).contains(&seen.wait_ms), "ceiling, got {} ms", seen.wait_ms);
        drop(burst);
        wait_until_idle().await;
    }

    #[tokio::test]
    async fn a_burst_ended_by_the_system_never_serves_its_last_frame() {
        let _serial = BURST_TESTS.lock().await;
        let shared = PaneStreamShared::new(false);
        let burst = BurstStream::with_stop(shared.clone(), burst_test_display(), || {});
        let window = burst_test_display().bounds;
        shared.publish(screen((40, 40), 0));
        let before = burst.latest_frame().unwrap();
        assert!(burst.covers(window));
        let feeder = tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(10)).await;
            shared.mark_ended();
        });
        assert!(burst.wait_changed(&before, Instant::now(), window, None).await.is_none());
        feeder.await.unwrap();
        assert!(!burst.covers(window));
        assert!(burst.latest_frame().is_none());
        drop(burst);
        wait_until_idle().await;
    }

    #[tokio::test]
    async fn burst_wait_takes_the_last_frame_of_a_batch_repaint() {
        let _serial = BURST_TESTS.lock().await;
        let shared = PaneStreamShared::new(false);
        let burst = BurstStream::with_stop(shared.clone(), burst_test_display(), || {});
        shared.publish(screen((40, 40), 0));
        let before = burst.latest_frame().unwrap();
        let acted_at = Instant::now();
        let feed = shared.clone();
        let feeder = tokio::spawn(async move {
            for x in [100, 130, 160] {
                tokio::time::sleep(Duration::from_millis(6)).await;
                feed.publish(screen((x, 160), 0));
            }
        });
        let seen = burst
            .wait_changed(&before, acted_at, burst_test_display().bounds, Some(LogicalPoint::new(60.0, 60.0)))
            .await
            .unwrap();
        feeder.await.unwrap();
        assert_eq!(seen.frame.bgra[(180 * 256 + 190) * 4], 20, "a half-finished repaint was returned");
        drop(burst);
        wait_until_idle().await;
    }
}
