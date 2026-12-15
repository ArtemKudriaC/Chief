//! Phase 3 Module 4 — Closed-Loop Local 30 FPS Primitives.
//!
//! Runs deterministic, sub-50ms local vision/AX feedback loops in Rust using a task-scoped RAII
//! `ScanPaneStream` (~30 FPS, Chief PID excluded, unconditional `Drop` teardown) and
//! `PointerGuardHandle` (hardware-delta `CGEventTap` + `Esc × 2`):
//! 1. `wait_and_act` — reacts in ~20–40ms to pixel changes, text appearing/disappearing, or AX
//!    controls becoming enabled without burning LLM polling turns.
//! 2. `scroll_until` — pipelined pixel-scroll + parallel 3-worker ANE OCR search with `AtomicBool`
//!    early stop and optional highlight on the matched element.
//! 3. `drag_to_value` — closed-loop slider/scrubber dragging reading live `AXValue` / adjacent OCR
//!    numbers with a `200ms` Action Preview trajectory.
//! 4. `capture_filmstrip` — 2–4s temporal capture selecting up to 4 highest-delta keyframes and
//!    compositing them in RAM into a `2×2` JPEG contact sheet with burned-in timestamps.

use anyhow::{bail, Context, Result};
use base64::Engine;
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tauri::AppHandle;

use crate::os::ax::{self, AppAutomation};
use crate::os::coords::{
    active_displays, display_for_rect, primary_display, DisplayGeometry, LogicalPoint, LogicalRect,
};
use crate::os::live_capture::{
    compute_scan_pane_source_rect_with_split, ScanPaneFrame, ScanPaneStream,
};
use crate::os::overlay;
use crate::os::pointer_guard::PointerGuardHandle;
use crate::os::vision_ocr::{self, RawOcrBox};
use crate::tools::app_ui::{scroll_pixel_delta_for_pane, ScrollDirection};
use crate::tools::screen_index::ScreenIndex;
use crate::tools::Output;

pub const DEFAULT_WAIT_TIMEOUT_MS: u64 = 15_000;
pub const MAX_WAIT_TIMEOUT_MS: u64 = 60_000;
pub const DEFAULT_SCROLL_UNTIL_MAX_PAGES: usize = 25;
pub const MAX_SCROLL_UNTIL_PAGES: usize = 50;
pub const DEFAULT_DRAG_MAX_STEPS: usize = 8;
pub const MAX_DRAG_STEPS: usize = 16;
pub const DEFAULT_FILMSTRIP_DURATION_MS: u64 = 2_000;
pub const MAX_FILMSTRIP_DURATION_MS: u64 = 4_000;
pub const DEFAULT_FILMSTRIP_FRAMES: usize = 4;

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum WaitCondition {
    PixelChange,
    TextAppears { text: String },
    TextDisappears { text: String },
    ControlEnabled { text_query: String },
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ThenAction {
    Notify,
    OverlayHighlight { label: Option<String> },
    ActivateApp { app_name: String },
    Click,
}

#[derive(Clone, Debug, PartialEq)]
pub struct WaitAndActRequest {
    pub condition: WaitCondition,
    pub region_norm: Option<[f64; 4]>,
    pub timeout_ms: u64,
    pub then_action: ThenAction,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ScrollUntilRequest {
    pub app_name: Option<String>,
    pub target_text: String,
    pub direction: ScrollDirection,
    pub max_pages: usize,
    pub then_action: ThenAction,
}

#[derive(Clone, Debug, Copy, PartialEq, Eq)]
pub enum DragAxis {
    Horizontal,
    Vertical,
}

#[derive(Clone, Debug, PartialEq)]
pub struct DragToValueRequest {
    pub node_id: Option<usize>,
    pub text_query: Option<String>,
    pub target_value: f64,
    pub axis: DragAxis,
    pub max_steps: usize,
}

#[derive(Clone, Debug, PartialEq)]
pub struct CaptureFilmstripRequest {
    pub duration_ms: u64,
    pub max_frames: usize,
}

/// Computes a compact `[x, y, w, h]` sub-rect inside `container` from normalized `[0..1]` bounds.
pub fn resolve_norm_subrect(container: LogicalRect, region_norm: Option<[f64; 4]>) -> LogicalRect {
    let Some([nx, ny, nw, nh]) = region_norm else {
        return container;
    };
    let x = nx.clamp(0.0, 0.98);
    let y = ny.clamp(0.0, 0.98);
    let w = nw.clamp(0.02, 1.0 - x);
    let h = nh.clamp(0.02, 1.0 - y);
    LogicalRect::new(
        container.x + x * container.width,
        container.y + y * container.height,
        (w * container.width).max(24.0),
        (h * container.height).max(24.0),
    )
}

/// Maps a normalized `[0..1]` OCR box inside `pane_rect` to global `LogicalRect`.
pub fn ocr_box_to_logical_rect(pane_rect: LogicalRect, b: &RawOcrBox) -> LogicalRect {
    LogicalRect::new(
        pane_rect.x + b.x_left.clamp(0.0, 1.0) * pane_rect.width,
        pane_rect.y + b.y_top.clamp(0.0, 1.0) * pane_rect.height,
        (b.width.clamp(0.01, 1.0) * pane_rect.width).max(16.0),
        (b.height.clamp(0.01, 1.0) * pane_rect.height).max(14.0),
    )
}

/// Finds the first OCR box whose text matches `target_text` (case-insensitive substring).
pub fn find_matching_ocr_box<'a>(boxes: &'a [RawOcrBox], target_text: &str) -> Option<&'a RawOcrBox> {
    let needle = target_text.trim().to_lowercase();
    if needle.is_empty() {
        return None;
    }
    boxes
        .iter()
        .find(|b| b.text.to_lowercase().contains(&needle))
}

/// Parses a floating-point readout from AXValue / OCR text (`"75%"`, `"0.75"`, `"75 / 100"`, `"-12.5 dB"`).
pub fn parse_numeric_value(raw: &str) -> Option<f64> {
    let mut buf = String::new();
    let mut started = false;
    let mut has_dot = false;
    for ch in raw.chars() {
        if ch.is_ascii_digit() || ((ch == '-' || ch == '+') && !started) {
            buf.push(ch);
            started = true;
        } else if (ch == '.' || ch == ',') && started && !has_dot {
            buf.push('.');
            has_dot = true;
        } else if started {
            break;
        }
    }
    buf.parse::<f64>().ok().filter(|v| v.is_finite())
}

/// Returns `true` when `current` is within tolerance of `target` (1.5% of magnitude or 1.0 unit,
/// or 0.02 for normalized `[0..1]` sliders).
pub fn is_within_drag_tolerance(current: f64, target: f64) -> bool {
    let tol = if target.abs() <= 1.0 && current.abs() <= 1.0 {
        0.02
    } else {
        (target.abs() * 0.015).max(1.0)
    };
    (current - target).abs() <= tol
}

/// Computes the next signed pixel drag step in a closed-loop slider/scrubber controller.
/// Uses proportional control from `(current -> target)` and adapts using observed sensitivity
/// `(delta_value / delta_px)` from the previous step so it converges smoothly without oscillation.
pub fn compute_closed_loop_drag_step(
    current: f64,
    target: f64,
    track_span_px: f64,
    prev_step_px: Option<f64>,
    prev_value_delta: Option<f64>,
) -> f64 {
    let err = target - current;
    if is_within_drag_tolerance(current, target) {
        return 0.0;
    }
    let span = track_span_px.clamp(40.0, 1200.0);
    let raw_step = match (prev_step_px, prev_value_delta) {
        (Some(dp), Some(dv)) if dp.abs() >= 2.0 && dv.abs() > 1e-4 => {
            let px_per_unit = dp / dv;
            // Damped proportional step (0.85x) to prevent overshoot on nonlinear sliders.
            (err * px_per_unit * 0.85).clamp(-span * 0.45, span * 0.45)
        }
        _ => {
            // Initial calibrated guess: assume 0..100 scale (or 0..1 when <= 1.0).
            let scale = if target.abs() <= 1.0 && current.abs() <= 1.0 {
                1.0
            } else {
                100.0
            };
            ((err / scale) * span * 0.75).clamp(-span * 0.40, span * 0.40)
        }
    };
    if raw_step.abs() < 3.0 {
        3.0 * err.signum()
    } else {
        raw_step
    }
}

/// Computes a fast normalized mean-absolute luma delta `[0.0..255.0]` between two BGRA frames of
/// matching or comparable size (sampled on a 24×24 grid for `< 0.05ms` per comparison).
pub fn frame_luma_delta(a: &ScanPaneFrame, b: &ScanPaneFrame) -> f64 {
    if a.width == 0 || a.height == 0 || b.width == 0 || b.height == 0 {
        return 0.0;
    }
    let grid = 24usize;
    let mut sum = 0.0f64;
    let mut count = 0usize;
    for gy in 0..grid {
        let ay = (gy * a.height as usize) / grid;
        let by = (gy * b.height as usize) / grid;
        for gx in 0..grid {
            let ax = (gx * a.width as usize) / grid;
            let bx = (gx * b.width as usize) / grid;
            let ai = (ay * a.width as usize + ax) * 4;
            let bi = (by * b.width as usize + bx) * 4;
            if ai + 2 < a.bgra.len() && bi + 2 < b.bgra.len() {
                let la = 0.114 * f64::from(a.bgra[ai])
                    + 0.587 * f64::from(a.bgra[ai + 1])
                    + 0.299 * f64::from(a.bgra[ai + 2]);
                let lb = 0.114 * f64::from(b.bgra[bi])
                    + 0.587 * f64::from(b.bgra[bi + 1])
                    + 0.299 * f64::from(b.bgra[bi + 2]);
                sum += (la - lb).abs();
                count += 1;
            }
        }
    }
    if count == 0 {
        0.0
    } else {
        sum / count as f64
    }
}

#[derive(Clone)]
pub struct TimestampedFrame {
    pub offset_ms: u64,
    pub frame: ScanPaneFrame,
}

/// Selects up to `max_frames` (`2..=4`) keyframes in strict chronological order maximizing
/// inter-frame visual change: always anchors the first (`t=0`) and last frame, then greedily
/// picks the remaining frames with highest minimum delta from already-selected keyframes.
pub fn select_filmstrip_keyframes(
    samples: &[TimestampedFrame],
    max_frames: usize,
) -> Vec<TimestampedFrame> {
    let k = max_frames.clamp(1, 4);
    if samples.len() <= k {
        return samples.to_vec();
    }
    if k == 1 {
        return vec![samples[0].clone()];
    }
    let mut chosen_indices: Vec<usize> = vec![0, samples.len() - 1];
    while chosen_indices.len() < k {
        let mut best_idx = None;
        let mut best_score = -1.0f64;
        for (i, cand) in samples.iter().enumerate() {
            if chosen_indices.contains(&i) {
                continue;
            }
            let min_delta = chosen_indices
                .iter()
                .map(|&ci| frame_luma_delta(&cand.frame, &samples[ci].frame))
                .fold(f64::INFINITY, f64::min);
            if min_delta > best_score {
                best_score = min_delta;
                best_idx = Some(i);
            }
        }
        match best_idx {
            Some(idx) => chosen_indices.push(idx),
            None => break,
        }
    }
    chosen_indices.sort_unstable();
    chosen_indices
        .into_iter()
        .map(|i| samples[i].clone())
        .collect()
}

/// Tiny 5×7 bitmap glyph table for burning crisp timestamps (`t=0.0s`) into filmstrip tiles.
fn glyph_5x7(ch: char) -> [u8; 7] {
    match ch {
        '0' => [0b01110, 0b10001, 0b10011, 0b10101, 0b11001, 0b10001, 0b01110],
        '1' => [0b00100, 0b01100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110],
        '2' => [0b01110, 0b10001, 0b00001, 0b00110, 0b01000, 0b10000, 0b11111],
        '3' => [0b11110, 0b00001, 0b00001, 0b01110, 0b00001, 0b00001, 0b11110],
        '4' => [0b00010, 0b00110, 0b01010, 0b10010, 0b11111, 0b00010, 0b00010],
        '5' => [0b11111, 0b10000, 0b11110, 0b00001, 0b00001, 0b10001, 0b01110],
        '6' => [0b01110, 0b10000, 0b11110, 0b10001, 0b10001, 0b10001, 0b01110],
        '7' => [0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b01000, 0b01000],
        '8' => [0b01110, 0b10001, 0b10001, 0b01110, 0b10001, 0b10001, 0b01110],
        '9' => [0b01110, 0b10001, 0b10001, 0b01111, 0b00001, 0b00001, 0b01110],
        't' => [0b00100, 0b00100, 0b11111, 0b00100, 0b00100, 0b00101, 0b00010],
        's' => [0b00000, 0b01111, 0b10000, 0b01110, 0b00001, 0b11110, 0b00000],
        '=' => [0b00000, 0b00000, 0b11111, 0b00000, 0b11111, 0b00000, 0b00000],
        '.' => [0b00000, 0b00000, 0b00000, 0b00000, 0b00000, 0b01100, 0b01100],
        _ => [0; 7],
    }
}

fn draw_timestamp_badge(img: &mut image::RgbImage, origin_x: u32, origin_y: u32, label: &str) {
    let scale = 2u32;
    let char_w = 6 * scale;
    let pad_x = 8u32;
    let pad_y = 6u32;
    let badge_w = (label.chars().count() as u32) * char_w + pad_x * 2;
    let badge_h = 7 * scale + pad_y * 2;
    let max_x = (origin_x + badge_w).min(img.width());
    let max_y = (origin_y + badge_h).min(img.height());
    // Dark pill background for contrast over any bright/dark UI.
    for y in origin_y..max_y {
        for x in origin_x..max_x {
            img.put_pixel(x, y, image::Rgb([16, 18, 24]));
        }
    }
    let mut cx = origin_x + pad_x;
    let cy = origin_y + pad_y;
    for ch in label.chars() {
        let rows = glyph_5x7(ch);
        for (ry, bits) in rows.iter().enumerate() {
            for rx in 0..5u32 {
                if (bits & (1 << (4 - rx))) != 0 {
                    for sy in 0..scale {
                        for sx in 0..scale {
                            let px = cx + rx * scale + sx;
                            let py = cy + (ry as u32) * scale + sy;
                            if px < img.width() && py < img.height() {
                                img.put_pixel(px, py, image::Rgb([255, 224, 102]));
                            }
                        }
                    }
                }
            }
        }
        cx += char_w;
    }
}

/// Composites `1..=4` keyframes into a compact `2×2` JPEG contact sheet in RAM (`<= 960×640`, q75)
/// with burned-in timestamps (`t=0.0s`, `t=0.6s`, ...). Returns `(base64_jpeg, width, height)`.
pub fn composite_filmstrip_2x2_jpeg(frames: &[TimestampedFrame]) -> Result<(String, u32, u32)> {
    if frames.is_empty() {
        bail!("No frames captured for filmstrip");
    }
    let count = frames.len().min(4);
    let cols = if count == 1 { 1 } else { 2 };
    let rows = if count <= 2 { 1 } else { 2 };
    let tile_w = 480u32;
    let src_aspect = (frames[0].frame.height.max(1) as f64) / (frames[0].frame.width.max(1) as f64);
    let tile_h = ((f64::from(tile_w) * src_aspect).round() as u32).clamp(180, 320);
    let gap = 4u32;
    let canvas_w = cols * tile_w + (cols - 1) * gap;
    let canvas_h = rows * tile_h + (rows - 1) * gap;
    let mut canvas = image::RgbImage::from_pixel(canvas_w, canvas_h, image::Rgb([22, 24, 30]));

    for (idx, item) in frames.iter().take(count).enumerate() {
        let col = (idx as u32) % cols;
        let row = (idx as u32) / cols;
        let ox = col * (tile_w + gap);
        let oy = row * (tile_h + gap);
        let fw = item.frame.width.max(1);
        let fh = item.frame.height.max(1);
        let mut rgb = image::RgbImage::new(fw, fh);
        for (px, chunk) in rgb.pixels_mut().zip(item.frame.bgra.chunks_exact(4)) {
            *px = image::Rgb([chunk[2], chunk[1], chunk[0]]);
        }
        let resized =
            image::imageops::resize(&rgb, tile_w, tile_h, image::imageops::FilterType::Triangle);
        image::imageops::overlay(&mut canvas, &resized, i64::from(ox), i64::from(oy));
        let label = format!("t={:.1}s", item.offset_ms as f64 / 1000.0);
        draw_timestamp_badge(&mut canvas, ox + 8, oy + 8, &label);
    }

    let mut jpeg = Vec::with_capacity(64 * 1024);
    let mut enc = image::codecs::jpeg::JpegEncoder::new_with_quality(&mut jpeg, 75);
    enc.encode(
        canvas.as_raw(),
        canvas_w,
        canvas_h,
        image::ExtendedColorType::Rgb8,
    )
    .context("Failed to encode filmstrip contact sheet JPEG")?;
    let b64 = base64::engine::general_purpose::STANDARD.encode(&jpeg);
    Ok((b64, canvas_w, canvas_h))
}

/// Checks messaging-app safety before executing a click inside `wait_and_act` / `scroll_until`.
pub fn click_allowed_in_app(
    app_name: &str,
    window_rect: LogicalRect,
    click_point: LogicalPoint,
) -> Result<()> {
    if ax::is_messaging_app(app_name) && window_rect.is_valid() {
        let rel_x = (click_point.x - window_rect.x) / window_rect.width.max(1.0);
        if window_rect.contains_point(click_point) && rel_x >= 0.45 {
            bail!(
                "Blocked click inside {} message/composer pane (rel_x={:.2} >= 0.45)",
                app_name,
                rel_x
            );
        }
    }
    Ok(())
}

fn frontmost_non_chief_window() -> Result<(i32, String, LogicalRect, DisplayGeometry)> {
    let os = crate::os::current();
    let own_pid = std::process::id() as i32;
    let (pid, app_name) = os
        .frontmost_app()
        .filter(|(p, _)| *p != own_pid)
        .context("No active application window found")?;
    let win_rect: LogicalRect = os
        .window_bounds_for_pid(pid)
        .map(Into::into)
        .unwrap_or_else(|| primary_display().bounds);
    let displays = active_displays();
    let display = display_for_rect(&displays, win_rect).unwrap_or_else(primary_display);
    Ok((pid, app_name, win_rect, display))
}

async fn execute_then_action(
    action: &ThenAction,
    app: Option<&AppHandle>,
    app_name: &str,
    window_rect: LogicalRect,
    display: DisplayGeometry,
    target_rect: LogicalRect,
) -> Result<String> {
    match action {
        ThenAction::Notify => Ok("notified".into()),
        ThenAction::OverlayHighlight { label } => {
            if let Some(app) = app {
                let _ = overlay::show_highlight(
                    app,
                    target_rect,
                    display,
                    label.clone(),
                    None,
                    Some(overlay::DEFAULT_OVERLAY_TTL_MS),
                );
            }
            Ok(format!(
                "highlighted at ({:.0},{:.0} {:.0}x{:.0})",
                target_rect.x, target_rect.y, target_rect.width, target_rect.height
            ))
        }
        ThenAction::ActivateApp {
            app_name: target_app,
        } => {
            let name = target_app.clone();
            let _ = tokio::task::spawn_blocking(move || {
                let running = ax::running_regular_apps();
                if let Some(rec) = running
                    .iter()
                    .find(|r| r.app_name.eq_ignore_ascii_case(&name))
                {
                    let _ = crate::os::current().activate_pid(rec.pid);
                }
            })
            .await;
            Ok(format!("activated {target_app}"))
        }
        ThenAction::Click => {
            let pt = target_rect.center();
            click_allowed_in_app(app_name, window_rect, pt)?;
            let press_x = pt.x;
            let press_y = pt.y;
            let _ = tokio::task::spawn_blocking(move || {
                if !ax::ax_press_at_point(press_x, press_y) {
                    #[cfg(target_os = "macos")]
                    {
                        use crate::os::desktop::with_input;
                        use enigo::{Button, Coordinate, Direction, Mouse};
                        let p = (press_x.round() as i32, press_y.round() as i32);
                        crate::tools::gui::record_programmatic_move_start(p);
                        let _ = with_input(move |input| {
                            let _ = input.0.move_mouse(p.0, p.1, Coordinate::Abs);
                            let _ = input.0.button(Button::Left, Direction::Click);
                            Ok(())
                        });
                        crate::tools::gui::record_programmatic_move_finish(p);
                    }
                }
            })
            .await;
            Ok(format!("clicked at ({:.0},{:.0})", pt.x, pt.y))
        }
    }
}

/// 1. `wait_and_act`: closed-loop 30 FPS watcher reacting in ~20–40ms on trigger.
pub async fn run_wait_and_act(
    req: WaitAndActRequest,
    app: Option<&AppHandle>,
    cancel: &Arc<AtomicBool>,
) -> Result<Output> {
    let t0 = Instant::now();
    let timeout = Duration::from_millis(req.timeout_ms.clamp(500, MAX_WAIT_TIMEOUT_MS));
    let deadline = t0 + timeout;
    let (pid, app_name, window_rect, display) = frontmost_non_chief_window()?;
    let watch_rect = resolve_norm_subrect(window_rect, req.region_norm);
    let pointer_guard = PointerGuardHandle::acquire(true);

    let matched_rect: Option<LogicalRect> = match &req.condition {
        WaitCondition::ControlEnabled { text_query } => {
            let mut found = None;
            while Instant::now() < deadline {
                if cancel.load(Ordering::Acquire) {
                    bail!("Cancelled wait_and_act");
                }
                pointer_guard.check()?;
                let q = text_query.clone();
                if let Ok(Some(rect)) = tokio::task::spawn_blocking(move || {
                    ax::ax_is_control_enabled_matching(pid, &q, 35)
                })
                .await
                {
                    found = Some(rect);
                    break;
                }
                tokio::time::sleep(Duration::from_millis(55)).await;
            }
            found
        }
        WaitCondition::PixelChange
        | WaitCondition::TextAppears { .. }
        | WaitCondition::TextDisappears { .. } => {
            let stream = ScanPaneStream::start(watch_rect)?;
            let baseline = stream
                .wait_initial_frame(600)
                .await
                .context("Timed out waiting for initial ScanPaneStream frame")?;
            let baseline_fp = baseline.fingerprint;
            let mut last_ocr_fp = 0u64;
            let mut found = None;

            while Instant::now() < deadline {
                if cancel.load(Ordering::Acquire) {
                    bail!("Cancelled wait_and_act");
                }
                pointer_guard.check()?;
                let Some(frame) = stream.latest_frame() else {
                    tokio::time::sleep(Duration::from_millis(25)).await;
                    continue;
                };
                match &req.condition {
                    WaitCondition::PixelChange => {
                        if frame.fingerprint != baseline_fp
                            && frame_luma_delta(&baseline, &frame) >= 3.5
                        {
                            found = Some(watch_rect);
                            break;
                        }
                    }
                    WaitCondition::TextAppears { text } => {
                        if frame.fingerprint != last_ocr_fp || last_ocr_fp == 0 {
                            last_ocr_fp = frame.fingerprint;
                            let f = frame.clone();
                            let needle = text.clone();
                            if let Ok(Ok(boxes)) = tokio::task::spawn_blocking(move || {
                                vision_ocr::ocr_bgra_boxes(&f.bgra, f.width, f.height, None)
                            })
                            .await
                            {
                                if let Some(b) = find_matching_ocr_box(&boxes, &needle) {
                                    found = Some(ocr_box_to_logical_rect(watch_rect, b));
                                    break;
                                }
                            }
                        }
                    }
                    WaitCondition::TextDisappears { text } => {
                        if frame.fingerprint != last_ocr_fp || last_ocr_fp == 0 {
                            last_ocr_fp = frame.fingerprint;
                            let f = frame.clone();
                            let needle = text.clone();
                            if let Ok(Ok(boxes)) = tokio::task::spawn_blocking(move || {
                                vision_ocr::ocr_bgra_boxes(&f.bgra, f.width, f.height, None)
                            })
                            .await
                            {
                                if find_matching_ocr_box(&boxes, &needle).is_none() {
                                    found = Some(watch_rect);
                                    break;
                                }
                            }
                        }
                    }
                    WaitCondition::ControlEnabled { .. } => unreachable!(),
                }
                tokio::time::sleep(Duration::from_millis(30)).await;
            }
            // `stream` drops right here (RAII teardown before any follow-up action!).
            drop(stream);
            found
        }
    };

    let elapsed_ms = t0.elapsed().as_millis() as u64;
    match matched_rect {
        Some(rect) => {
            let action_note = execute_then_action(
                &req.then_action,
                app,
                &app_name,
                window_rect,
                display,
                rect,
            )
            .await?;
            tracing::info!(
                elapsed_ms,
                action = %action_note,
                "wait_and_act triggered cleanly"
            );
            Ok(Output::text(
                json!({
                    "triggered": true,
                    "elapsed_ms": elapsed_ms,
                    "app_name": app_name,
                    "action": action_note,
                    "matched_rect": {
                        "x": rect.x.round(),
                        "y": rect.y.round(),
                        "width": rect.width.round(),
                        "height": rect.height.round(),
                    }
                })
                .to_string(),
            ))
        }
        None => Ok(Output::text(
            json!({
                "triggered": false,
                "timed_out": true,
                "elapsed_ms": elapsed_ms,
                "app_name": app_name,
            })
            .to_string(),
        )),
    }
}

/// `scroll_until`: fast pipelined pixel-scroll + parallel 3-worker ANE OCR search with
/// `AtomicBool` early stop, dynamic `AXSplitter` pane crop, and optional highlight on match.
pub async fn run_scroll_until(
    req: ScrollUntilRequest,
    app: Option<&AppHandle>,
    cancel: &Arc<AtomicBool>,
) -> Result<Output> {
    let t0 = Instant::now();
    if req.target_text.trim().is_empty() {
        bail!("scroll_until requires a non-empty target_text");
    }
    if let Some(ref target_app) = req.app_name {
        let name = target_app.clone();
        let _ = tokio::task::spawn_blocking(move || {
            let running = ax::running_regular_apps();
            if let Some(rec) = running
                .iter()
                .find(|r| r.app_name.eq_ignore_ascii_case(&name))
            {
                let _ = crate::os::current().activate_pid(rec.pid);
            }
        })
        .await;
        tokio::time::sleep(Duration::from_millis(80)).await;
    }

    let (pid, app_name, window_rect, display) = frontmost_non_chief_window()?;
    let is_messaging = ax::is_messaging_app(&app_name);
    let split_x = if is_messaging {
        #[cfg(target_os = "macos")]
        {
            tokio::task::spawn_blocking(move || {
                ax::macos_impl::query_right_pane_left_edge_for_pid(pid, window_rect.into())
            })
            .await
            .ok()
            .flatten()
        }
        #[cfg(not(target_os = "macos"))]
        {
            None
        }
    } else {
        None
    };
    let pane_rect = compute_scan_pane_source_rect_with_split(window_rect, is_messaging, split_x);
    let max_pages = req.max_pages.clamp(1, MAX_SCROLL_UNTIL_PAGES);

    #[cfg(target_os = "macos")]
    let hud_guard = crate::tools::app_ui::HudMousePassthroughGuard::acquire(app);
    #[cfg(target_os = "macos")]
    let hud_rects = hud_guard.rects().to_vec();
    #[cfg(not(target_os = "macos"))]
    let hud_rects: Vec<ax::ScreenRect> = Vec::new();

    let scroll_points =
        ax::resolve_safe_scroll_points(window_rect.into(), &[], is_messaging, &hud_rects);
    let scroll_point = scroll_points.primary;
    let pixel_delta = scroll_pixel_delta_for_pane(req.direction, pane_rect.height);

    let pointer_guard = PointerGuardHandle::acquire(true);
    let stream = ScanPaneStream::start(pane_rect)?;
    let initial = stream
        .wait_initial_frame(600)
        .await
        .context("Timed out waiting for initial ScanPaneStream frame")?;

    // Parallel 3-worker ANE OCR pool with AtomicBool early stop!
    let found_flag = Arc::new(AtomicBool::new(false));
    let found_result: Arc<Mutex<Option<(usize, String, LogicalRect)>>> = Arc::new(Mutex::new(None));
    let (job_tx, job_rx) = crossbeam_channel::bounded::<(usize, ScanPaneFrame)>(4);
    let mut workers = Vec::with_capacity(3);
    for _ in 0..3 {
        let rx = job_rx.clone();
        let needle = req.target_text.clone();
        let flag = found_flag.clone();
        let res = found_result.clone();
        workers.push(std::thread::spawn(move || {
            while let Ok((page_idx, frame)) = rx.recv() {
                if flag.load(Ordering::Acquire) {
                    continue;
                }
                if let Ok(boxes) =
                    vision_ocr::ocr_bgra_boxes(&frame.bgra, frame.width, frame.height, None)
                {
                    if let Some(b) = find_matching_ocr_box(&boxes, &needle) {
                        let rect = ocr_box_to_logical_rect(pane_rect, b);
                        let mut guard = res.lock().unwrap_or_else(|e| e.into_inner());
                        if guard.is_none() {
                            *guard = Some((page_idx, b.text.clone(), rect));
                            flag.store(true, Ordering::Release);
                        }
                    }
                }
            }
        }));
    }
    drop(job_rx);

    let mut cur_frame = initial;
    let mut pages_scanned = 0usize;
    let mut stalled_steps = 0usize;

    for page_idx in 0..max_pages {
        if cancel.load(Ordering::Acquire) {
            break;
        }
        if let Err(err) = pointer_guard.check() {
            drop(job_tx);
            for w in workers {
                let _ = w.join();
            }
            return Err(err);
        }
        if found_flag.load(Ordering::Acquire) {
            break;
        }
        pages_scanned = page_idx + 1;
        let _ = job_tx.send((page_idx, cur_frame.clone()));
        // Give OCR a tiny head start on page 0 so already-visible targets stop without scrolling!
        if page_idx == 0 {
            tokio::time::sleep(Duration::from_millis(90)).await;
            if found_flag.load(Ordering::Acquire) {
                break;
            }
        }

        let prev_fp = cur_frame.fingerprint;
        #[cfg(target_os = "macos")]
        {
            let _ = tokio::task::spawn_blocking(move || {
                let _ = ax::macos_impl::position_cursor_for_scroll(pid, scroll_point)?;
                ax::macos_impl::post_pixel_scroll_wheel(scroll_point, pixel_delta)
            })
            .await;
        }
        if let Some((next_frame, moved)) = stream.wait_for_scroll_settle(prev_fp, 320, 65, 180).await
        {
            cur_frame = next_frame;
            if !moved {
                stalled_steps += 1;
                if stalled_steps >= 2 {
                    break;
                }
            } else {
                stalled_steps = 0;
            }
        }
    }

    drop(job_tx);
    for w in workers {
        let _ = w.join();
    }
    drop(stream);
    #[cfg(target_os = "macos")]
    drop(hud_guard);

    let elapsed_ms = t0.elapsed().as_millis() as u64;
    let hit = found_result
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clone();
    match hit {
        Some((page_idx, matched_text, rect)) => {
            let action_note = execute_then_action(
                &req.then_action,
                app,
                &app_name,
                window_rect,
                display,
                rect,
            )
            .await?;
            tracing::info!(
                elapsed_ms,
                pages_scanned,
                page_idx,
                matched_text = %matched_text,
                "scroll_until found target cleanly"
            );
            Ok(Output::text(
                json!({
                    "found": true,
                    "pages_scanned": pages_scanned,
                    "matched_page": page_idx + 1,
                    "matched_text": matched_text,
                    "elapsed_ms": elapsed_ms,
                    "action": action_note,
                    "matched_rect": {
                        "x": rect.x.round(),
                        "y": rect.y.round(),
                        "width": rect.width.round(),
                        "height": rect.height.round(),
                    }
                })
                .to_string(),
            ))
        }
        None => Ok(Output::text(
            json!({
                "found": false,
                "pages_scanned": pages_scanned,
                "elapsed_ms": elapsed_ms,
                "app_name": app_name,
            })
            .to_string(),
        )),
    }
}

/// `drag_to_value`: closed-loop slider/scrubber drag with `200ms` Action Preview trajectory
/// and live `AXValue` / adjacent OCR readout feedback.
pub async fn run_drag_to_value(
    req: DragToValueRequest,
    live_index: Option<&ScreenIndex>,
    app: Option<&AppHandle>,
    cancel: &Arc<AtomicBool>,
) -> Result<Output> {
    let t0 = Instant::now();
    let (_pid, app_name, window_rect, display) = frontmost_non_chief_window()?;
    let idx = live_index.context("Live ScreenIndex is required to locate slider/scrubber target")?;
    let target = idx
        .resolve_target_with_image(req.node_id, req.text_query.as_deref(), None, None, None, None)
        .context("Could not resolve slider/scrubber control in ScreenIndex")?;
    let control_rect = target.rect;
    let start_pt = control_rect.center();
    click_allowed_in_app(&app_name, window_rect, start_pt)?;

    let track_span = match req.axis {
        DragAxis::Horizontal => control_rect.width.clamp(80.0, 600.0),
        DragAxis::Vertical => control_rect.height.clamp(80.0, 400.0),
    };
    let preview_end = match req.axis {
        DragAxis::Horizontal => LogicalPoint::new(start_pt.x + track_span * 0.25, start_pt.y),
        DragAxis::Vertical => LogicalPoint::new(start_pt.x, start_pt.y - track_span * 0.25),
    };

    // Standard 200ms Action Preview drag trajectory on ChiefOverlayPanel.
    if let Some(app) = app {
        let _ = overlay::show_action_preview(
            app,
            display,
            "drag",
            start_pt,
            Some(preview_end),
            Some(format!("Drag to {:.1}", req.target_value)),
            None,
            600,
        );
        tokio::time::sleep(Duration::from_millis(200)).await;
    }

    let pointer_guard = PointerGuardHandle::acquire(true);
    // Open a tight stream around the control + adjacent readout area for OCR fallback if AXValue
    // is unavailable on custom controls.
    let readout_rect = LogicalRect::new(
        (control_rect.x - 40.0).max(window_rect.x),
        (control_rect.y - 30.0).max(window_rect.y),
        (control_rect.width + 140.0).min(window_rect.width),
        (control_rect.height + 60.0).min(window_rect.height),
    );
    let stream = ScanPaneStream::start(readout_rect).ok();
    if let Some(ref s) = stream {
        let _ = s.wait_initial_frame(300).await;
    }

    let read_current_value = |pt: LogicalPoint, stream_ref: Option<&ScanPaneStream>| -> Option<f64> {
        if let Some(raw) = ax::ax_read_value_at_point(pt.x, pt.y) {
            if let Some(v) = parse_numeric_value(&raw) {
                return Some(v);
            }
        }
        if let Some(s) = stream_ref {
            if let Some(frame) = s.latest_frame() {
                if let Ok(boxes) =
                    vision_ocr::ocr_bgra_boxes(&frame.bgra, frame.width, frame.height, None)
                {
                    for b in &boxes {
                        if let Some(v) = parse_numeric_value(&b.text) {
                            return Some(v);
                        }
                    }
                }
            }
        }
        None
    };

    let max_steps = req.max_steps.clamp(1, MAX_DRAG_STEPS);
    let mut cur_pt = start_pt;
    let mut current_val = read_current_value(cur_pt, stream.as_ref());
    let mut prev_step_px: Option<f64> = None;
    let mut prev_val_delta: Option<f64> = None;
    let mut steps_taken = 0usize;
    let mut converged = current_val
        .map(|v| is_within_drag_tolerance(v, req.target_value))
        .unwrap_or(false);

    // Press mouse button at start_pt, perform calibrated steps, and release unconditionally!
    if !converged {
        #[cfg(target_os = "macos")]
        {
            use crate::os::desktop::with_input;
            use enigo::{Button, Coordinate, Direction, Mouse};
            let p = (cur_pt.x.round() as i32, cur_pt.y.round() as i32);
            crate::tools::gui::record_programmatic_move_start(p);
            let _ = with_input(move |input| {
                let _ = input.0.move_mouse(p.0, p.1, Coordinate::Abs);
                let _ = input.0.button(Button::Left, Direction::Press);
                Ok(())
            });
            crate::tools::gui::record_programmatic_move_finish(p);
        }

        for _ in 0..max_steps {
            if cancel.load(Ordering::Acquire) || pointer_guard.check().is_err() {
                break;
            }
            let cur_v = current_val.unwrap_or(0.0);
            let step_px = compute_closed_loop_drag_step(
                cur_v,
                req.target_value,
                track_span,
                prev_step_px,
                prev_val_delta,
            );
            if step_px.abs() < 0.5 {
                converged = true;
                break;
            }
            let next_pt = match req.axis {
                DragAxis::Horizontal => LogicalPoint::new(
                    (cur_pt.x + step_px).clamp(window_rect.x + 8.0, window_rect.right() - 8.0),
                    cur_pt.y,
                ),
                DragAxis::Vertical => LogicalPoint::new(
                    cur_pt.x,
                    (cur_pt.y - step_px).clamp(window_rect.y + 8.0, window_rect.bottom() - 8.0),
                ),
            };
            #[cfg(target_os = "macos")]
            {
                use crate::os::desktop::with_input;
                use enigo::{Coordinate, Mouse};
                let p = (next_pt.x.round() as i32, next_pt.y.round() as i32);
                crate::tools::gui::record_programmatic_move_start(p);
                let _ = with_input(move |input| {
                    let _ = input.0.move_mouse(p.0, p.1, Coordinate::Abs);
                    Ok(())
                });
                crate::tools::gui::record_programmatic_move_finish(p);
            }
            cur_pt = next_pt;
            steps_taken += 1;
            tokio::time::sleep(Duration::from_millis(65)).await;

            let next_val = read_current_value(cur_pt, stream.as_ref());
            if let (Some(old_v), Some(new_v)) = (current_val, next_val) {
                prev_step_px = Some(step_px);
                prev_val_delta = Some(new_v - old_v);
            }
            current_val = next_val;
            if current_val.is_some_and(|v| is_within_drag_tolerance(v, req.target_value)) {
                converged = true;
                break;
            }
        }

        #[cfg(target_os = "macos")]
        {
            use crate::os::desktop::with_input;
            use enigo::{Button, Direction, Mouse};
            let _ = with_input(|input| {
                let _ = input.0.button(Button::Left, Direction::Release);
                Ok(())
            });
        }
    }

    drop(stream);
    let elapsed_ms = t0.elapsed().as_millis() as u64;
    Ok(Output::text(
        json!({
            "converged": converged,
            "target_value": req.target_value,
            "final_value": current_val,
            "steps_taken": steps_taken,
            "elapsed_ms": elapsed_ms,
        })
        .to_string(),
    ))
}

/// Builds structured telemetry metadata for `capture_filmstrip`, explicitly distinguishing a
/// static ScreenCaptureKit window (`frames_received <= 1` over `elapsed_ms >= 500` => `0` pixel
/// updates) from an animated window.
pub fn build_filmstrip_metadata(
    app_name: &str,
    frames_received: usize,
    elapsed_ms: u64,
    timestamps: &[String],
    sheet_width: u32,
    sheet_height: u32,
) -> serde_json::Value {
    let pixel_updates = frames_received.saturating_sub(1);
    let screen_static = frames_received <= 1 && elapsed_ms >= 500;
    let summary = if screen_static {
        format!(
            "ScreenCaptureKit delivered 0 pixel-change updates over {elapsed_ms}ms — the captured {app_name} window was completely static with zero visual movement."
        )
    } else {
        format!(
            "Captured {elapsed_ms}ms filmstrip of {app_name} ({frames_received} frames, {pixel_updates} pixel updates -> {} highest-delta keyframes: {}; {sheet_width}x{sheet_height} 2x2 contact sheet).",
            timestamps.len(),
            timestamps.join(", ")
        )
    };
    json!({
        "app_name": app_name,
        "frames_received": frames_received,
        "pixel_updates": pixel_updates,
        "elapsed_ms": elapsed_ms,
        "screen_static": screen_static,
        "keyframes": timestamps,
        "sheet_width": sheet_width,
        "sheet_height": sheet_height,
        "summary": summary,
    })
}

/// `capture_filmstrip` (`ActionClass::ReadNavigation`): opens a task-scoped `ScanPaneStream`
/// for `duration_ms` (`400..=4000ms`), selects up to `4` highest-delta keyframes, tears down the
/// stream unconditionally on drop, and returns a `2×2` JPEG contact sheet with burned-in timestamps.
pub async fn run_capture_filmstrip(
    req: CaptureFilmstripRequest,
    cancel: &Arc<AtomicBool>,
) -> Result<Output> {
    let duration_ms = req.duration_ms.clamp(400, MAX_FILMSTRIP_DURATION_MS);
    let max_frames = req.max_frames.clamp(2, 4);
    let (_pid, app_name, window_rect, _display) = frontmost_non_chief_window()?;

    let t0 = Instant::now();
    let stream = ScanPaneStream::start(window_rect)?;
    let mut samples: Vec<TimestampedFrame> = Vec::with_capacity(48);
    if let Some(first) = stream.wait_initial_frame(500).await {
        samples.push(TimestampedFrame {
            offset_ms: 0,
            frame: first,
        });
    }
    let deadline = t0 + Duration::from_millis(duration_ms);
    let mut last_seq = samples.last().map(|s| s.frame.seq).unwrap_or(0);
    while Instant::now() < deadline {
        if cancel.load(Ordering::Acquire) {
            break;
        }
        if let Some(f) = stream.latest_frame() {
            if f.seq != last_seq {
                last_seq = f.seq;
                samples.push(TimestampedFrame {
                    offset_ms: t0.elapsed().as_millis() as u64,
                    frame: f,
                });
            }
        }
        tokio::time::sleep(Duration::from_millis(80)).await;
    }
    // Always grab the final frame right at the end of the window if new.
    if let Some(f) = stream.latest_frame() {
        if f.seq != last_seq || samples.is_empty() {
            samples.push(TimestampedFrame {
                offset_ms: t0.elapsed().as_millis() as u64,
                frame: f,
            });
        }
    }
    let elapsed_ms = t0.elapsed().as_millis() as u64;
    // Unconditional RAII stream teardown before compositing!
    drop(stream);

    if samples.is_empty() {
        bail!("capture_filmstrip received zero frames from {app_name}");
    }
    let frames_received = samples.len();
    let keyframes = select_filmstrip_keyframes(&samples, max_frames);
    let timestamps: Vec<String> = keyframes
        .iter()
        .map(|k| format!("t={:.1}s", k.offset_ms as f64 / 1000.0))
        .collect();
    let (b64, w, h) =
        tokio::task::spawn_blocking(move || composite_filmstrip_2x2_jpeg(&keyframes)).await??;

    let meta = build_filmstrip_metadata(
        &app_name,
        frames_received,
        elapsed_ms,
        &timestamps,
        w,
        h,
    );
    Ok(Output {
        content: vec![
            json!({"type": "text", "text": meta.to_string()}),
            json!({
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": "image/jpeg",
                    "data": b64,
                }
            }),
        ],
        card: None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn solid_frame(seq: u64, w: u32, h: u32, bgr: [u8; 3]) -> ScanPaneFrame {
        let mut bgra = Vec::with_capacity((w * h * 4) as usize);
        for _ in 0..(w * h) {
            bgra.extend_from_slice(&[bgr[0], bgr[1], bgr[2], 255]);
        }
        ScanPaneFrame {
            width: w,
            height: h,
            bgra: Arc::new(bgra),
            fingerprint: seq,
            seq,
        }
    }

    #[test]
    fn wait_and_act_norm_subrect_and_messaging_safety_guard() {
        let win = LogicalRect::new(100.0, 50.0, 1000.0, 800.0);
        let sub = resolve_norm_subrect(win, Some([0.5, 0.25, 0.4, 0.5]));
        assert!((sub.x - 600.0).abs() < 1e-6);
        assert!((sub.y - 250.0).abs() < 1e-6);
        assert!((sub.width - 400.0).abs() < 1e-6);
        assert!((sub.height - 400.0).abs() < 1e-6);

        // Messaging apps strictly block message-pane clicks (rel_x >= 0.45) and allow left sidebar.
        assert!(click_allowed_in_app("Telegram", win, LogicalPoint::new(250.0, 300.0)).is_ok());
        assert!(click_allowed_in_app("Telegram", win, LogicalPoint::new(700.0, 300.0)).is_err());
        // General apps allow clicks anywhere in the window.
        assert!(click_allowed_in_app("Dia", win, LogicalPoint::new(700.0, 300.0)).is_ok());
    }

    #[test]
    fn scroll_until_matches_case_insensitive_ocr_box_and_projects_to_logical_rect() {
        let pane = LogicalRect::new(500.0, 100.0, 800.0, 600.0);
        let boxes = vec![
            RawOcrBox {
                text: "October 12".into(),
                x_left: 0.4,
                y_top: 0.1,
                width: 0.2,
                height: 0.05,
            },
            RawOcrBox {
                text: "Deployment Complete".into(),
                x_left: 0.1,
                y_top: 0.5,
                width: 0.3,
                height: 0.06,
            },
        ];
        let matched = find_matching_ocr_box(&boxes, "deployment").unwrap();
        let rect = ocr_box_to_logical_rect(pane, matched);
        assert!((rect.x - 580.0).abs() < 1e-6);
        assert!((rect.y - 400.0).abs() < 1e-6);
        assert!((rect.width - 240.0).abs() < 1e-6);
    }

    #[test]
    fn drag_to_value_converges_cleanly_in_closed_loop_simulation() {
        assert_eq!(parse_numeric_value("75%"), Some(75.0));
        assert_eq!(parse_numeric_value("Volume: 42.5 dB"), Some(42.5));
        assert_eq!(parse_numeric_value("0.80"), Some(0.8));

        // Simulate a 200px slider covering [0..100], starting at 20 and targeting 80.
        let mut value = 20.0;
        let target = 80.0;
        let span = 200.0;
        let mut prev_px = None;
        let mut prev_dv = None;
        let mut steps = 0;
        while !is_within_drag_tolerance(value, target) && steps < 8 {
            let dp = compute_closed_loop_drag_step(value, target, span, prev_px, prev_dv);
            assert!(dp > 0.0);
            let new_val = (value + (dp / span) * 100.0).clamp(0.0, 100.0);
            prev_px = Some(dp);
            prev_dv = Some(new_val - value);
            value = new_val;
            steps += 1;
        }
        assert!(is_within_drag_tolerance(value, target));
        assert!(steps <= 4, "expected fast convergence, took {steps} steps");
    }

    #[test]
    fn capture_filmstrip_selects_highest_delta_keyframes_and_composites_2x2_jpeg() {
        let samples = vec![
            TimestampedFrame { offset_ms: 0, frame: solid_frame(1, 320, 200, [10, 10, 10]) },
            TimestampedFrame { offset_ms: 300, frame: solid_frame(2, 320, 200, [12, 12, 12]) },
            TimestampedFrame { offset_ms: 800, frame: solid_frame(3, 320, 200, [240, 240, 240]) },
            TimestampedFrame { offset_ms: 1200, frame: solid_frame(4, 320, 200, [238, 238, 238]) },
            TimestampedFrame { offset_ms: 1600, frame: solid_frame(5, 320, 200, [20, 180, 20]) },
            TimestampedFrame { offset_ms: 2000, frame: solid_frame(6, 320, 200, [200, 40, 20]) },
        ];
        let picked = select_filmstrip_keyframes(&samples, 4);
        assert_eq!(picked.len(), 4);
        // Must stay strictly chronological and include t=0, t=2000, plus the bright white transition!
        assert_eq!(picked[0].offset_ms, 0);
        assert_eq!(picked[3].offset_ms, 2000);
        assert!(picked.windows(2).all(|w| w[0].offset_ms < w[1].offset_ms));
        assert!(picked.iter().any(|k| k.offset_ms == 800 || k.offset_ms == 1200));

        let (b64, w, h) = composite_filmstrip_2x2_jpeg(&picked).unwrap();
        assert!(!b64.is_empty());
        assert_eq!(w, 480 * 2 + 4);
        assert!((360..=644).contains(&h));
        let decoded = base64::engine::general_purpose::STANDARD.decode(&b64).unwrap();
        assert_eq!(&decoded[0..2], &[0xFF, 0xD8], "valid JPEG SOI header");
    }

    #[test]
    fn capture_filmstrip_reports_screen_static_and_zero_pixel_updates_on_single_frame() {
        let meta = build_filmstrip_metadata("Telegram", 1, 2005, &["t=0.0s".into()], 480, 300);
        assert_eq!(meta["screen_static"], true);
        assert_eq!(meta["pixel_updates"], 0);
        assert_eq!(meta["frames_received"], 1);
        assert!(meta["summary"]
            .as_str()
            .unwrap()
            .contains("0 pixel-change updates over 2005ms"));
        assert!(meta["summary"]
            .as_str()
            .unwrap()
            .contains("completely static"));

        // Multiple frames -> NOT static.
        let moving = build_filmstrip_metadata(
            "Dia",
            12,
            2000,
            &["t=0.0s".into(), "t=0.6s".into(), "t=1.4s".into(), "t=2.0s".into()],
            964,
            604,
        );
        assert_eq!(moving["screen_static"], false);
        assert_eq!(moving["pixel_updates"], 11);
    }
}
