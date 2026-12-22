use anyhow::{bail, Context, Result};
use serde_json::json;
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant};
use tauri::{AppHandle, Manager};

use crate::os::ax::{
    self, AppAutomation, WindowInfo,
};
use crate::tools::{gui, Output};

/// RAII temp-file guard ensuring `/tmp/chief-win-<uuid>.png` is always deleted.
pub struct TempWindowFile(pub PathBuf);

impl Drop for TempWindowFile {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

/// RAII focus-restore guard ensuring focus always returns to the user's previous app.
struct FocusRestoreGuard(Option<i32>);

impl Drop for FocusRestoreGuard {
    fn drop(&mut self) {
        if let Some(pid) = self.0 {
            let _ = crate::os::current().activate_pid(pid);
        }
    }
}

/// RAII cursor-restore guard returning the pointer to its prior position after pane scrolling.
#[cfg(target_os = "macos")]
struct CursorRestoreGuard(Option<(i32, i32)>);

#[cfg(target_os = "macos")]
impl Drop for CursorRestoreGuard {
    fn drop(&mut self) {
        if let Some((x, y)) = self.0 {
            use crate::os::desktop::with_input;
            use enigo::{Coordinate, Mouse};
            gui::record_programmatic_move_start((x, y));
            let _ = with_input(move |input| {
                let _ = input.0.move_mouse(x, y, Coordinate::Abs);
                Ok(())
            });
            gui::record_programmatic_move_finish((x, y));
        }
    }
}

/// RAII guard that makes Chief's floating HUD windows ignore mouse events (`setIgnoresMouseEvents`)
/// for the duration of a local scroll pass and unconditionally restores them on `Drop` — even on
/// early error, cancel, or unwind.
#[cfg(target_os = "macos")]
pub(crate) struct HudMousePassthroughGuard {
    windows: Vec<tauri::WebviewWindow>,
    rects: Vec<ax::ScreenRect>,
}

#[cfg(target_os = "macos")]
impl HudMousePassthroughGuard {
    pub(crate) fn acquire(app: Option<&AppHandle>) -> Self {
        let mut windows = Vec::new();
        let mut rects = Vec::new();
        if let Some(app) = app {
            for label in ["hud", "settings", "onboarding"] {
                if let Some(win) = app.get_webview_window(label) {
                    if let (Ok(pos), Ok(size), Ok(scale)) = (
                        win.outer_position(),
                        win.outer_size(),
                        win.scale_factor(),
                    ) {
                        let s = if scale > 0.0 { scale } else { 1.0 };
                        let rect = ax::ScreenRect {
                            x: f64::from(pos.x) / s,
                            y: f64::from(pos.y) / s,
                            width: f64::from(size.width) / s,
                            height: f64::from(size.height) / s,
                        };
                        if rect.is_valid() {
                            rects.push(rect);
                        }
                    }
                    if win.set_ignore_cursor_events(true).is_ok() {
                        windows.push(win);
                    }
                }
            }
        }
        Self { windows, rects }
    }

}

#[cfg(target_os = "macos")]
impl Drop for HudMousePassthroughGuard {
    fn drop(&mut self) {
        for win in &self.windows {
            let _ = win.set_ignore_cursor_events(false);
        }
    }
}

#[cfg(target_os = "macos")]
async fn capture_window_jpeg_by_info(target: &WindowInfo) -> Result<(String, u32, u32)> {
    let temp = TempWindowFile(temp_window_path());
    let status = tokio::process::Command::new("/usr/sbin/screencapture")
        .args(["-x", "-o", "-l", &target.window_id.to_string()])
        .arg(&temp.0)
        .kill_on_drop(true)
        .status()
        .await
        .context("Could not run macOS screencapture")?;
    if !status.success() || !temp.0.is_file() {
        bail!(
            "Could not capture window {} of {} (grant Screen Recording permission in macOS Privacy & Security)",
            target.window_id,
            target.app_name
        );
    }
    let path = temp.0.clone();
    let (encoded, width, height, _) =
        tokio::task::spawn_blocking(move || crate::tools::screen::encode_screen_file(&path))
            .await??;
    // Drop guard immediately deletes /tmp/chief-win-<uuid>.png.
    drop(temp);
    Ok((encoded, width, height))
}

#[cfg(target_os = "macos")]
async fn build_window_frame_meta(
    app_name: &str,
    pid: i32,
    image_width: u32,
    image_height: u32,
) -> Option<gui::WindowFrameMeta> {
    let rect = tokio::task::spawn_blocking(move || crate::os::current().window_bounds_for_pid(pid))
        .await
        .ok()
        .flatten()
        .filter(ax::ScreenRect::is_valid)?;
    Some(gui::WindowFrameMeta {
        app_name: app_name.to_owned(),
        pid,
        window_rect: rect,
        image_width,
        image_height,
        captured_display: None,
    })
}

#[cfg(target_os = "macos")]
async fn capture_window_jpeg_for_app(app_name: &str) -> Option<(String, u32, u32, i32)> {
    let windows = tokio::task::spawn_blocking(|| crate::os::current().list_windows())
        .await
        .ok()?
        .ok()?;
    let win = select_window_for_app(&windows, app_name)
        .filter(|w| w.has_window && w.window_id != 0)?
        .clone();
    let (encoded, w, h) = capture_window_jpeg_by_info(&win).await.ok()?;
    Some((encoded, w, h, win.pid))
}

/// Computes crisp pixel-unit scroll delta (`kCGScrollEventUnitPixel`) equal to ~78% of the
/// pane's logical height so consecutive frames keep ~22% visual overlap for overlap deduplication.
pub fn scroll_pixel_delta_for_pane(direction: ScrollDirection, pane_height_pt: f64) -> i32 {
    let mag = (pane_height_pt * 0.78).round().clamp(260.0, 920.0) as i32;
    match direction {
        ScrollDirection::Up => mag,
        ScrollDirection::Down => -mag,
    }
}

/// Compact downscaled RAM JPEG crop extracted for a captionless photo/media post gap.
#[derive(Clone, Debug)]
pub struct ScannedPhotoCrop {
    pub marker_key: String,
    pub jpeg_base64: String,
    pub width: u32,
    pub height: u32,
}

const MAX_SCAN_PHOTO_CROPS: usize = 6;
const SCAN_PHOTO_CROP_MAX_DIM: u32 = 384;
#[cfg(target_os = "macos")]
const SCAN_OCR_WORKERS: usize = 3;

/// Crops a vertical band `[y_top_norm..y_bot_norm]` directly from an in-RAM BGRA pane buffer,
/// downscales it so `max(w, h) <= max_dim`, and encodes a compact JPEG base64 string (zero disk).
pub fn encode_bgra_band_jpeg(
    bgra: &[u8],
    width: u32,
    height: u32,
    y_top_norm: f64,
    y_bot_norm: f64,
    max_dim: u32,
) -> Option<(String, u32, u32)> {
    use base64::Engine;
    if width < 32 || height < 32 || bgra.len() < (width as usize) * (height as usize) * 4 {
        return None;
    }
    let y0 = (y_top_norm.clamp(0.0, 0.98) * f64::from(height)).floor() as u32;
    let y1 = (y_bot_norm.clamp(0.02, 1.0) * f64::from(height)).ceil() as u32;
    let crop_h = y1.saturating_sub(y0);
    if crop_h < 24 {
        return None;
    }
    let x0 = (0.04 * f64::from(width)).floor() as u32;
    let x1 = (0.96 * f64::from(width)).ceil() as u32;
    let crop_w = x1.saturating_sub(x0);
    if crop_w < 24 {
        return None;
    }

    let mut rgb = Vec::with_capacity((crop_w as usize) * (crop_h as usize) * 3);
    let stride = (width as usize) * 4;
    for y in y0..y1 {
        let row_off = (y as usize) * stride;
        for x in x0..x1 {
            let off = row_off + (x as usize) * 4;
            rgb.push(bgra[off + 2]); // R
            rgb.push(bgra[off + 1]); // G
            rgb.push(bgra[off]); // B
        }
    }

    let img = image::RgbImage::from_raw(crop_w, crop_h, rgb)?;
    let dyn_img = image::DynamicImage::ImageRgb8(img);
    let resized = if crop_w > max_dim || crop_h > max_dim {
        dyn_img.resize(max_dim, max_dim, image::imageops::FilterType::Triangle)
    } else {
        dyn_img
    };
    let out_w = resized.width();
    let out_h = resized.height();
    let mut jpeg = Vec::with_capacity(16 * 1024);
    let mut encoder = image::codecs::jpeg::JpegEncoder::new_with_quality(&mut jpeg, 72);
    encoder.encode_image(&resized).ok()?;
    let b64 = base64::engine::general_purpose::STANDARD.encode(&jpeg);
    Some((b64, out_w, out_h))
}

/// Renumbers chronological photo-gap tokens in `stitched_lines` into `[PHOTO_CROP_#1]`..`[PHOTO_CROP_#N]`
/// (capped at `max_crops`) and returns the ordered JPEG crops to attach to `Output.content`.
pub fn finalize_photo_crop_markers(
    stitched_lines: &mut [String],
    crops: &[ScannedPhotoCrop],
    max_crops: usize,
) -> Vec<(usize, ScannedPhotoCrop)> {
    let mut map: std::collections::HashMap<&str, &ScannedPhotoCrop> =
        std::collections::HashMap::with_capacity(crops.len());
    for crop in crops {
        map.insert(crop.marker_key.as_str(), crop);
    }
    let mut attached: Vec<(usize, ScannedPhotoCrop)> = Vec::new();
    for line in stitched_lines.iter_mut() {
        let trimmed = line.trim();
        if let Some(crop) = map.get(trimmed) {
            if attached.len() < max_crops {
                let idx = attached.len() + 1;
                *line = format!("[PHOTO_CROP_#{idx}] (captionless media post — see attached image #{idx})");
                attached.push((idx, (*crop).clone()));
            } else {
                *line = "[Photo/media post without text caption]".into();
            }
        }
    }
    attached
}

/// Fast pixel-unit scroll burst (`kCGScrollEventUnitPixel`) when the cursor is already over `point`.
#[cfg(target_os = "macos")]
async fn send_fast_pixel_scroll_mac(
    target_pid: i32,
    point: (i32, i32),
    total_dy_px: i32,
) -> Result<()> {
    tokio::task::spawn_blocking(move || -> Result<()> {
        if ax::macos_impl::frontmost_app().map(|(p, _)| p) != Some(target_pid) {
            let _ = ax::macos_impl::position_cursor_for_scroll(target_pid, point)?;
        }
        ax::macos_impl::post_pixel_scroll_wheel(point, total_dy_px)
    })
    .await?
}

#[cfg(target_os = "macos")]
async fn send_verified_pixel_scroll_mac(
    target_pid: i32,
    point: (i32, i32),
    total_dy_px: i32,
) -> Result<(i32, i32)> {
    tokio::task::spawn_blocking(move || {
        let verified = ax::macos_impl::position_cursor_for_scroll(target_pid, point)?;
        ax::macos_impl::post_pixel_scroll_wheel(verified, total_dy_px)?;
        Ok(verified)
    })
    .await?
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScrollDirection {
    Up,
    Down,
}

impl ScrollDirection {
    pub fn parse(raw: &str) -> Result<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "up" => Ok(Self::Up),
            "down" => Ok(Self::Down),
            other => bail!("Invalid scroll_direction “{other}” (use \"up\" or \"down\")"),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Up => "up",
            Self::Down => "down",
        }
    }
}

/// Maximum fast downward scroll nudges for `reset_to_bottom`.
pub const RESET_TO_BOTTOM_MAX_NUDGES: usize = 16;
/// Settle wait (ms) after emitting a single probe scroll tick (used in unit tests).
#[cfg(test)]
pub const PROBE_SETTLE_MS: u64 = 180;
/// Default maximum pages scanned by `scan_scroll_ocr`.
pub const DEFAULT_SCAN_MAX_PAGES: usize = 35;
/// Hard ceiling on pages scanned by a single `scan_scroll_ocr` call.
pub const HARD_CAP_SCAN_MAX_PAGES: usize = 60;
#[cfg(target_os = "macos")]
const MAX_STITCHED_TRANSCRIPT_CHARS: usize = 48_000;

/// Result of the probe-first check before entering a local scroll-and-OCR scan loop.
#[cfg(test)]
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ProbeOutcome {
    Moved {
        active_point: (i32, i32),
        moved_fp: u64,
    },
    Unscrollable {
        primary: (i32, i32),
        fallback: (i32, i32),
        cursor_pos: Option<(i32, i32)>,
        frontmost_app: Option<String>,
    },
}

/// Probe-first scrollability check: emits a single small scroll tick at `primary` and checks the
/// 32×32 grayscale pane fingerprint after `PROBE_SETTLE_MS` (~180ms); if unchanged, tries
/// `fallback` once; if still unchanged, fails fast immediately with diagnostics instead of looping.
#[cfg(test)]
pub async fn probe_scrollable_pane<FProbe, FutProbe, FSleep, FutSleep, FCap, FutCap, FDiag>(
    initial_fp: u64,
    primary: (i32, i32),
    fallback: (i32, i32),
    mut send_probe_at: FProbe,
    mut sleep_ms: FSleep,
    mut capture_fp: FCap,
    mut diagnostics: FDiag,
) -> Result<ProbeOutcome>
where
    FProbe: FnMut((i32, i32)) -> FutProbe,
    FutProbe: std::future::Future<Output = Result<()>>,
    FSleep: FnMut(u64) -> FutSleep,
    FutSleep: std::future::Future<Output = ()>,
    FCap: FnMut() -> FutCap,
    FutCap: std::future::Future<Output = Option<u64>>,
    FDiag: FnMut() -> (Option<(i32, i32)>, Option<String>),
{
    send_probe_at(primary).await?;
    sleep_ms(PROBE_SETTLE_MS).await;
    if let Some(fp1) = capture_fp().await {
        if fp1 != initial_fp {
            return Ok(ProbeOutcome::Moved {
                active_point: primary,
                moved_fp: fp1,
            });
        }
    }

    if fallback != primary {
        send_probe_at(fallback).await?;
        sleep_ms(PROBE_SETTLE_MS).await;
        if let Some(fp2) = capture_fp().await {
            if fp2 != initial_fp {
                return Ok(ProbeOutcome::Moved {
                    active_point: fallback,
                    moved_fp: fp2,
                });
            }
        }
    }

    let (cursor_pos, frontmost_app) = diagnostics();
    Ok(ProbeOutcome::Unscrollable {
        primary,
        fallback,
        cursor_pos,
        frontmost_app,
    })
}

/// Normalizes an OCR line for overlap comparison and case/whitespace/ё-insensitive matching.
pub fn normalize_ocr_line(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for ch in raw.chars() {
        let mapped = match ch {
            'Ё' | 'ё' => 'е',
            c => c,
        };
        for lc in mapped.to_lowercase() {
            out.push(lc);
        }
    }
    out.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Parsed standalone date-divider pill from a messaging feed (e.g. `24 сентября`, `August 29`, `01.09.2026`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParsedDatePill {
    pub display_text: String,
    pub month: u32,
    pub day: u32,
    pub year: Option<i32>,
}

impl ParsedDatePill {
    /// Resolves calendar `NaiveDate` relative to `today` when the year is omitted on the pill.
    pub fn resolve_date(&self, today: chrono::NaiveDate) -> Option<chrono::NaiveDate> {
        use chrono::Datelike;
        if let Some(y) = self.year {
            return chrono::NaiveDate::from_ymd_opt(y, self.month, self.day);
        }
        let cur_year = today.year();
        if let Some(candidate) = chrono::NaiveDate::from_ymd_opt(cur_year, self.month, self.day) {
            // Allow 1-day clock-skew tolerance; dates strictly in the future belong to last year.
            if candidate > today + chrono::Duration::days(1) {
                return chrono::NaiveDate::from_ymd_opt(cur_year - 1, self.month, self.day);
            }
            return Some(candidate);
        }
        chrono::NaiveDate::from_ymd_opt(cur_year - 1, self.month, self.day)
    }
}

fn parse_month_name_token(tok: &str) -> Option<u32> {
    let cleaned = tok.trim_matches(|c: char| !c.is_alphabetic());
    match cleaned {
        "январь" | "января" | "янв" | "january" | "jan" => Some(1),
        "февраль" | "февраля" | "фев" | "february" | "feb" => Some(2),
        "март" | "марта" | "мар" | "march" | "mar" => Some(3),
        "апрель" | "апреля" | "апр" | "april" | "apr" => Some(4),
        "май" | "мая" | "may" => Some(5),
        "июнь" | "июня" | "июн" | "june" | "jun" => Some(6),
        "июль" | "июля" | "июл" | "july" | "jul" => Some(7),
        "август" | "августа" | "авг" | "august" | "aug" => Some(8),
        "сентябрь" | "сентября" | "сен" | "сент" | "september" | "sep" | "sept" => Some(9),
        "октябрь" | "октября" | "окт" | "october" | "oct" => Some(10),
        "ноябрь" | "ноября" | "ноя" | "november" | "nov" => Some(11),
        "декабрь" | "декабря" | "дек" | "december" | "dec" => Some(12),
        _ => None,
    }
}

fn parse_year_token(raw: &str) -> Option<i32> {
    let trimmed = raw
        .trim_end_matches("г.")
        .trim_end_matches('г')
        .trim_matches(|c: char| !c.is_ascii_digit());
    if trimmed.len() == 4 {
        let y: i32 = trimmed.parse().ok()?;
        (2000..=2100).contains(&y).then_some(y)
    } else if trimmed.len() == 2 {
        let y: i32 = trimmed.parse().ok()?;
        Some(2000 + y)
    } else {
        None
    }
}

/// Parses a short standalone date string (RU/EN/numeric/relative) without geometry checks.
pub fn parse_standalone_date_text(raw: &str, today: chrono::NaiveDate) -> Option<ParsedDatePill> {
    use chrono::Datelike;

    let display = raw.split_whitespace().collect::<Vec<_>>().join(" ");
    if display.is_empty() || display.chars().count() > 28 {
        return None;
    }
    let norm = normalize_ocr_line(&display);

    // 1. Relative date pills ("Сегодня", "Вчера", "Today", "Yesterday").
    if matches!(norm.as_str(), "сегодня" | "today") {
        return Some(ParsedDatePill {
            display_text: display,
            month: today.month(),
            day: today.day(),
            year: Some(today.year()),
        });
    }
    if matches!(norm.as_str(), "вчера" | "yesterday") {
        let yest = today - chrono::Duration::days(1);
        return Some(ParsedDatePill {
            display_text: display,
            month: yest.month(),
            day: yest.day(),
            year: Some(yest.year()),
        });
    }

    // 2. ISO date YYYY-MM-DD (used mainly for `stop_before_date` inputs).
    if let Ok(iso) = chrono::NaiveDate::parse_from_str(&norm, "%Y-%m-%d") {
        return Some(ParsedDatePill {
            display_text: display,
            month: iso.month(),
            day: iso.day(),
            year: Some(iso.year()),
        });
    }

    // 3. Numeric DD.MM or DD.MM.YY(YY)
    if !norm.contains(' ') && norm.contains('.') {
        let parts: Vec<&str> = norm.split('.').collect();
        if (parts.len() == 2 || parts.len() == 3)
            && parts.iter().all(|p| !p.is_empty() && p.chars().all(|c| c.is_ascii_digit()))
        {
            let day: u32 = parts[0].parse().ok()?;
            let month: u32 = parts[1].parse().ok()?;
            let year = if parts.len() == 3 {
                Some(parse_year_token(parts[2])?)
            } else {
                None
            };
            if (1..=12).contains(&month) && (1..=31).contains(&day) {
                return Some(ParsedDatePill {
                    display_text: display,
                    month,
                    day,
                    year,
                });
            }
        }
    }

    // 4. Tokenized RU/EN date pills: `24 сентября [2026]`, `September 24[, 2026]`, `24 September [2026]`.
    let tokens: Vec<&str> = norm.split_whitespace().collect();
    if !(2..=4).contains(&tokens.len()) {
        return None;
    }
    // Strip trailing standalone "г." / "г" if present as a separate token.
    let effective = if tokens.last().is_some_and(|t| matches!(*t, "г" | "г.")) {
        &tokens[..tokens.len() - 1]
    } else {
        &tokens[..]
    };
    if !(2..=3).contains(&effective.len()) {
        return None;
    }

    // Case A: `DD Month [YYYY]`
    if let Ok(day) = effective[0].trim_end_matches(',').parse::<u32>() {
        if (1..=31).contains(&day) {
            if let Some(month) = parse_month_name_token(effective[1]) {
                let year = if effective.len() == 3 {
                    Some(parse_year_token(effective[2])?)
                } else {
                    None
                };
                return Some(ParsedDatePill {
                    display_text: display,
                    month,
                    day,
                    year,
                });
            }
        }
    }

    // Case B: `Month DD[, YYYY]`
    if let Some(month) = parse_month_name_token(effective[0]) {
        if let Ok(day) = effective[1].trim_end_matches(',').parse::<u32>() {
            if (1..=31).contains(&day) {
                let year = if effective.len() == 3 {
                    Some(parse_year_token(effective[2])?)
                } else {
                    None
                };
                return Some(ParsedDatePill {
                    display_text: display,
                    month,
                    day,
                    year,
                });
            }
        }
    }

    None
}

/// Strictly classifies whether an OCR observation box inside a message pane is a centered
/// standalone date-divider pill (rejecting inline dates inside paragraph lines or link previews).
pub fn is_standalone_date_divider(
    obs: &crate::os::vision_ocr::RawOcrBox,
    today: chrono::NaiveDate,
) -> Option<ParsedDatePill> {
    let center_x = obs.x_left + obs.width * 0.5;
    if !(0.22..=0.78).contains(&center_x) || obs.width > 0.55 {
        return None;
    }
    parse_standalone_date_text(&obs.text, today)
}

/// Compiled stop rule distinguishing strict date-divider rules from literal non-date patterns.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum StopRule {
    /// Trigger ONLY on a verified standalone date-divider pill strictly earlier than `cutoff`.
    DateBefore {
        cutoff: chrono::NaiveDate,
        label: String,
    },
    /// Trigger ONLY on a verified standalone date-divider pill in `month` (1..=12).
    DateMonth { month: u32, label: String },
    /// Trigger on any literal substring match for non-date patterns (e.g. `"Order #1234"`).
    LiteralText { norm: String, label: String },
}

/// Compiles `stop_before_date` and `stop_patterns` into typed [`StopRule`]s so month/date
/// cutoffs NEVER false-trigger on ordinary message body text or link previews.
pub fn compile_stop_rules(
    stop_before_date: Option<&str>,
    stop_patterns: &[String],
    today: chrono::NaiveDate,
) -> Vec<StopRule> {
    let mut rules = Vec::new();
    if let Some(raw_date) = stop_before_date.map(str::trim).filter(|s| !s.is_empty()) {
        if let Some(pill) = parse_standalone_date_text(raw_date, today) {
            if let Some(cutoff) = pill.resolve_date(today) {
                rules.push(StopRule::DateBefore {
                    cutoff,
                    label: raw_date.to_owned(),
                });
            }
        } else if let Some(month) = parse_month_name_token(&normalize_ocr_line(raw_date)) {
            rules.push(StopRule::DateMonth {
                month,
                label: raw_date.to_owned(),
            });
        }
    }

    for pat in stop_patterns {
        let trimmed = pat.trim();
        let norm = normalize_ocr_line(trimmed);
        if norm.is_empty() {
            continue;
        }
        // Single month token like "август", "августа", "июль", "august", "july" -> strict date-divider rule!
        if !norm.contains(' ') {
            if let Some(month) = parse_month_name_token(&norm) {
                rules.push(StopRule::DateMonth {
                    month,
                    label: trimmed.to_owned(),
                });
                continue;
            }
        }
        // Full date string like "31 августа", "2026-09-01", "31.08.2026" -> strict date-divider rule!
        if let Some(pill) = parse_standalone_date_text(trimmed, today) {
            if let Some(d) = pill.resolve_date(today) {
                // Stop when a date pill is strictly earlier than the next day (i.e. `<= d`).
                rules.push(StopRule::DateBefore {
                    cutoff: d + chrono::Duration::days(1),
                    label: trimmed.to_owned(),
                });
                continue;
            }
        }
        rules.push(StopRule::LiteralText {
            norm,
            label: trimmed.to_owned(),
        });
    }

    rules
}

/// One row on a scanned page, ordered top-to-bottom (`y_top` ascending).
#[derive(Clone, Debug, PartialEq)]
pub struct ScannedRow {
    pub text: String,
    pub y_top: f64,
    pub y_bottom: f64,
    pub date_pill: Option<ParsedDatePill>,
}

/// Structured result of one scanned viewport page (ordered top-to-bottom).
#[derive(Clone, Debug, Default)]
pub struct ScannedPage {
    pub rows: Vec<ScannedRow>,
}

impl ScannedPage {
    pub fn into_lines(self) -> Vec<String> {
        self.rows.into_iter().map(|r| r.text).collect()
    }
}

/// Detects whether a horizontal band `[y_top_norm..y_bot_norm]` inside a pane BGRA frame contains
/// rich visual media (photo/video/sticker) rather than uniform chat background.
pub fn band_has_photo_variance(
    bgra: &[u8],
    width: u32,
    height: u32,
    y_top_norm: f64,
    y_bot_norm: f64,
) -> bool {
    if width < 32 || height < 32 || bgra.len() < (width as usize) * (height as usize) * 4 {
        return false;
    }
    let y0 = ((y_top_norm + 0.03).clamp(0.0, 0.98) * f64::from(height)) as u32;
    let y1 = ((y_bot_norm - 0.03).clamp(0.02, 1.0) * f64::from(height)) as u32;
    if y1 <= y0 + 16 {
        return false;
    }
    let x0 = (0.18 * f64::from(width)) as u32;
    let x1 = (0.82 * f64::from(width)) as u32;
    if x1 <= x0 + 16 {
        return false;
    }

    let mut samples = Vec::with_capacity(16 * 16);
    let mut sum_luma = 0.0f64;
    let mut sum_chroma = 0.0f64;
    let stride = (width as usize) * 4;
    for gy in 0..16u32 {
        let py = y0 + (gy * (y1 - y0)) / 16;
        let row_off = (py as usize) * stride;
        for gx in 0..16u32 {
            let px = x0 + (gx * (x1 - x0)) / 16;
            let off = row_off + (px as usize) * 4;
            let b = f64::from(bgra[off]);
            let g = f64::from(bgra[off + 1]);
            let r = f64::from(bgra[off + 2]);
            let luma = 0.299 * r + 0.587 * g + 0.114 * b;
            let chroma = (r - g).abs().max((g - b).abs()).max((r - b).abs());
            sum_luma += luma;
            sum_chroma += chroma;
            samples.push(luma);
        }
    }
    let n = samples.len() as f64;
    if n < 16.0 {
        return false;
    }
    let mean = sum_luma / n;
    let var = samples.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / n;
    let std_dev = var.sqrt();
    let mean_chroma = sum_chroma / n;
    std_dev >= 18.0 || (std_dev >= 14.0 && mean_chroma >= 22.0)
}

/// Returns `true` when an OCR box represents a tiny corner metadata badge overlaid on a photo
/// bubble (timestamps like `14:22`, view/reaction counts like `👁 2` or `12`, or short `<= 8`
/// char metadata with physical size `<= 95×30 pt`) so it does NOT split vertical photo gaps.
pub fn is_corner_metadata_ocr_box(
    obs: &crate::os::vision_ocr::RawOcrBox,
    pane_width_pt: f64,
    pane_height_pt: f64,
) -> bool {
    let trimmed = obs.text.trim();
    if trimmed.is_empty() {
        return true;
    }
    let w_pt = obs.width * pane_width_pt.max(200.0);
    let h_pt = obs.height * pane_height_pt.max(200.0);
    if w_pt > 120.0 || h_pt > 34.0 {
        return false;
    }

    // Strict HH:MM timestamp check (e.g. "14:22", "9:05", "👁 12 14:22", "ред. 14:22").
    let has_clock = trimmed.split_whitespace().any(|tok| {
        let clean = tok.trim_matches(|c: char| !c.is_ascii_digit() && c != ':');
        let mut parts = clean.split(':');
        if let (Some(hh), Some(mm), None) = (parts.next(), parts.next(), parts.next()) {
            (1..=2).contains(&hh.len())
                && mm.len() == 2
                && hh.chars().all(|c| c.is_ascii_digit())
                && mm.chars().all(|c| c.is_ascii_digit())
        } else {
            false
        }
    });
    if has_clock && trimmed.chars().count() <= 16 {
        return true;
    }

    // Short corner metadata (<= 8 chars, <= 95x30 pt): view counts, checkmarks, short counters.
    if trimmed.chars().count() <= 8 && w_pt <= 95.0 && h_pt <= 30.0 {
        let non_meta_letters = trimmed
            .chars()
            .filter(|c| c.is_alphabetic() && !matches!(c.to_ascii_lowercase(), 'k' | 'm' | 'к' | 'м'))
            .count();
        if non_meta_letters == 0 {
            return true;
        }
    }
    false
}

/// Converts raw Vision OCR boxes + optional pane BGRA pixels into a top-to-bottom [`ScannedPage`]
/// and optional compact downscaled RAM JPEG crops for large captionless photo/media gaps
/// (`>= 110pt` / `>= 13%` pane height with high visual variance, ignoring corner timestamp badges).
pub fn build_scanned_page_with_photo_crops(
    boxes: Vec<crate::os::vision_ocr::RawOcrBox>,
    bgra_frame: Option<(&[u8], u32, u32)>,
    pane_width_pt: f64,
    pane_height_pt: f64,
    page_idx: usize,
    extract_crops: bool,
    today: chrono::NaiveDate,
) -> (ScannedPage, Vec<ScannedPhotoCrop>) {
    let mut cleaned: Vec<crate::os::vision_ocr::RawOcrBox> = boxes
        .into_iter()
        .filter_map(|mut b| {
            let trimmed = b.text.split_whitespace().collect::<Vec<_>>().join(" ");
            if trimmed.is_empty() {
                None
            } else {
                b.text = trimmed;
                b.y_top = b.y_top.clamp(0.0, 1.0);
                b.x_left = b.x_left.clamp(0.0, 1.0);
                b.width = b.width.clamp(0.005, (1.0 - b.x_left).max(0.005));
                b.height = b.height.clamp(0.005, (1.0 - b.y_top).max(0.005));
                Some(b)
            }
        })
        .collect();

    cleaned.sort_by(|a, b| {
        a.y_top
            .total_cmp(&b.y_top)
            .then_with(|| a.x_left.total_cmp(&b.x_left))
    });

    // Track vertical spans of real content boxes (filtering out tiny corner timestamps/counters
    // like `14:22` or `👁 2` overlaid on Telegram photo bubbles so they don't split photo gaps).
    let content_y_spans: Vec<(f64, f64)> = cleaned
        .iter()
        .filter(|b| !is_corner_metadata_ocr_box(b, pane_width_pt, pane_height_pt))
        .map(|b| (b.y_top, (b.y_top + b.height).min(1.0)))
        .collect();

    struct Group {
        y_top: f64,
        y_bottom: f64,
        height: f64,
        parts: Vec<crate::os::vision_ocr::RawOcrBox>,
    }

    let mut groups: Vec<Group> = Vec::new();
    for item in cleaned {
        let item_is_date = is_standalone_date_divider(&item, today).is_some();
        let matched = !item_is_date
            && groups.last().is_some_and(|g| {
                let g_is_date = g.parts.len() == 1
                    && is_standalone_date_divider(&g.parts[0], today).is_some();
                if g_is_date {
                    return false;
                }
                let tol = (g.height.min(item.height) * 0.55).max(0.012);
                (item.y_top - g.y_top).abs() <= tol
            });
        if matched {
            let g = groups.last_mut().expect("non-empty");
            g.height = g.height.max(item.height);
            g.y_bottom = g.y_bottom.max(item.y_top + item.height);
            g.parts.push(item);
        } else {
            let y_top = item.y_top;
            let y_bottom = (item.y_top + item.height).min(1.0);
            let height = item.height;
            groups.push(Group {
                y_top,
                y_bottom,
                height,
                parts: vec![item],
            });
        }
    }

    let mut rows: Vec<ScannedRow> = groups
        .into_iter()
        .map(|mut g| {
            g.parts.sort_by(|a, b| a.x_left.total_cmp(&b.x_left));
            if g.parts.len() == 1 {
                if let Some(pill) = is_standalone_date_divider(&g.parts[0], today) {
                    return ScannedRow {
                        text: format!("=== DATE: {} ===", pill.display_text),
                        y_top: g.y_top,
                        y_bottom: g.y_bottom,
                        date_pill: Some(pill),
                    };
                }
            }
            let text = g
                .parts
                .into_iter()
                .map(|p| p.text)
                .collect::<Vec<_>>()
                .join(" ");
            ScannedRow {
                text,
                y_top: g.y_top,
                y_bottom: g.y_bottom,
                date_pill: None,
            }
        })
        .collect();

    let mut photo_crops: Vec<ScannedPhotoCrop> = Vec::new();
    // Detect captionless photo/media posts by checking vertical gaps (>= 110pt or >= 13% pane
    // height) between non-metadata OCR boxes for high visual pixel variance in the RAM BGRA buffer.
    if let Some((bgra, w, h)) = bgra_frame {
        let min_gap_norm = if pane_height_pt > 200.0 {
            (110.0 / pane_height_pt).clamp(0.13, 0.24)
        } else {
            0.15
        };
        let mut insertions: Vec<ScannedRow> = Vec::new();
        let mut prev_bottom = 0.0f64;
        let mut slot = 0usize;

        let mut push_gap = |y0: f64, y1: f64| {
            slot += 1;
            let text = if extract_crops {
                if let Some((b64, cw, ch)) =
                    encode_bgra_band_jpeg(bgra, w, h, y0, y1, SCAN_PHOTO_CROP_MAX_DIM)
                {
                    let marker_key = format!("[[PHOTO_GAP:{page_idx}:{slot}]]");
                    photo_crops.push(ScannedPhotoCrop {
                        marker_key: marker_key.clone(),
                        jpeg_base64: b64,
                        width: cw,
                        height: ch,
                    });
                    marker_key
                } else {
                    "[Photo/media post without text caption]".into()
                }
            } else {
                "[Photo/media post without text caption]".into()
            };
            insertions.push(ScannedRow {
                text,
                y_top: y0 + 0.02,
                y_bottom: (y1 - 0.02).max(y0 + 0.04),
                date_pill: None,
            });
        };

        for (y_top, y_bottom) in &content_y_spans {
            let gap = *y_top - prev_bottom;
            if gap >= min_gap_norm && band_has_photo_variance(bgra, w, h, prev_bottom, *y_top) {
                push_gap(prev_bottom, *y_top);
            }
            prev_bottom = prev_bottom.max(*y_bottom);
        }
        if 1.0 - prev_bottom >= (min_gap_norm + 0.02).min(0.26)
            && band_has_photo_variance(bgra, w, h, prev_bottom, 0.98)
        {
            push_gap(prev_bottom, 0.98);
        }
        if !insertions.is_empty() {
            rows.extend(insertions);
            rows.sort_by(|a, b| a.y_top.total_cmp(&b.y_top));
        }
    }

    (ScannedPage { rows }, photo_crops)
}

/// Converts raw Vision OCR boxes + optional pane BGRA pixels into a top-to-bottom [`ScannedPage`],
/// tagging standalone centered date dividers as `=== DATE: <date> ===` and marking large
/// captionless photo/media gaps explicitly so image-only posts are never lost.
#[cfg(test)]
pub fn build_scanned_page_from_ocr_and_bgra(
    boxes: Vec<crate::os::vision_ocr::RawOcrBox>,
    bgra_frame: Option<(&[u8], u32, u32)>,
    today: chrono::NaiveDate,
) -> ScannedPage {
    build_scanned_page_with_photo_crops(boxes, bgra_frame, 640.0, 720.0, 0, false, today).0
}

/// Outcome of checking stop rules on a [`ScannedPage`].
#[derive(Clone, Debug, PartialEq)]
pub struct PageStopHit {
    pub reason: String,
    pub stop_row_idx: usize,
    pub stop_y_top: f64,
    pub is_date_rule: bool,
}

fn pill_triggers_rule(
    pill: &ParsedDatePill,
    rule: &StopRule,
    today: chrono::NaiveDate,
) -> bool {
    match rule {
        StopRule::DateBefore { cutoff, .. } => pill
            .resolve_date(today)
            .is_some_and(|d| d < *cutoff),
        StopRule::DateMonth { month, .. } => pill.month == *month,
        StopRule::LiteralText { .. } => false,
    }
}

/// Evaluates stop rules against a scanned page:
/// - Date/month stop rules ONLY trigger on verified standalone centered date-divider pills
///   (never on inline message body text or URLs).
/// - Literal non-date rules match any normalized line as before.
pub fn evaluate_page_stop(
    page: &ScannedPage,
    rules: &[StopRule],
    today: chrono::NaiveDate,
) -> Option<PageStopHit> {
    if page.rows.is_empty() || rules.is_empty() {
        return None;
    }

    // 1. Check strict standalone date-divider rules first (scanning top-to-bottom; find the
    //    lowest/newest older-than-cutoff pill on this page so we know the exact boundary).
    let mut best_date_hit: Option<PageStopHit> = None;
    for (idx, row) in page.rows.iter().enumerate() {
        let Some(pill) = row.date_pill.as_ref() else {
            continue;
        };
        for rule in rules {
            if pill_triggers_rule(pill, rule, today) {
                let label = match rule {
                    StopRule::DateBefore { label, .. } | StopRule::DateMonth { label, .. } => {
                        format!("{} (pill: {})", label, pill.display_text)
                    }
                    StopRule::LiteralText { label, .. } => label.clone(),
                };
                best_date_hit = Some(PageStopHit {
                    reason: label,
                    stop_row_idx: idx,
                    stop_y_top: row.y_top,
                    is_date_rule: true,
                });
            }
        }
    }
    if best_date_hit.is_some() {
        return best_date_hit;
    }

    // 2. Check non-date literal text stop rules.
    for rule in rules {
        let StopRule::LiteralText { norm, label } = rule else {
            continue;
        };
        for (idx, row) in page.rows.iter().enumerate() {
            if normalize_ocr_line(&row.text).contains(norm) {
                return Some(PageStopHit {
                    reason: label.clone(),
                    stop_row_idx: idx,
                    stop_y_top: row.y_top,
                    is_date_rule: false,
                });
            }
        }
    }

    None
}

/// Trims a stopping page so lines strictly *above* an older-than-cutoff date pill are dropped
/// while retaining all in-range lines below it (if a newer in-range date divider sits below the
/// cutoff pill, retains from that in-range divider downward; otherwise retains from `stop_row_idx`).
pub fn trim_page_for_date_stop(
    page: &ScannedPage,
    hit: &PageStopHit,
    rules: &[StopRule],
    today: chrono::NaiveDate,
) -> Vec<String> {
    if !hit.is_date_rule {
        return page.rows.iter().map(|r| r.text.clone()).collect();
    }
    // Check if an in-range standalone date pill appears BELOW the older-than-cutoff pill on this page.
    let next_in_range_idx = page
        .rows
        .iter()
        .enumerate()
        .skip(hit.stop_row_idx + 1)
        .find_map(|(idx, row)| {
            let pill = row.date_pill.as_ref()?;
            let still_older = rules.iter().any(|r| pill_triggers_rule(pill, r, today));
            (!still_older).then_some(idx)
        });

    let start_idx = next_in_range_idx.unwrap_or(hit.stop_row_idx);
    page.rows[start_idx..]
        .iter()
        .map(|r| r.text.clone())
        .collect()
}

/// Returns the first `stop_patterns` entry matching a page of plain lines (used for unit tests
/// and literal pattern compatibility; date/month patterns only match standalone date lines).
#[cfg(test)]
pub fn matches_stop_pattern(page_lines: &[String], stop_patterns: &[String]) -> Option<String> {
    if page_lines.is_empty() || stop_patterns.is_empty() {
        return None;
    }
    let today = chrono::Local::now().date_naive();
    let rules = compile_stop_rules(None, stop_patterns, today);
    let rows = page_lines
        .iter()
        .enumerate()
        .map(|(i, l)| {
            let trimmed = l.trim();
            let stripped = trimmed
                .strip_prefix("=== DATE:")
                .and_then(|s| s.strip_suffix("==="))
                .map(str::trim)
                .unwrap_or(trimmed);
            let date_pill = parse_standalone_date_text(stripped, today);
            ScannedRow {
                text: l.clone(),
                y_top: (i as f64) * 0.05,
                y_bottom: (i as f64) * 0.05 + 0.03,
                date_pill,
            }
        })
        .collect();
    evaluate_page_stop(&ScannedPage { rows }, &rules, today).map(|hit| {
        hit.reason
            .split(" (pill:")
            .next()
            .unwrap_or(&hit.reason)
            .to_owned()
    })
}

fn is_short_noisy_timestamp(norm: &str) -> bool {
    if norm.chars().count() >= 12 {
        return false;
    }
    norm.chars()
        .all(|c| c.is_ascii_digit() || matches!(c, ':' | '.' | ' ' | 'a' | 'p' | 'm' | 'k' | 'м' | 'к'))
}

fn is_date_divider_marker_line(line: &str) -> bool {
    line.starts_with("=== DATE:") && line.ends_with("===")
}

/// Fuzzy normalized line similarity (`>= 0.85` character bigram Dice coefficient or exact/containment)
/// so minor 1-char Vision OCR jitter across adjacent frames never breaks overlap deduplication.
fn ocr_lines_match(a: &str, b: &str) -> bool {
    if a == b {
        return true;
    }
    let len_a = a.chars().count();
    let len_b = b.chars().count();
    if len_a < 10 || len_b < 10 {
        return false;
    }
    let (min_len, max_len) = (len_a.min(len_b), len_a.max(len_b));
    if (min_len as f64) / (max_len as f64) < 0.78 {
        return false;
    }
    if a.contains(b) || b.contains(a) {
        return true;
    }
    let chars_a: Vec<char> = a.chars().collect();
    let chars_b: Vec<char> = b.chars().collect();
    let mut bigrams_a: Vec<(char, char)> = chars_a.windows(2).map(|w| (w[0], w[1])).collect();
    let mut bigrams_b: Vec<(char, char)> = chars_b.windows(2).map(|w| (w[0], w[1])).collect();
    if bigrams_a.is_empty() || bigrams_b.is_empty() {
        return false;
    }
    bigrams_a.sort_unstable();
    bigrams_b.sort_unstable();
    let (mut i, mut j, mut shared) = (0usize, 0usize, 0usize);
    while i < bigrams_a.len() && j < bigrams_b.len() {
        match bigrams_a[i].cmp(&bigrams_b[j]) {
            std::cmp::Ordering::Equal => {
                shared += 1;
                i += 1;
                j += 1;
            }
            std::cmp::Ordering::Less => i += 1,
            std::cmp::Ordering::Greater => j += 1,
        }
    }
    let dice = (2.0 * shared as f64) / ((bigrams_a.len() + bigrams_b.len()) as f64);
    dice >= 0.85
}

/// Stitches consecutive overlapping OCR pages into one clean, strictly chronological sequence
/// (oldest-to-newest when `direction == ScrollDirection::Up`, newest-to-oldest when `Down`).
///
/// Reverses captured pages on `ScrollDirection::Up` so pages run oldest → newest while preserving
/// top-to-bottom line order within each page, aligns `tail(acc)` against `head(next)` with fuzzy
/// normalized line matching (tolerating floating sticky date headers & minor OCR jitter), and
/// suppresses duplicate consecutive date dividers so sawtooth date jumps cannot occur.
pub fn stitch_ocr_pages(pages: &[Vec<String>], direction: ScrollDirection) -> Vec<String> {
    let ordered: Vec<&Vec<String>> = match direction {
        ScrollDirection::Up => pages.iter().rev().collect(),
        ScrollDirection::Down => pages.iter().collect(),
    };

    let mut acc: Vec<String> = Vec::new();
    let mut acc_norm: Vec<String> = Vec::new();
    let mut active_date_norm: Option<String> = None;

    let push_line = |acc: &mut Vec<String>,
                     acc_norm: &mut Vec<String>,
                     active_date_norm: &mut Option<String>,
                     line: String,
                     norm: String| {
        if is_date_divider_marker_line(&line) {
            // Never emit a duplicate floating sticky date divider for the already-active date.
            if active_date_norm.as_deref() == Some(norm.as_str()) {
                return;
            }
            *active_date_norm = Some(norm.clone());
            acc.push(line);
            acc_norm.push(norm);
            return;
        }
        if acc_norm.last().is_some_and(|prev| ocr_lines_match(prev, &norm)) {
            return;
        }
        acc.push(line);
        acc_norm.push(norm);
    };

    for page in ordered {
        let next: Vec<String> = page
            .iter()
            .map(|l| l.split_whitespace().collect::<Vec<_>>().join(" "))
            .filter(|l| !l.is_empty())
            .collect();
        if next.is_empty() {
            continue;
        }
        let next_norm: Vec<String> = next.iter().map(|l| normalize_ocr_line(l)).collect();

        if acc.is_empty() {
            for (line, norm) in next.into_iter().zip(next_norm) {
                push_line(&mut acc, &mut acc_norm, &mut active_date_norm, line, norm);
            }
            continue;
        }

        // Find the longest fuzzy-matching overlap block between the tail of `acc` and head of `next`,
        // allowing up to 3 clipped/noisy lines on the tail and up to 4 on the head (to skip a
        // floating sticky date pill + partially clipped top message on the newer page).
        let max_tail_trim = acc_norm.len().saturating_sub(1).min(3);
        let max_head_trim = next_norm.len().saturating_sub(1).min(4);
        let mut best: Option<(usize, usize, usize)> = None; // (overlap_len, tail_trim, head_trim)

        for tail_trim in 0..=max_tail_trim {
            let acc_end = acc_norm.len() - tail_trim;
            for head_trim in 0..=max_head_trim {
                let next_slice = &next_norm[head_trim..];
                let max_k = acc_end.min(next_slice.len()).min(28);
                for k in (1..=max_k).rev() {
                    if k == 1 {
                        let single = &next_slice[0];
                        if single.chars().count() < 12
                            || is_short_noisy_timestamp(single)
                            || is_date_divider_marker_line(&next[head_trim])
                        {
                            continue;
                        }
                    }
                    let tail_slice = &acc_norm[acc_end - k..acc_end];
                    let all_match = tail_slice
                        .iter()
                        .zip(&next_slice[..k])
                        .all(|(a, b)| ocr_lines_match(a, b));
                    if all_match {
                        let better = match best {
                            None => true,
                            Some((best_k, best_tt, best_ht)) => {
                                k > best_k
                                    || (k == best_k
                                        && (tail_trim + head_trim) < (best_tt + best_ht))
                            }
                        };
                        if better {
                            best = Some((k, tail_trim, head_trim));
                        }
                        break;
                    }
                }
            }
        }

        if let Some((overlap_len, tail_trim, head_trim)) = best {
            if overlap_len >= 2 && tail_trim > 0 {
                let new_len = acc.len().saturating_sub(tail_trim);
                acc.truncate(new_len);
                acc_norm.truncate(new_len);
                active_date_norm = acc
                    .iter()
                    .rev()
                    .find(|l| is_date_divider_marker_line(l))
                    .map(|l| normalize_ocr_line(l));
            }
            for (line, norm) in next
                .into_iter()
                .zip(next_norm)
                .skip(head_trim + overlap_len)
            {
                push_line(&mut acc, &mut acc_norm, &mut active_date_norm, line, norm);
            }
        } else {
            // Even when no multi-line seam block matched (e.g. photo post straddling the seam),
            // suppress leading lines in `next` that already appeared in the last 16 lines of `acc`.
            let seam_start = acc_norm.len().saturating_sub(16);
            let mut skip_leading = 0usize;
            for (idx, (line, norm)) in next.iter().zip(next_norm.iter()).enumerate().take(6) {
                let is_dup_date = is_date_divider_marker_line(line)
                    && active_date_norm.as_deref() == Some(norm.as_str());
                let is_recent_dup = norm.chars().count() >= 14
                    && acc_norm[seam_start..]
                        .iter()
                        .any(|prev| ocr_lines_match(prev, norm));
                if is_dup_date || is_recent_dup {
                    skip_leading = idx + 1;
                } else {
                    break;
                }
            }
            for (line, norm) in next.into_iter().zip(next_norm).skip(skip_leading) {
                push_line(&mut acc, &mut acc_norm, &mut active_date_norm, line, norm);
            }
        }
    }

    acc
}

/// Request parameters for the deterministic local scroll + native Vision OCR scanner.
pub struct ScanScrollOcrRequest {
    pub app_name: String,
    pub target_chat: Option<String>,
    pub direction: ScrollDirection,
    pub reset_to_bottom: bool,
    pub stop_before_date: Option<String>,
    pub stop_patterns: Vec<String>,
    pub max_pages: usize,
    pub skip_redundant_chat_switch: bool,
}

/// Outcome of `scan_scroll_ocr` preserving fail-closed chat verification & session state.
pub struct ScanScrollOcrOutcome {
    pub output: Output,
    pub verified_target_chat: Option<(String, String)>,
    pub pending_unverified_chat: Option<(String, String)>,
    pub window_frame: Option<gui::WindowFrameMeta>,
    pub scanned: bool,
}

/// Fast, deterministic local scroll + native macOS Vision OCR scanner.
///
/// Executes the entire multi-page scroll loop locally in Rust (zero LLM round-trips inside the
/// loop, zero base64 images attached on success), with HUD mouse-passthrough RAII safety,
/// verified pointer placement, probe-first fail-fast diagnostics, lazy-load backoff, and
/// overlap line stitching.
pub async fn scan_scroll_ocr(
    request: ScanScrollOcrRequest,
    app: Option<&AppHandle>,
    cancel: &AtomicBool,
) -> Result<ScanScrollOcrOutcome> {
    #[cfg(not(target_os = "macos"))]
    {
        let _ = (request, app, cancel);
        bail!("Local scroll + Vision OCR scanning is available on macOS");
    }

    #[cfg(target_os = "macos")]
    {
        let started = Instant::now();
        let max_pages = request.max_pages.clamp(1, HARD_CAP_SCAN_MAX_PAGES);

        let (prev_pid, target_pid, resolved_name, needs_reopen) = tokio::task::spawn_blocking({
            let name = request.app_name.clone();
            move || -> Result<(Option<i32>, i32, String, bool)> {
                let prev = crate::os::current().frontmost_app().map(|(pid, _)| pid);
                let (pid, resolved) = crate::os::current().find_app_pid(&name)?;
                let wins = crate::os::current().list_windows().unwrap_or_default();
                let has_win = wins.iter().any(|w| w.pid == pid && w.has_window);
                Ok((prev, pid, resolved, !has_win))
            }
        })
        .await??;

        let _restore = FocusRestoreGuard(prev_pid.filter(|&p| p != target_pid));
        tokio::task::spawn_blocking(move || crate::os::current().activate_pid(target_pid))
            .await??;
        if needs_reopen {
            let _ = tokio::process::Command::new("/usr/bin/open")
                .args(["-a", &resolved_name])
                .status()
                .await;
            tokio::time::sleep(Duration::from_millis(280)).await;
        } else {
            tokio::time::sleep(Duration::from_millis(180)).await;
        }

        if cancel.load(Ordering::SeqCst) {
            bail!("Turn stopped");
        }

        // Enforce the exact same fail-closed target_chat verification guard for messaging apps:
        // NEVER scan an unrelated open chat when target_chat was requested but not confirmed.
        let mut verified_target_chat = None;
        if let Some(ref target_chat) = request.target_chat {
            let (current_title, latest_snap, current_headers) =
                inspect_snapshot_title_and_headers(&resolved_name, target_pid).await;
            let empty_snap = ax::AxSnapshot {
                app_name: resolved_name.clone(),
                pid: target_pid,
                hidden: false,
                has_window: true,
                on_current_space: true,
                nodes: Vec::new(),
                truncated: false,
            };
            let snap_ref = latest_snap.as_ref().unwrap_or(&empty_snap);
            let eval = ax::evaluate_post_switch_target(
                &resolved_name,
                &current_title,
                &current_headers,
                snap_ref,
                target_chat,
            );
            match ax::decide_target_chat_scroll_gate(
                Some(target_chat.as_str()),
                request.skip_redundant_chat_switch,
                Some(&eval),
            ) {
                ax::ScrollGateDecision::AbortWrongChat { observed } => {
                    bail!(
                        "Aborted scan_scroll_ocr: active chat in {resolved_name} is “{observed}”, which does not match “{}”. Open/verify the target chat first before scanning.",
                        target_chat.trim()
                    );
                }
                ax::ScrollGateDecision::BlockScrollUnverified { observed } => {
                    let target = target_chat.trim().to_owned();
                    let obs_suffix = observed
                        .as_deref()
                        .filter(|s| !s.is_empty())
                        .map(|o| format!(" (AX observed only generic title “{o}”)"))
                        .unwrap_or_default();
                    let captured = capture_window_jpeg_for_app(&resolved_name).await;
                    let (img_b64, img_dims, window_frame) =
                        if let Some((b64, w, h, cap_pid)) = captured {
                            let meta = build_window_frame_meta(&resolved_name, cap_pid, w, h).await;
                            (Some(b64), Some((w, h)), meta)
                        } else {
                            (None, None, None)
                        };
                    drop(_restore);
                    let mut text = format!(
                        "scan_scroll_ocr paused because “{target}” is NOT confirmed as the active chat in {resolved_name}{obs_suffix}."
                    );
                    if let Some((w, h)) = img_dims {
                        text.push_str(&format!(
                            "\nFront window screenshot: {w}x{h} px (for vision-guided ui_act target coordinates inside {resolved_name})."
                        ));
                    }
                    text.push_str(&format!(
                        "\nInspect the attached front_window screenshot: (1) if the right-pane chat header ALREADY shows “{target}”, immediately call scan_scroll_ocr(app_name: \"{resolved_name}\", direction: \"{}\", reset_to_bottom: {}, stop_patterns: {:?}) without target_chat; (2) if a DIFFERENT chat is open, do NOT scan it — click the matching “{target}” row or top-left Search bar with ui_act using the attached image coordinates, verify the header, then call scan_scroll_ocr.",
                        request.direction.as_str(),
                        request.reset_to_bottom,
                        request.stop_patterns
                    ));
                    let mut content = vec![json!({"type": "text", "text": text})];
                    if let Some(b64) = img_b64 {
                        content.push(json!({
                            "type": "image",
                            "source": {"type": "base64", "media_type": "image/jpeg", "data": b64}
                        }));
                    }
                    return Ok(ScanScrollOcrOutcome {
                        output: Output {
                            content,
                            card: None,
                        },
                        verified_target_chat: None,
                        pending_unverified_chat: Some((resolved_name, target)),
                        window_frame,
                        scanned: false,
                    });
                }
                ax::ScrollGateDecision::AllowScroll {
                    verified_target_chat: true,
                } => {
                    verified_target_chat = Some((resolved_name.clone(), target_chat.trim().to_owned()));
                }
                ax::ScrollGateDecision::AllowScroll {
                    verified_target_chat: false,
                } => {}
            }
        }

        // Acquire HUD mouse-passthrough RAII guard so Chief's floating HUD never intercepts wheel
        // events and ALWAYS restores even on error/abort.
        let hud_guard = HudMousePassthroughGuard::acquire(app);
        let hud_rects = hud_guard.rects.clone();
        let is_messaging = ax::is_messaging_app(&resolved_name);

        let (scroll_points, window_rect) = tokio::task::spawn_blocking(move || {
            ax::macos_impl::scroll_points_for_pid(target_pid, is_messaging, &hud_rects)
        })
        .await
        .ok()
        .flatten()
        .with_context(|| {
            format!("Could not resolve visible window bounds for {resolved_name} to start scan_scroll_ocr")
        })?;

        let _cursor_restore = CursorRestoreGuard(current_cursor_mac().await);
        let pointer_guard = crate::os::pointer_guard::PointerGuardHandle::acquire(true);

        // Query AXSplitter / rightmost wide AXScrollArea (<= 25ms cap) to exclude sidebar text
        // cleanly even on narrower windows or when Telegram's Folders sidebar is open.
        let detected_split_x = if is_messaging {
            tokio::task::spawn_blocking(move || {
                ax::query_right_pane_left_edge_for_pid(target_pid, window_rect)
            })
            .await
            .ok()
            .flatten()
        } else {
            None
        };
        let pane_source_rect = crate::os::live_capture::compute_scan_pane_source_rect_with_split(
            window_rect.into(),
            is_messaging,
            detected_split_x,
        );
        let pane_width_pt = pane_source_rect.width.max(240.0);
        let t_capture = Instant::now();
        let pane_stream = tokio::task::spawn_blocking(move || {
            crate::os::live_capture::ScanPaneStream::start(pane_source_rect)
        })
        .await??;

        let initial_frame = pane_stream
            .wait_initial_frame(650)
            .await
            .context("Task-scoped ScreenCaptureKit pane stream delivered no initial frame")?;
        let capture_ms = t_capture.elapsed().as_millis() as u64;
        let today = chrono::Local::now().date_naive();
        let stop_rules = std::sync::Arc::new(compile_stop_rules(
            request.stop_before_date.as_deref(),
            &request.stop_patterns,
            today,
        ));
        let setup_ms = started.elapsed().as_millis() as u64;
        let pane_height_pt = pane_source_rect.height.max(240.0);

        // Optional fast zero-disk deterministic reset_to_bottom before scanning upward.
        let mut reset_note: Option<String> = None;
        let mut reset_bottom_ms: u64 = 0;
        let mut current_frame = initial_frame;
        if request.reset_to_bottom && matches!(request.direction, ScrollDirection::Up) {
            let t_reset = Instant::now();
            let reset_px = -((pane_height_pt * 1.45).round().clamp(520.0, 1400.0) as i32);
            let _ = send_verified_pixel_scroll_mac(target_pid, scroll_points.primary, reset_px)
                .await?;
            let mut nudges = 1usize;
            let mut unchanged_streak = 0usize;
            let mut prev_reset_fp = current_frame.fingerprint;
            let mut reached_bottom = false;

            if let Some((f, moved)) = pane_stream
                .wait_for_scroll_settle(prev_reset_fp, 85, 32, 100)
                .await
            {
                current_frame = f;
                if moved {
                    prev_reset_fp = current_frame.fingerprint;
                } else {
                    unchanged_streak = 1;
                }
            }

            while nudges < RESET_TO_BOTTOM_MAX_NUDGES {
                if cancel.load(Ordering::SeqCst) {
                    bail!("Turn stopped");
                }
                pointer_guard.check()?;
                send_fast_pixel_scroll_mac(target_pid, scroll_points.primary, reset_px).await?;
                nudges += 1;
                if let Some((f, moved)) = pane_stream
                    .wait_for_scroll_settle(prev_reset_fp, 80, 32, 95)
                    .await
                {
                    current_frame = f;
                    if moved {
                        prev_reset_fp = current_frame.fingerprint;
                        unchanged_streak = 0;
                    } else {
                        unchanged_streak += 1;
                        if unchanged_streak >= 2 {
                            reached_bottom = true;
                            break;
                        }
                    }
                } else {
                    break;
                }
            }
            reset_bottom_ms = t_reset.elapsed().as_millis() as u64;
            reset_note = Some(format!(
                "reset_to_bottom: {} ({nudges} nudge(s), {reset_bottom_ms}ms)",
                if reached_bottom {
                    "reached_bottom"
                } else {
                    "nudge_cap"
                }
            ));
        }

        // Parallel ANE OCR worker pool (3 workers over bounded channel + AtomicBool early-stop).
        // The main loop dispatches settled BGRA frames and IMMEDIATELY scrolls the next page
        // without waiting on OCR; workers trip `early_stop` the instant a standalone cutoff date
        // pill is recognized.
        struct OcrJob {
            page_idx: usize,
            frame: crate::os::live_capture::ScanPaneFrame,
        }
        struct OcrWorkerOut {
            page_idx: usize,
            page: ScannedPage,
            photo_crops: Vec<ScannedPhotoCrop>,
            stop_hit: Option<PageStopHit>,
            ocr_ms: u64,
        }

        let (job_tx, job_rx) = std::sync::mpsc::sync_channel::<OcrJob>(4);
        let shared_rx = std::sync::Arc::new(std::sync::Mutex::new(job_rx));
        let worker_results: std::sync::Arc<std::sync::Mutex<Vec<OcrWorkerOut>>> =
            std::sync::Arc::new(std::sync::Mutex::new(Vec::with_capacity(max_pages)));
        let early_stop = std::sync::Arc::new(AtomicBool::new(false));
        let early_stop_y_low = std::sync::Arc::new(AtomicBool::new(false));

        let t_ocr_pool_start = Instant::now();
        let mut ocr_workers = Vec::with_capacity(SCAN_OCR_WORKERS);
        for _ in 0..SCAN_OCR_WORKERS {
            let rx = shared_rx.clone();
            let results = worker_results.clone();
            let rules = stop_rules.clone();
            let stop_flag = early_stop.clone();
            let stop_y_low = early_stop_y_low.clone();
            ocr_workers.push(tokio::task::spawn_blocking(move || {
                loop {
                    let job = {
                        let guard = rx.lock().unwrap_or_else(|e| e.into_inner());
                        guard.recv()
                    };
                    let Ok(job) = job else { break };
                    let t0 = Instant::now();
                    let boxes = match crate::os::vision_ocr::ocr_bgra_boxes(
                        &job.frame.bgra,
                        job.frame.width,
                        job.frame.height,
                        None,
                    ) {
                        Ok(b) => b,
                        Err(e) => {
                            tracing::warn!(page = job.page_idx, "Vision OCR worker error: {e:#}");
                            Vec::new()
                        }
                    };
                    let (page, photo_crops) = build_scanned_page_with_photo_crops(
                        boxes,
                        Some((&job.frame.bgra, job.frame.width, job.frame.height)),
                        pane_width_pt,
                        pane_height_pt,
                        job.page_idx,
                        true,
                        today,
                    );
                    let stop_hit = evaluate_page_stop(&page, &rules, today);
                    if let Some(ref hit) = stop_hit {
                        if hit.is_date_rule && hit.stop_y_top > 0.72 {
                            stop_y_low.store(true, Ordering::Release);
                        } else {
                            stop_flag.store(true, Ordering::Release);
                        }
                    }
                    let ocr_ms = t0.elapsed().as_millis() as u64;
                    results
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .push(OcrWorkerOut {
                            page_idx: job.page_idx,
                            page,
                            photo_crops,
                            stop_hit,
                            ocr_ms,
                        });
                }
            }));
        }

        // Dispatch page 0 immediately so ANE OCR starts in parallel with the probe check!
        let page0_fp = current_frame.fingerprint;
        let _ = job_tx.send(OcrJob {
            page_idx: 0,
            frame: current_frame,
        });

        let mut stop_reason = String::from("reached_max_pages");
        let mut probe_ms: u64 = 0;
        let mut scroll_settle_ms: u64 = 0;
        let mut active_point_opt: Option<(i32, i32)> = None;
        let mut prev_fp = page0_fp;
        let mut probe_moved_frame: Option<crate::os::live_capture::ScanPaneFrame> = None;

        // Probe-first check (small pixel burst ~180px) while page 0 OCR runs in background.
        let probe_px = match request.direction {
            ScrollDirection::Up => 180,
            ScrollDirection::Down => -180,
        };
        if max_pages > 1 {
            let t_probe = Instant::now();
            let _ = send_verified_pixel_scroll_mac(target_pid, scroll_points.primary, probe_px)
                .await?;
            if let Some((f1, moved1)) = pane_stream
                .wait_for_scroll_settle(page0_fp, 140, 35, 160)
                .await
            {
                if moved1 {
                    active_point_opt = Some(scroll_points.primary);
                    prev_fp = f1.fingerprint;
                    probe_moved_frame = Some(f1);
                }
            }
            if active_point_opt.is_none() && scroll_points.fallback != scroll_points.primary {
                let _ =
                    send_verified_pixel_scroll_mac(target_pid, scroll_points.fallback, probe_px)
                        .await?;
                if let Some((f2, moved2)) = pane_stream
                    .wait_for_scroll_settle(page0_fp, 140, 35, 160)
                    .await
                {
                    if moved2 {
                        active_point_opt = Some(scroll_points.fallback);
                        prev_fp = f2.fingerprint;
                        probe_moved_frame = Some(f2);
                    }
                }
            }
            probe_ms = t_probe.elapsed().as_millis() as u64;
        }

        let mut probe_failed = false;
        if max_pages > 1 && !early_stop.load(Ordering::Acquire) {
            if let Some(active_point) = active_point_opt {
                let full_step_px = scroll_pixel_delta_for_pane(request.direction, pane_height_pt);
                let first_rem_mag = (full_step_px.abs() - probe_px.abs()).max(160);
                let first_remainder_px = match request.direction {
                    ScrollDirection::Up => first_rem_mag,
                    ScrollDirection::Down => -first_rem_mag,
                };
                let mut extra_verify_budget: usize = 0;

                for page_idx in 1..max_pages {
                    if cancel.load(Ordering::SeqCst) {
                        drop(job_tx);
                        bail!("Turn stopped");
                    }
                    if early_stop.load(Ordering::Acquire) {
                        break;
                    }
                    if early_stop_y_low.swap(false, Ordering::AcqRel) {
                        // Cutoff pill appeared near the bottom of a prior frame; allow 1 final
                        // verification step so any earlier target-month lines above are captured.
                        extra_verify_budget = 1;
                    }
                    if let Err(err) = pointer_guard.check() {
                        drop(job_tx);
                        drop(pane_stream);
                        drop(pointer_guard);
                        drop(_cursor_restore);
                        drop(hud_guard);
                        drop(_restore);
                        return Err(err);
                    }

                    let step_px = if page_idx == 1 {
                        first_remainder_px
                    } else {
                        full_step_px
                    };

                    let t_scroll = Instant::now();
                    send_fast_pixel_scroll_mac(target_pid, active_point, step_px).await?;
                    // Adaptive luma-strip settle (~32ms quiet window ≈ 2 ticks @ 30fps, ~110ms cap).
                    let mut settled = pane_stream
                        .wait_for_scroll_settle(prev_fp, 110, 32, 115)
                        .await;

                    // Lazy-load backoff stage 1 (network history fetch): wait up to 480ms.
                    if settled.as_ref().is_none_or(|(_, moved)| !*moved)
                        && !early_stop.load(Ordering::Acquire)
                    {
                        if let Some(s1) = pane_stream
                            .wait_for_scroll_settle(prev_fp, 480, 45, 540)
                            .await
                        {
                            if s1.1 {
                                settled = Some(s1);
                            }
                        }
                    }
                    // Lazy-load backoff stage 2: re-verify cursor & retry once + wait up to 880ms.
                    if settled.as_ref().is_none_or(|(_, moved)| !*moved)
                        && !early_stop.load(Ordering::Acquire)
                    {
                        pointer_guard.check()?;
                        let _ = send_verified_pixel_scroll_mac(target_pid, active_point, step_px)
                            .await?;
                        if let Some(s2) = pane_stream
                            .wait_for_scroll_settle(prev_fp, 880, 45, 920)
                            .await
                        {
                            settled = Some(s2);
                        }
                    }
                    scroll_settle_ms += t_scroll.elapsed().as_millis() as u64;

                    match settled {
                        Some((frame, true)) => {
                            prev_fp = frame.fingerprint;
                            if job_tx.send(OcrJob { page_idx, frame }).is_err() {
                                break;
                            }
                            if extra_verify_budget > 0 {
                                extra_verify_budget -= 1;
                                if extra_verify_budget == 0 {
                                    break;
                                }
                            }
                        }
                        Some((_, false)) => {
                            if page_idx == 1 {
                                if let Some(pf) = probe_moved_frame.take() {
                                    let _ = job_tx.send(OcrJob { page_idx, frame: pf });
                                }
                            }
                            stop_reason = "reached_boundary".into();
                            break;
                        }
                        None => {
                            stop_reason = "capture_unavailable".into();
                            break;
                        }
                    }
                }
            } else {
                probe_failed = true;
            }
        }

        // Close channel & tear down the temporary SCStream immediately while workers finish the
        // final 1–2 frames already in RAM!
        drop(job_tx);
        drop(pane_stream);
        drop(pointer_guard);
        drop(_cursor_restore);
        drop(hud_guard);
        drop(_restore);

        for worker in ocr_workers {
            let _ = worker.await;
        }
        let ocr_wall_ms = t_ocr_pool_start.elapsed().as_millis() as u64;

        let mut done_pages = worker_results
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .drain(..)
            .collect::<Vec<_>>();
        done_pages.sort_by_key(|p| p.page_idx);

        // If probe failed and page 0 didn't already satisfy a stop rule, fail fast with diagnostics.
        let page0_has_stop = done_pages
            .first()
            .is_some_and(|p| p.page_idx == 0 && p.stop_hit.is_some());
        if probe_failed && !page0_has_stop {
            let cursor_pos = ax::macos_impl::current_cg_cursor_location();
            let frontmost_app = ax::macos_impl::frontmost_app().map(|(_, n)| n);
            bail!(
                "Scroll probe failed fast in {resolved_name}: pane fingerprint did not change after probing primary={:?} and fallback={:?} (cursor_pos={cursor_pos:?}, frontmost_app={frontmost_app:?}). The pane may already be at the top/bottom boundary or not scrollable at that point.",
                scroll_points.primary,
                scroll_points.fallback
            );
        }

        let mut collected_pages: Vec<Vec<String>> = Vec::with_capacity(done_pages.len());
        let mut all_photo_crops: Vec<ScannedPhotoCrop> = Vec::new();
        let mut ocr_sum_ms: u64 = 0;
        let mut verification_step_used = false;
        for entry in done_pages {
            ocr_sum_ms += entry.ocr_ms;
            all_photo_crops.extend(entry.photo_crops);
            if let Some(hit) = entry.stop_hit {
                let trimmed = trim_page_for_date_stop(&entry.page, &hit, &stop_rules, today);
                collected_pages.push(trimmed);
                if hit.is_date_rule && hit.stop_y_top > 0.72 && !verification_step_used {
                    verification_step_used = true;
                } else {
                    stop_reason = format!("matched_stop_rule ({})", hit.reason);
                    break;
                }
            } else {
                collected_pages.push(entry.page.into_lines());
            }
        }

        let t_stitch = Instant::now();
        let mut stitched = stitch_ocr_pages(&collected_pages, request.direction);
        let attached_crops =
            finalize_photo_crop_markers(&mut stitched, &all_photo_crops, MAX_SCAN_PHOTO_CROPS);
        let stitch_ms = t_stitch.elapsed().as_millis() as u64;

        let mut transcript = stitched.join("\n");
        let mut truncated_note = "";
        if transcript.chars().count() > MAX_STITCHED_TRANSCRIPT_CHARS {
            let cut: String = transcript
                .chars()
                .take(MAX_STITCHED_TRANSCRIPT_CHARS)
                .collect();
            transcript = cut;
            truncated_note = "\n[transcript truncated at 48,000 chars]";
        }

        let ordering = match request.direction {
            ScrollDirection::Up => "oldest_to_newest",
            ScrollDirection::Down => "newest_to_oldest",
        };
        let order_desc = match request.direction {
            ScrollDirection::Up => "oldest_to_newest (strictly chronological — preserve exact monotonic date order)",
            ScrollDirection::Down => "newest_to_oldest (top-to-bottom)",
        };
        let total_scan_ms = started.elapsed().as_millis() as u64;
        tracing::info!(
            app = %resolved_name,
            stop_reason = %stop_reason,
            pages = collected_pages.len(),
            photo_crops = attached_crops.len(),
            ordering,
            setup_ms,
            capture_ms,
            reset_bottom_ms,
            probe_ms,
            scroll_settle_ms,
            ocr_wall_ms,
            ocr_sum_ms,
            stitch_ms,
            total_scan_ms,
            "scan_scroll_ocr phase timing telemetry"
        );
        let mut header = format!(
            "scan_scroll_ocr completed for {resolved_name}.\nstop_reason: {stop_reason}\nordering: {ordering}\npages_scanned: {}\nphoto_crops_attached: {}\nelapsed_ms: {total_scan_ms}\ntiming_ms: setup={setup_ms}, capture={capture_ms}, reset_bottom={reset_bottom_ms}, probe={probe_ms}, scroll_settle={scroll_settle_ms}, ocr_wall={ocr_wall_ms}, stitch={stitch_ms}, total_scan={total_scan_ms}\norder_note: {order_desc}",
            collected_pages.len(),
            attached_crops.len()
        );
        if let Some(rn) = reset_note {
            header.push('\n');
            header.push_str(&rn);
        }
        if let Some(warning) = ocr_quality_warning(&resolved_name, &transcript, collected_pages.len()) {
            header.push('\n');
            header.push_str(&warning);
        }
        let body = if transcript.trim().is_empty() {
            format!("{header}\n\n(No text recognized by Vision OCR.)")
        } else {
            format!("{header}\n\n--- Extracted Transcript ---\n{transcript}{truncated_note}")
        };

        let mut content = vec![json!({"type": "text", "text": body})];
        for (idx, crop) in attached_crops {
            content.push(json!({
                "type": "text",
                "text": format!("[PHOTO_CROP_#{idx}] ({}x{} px):", crop.width, crop.height)
            }));
            content.push(json!({
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": "image/jpeg",
                    "data": crop.jpeg_base64
                }
            }));
        }

        Ok(ScanScrollOcrOutcome {
            output: Output {
                content,
                card: None,
            },
            verified_target_chat,
            pending_unverified_chat: None,
            window_frame: None,
            scanned: true,
        })
    }
}

#[cfg(target_os = "macos")]
async fn current_cursor_mac() -> Option<(i32, i32)> {
    use crate::os::desktop::with_input;
    use crate::os::InputControl;
    tokio::task::spawn_blocking(|| with_input(|input| input.cursor_position()))
        .await
        .ok()
        .and_then(Result::ok)
}

#[cfg(target_os = "macos")]
async fn inspect_snapshot_title_and_headers(
    app_name: &str,
    pid: i32,
) -> (String, Option<ax::AxSnapshot>, Vec<String>) {
    let name_for_wins = app_name.to_owned();
    let name_for_ax = app_name.to_owned();
    tokio::task::spawn_blocking(move || {
        let title = crate::os::current()
            .list_windows()
            .ok()
            .and_then(|wins| select_window_for_app(&wins, &name_for_wins).map(|w| w.title.clone()))
            .unwrap_or_default();
        let snap = crate::os::current().inspect_app_ui(&name_for_ax, 260).ok();
        let headers = crate::os::current().active_chat_header_texts_for_pid(pid);
        (title, snap, headers)
    })
    .await
    .unwrap_or_else(|_| (String::new(), None, Vec::new()))
}

pub fn select_window_for_app<'a>(
    windows: &'a [WindowInfo],
    app_name: &str,
) -> Option<&'a WindowInfo> {
    let needle = app_name.trim().to_lowercase();
    if needle.is_empty() {
        return None;
    }
    let aliases: Vec<&str> = match needle.as_str() {
        "telegram" | "telegram desktop" => vec!["telegram", "telegram desktop", "telegram lite"],
        "vscode" | "vs code" | "code" => vec!["visual studio code", "code", "vscode"],
        "chrome" | "google chrome" => vec!["google chrome", "chrome"],
        "iterm" | "iterm2" => vec!["iterm2", "iterm"],
        _ => vec![needle.as_str()],
    };
    let best = |mut list: Vec<&'a WindowInfo>| -> Option<&'a WindowInfo> {
        list.sort_by(|a, b| {
            b.has_window
                .cmp(&a.has_window)
                .then_with(|| b.on_current_space.cmp(&a.on_current_space))
                .then_with(|| (!b.title.trim().is_empty()).cmp(&(!a.title.trim().is_empty())))
        });
        list.into_iter().next()
    };
    for alias in &aliases {
        let exact: Vec<_> = windows
            .iter()
            .filter(|w| w.app_name.to_lowercase() == *alias)
            .collect();
        if let Some(found) = best(exact) {
            return Some(found);
        }
    }
    for alias in &aliases {
        let partial: Vec<_> = windows
            .iter()
            .filter(|w| w.app_name.to_lowercase().contains(alias))
            .collect();
        if let Some(found) = best(partial) {
            return Some(found);
        }
    }
    None
}

/// Detects degraded, fragmentary, or grid-misaligned `scan_scroll_ocr` transcripts so the model
/// does not silently treat flat OCR output as a reliable structured table/list.
pub(crate) fn ocr_quality_warning(
    app_name: &str,
    transcript: &str,
    pages_scanned: usize,
) -> Option<String> {
    let mut reasons: Vec<&'static str> = Vec::new();
    let non_empty_lines: Vec<&str> = transcript
        .lines()
        .map(str::trim)
        .filter(|line| !line.is_empty() && !line.starts_with("=== DATE:"))
        .collect();

    if non_empty_lines.is_empty() || (pages_scanned >= 2 && non_empty_lines.len() < 3) {
        reasons.push("empty or sparse OCR transcript");
    }

    let ellipsis_lines = non_empty_lines
        .iter()
        .filter(|line| line.contains("...") || line.contains('…'))
        .count();
    if ellipsis_lines >= 2 && ellipsis_lines * 4 >= non_empty_lines.len() {
        reasons.push("multiple truncated/fragmentary lines with ellipsis");
    }

    let placeholder_lines = non_empty_lines
        .iter()
        .filter(|line| {
            let lower = line.to_lowercase();
            lower.contains("не распознан")
                || lower.contains("нераспознан")
                || lower.contains("unrecognized")
                || lower.contains("[unreadable")
                || lower.contains("[?")
        })
        .count();
    if placeholder_lines > 0 {
        reasons.push("unrecognized text markers present");
    }

    let is_currency = |ch: char| matches!(ch, '£' | '$' | '€' | '₽');
    let detached_price_lines = non_empty_lines
        .iter()
        .filter(|line| {
            let currency_count = line.chars().filter(|ch| is_currency(*ch)).count();
            currency_count == 1 && line.chars().count() <= 16 && line.chars().any(|ch| ch.is_ascii_digit())
        })
        .count();
    let multi_price_lines = non_empty_lines
        .iter()
        .filter(|line| line.chars().filter(|ch| is_currency(*ch)).count() >= 2)
        .count();
    if detached_price_lines >= 3 || multi_price_lines >= 2 {
        reasons.push("multi-column grid layout risk (values/prices may shift across items)");
    }

    let is_browser = super::sequence::is_browser(app_name);
    if is_browser {
        reasons.push("flat OCR on a browser page may merge or misalign columns");
    }

    if reasons.is_empty() {
        return None;
    }

    let advice = if is_browser {
        "Do NOT treat this flat OCR transcript as a reliable structured list; prefer open_url (full page_text + links) or direct visual reading (capture_screen), and explicitly report any gaps or uncertain items rather than claiming clean completion."
    } else {
        "Do NOT treat this OCR transcript as a complete structured list; verify visually if needed and explicitly note any gaps, placeholders, or uncertain values rather than claiming clean completion."
    };
    Some(format!("ocr_quality_warning: {}. {advice}", reasons.join("; ")))
}

#[cfg(target_os = "macos")]
fn temp_window_path() -> PathBuf {
    static SEQ: AtomicU64 = AtomicU64::new(1);
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or_default();
    let seq = SEQ.fetch_add(1, Ordering::Relaxed);
    PathBuf::from(format!(
        "/tmp/chief-win-{}-{nanos}-{seq}.png",
        std::process::id()
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn temp_window_file_is_deleted_on_drop() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("win.png");
        fs::write(&path, b"png").unwrap();
        {
            let _guard = TempWindowFile(path.clone());
            assert!(path.exists());
        }
        assert!(!path.exists(), "window capture temp PNG must be removed on drop");
    }

    #[test]
    fn select_window_prefers_exact_and_titled_window() {
        let windows = vec![
            WindowInfo {
                app_name: "Telegram Lite".into(),
                pid: 1,
                window_id: 10,
                title: "Chats".into(),
                is_frontmost: false,
                on_current_space: true,
                hidden: false,
                has_window: true,
            },
            WindowInfo {
                app_name: "Telegram".into(),
                pid: 2,
                window_id: 20,
                title: String::new(),
                is_frontmost: false,
                on_current_space: true,
                hidden: false,
                has_window: true,
            },
            WindowInfo {
                app_name: "Telegram".into(),
                pid: 2,
                window_id: 21,
                title: "Telegram (3)".into(),
                is_frontmost: false,
                on_current_space: true,
                hidden: false,
                has_window: true,
            },
        ];
        assert_eq!(select_window_for_app(&windows, "telegram").unwrap().window_id, 21);
        assert_eq!(select_window_for_app(&windows, "lite").unwrap().window_id, 10);
        assert!(select_window_for_app(&windows, "NonExistent").is_none());
    }

    #[test]
    fn overlap_line_stitching_handles_up_down_partial_overlaps_and_noisy_timestamps() {
        // Scanning UP: page 0 is newest (bottom), page 2 is oldest (top).
        // Includes noisy short timestamps ("18:45") and a clipped edge line at seam.
        let up_pages = vec![
            vec![
                "18:45".into(), // sticky/edge noise at top of page 0
                "10 декабря".into(),
                "Dyson Airwrap Coanda".into(),
                "14 декабря".into(),
                "Шёлковая наволочка".into(),
                "18:45".into(),
            ],
            vec![
                "25 ноября".into(),
                "Керамическая кружка Matcha".into(),
                "10 декабря".into(),
                "Dyson Airwrap Coanda".into(),
                "14 дек...".into(), // clipped trailing edge on page 1
            ],
            vec![
                "12 сентября".into(),
                "Книга про архитектуру".into(),
                "25 ноября".into(),
                "Керамическая кружка Matcha".into(),
            ],
        ];
        let stitched_up = stitch_ocr_pages(&up_pages, ScrollDirection::Up);
        assert_eq!(
            stitched_up,
            vec![
                "12 сентября",
                "Книга про архитектуру",
                "25 ноября",
                "Керамическая кружка Matcha",
                "10 декабря",
                "Dyson Airwrap Coanda",
                "14 декабря",
                "Шёлковая наволочка",
                "18:45",
            ]
        );

        // Scanning DOWN: preserves top-to-bottom order and deduplicates overlap.
        let down_pages = vec![
            vec![
                "Section 1: Overview".into(),
                "Bullet A".into(),
                "Bullet B".into(),
            ],
            vec![
                "Bullet A".into(),
                "Bullet B".into(),
                "Section 2: Details".into(),
            ],
        ];
        let stitched_down = stitch_ocr_pages(&down_pages, ScrollDirection::Down);
        assert_eq!(
            stitched_down,
            vec![
                "Section 1: Overview",
                "Bullet A",
                "Bullet B",
                "Section 2: Details",
            ]
        );

        // Case- and ё/е-insensitive stop_patterns detection.
        let lines = vec![
            "29 АВГУСТА 2026".into(),
            "Тёплый плед".into(),
        ];
        assert_eq!(
            matches_stop_pattern(&lines, &["август".into(), "июль".into()]).as_deref(),
            Some("август")
        );
        assert_eq!(
            matches_stop_pattern(&lines, &["теплый плед".into()]).as_deref(),
            Some("теплый плед")
        );
        assert_eq!(
            matches_stop_pattern(&lines, &["июнь".into(), "may".into()]),
            None
        );
    }

    #[tokio::test]
    async fn probe_first_tries_fallback_once_and_fails_fast_with_diagnostics() {
        use std::cell::RefCell;

        let primary = (920, 440);
        let fallback = (840, 560);

        // 1. Primary succeeds immediately on 1 probe tick.
        let probed = RefCell::new(Vec::new());
        let outcome = probe_scrollable_pane(
            111,
            primary,
            fallback,
            |pt| {
                probed.borrow_mut().push(pt);
                async { Ok(()) }
            },
            |_| async {},
            || async { Some(222) },
            || (Some(primary), Some("Telegram".into())),
        )
        .await
        .unwrap();
        assert_eq!(
            outcome,
            ProbeOutcome::Moved {
                active_point: primary,
                moved_fp: 222,
            }
        );
        assert_eq!(*probed.borrow(), vec![primary]);

        // 2. Primary unchanged -> tries fallback once -> succeeds.
        let probed = RefCell::new(Vec::new());
        let fps = RefCell::new(std::collections::VecDeque::from([111u64, 333]));
        let outcome = probe_scrollable_pane(
            111,
            primary,
            fallback,
            |pt| {
                probed.borrow_mut().push(pt);
                async { Ok(()) }
            },
            |_| async {},
            || async { fps.borrow_mut().pop_front() },
            || (Some(fallback), Some("Telegram".into())),
        )
        .await
        .unwrap();
        assert_eq!(
            outcome,
            ProbeOutcome::Moved {
                active_point: fallback,
                moved_fp: 333,
            }
        );
        assert_eq!(*probed.borrow(), vec![primary, fallback]);

        // 3. Both unchanged -> fails fast immediately with (cursor_pos, scroll_point, frontmost_app).
        let probed = RefCell::new(Vec::new());
        let sleeps = RefCell::new(Vec::new());
        let outcome = probe_scrollable_pane(
            111,
            primary,
            fallback,
            |pt| {
                probed.borrow_mut().push(pt);
                async { Ok(()) }
            },
            |ms| {
                sleeps.borrow_mut().push(ms);
                async {}
            },
            || async { Some(111) },
            || (Some((840, 560)), Some("Telegram".into())),
        )
        .await
        .unwrap();
        assert_eq!(
            outcome,
            ProbeOutcome::Unscrollable {
                primary,
                fallback,
                cursor_pos: Some((840, 560)),
                frontmost_app: Some("Telegram".into()),
            }
        );
        assert_eq!(*probed.borrow(), vec![primary, fallback]);
        assert_eq!(*sleeps.borrow(), vec![PROBE_SETTLE_MS, PROBE_SETTLE_MS]);
    }

    #[test]
    fn standalone_date_divider_ignores_body_text_and_triggers_only_on_centered_date_pills() {
        use crate::os::vision_ocr::RawOcrBox;

        let today = chrono::NaiveDate::from_ymd_opt(2026, 12, 15).unwrap();
        let rules = compile_stop_rules(Some("2026-09-01"), &["август".into(), "июль".into()], today);

        // Page with September date pill AND ordinary message body mentioning "август" -> MUST NOT STOP!
        let sep_page = build_scanned_page_from_ocr_and_bgra(
            vec![
                RawOcrBox {
                    text: "24 сентября".into(),
                    x_left: 0.42,
                    y_top: 0.08,
                    width: 0.16,
                    height: 0.03,
                },
                RawOcrBox {
                    text: "В августе я мечтала про Dyson Airwrap, вот ссылка на скидку".into(),
                    x_left: 0.06,
                    y_top: 0.20,
                    width: 0.78,
                    height: 0.03,
                },
                RawOcrBox {
                    text: "август 2026 — лучшие подарки на лето".into(),
                    x_left: 0.08,
                    y_top: 0.34,
                    width: 0.62,
                    height: 0.03,
                },
            ],
            None,
            today,
        );
        assert!(
            evaluate_page_stop(&sep_page, &rules, today).is_none(),
            "inline 'август' in body text or link preview MUST NOT trigger date cutoff"
        );
        assert_eq!(sep_page.rows[0].text, "=== DATE: 24 сентября ===");

        // Page containing a real centered standalone "29 августа" pill above "2 сентября" -> MUST STOP
        // AND trim lines strictly above "29 августа", keeping "2 сентября" posts below!
        let boundary_page = build_scanned_page_from_ocr_and_bgra(
            vec![
                RawOcrBox {
                    text: "Старый пост до 29 августа".into(),
                    x_left: 0.08,
                    y_top: 0.10,
                    width: 0.55,
                    height: 0.03,
                },
                RawOcrBox {
                    text: "29 августа".into(),
                    x_left: 0.43,
                    y_top: 0.25,
                    width: 0.14,
                    height: 0.03,
                },
                RawOcrBox {
                    text: "Пост от 29 августа (должен отсечься)".into(),
                    x_left: 0.08,
                    y_top: 0.36,
                    width: 0.60,
                    height: 0.03,
                },
                RawOcrBox {
                    text: "2 сентября".into(),
                    x_left: 0.43,
                    y_top: 0.60,
                    width: 0.14,
                    height: 0.03,
                },
                RawOcrBox {
                    text: "Керамическая кружка Matcha Set".into(),
                    x_left: 0.08,
                    y_top: 0.72,
                    width: 0.58,
                    height: 0.03,
                },
            ],
            None,
            today,
        );
        let hit = evaluate_page_stop(&boundary_page, &rules, today)
            .expect("centered standalone '29 августа' date pill must trigger cutoff");
        assert!(hit.is_date_rule);
        let trimmed = trim_page_for_date_stop(&boundary_page, &hit, &rules, today);
        assert_eq!(
            trimmed,
            vec![
                "=== DATE: 2 сентября ===",
                "Керамическая кружка Matcha Set"
            ]
        );
    }

    #[test]
    fn upward_stitching_is_strictly_chronological_without_sawtooth_dates_even_with_sticky_pills_and_ocr_jitter() {
        // Captured newest-first while scrolling UP:
        // Page 0 (newest): Nov 23 + Nov 22 (with floating sticky date pill at top + 1-char OCR jitter)
        // Page 1 (middle): Nov 10 + Nov 22
        // Page 2 (oldest): Nov 4 + Nov 10
        let pages = vec![
            vec![
                "=== DATE: 22 ноября ===".into(), // floating sticky pill on newer viewport
                "Наушники Sony WH-1000XM5 черныe".into(), // subtle latin 'e' OCR jitter
                "=== DATE: 23 ноября ===".into(),
                "Увлажнитель воздуха Dyson".into(),
            ],
            vec![
                "=== DATE: 10 ноября ===".into(),
                "Кофемашина Delonghi Dedica".into(),
                "=== DATE: 22 ноября ===".into(),
                "Наушники Sony WH-1000XM5 черные".into(),
            ],
            vec![
                "=== DATE: 4 ноября ===".into(),
                "Шарф кашемировый бежевый".into(),
                "=== DATE: 10 ноября ===".into(),
                "Кофемашина Delonghi Dedica".into(),
            ],
        ];

        let stitched = stitch_ocr_pages(&pages, ScrollDirection::Up);
        assert_eq!(
            stitched,
            vec![
                "=== DATE: 4 ноября ===",
                "Шарф кашемировый бежевый",
                "=== DATE: 10 ноября ===",
                "Кофемашина Delonghi Dedica",
                "=== DATE: 22 ноября ===",
                "Наушники Sony WH-1000XM5 черные",
                "=== DATE: 23 ноября ===",
                "Увлажнитель воздуха Dyson",
            ]
        );
    }

    #[test]
    fn detects_captionless_photo_post_gap_and_ignores_uniform_chat_background() {
        use crate::os::vision_ocr::RawOcrBox;

        let today = chrono::NaiveDate::from_ymd_opt(2026, 12, 15).unwrap();
        let w = 200u32;
        let h = 400u32;

        // 1. Frame with a colorful photo region in y = 15%..65% between "15 декабря" and timestamp "14:32".
        let mut photo_bgra = vec![240u8; (w * h * 4) as usize];
        for y in 60..260u32 {
            for x in 20..180u32 {
                let off = ((y * w + x) * 4) as usize;
                photo_bgra[off] = ((x * 7 + y * 3) % 255) as u8;
                photo_bgra[off + 1] = ((x * 13 + y * 11) % 255) as u8;
                photo_bgra[off + 2] = ((x * 5 + y * 17) % 255) as u8;
                photo_bgra[off + 3] = 255;
            }
        }
        let boxes = vec![
            RawOcrBox {
                text: "15 декабря".into(),
                x_left: 0.42,
                y_top: 0.04,
                width: 0.16,
                height: 0.04,
            },
            RawOcrBox {
                text: "14:32".into(),
                x_left: 0.78,
                y_top: 0.70,
                width: 0.10,
                height: 0.03,
            },
        ];
        let page = build_scanned_page_from_ocr_and_bgra(
            boxes.clone(),
            Some((&photo_bgra, w, h)),
            today,
        );
        let texts: Vec<&str> = page.rows.iter().map(|r| r.text.as_str()).collect();
        assert_eq!(
            texts,
            vec![
                "=== DATE: 15 декабря ===",
                "[Photo/media post without text caption]",
                "14:32",
            ]
        );

        // 2. Uniform solid chat background in the same gap MUST NOT fabricate a photo marker.
        let flat_bgra = vec![240u8; (w * h * 4) as usize];
        let flat_page = build_scanned_page_from_ocr_and_bgra(boxes, Some((&flat_bgra, w, h)), today);
        let flat_texts: Vec<&str> = flat_page.rows.iter().map(|r| r.text.as_str()).collect();
        assert_eq!(flat_texts, vec!["=== DATE: 15 декабря ===", "14:32"]);
    }

    #[test]
    fn scan_pane_source_rect_crops_strictly_to_right_message_feed_body() {
        let win = crate::os::coords::LogicalRect::new(100.0, 50.0, 1200.0, 800.0);
        // 1. No AX splitter exposed -> graceful 48% fallback excluding sidebar & folder rail.
        let fallback_pane = crate::os::live_capture::compute_scan_pane_source_rect(win, true);
        assert!((fallback_pane.x - (100.0 + 1200.0 * 0.48)).abs() < 1e-6);
        assert!(fallback_pane.y >= win.y + 48.0);
        assert!(fallback_pane.bottom() <= win.bottom() - 44.0);
        assert!((fallback_pane.right() - win.right()).abs() < 1e-6);

        // 2. Detected AXSplitter at x=720 (51.7% of window) -> aligns to 720 + 8pt inner margin!
        let split_pane = crate::os::live_capture::compute_scan_pane_source_rect_with_split(
            win,
            true,
            Some(720.0),
        );
        assert!((split_pane.x - 728.0).abs() < 1e-6);

        // 3. Narrower AXSplitter at x=450 (29% of window) -> safely clamps to >= 45% + 8pt!
        let clamped_pane = crate::os::live_capture::compute_scan_pane_source_rect_with_split(
            win,
            true,
            Some(450.0),
        );
        assert!((clamped_pane.x - (100.0 + 1200.0 * 0.45 + 8.0)).abs() < 1e-6);
    }

    #[test]
    fn photo_gap_detection_ignores_tiny_corner_timestamps_and_catches_110pt_photos() {
        use crate::os::vision_ocr::RawOcrBox;

        let today = chrono::NaiveDate::from_ymd_opt(2026, 12, 15).unwrap();
        let w = 600u32;
        let h = 800u32;
        let mut photo_bgra = vec![240u8; (w * h * 4) as usize];
        // Colorful 140pt-equivalent photo band from y=0.20..0.42 (0.22 * 700pt = 154pt).
        for y in 160..336u32 {
            for x in 40..560u32 {
                let off = ((y * w + x) * 4) as usize;
                photo_bgra[off] = ((x * 7 + y * 5) % 255) as u8;
                photo_bgra[off + 1] = ((x * 11 + y * 13) % 255) as u8;
                photo_bgra[off + 2] = ((x * 3 + y * 17) % 255) as u8;
                photo_bgra[off + 3] = 255;
            }
        }
        // A tiny overlaid corner timestamp ("14:22") sits right inside the photo band at y=0.32,
        // which previously split the gap in half!
        let boxes = vec![
            RawOcrBox {
                text: "15 декабря".into(),
                x_left: 0.42,
                y_top: 0.14,
                width: 0.16,
                height: 0.04,
            },
            RawOcrBox {
                text: "14:22".into(),
                x_left: 0.80,
                y_top: 0.31,
                width: 0.09,
                height: 0.025,
            },
            RawOcrBox {
                text: "Следующий пост с текстом".into(),
                x_left: 0.10,
                y_top: 0.44,
                width: 0.45,
                height: 0.04,
            },
        ];
        assert!(is_corner_metadata_ocr_box(&boxes[1], 640.0, 700.0));
        assert!(!is_corner_metadata_ocr_box(&boxes[2], 640.0, 700.0));

        let (_page, crops) = build_scanned_page_with_photo_crops(
            boxes.clone(),
            Some((&photo_bgra, w, h)),
            640.0,
            700.0,
            1,
            true,
            today,
        );
        assert_eq!(
            crops.len(),
            1,
            "tiny corner timestamp must NOT split or hide the >=110pt photo gap"
        );

        // Flat wallpaper in the exact same band still yields 0 crops.
        let flat_bgra = vec![240u8; (w * h * 4) as usize];
        let (_flat_page, flat_crops) = build_scanned_page_with_photo_crops(
            boxes,
            Some((&flat_bgra, w, h)),
            640.0,
            700.0,
            1,
            true,
            today,
        );
        assert!(flat_crops.is_empty());
    }

    #[test]
    fn pixel_scroll_delta_targets_78_percent_of_pane_height() {
        let up = scroll_pixel_delta_for_pane(ScrollDirection::Up, 700.0);
        assert_eq!(up, 546);
        let down = scroll_pixel_delta_for_pane(ScrollDirection::Down, 700.0);
        assert_eq!(down, -546);
        // Clamps reasonably for very small or very tall panes.
        assert_eq!(scroll_pixel_delta_for_pane(ScrollDirection::Up, 200.0), 260);
        assert_eq!(scroll_pixel_delta_for_pane(ScrollDirection::Up, 1800.0), 920);
    }

    #[test]
    fn captionless_photo_crops_encode_downscaled_jpeg_and_renumber_chronologically_capped_at_6() {
        use crate::os::vision_ocr::RawOcrBox;

        let today = chrono::NaiveDate::from_ymd_opt(2026, 12, 15).unwrap();
        let w = 600u32;
        let h = 800u32;
        let mut photo_bgra = vec![240u8; (w * h * 4) as usize];
        for y in 120..520u32 {
            for x in 40..560u32 {
                let off = ((y * w + x) * 4) as usize;
                photo_bgra[off] = ((x * 7 + y * 3) % 255) as u8;
                photo_bgra[off + 1] = ((x * 13 + y * 11) % 255) as u8;
                photo_bgra[off + 2] = ((x * 5 + y * 17) % 255) as u8;
                photo_bgra[off + 3] = 255;
            }
        }
        let boxes = vec![
            RawOcrBox {
                text: "15 декабря".into(),
                x_left: 0.42,
                y_top: 0.04,
                width: 0.16,
                height: 0.04,
            },
            RawOcrBox {
                text: "14:32".into(),
                x_left: 0.78,
                y_top: 0.72,
                width: 0.10,
                height: 0.03,
            },
        ];
        let (page, crops) = build_scanned_page_with_photo_crops(
            boxes,
            Some((&photo_bgra, w, h)),
            640.0,
            720.0,
            2,
            true,
            today,
        );
        assert_eq!(crops.len(), 1);
        assert!(crops[0].width <= SCAN_PHOTO_CROP_MAX_DIM);
        assert!(crops[0].height <= SCAN_PHOTO_CROP_MAX_DIM);
        assert!(!crops[0].jpeg_base64.is_empty());

        // Verify chronological renumbering and cap at 6 crops.
        let mut lines = vec![
            "=== DATE: 15 декабря ===".into(),
            crops[0].marker_key.clone(),
        ];
        let mut all_crops = crops.clone();
        for i in 1..8usize {
            let key = format!("[[PHOTO_GAP:9:{i}]]");
            lines.push(key.clone());
            all_crops.push(ScannedPhotoCrop {
                marker_key: key,
                jpeg_base64: "abc".into(),
                width: 200,
                height: 150,
            });
        }
        let attached = finalize_photo_crop_markers(&mut lines, &all_crops, MAX_SCAN_PHOTO_CROPS);
        assert_eq!(attached.len(), MAX_SCAN_PHOTO_CROPS);
        assert!(lines[1].starts_with("[PHOTO_CROP_#1]"));
        assert!(lines[6].starts_with("[PHOTO_CROP_#6]"));
        assert_eq!(lines[7], "[Photo/media post without text caption]");
        assert_eq!(page.rows.len(), 3);
    }

    #[test]
    fn ocr_quality_warning_flags_degraded_grid_empty_and_browser_transcripts_but_not_clean_chats() {
        // Clean linear chat transcript in Telegram (even with casual ellipses and "???"): no warning.
        let mut clean_lines = vec!["=== DATE: 12 декабря ===".to_owned()];
        clean_lines.push("Анна".into());
        clean_lines.push("Ну ладно... Ты где???".into());
        clean_lines.push("Иван".into());
        clean_lines.push("Подожди... уже выхожу!".into());
        for i in 0..16 {
            clean_lines.push(format!("Обычное сообщение номер {i} в чате."));
        }
        assert_eq!(ocr_quality_warning("Telegram", &clean_lines.join("\n"), 2), None);

        // Empty or sparse transcript: warns.
        let empty_warn = ocr_quality_warning("Notes", "", 2).expect("empty transcript must warn");
        assert!(empty_warn.starts_with("ocr_quality_warning:"));
        assert!(empty_warn.contains("empty or sparse"));

        // Truncated/ellipsis + detached prices (multi-column grid shift risk): warns.
        let grid_ocr = "Unicorn Tracks Unbound: How Eight...\nTechnologies ... Chronicle 2 ...\n£50.27\n£14.27\n£18.78\n(название не распознано)";
        let grid_warn = ocr_quality_warning("Google Chrome", grid_ocr, 3).expect("grid/browser OCR must warn");
        assert!(grid_warn.contains("truncated/fragmentary"));
        assert!(grid_warn.contains("unrecognized text markers"));
        assert!(grid_warn.contains("multi-column grid layout risk"));
        assert!(grid_warn.contains("open_url"));
    }
}
