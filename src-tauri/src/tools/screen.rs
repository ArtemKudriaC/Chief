//! On-demand macOS screen / active-window vision capture for Chief.
//!
//! Captures the frontmost non-Chief application window (or the main display with Chief's
//! own windows excluded), downscales Retina captures in memory to `<= 1568px`, encodes a
//! compact JPEG (`< 400 KB`), and deletes any temporary file immediately on drop.

use anyhow::{bail, Context, Result};
use base64::{engine::general_purpose::STANDARD, Engine};
use image::{codecs::jpeg::JpegEncoder, imageops::FilterType, DynamicImage, ImageReader, Limits};
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;
use tauri::{AppHandle, Manager};

use crate::hud::{
    new_card_id, ActionStyle, Card, CardBody, CardLinkAction, CardSource, CustomCard,
};
use crate::os::ax::{AppAutomation, WindowInfo};
use crate::os::permissions::{self, PRIVACY_SCREEN_CAPTURE_URL};
use crate::tools::Output;

pub const MAX_SCREEN_VISION_EDGE: u32 = 1568;
pub const TARGET_MAX_JPEG_BYTES: usize = 400 * 1024;
const MAX_INPUT_BYTES: u64 = 64 * 1024 * 1024;

#[derive(Clone, Copy, Debug, Default, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ScreenTarget {
    #[default]
    FrontWindow,
    FullScreen,
}

impl ScreenTarget {
    pub fn parse(raw: Option<&str>) -> Result<Self> {
        match raw.map(str::trim).filter(|s| !s.is_empty()) {
            None | Some("front_window") => Ok(Self::FrontWindow),
            Some("full_screen") => Ok(Self::FullScreen),
            Some(other) => bail!("Invalid capture_screen target “{other}” (use front_window or full_screen)"),
        }
    }
}

#[derive(Debug, Clone)]
pub struct CapturedScreen {
    pub image_base64: String,
    pub context_line: String,
    pub hud_label: String,
    pub window_frame: Option<crate::tools::gui::WindowFrameMeta>,
}

#[derive(Debug)]
pub struct ScreenPermissionDenied {
    pub message: String,
}

impl std::fmt::Display for ScreenPermissionDenied {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for ScreenPermissionDenied {}

/// RAII temp-file guard ensuring `/tmp/chief-screen-*.png` is always deleted immediately.
pub struct TempScreenFile(pub PathBuf);

impl Drop for TempScreenFile {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

/// RAII guard that temporarily excludes Chief's own macOS windows from full-screen captures
/// via `NSWindowSharingNone` (`set_content_protected(true)`) without hiding or flickering the HUD.
struct HudCaptureExclusion {
    windows: Vec<tauri::WebviewWindow>,
}

impl HudCaptureExclusion {
    fn acquire(app: Option<&AppHandle>) -> Self {
        let mut windows = Vec::new();
        if let Some(app) = app {
            for label in ["hud", "settings", "onboarding"] {
                if let Some(win) = app.get_webview_window(label) {
                    if win.set_content_protected(true).is_ok() {
                        windows.push(win);
                    }
                }
            }
        }
        Self { windows }
    }
}

impl Drop for HudCaptureExclusion {
    fn drop(&mut self) {
        for win in &self.windows {
            let _ = win.set_content_protected(false);
        }
    }
}

pub fn has_screen_recording_permission() -> bool {
    permissions::check_permissions().screen_recording
}

pub fn screen_permission_denied_message() -> String {
    "Screen Recording permission is not granted yet. Enable Chief in System Settings → Privacy & Security → Screen & System Audio Recording, then try again.".into()
}

pub fn screen_permission_card() -> Card {
    Card {
        id: new_card_id("screen-permission"),
        collapsed: false,
        source: Some(CardSource {
            label: "System Settings".into(),
            url: Some(PRIVACY_SCREEN_CAPTURE_URL.into()),
        }),
        refresh_prompt: None,
        body: CardBody::Custom(Box::new(CustomCard {
            title: "Screen Recording permission needed".into(),
            subtitle: Some(
                "Allow Chief in System Settings → Privacy & Security → Screen & System Audio Recording so it can see your active window."
                    .into(),
            ),
            badge: Some("Permission".into()),
            metrics: Vec::new(),
            chart: None,
            table: None,
            sections: Vec::new(),
            actions: vec![CardLinkAction {
                label: "Open Screen Recording Settings".into(),
                style: ActionStyle::Primary,
                url: Some(PRIVACY_SCREEN_CAPTURE_URL.into()),
                prompt: None,
            }],
        })),
    }
}

/// Returns `true` when the user's transcript explicitly refers to what is currently visible on
/// their screen/window/page/chart/error, enabling the zero-round-trip vision pre-attach path.
pub fn should_preattach_screen(prompt: &str) -> bool {
    let norm = normalize_intent(prompt);
    if norm.is_empty() {
        return false;
    }
    let padded = format!(" {norm} ");

    const PHRASES: &[&str] = &[
        // Russian — explicit screen references
        " на экране ",
        " с экрана ",
        " видишь экран ",
        " видишь мой экран ",
        " посмотри на экран ",
        " посмотри экран ",
        " глянь на экран ",
        " глянь экран ",
        " что на экране ",
        " покажи экран ",
        " мой экран ",
        " моего экрана ",
        " скриншот ",
        " сделай скрин ",
        " посмотри скрин ",
        // Russian — active page / website / window / chart / error
        " на странице ",
        " на этой странице ",
        " что на странице ",
        " эту страницу ",
        " эта страница ",
        " открытая страница ",
        " посмотри на сайт ",
        " посмотри сайт ",
        " глянь на сайт ",
        " на этом сайте ",
        " этот сайт ",
        " открытый сайт ",
        " что за сайт ",
        " в этом окне ",
        " на этом окне ",
        " текущее окно ",
        " активное окно ",
        " открытое окно ",
        " на графике ",
        " этот график ",
        " на этом графике ",
        " что за ошибка ",
        " какая ошибка ",
        " какая тут ошибка ",
        " какая здесь ошибка ",
        " почему ошибка ",
        " исправь ошибку ",
        " исправь эту ошибку ",
        " объясни ошибку ",
        " объясни эту ошибку ",
        " помоги с ошибкой ",
        " что за баг ",
        // Russian — explicit deictic cues
        " что тут ",
        " что здесь ",
        " что у меня тут ",
        " что у меня здесь ",
        " посмотри сюда ",
        " глянь сюда ",
        " прочитай это ",
        " прочти это ",
        " переведи это ",
        // English — explicit screen references
        " on my screen ",
        " on the screen ",
        " see my screen ",
        " look at my screen ",
        " check my screen ",
        " what's on my screen ",
        " whats on my screen ",
        " what is on my screen ",
        " what's on the screen ",
        " whats on the screen ",
        " what is on the screen ",
        " take a screenshot ",
        // English — active page / website / window / chart / error
        " on this page ",
        " on the page ",
        " what's on this page ",
        " whats on this page ",
        " what is on this page ",
        " look at this page ",
        " read this page ",
        " summarize this page ",
        " on this site ",
        " on this website ",
        " look at this site ",
        " look at this website ",
        " this webpage ",
        " this window ",
        " active window ",
        " current window ",
        " open window ",
        " this chart ",
        " this graph ",
        " this error ",
        " what error ",
        " fix this error ",
        " explain this error ",
        // English — explicit deictic cues
        " look at this ",
        " see this ",
        " read this ",
        " translate this ",
        " what is this ",
        " what's this ",
        " whats this ",
    ];

    PHRASES.iter().any(|phrase| padded.contains(phrase))
}

fn normalize_intent(raw: &str) -> String {
    let mut cleaned = String::with_capacity(raw.len());
    for ch in raw.chars() {
        let mapped = match ch {
            'Ё' | 'ё' => 'е',
            '’' | '‘' | 'ʼ' => '\'',
            c if c.is_alphanumeric() || c == '\'' => c,
            _ => ' ',
        };
        for lc in mapped.to_lowercase() {
            cleaned.push(lc);
        }
    }
    cleaned.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn is_excluded_owner(app_name: &str) -> bool {
    let lower = app_name.trim().to_lowercase();
    matches!(
        lower.as_str(),
        "" | "chief"
            | "chief.app"
            | "window server"
            | "windowserver"
            | "dock"
            | "control center"
            | "notification center"
            | "systemuiserver"
            | "wallpaper"
            | "spotlight"
    )
}

fn is_browser_app(app_name: &str) -> bool {
    let lower = app_name.trim().to_lowercase();
    [
        "safari",
        "chrome",
        "chromium",
        "arc",
        "brave",
        "dia",
        "edge",
        "firefox",
        "vivaldi",
        "opera",
        "orion",
        "zen",
    ]
    .iter()
    .any(|b| lower.contains(b))
}

/// Selects the frontmost non-Chief application window from a z-ordered window list.
///
/// Always excludes Chief's own PID / app name, hidden windows, windowless entries, and macOS
/// system chrome. Prefers the frontmost app's topmost on-screen window; if Chief's own HUD was
/// temporarily focused, falls back to the topmost on-screen non-Chief window in z-order.
pub fn select_frontmost_non_chief_window(
    windows: &[WindowInfo],
    self_pid: i32,
) -> Option<&WindowInfo> {
    let eligible = |w: &&WindowInfo| -> bool {
        w.pid != self_pid
            && w.has_window
            && w.window_id != 0
            && !w.hidden
            && !is_excluded_owner(&w.app_name)
    };

    // 1. Frontmost non-Chief app window currently on screen (preserve z-order).
    if let Some(win) = windows
        .iter()
        .find(|w| eligible(w) && w.is_frontmost && w.on_current_space)
    {
        return Some(win);
    }
    // 2. Any frontmost non-Chief app window.
    if let Some(win) = windows.iter().find(|w| eligible(w) && w.is_frontmost) {
        return Some(win);
    }
    // 3. Topmost visible non-Chief window on the current Space (e.g. when Chief's HUD was key).
    windows
        .iter()
        .find(|w| eligible(w) && w.on_current_space)
}

/// Captures the requested screen target (`front_window` or `full_screen`), returning a compact
/// base64 JPEG alongside active window / browser URL metadata.
pub async fn capture_screen(
    target: ScreenTarget,
    app: Option<&AppHandle>,
) -> Result<CapturedScreen> {
    #[cfg(not(target_os = "macos"))]
    {
        let _ = (target, app);
        bail!("On-demand screen vision capture is available on macOS");
    }

    #[cfg(target_os = "macos")]
    {
        if !has_screen_recording_permission() {
            permissions::prompt_screen_recording_once();
            return Err(ScreenPermissionDenied {
                message: screen_permission_denied_message(),
            }
            .into());
        }

        let started = Instant::now();
        let self_pid = std::process::id() as i32;
        let front_info = tokio::task::spawn_blocking(move || {
            let ordered = crate::os::current()
                .on_screen_windows_ordered()
                .or_else(|_| crate::os::current().list_windows())
                .unwrap_or_default();
            let chosen = select_frontmost_non_chief_window(&ordered, self_pid).cloned();
            let url = chosen.as_ref().and_then(|win| {
                if is_browser_app(&win.app_name) {
                    crate::os::current().active_window_url(win.pid)
                } else {
                    None
                }
            });
            let bounds = chosen
                .as_ref()
                .and_then(|win| crate::os::current().window_bounds_for_pid(win.pid))
                .filter(crate::os::ax::ScreenRect::is_valid);
            (chosen, url, bounds)
        })
        .await
        .unwrap_or((None, None, None));

        let (front_window, browser_url, front_window_rect) = front_info;

        let captured_window = match target {
            ScreenTarget::FrontWindow => {
                if let Some(ref win) = front_window {
                    match capture_window_id_to_jpeg(win.window_id).await {
                        Ok(encoded) => Some((encoded, win.clone())),
                        Err(error) => {
                            tracing::warn!(
                                %error,
                                window_id = win.window_id,
                                app = %win.app_name,
                                "Front-window capture failed; falling back to main display"
                            );
                            None
                        }
                    }
                } else {
                    None
                }
            }
            ScreenTarget::FullScreen => None,
        };

        let ((image_base64, width, height, jpeg_bytes), used_full_screen) =
            if let Some((encoded, _)) = captured_window {
                (encoded, false)
            } else {
                let encoded = capture_full_display_to_jpeg(app).await?;
                (encoded, true)
            };

        let window_frame = if !used_full_screen {
            front_window.as_ref().zip(front_window_rect).map(|(win, rect)| {
                crate::tools::gui::WindowFrameMeta {
                    app_name: win.app_name.clone(),
                    pid: win.pid,
                    window_rect: rect,
                    image_width: width,
                    image_height: height,
                    protect_message_pane: crate::os::ax::is_messaging_app(&win.app_name),
                }
            })
        } else {
            None
        };

        let mut context_line = format_screen_context(
            front_window.as_ref(),
            browser_url.as_deref(),
            used_full_screen,
        );
        if window_frame.is_some() {
            context_line.push_str(&format!(" (image size: {width}x{height} px)"));
        }
        let hud_label = if used_full_screen {
            "Screen".into()
        } else {
            front_window
                .as_ref()
                .map(|w| compact_hud_label(&w.app_name))
                .unwrap_or_else(|| "Screen".into())
        };

        tracing::info!(
            target = ?target,
            used_full_screen,
            width,
            height,
            jpeg_bytes,
            elapsed_ms = started.elapsed().as_millis() as u64,
            context = %context_line,
            "Captured screen for vision"
        );

        Ok(CapturedScreen {
            image_base64,
            context_line,
            hud_label,
            window_frame,
        })
    }
}

/// Tool entrypoint for `capture_screen(target, reason)`.
pub async fn run_capture_screen_tool(
    target: ScreenTarget,
    app: Option<&AppHandle>,
) -> Result<(
    Output,
    Option<String>,
    Option<crate::tools::gui::WindowFrameMeta>,
)> {
    match capture_screen(target, app).await {
        Ok(captured) => {
            let output = Output {
                content: vec![
                    json!({"type": "text", "text": captured.context_line}),
                    json!({
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": "image/jpeg",
                            "data": captured.image_base64,
                        }
                    }),
                ],
                card: None,
            };
            Ok((output, Some(captured.hud_label), captured.window_frame))
        }
        Err(error) => {
            if let Some(denied) = error.downcast_ref::<ScreenPermissionDenied>() {
                return Ok((
                    Output {
                        content: vec![json!({"type": "text", "text": denied.message})],
                        card: Some(screen_permission_card()),
                    },
                    None,
                    None,
                ));
            }
            Err(error)
        }
    }
}

#[cfg(target_os = "macos")]
async fn capture_window_id_to_jpeg(window_id: u32) -> Result<(String, u32, u32, usize)> {
    let temp = TempScreenFile(temp_screen_path());
    let output = tokio::process::Command::new("/usr/sbin/screencapture")
        .args(["-x", "-o", "-l", &window_id.to_string()])
        .arg(&temp.0)
        .kill_on_drop(true)
        .output()
        .await
        .context("Could not run macOS screencapture")?;
    if !output.status.success() || !is_non_empty_file(&temp.0) {
        let stderr = String::from_utf8_lossy(&output.stderr);
        if stderr.to_lowercase().contains("could not create image")
            || !has_screen_recording_permission()
        {
            return Err(ScreenPermissionDenied {
                message: screen_permission_denied_message(),
            }
            .into());
        }
        bail!("screencapture -l {window_id} failed ({})", stderr.trim());
    }
    let path = temp.0.clone();
    let encoded = tokio::task::spawn_blocking(move || encode_screen_file(&path)).await??;
    drop(temp);
    Ok(encoded)
}

#[cfg(target_os = "macos")]
async fn capture_full_display_to_jpeg(
    app: Option<&AppHandle>,
) -> Result<(String, u32, u32, usize)> {
    let _exclude_hud = HudCaptureExclusion::acquire(app);
    let temp = TempScreenFile(temp_screen_path());
    let output = tokio::process::Command::new("/usr/sbin/screencapture")
        .args(["-x", "-m"])
        .arg(&temp.0)
        .kill_on_drop(true)
        .output()
        .await
        .context("Could not run macOS screencapture")?;
    drop(_exclude_hud);
    if !output.status.success() || !is_non_empty_file(&temp.0) {
        let stderr = String::from_utf8_lossy(&output.stderr);
        if !has_screen_recording_permission() {
            return Err(ScreenPermissionDenied {
                message: screen_permission_denied_message(),
            }
            .into());
        }
        bail!(
            "Could not capture primary display (grant Screen Recording permission in System Settings → Privacy & Security → Screen & System Audio Recording → Chief): {}",
            stderr.trim()
        );
    }
    let path = temp.0.clone();
    let encoded = tokio::task::spawn_blocking(move || encode_screen_file(&path)).await??;
    drop(temp);
    Ok(encoded)
}

#[cfg(target_os = "macos")]
fn is_non_empty_file(path: &Path) -> bool {
    fs::symlink_metadata(path)
        .map(|m| m.is_file() && m.len() > 0)
        .unwrap_or(false)
}

/// Pixel crop rectangle clamped strictly within a decoded screenshot's dimensions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PixelCropRect {
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
}

/// Computes the pixel crop rectangle for a two-pane messaging app's right-hand message pane
/// (retaining the top chat header bar at `y = 0` and excluding the left chat list sidebar).
///
/// Falls back to the full image on narrow single-pane windows (`window_rect.width < 700` or
/// `img_width < 600`) and always clamps safely within `(img_width, img_height)`.
pub fn compute_message_pane_crop_rect(
    img_width: u32,
    img_height: u32,
    window_rect: Option<crate::os::ax::ScreenRect>,
    ax_pane_rect: Option<crate::os::ax::ScreenRect>,
) -> PixelCropRect {
    if img_width == 0 || img_height == 0 {
        return PixelCropRect {
            x: 0,
            y: 0,
            width: img_width,
            height: img_height,
        };
    }
    if img_width < 600 || window_rect.is_some_and(|w| w.is_valid() && w.width < 700.0) {
        return PixelCropRect {
            x: 0,
            y: 0,
            width: img_width,
            height: img_height,
        };
    }

    let left_ratio = match (
        window_rect.filter(crate::os::ax::ScreenRect::is_valid),
        ax_pane_rect.filter(crate::os::ax::ScreenRect::is_valid),
    ) {
        (Some(win), Some(pane)) if pane.x > win.x && pane.x < win.right() => {
            let raw = (pane.x - win.x) / win.width;
            if (0.20..=0.52).contains(&raw) {
                raw.clamp(0.24, 0.46)
            } else {
                0.32
            }
        }
        _ => 0.32,
    };

    let x = ((f64::from(img_width) * left_ratio).round() as u32).min(img_width.saturating_sub(1));
    let width = img_width.saturating_sub(x).max(1);
    PixelCropRect {
        x,
        y: 0,
        width,
        height: img_height,
    }
}

/// Computes a fast, deterministic 64-bit grayscale pixel fingerprint of a message pane's feed
/// body (ignoring top header/clock, bottom composer, and right scrollbar chrome so scrollbar
/// fade or clock ticks do not cause false motion, while real post scrolling always changes the hash).
pub fn compute_pane_grayscale_fingerprint(img: &DynamicImage) -> u64 {
    let w = img.width();
    let h = img.height();
    if w == 0 || h == 0 {
        return 0;
    }
    let body_y = if h >= 80 { h / 10 } else { 0 };
    let body_bottom = if h >= 80 { h - (h * 8 / 100) } else { h };
    let body_h = body_bottom.saturating_sub(body_y).max(1);
    let body_w = if w >= 64 {
        w - (w * 3 / 100).max(1)
    } else {
        w
    };
    let body = img.crop_imm(0, body_y, body_w, body_h);
    let small = body.resize_exact(32, 32, FilterType::Triangle).to_luma8();

    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for pixel in small.pixels() {
        // Quantize luminance to 4-bit buckets (0..15) to stay resilient to minor subpixel/AA jitter
        // while staying highly sensitive to actual feed scroll displacement.
        let bucket = pixel.0[0] >> 4;
        hash ^= u64::from(bucket);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

fn decode_screen_file(path: &Path) -> Result<DynamicImage> {
    let meta = fs::metadata(path)?;
    if !meta.is_file() || meta.len() == 0 || meta.len() > MAX_INPUT_BYTES {
        bail!("Expected a non-empty screenshot under 64 MiB");
    }
    let mut reader = ImageReader::open(path)?.with_guessed_format()?;
    let mut limits = Limits::default();
    limits.max_image_width = Some(16_384);
    limits.max_image_height = Some(16_384);
    limits.max_alloc = Some(256 * 1024 * 1024);
    reader.limits(limits);
    reader.decode().context("Could not decode screenshot")
}

pub fn encode_screen_file(path: &Path) -> Result<(String, u32, u32, usize)> {
    let img = decode_screen_file(path)?;
    encode_screen_image(img)
}

/// Decodes a captured window PNG, optionally crops strictly to the right-hand message pane
/// (retaining the top header bar and excluding the left chat list sidebar) BEFORE downscaling,
/// computes a deterministic grayscale feed-body fingerprint, and encodes a crisp JPEG.
pub fn crop_and_encode_screen_file(
    path: &Path,
    crop_message_pane: bool,
    window_rect: Option<crate::os::ax::ScreenRect>,
    ax_pane_rect: Option<crate::os::ax::ScreenRect>,
) -> Result<(String, u32, u32, u64)> {
    let img = decode_screen_file(path)?;
    let target = if crop_message_pane {
        let rect = compute_message_pane_crop_rect(img.width(), img.height(), window_rect, ax_pane_rect);
        img.crop_imm(rect.x, rect.y, rect.width, rect.height)
    } else {
        img
    };
    let pane_fp = compute_pane_grayscale_fingerprint(&target);
    let (b64, width, height, _) = encode_screen_image(target)?;
    Ok((b64, width, height, pane_fp))
}

/// Fast fingerprint-only decode for deterministic `reset_to_bottom` downward nudges (skips JPEG encoding).
#[cfg(target_os = "macos")]
pub fn fingerprint_screen_file_pane(
    path: &Path,
    crop_message_pane: bool,
    window_rect: Option<crate::os::ax::ScreenRect>,
    ax_pane_rect: Option<crate::os::ax::ScreenRect>,
) -> Result<u64> {
    let img = decode_screen_file(path)?;
    let target = if crop_message_pane {
        let rect = compute_message_pane_crop_rect(img.width(), img.height(), window_rect, ax_pane_rect);
        img.crop_imm(rect.x, rect.y, rect.width, rect.height)
    } else {
        img
    };
    Ok(compute_pane_grayscale_fingerprint(&target))
}

/// Native-resolution Vision OCR + 32×32 grayscale pane fingerprinting in a single pass.
/// Feeds the raw native-resolution PNG buffer directly to Apple Vision (never downscales or
/// re-encodes to JPEG before OCR), optionally cropping strictly to the right-hand message pane.
#[cfg(target_os = "macos")]
pub fn ocr_and_fingerprint_screen_file(
    path: &Path,
    crop_message_pane: bool,
    window_rect: Option<crate::os::ax::ScreenRect>,
    ax_pane_rect: Option<crate::os::ax::ScreenRect>,
) -> Result<(Vec<String>, u64)> {
    let bytes = fs::read(path)?;
    if bytes.is_empty() || bytes.len() as u64 > MAX_INPUT_BYTES {
        bail!("Expected a non-empty screenshot under 64 MiB");
    }
    let mut reader = ImageReader::new(std::io::Cursor::new(&bytes)).with_guessed_format()?;
    let mut limits = Limits::default();
    limits.max_image_width = Some(16_384);
    limits.max_image_height = Some(16_384);
    limits.max_alloc = Some(256 * 1024 * 1024);
    reader.limits(limits);
    let img = reader.decode().context("Could not decode screenshot")?;

    let crop = if crop_message_pane {
        Some(compute_message_pane_crop_rect(
            img.width(),
            img.height(),
            window_rect,
            ax_pane_rect,
        ))
    } else {
        None
    };
    let target_for_fp = match crop {
        Some(rect) => img.crop_imm(rect.x, rect.y, rect.width, rect.height),
        None => img,
    };
    let pane_fp = compute_pane_grayscale_fingerprint(&target_for_fp);
    let ocr_lines = crate::os::vision_ocr::ocr_png_bytes(&bytes, crop)?;
    let texts = ocr_lines.into_iter().map(|line| line.text).collect();
    Ok((texts, pane_fp))
}

/// Downscales an image in memory so its longest edge is `<= 1568px` and encodes a compact JPEG
/// targeting `< 400 KB` (starting at quality 82).
pub fn encode_screen_image(img: DynamicImage) -> Result<(String, u32, u32, usize)> {
    if img.width() == 0 || img.height() == 0 {
        bail!("Screenshot has zero dimensions");
    }
    let resized = if img.width() > MAX_SCREEN_VISION_EDGE || img.height() > MAX_SCREEN_VISION_EDGE {
        img.resize(
            MAX_SCREEN_VISION_EDGE,
            MAX_SCREEN_VISION_EDGE,
            FilterType::CatmullRom,
        )
    } else {
        img
    };
    let (width, height) = (resized.width(), resized.height());
    let rgb = resized.to_rgb8();

    let mut jpeg = Vec::new();
    for quality in [82u8, 72, 62] {
        jpeg.clear();
        JpegEncoder::new_with_quality(&mut jpeg, quality).encode_image(&rgb)?;
        if jpeg.len() <= TARGET_MAX_JPEG_BYTES {
            break;
        }
    }
    let len = jpeg.len();
    Ok((STANDARD.encode(&jpeg), width, height, len))
}

pub fn format_screen_context(
    window: Option<&WindowInfo>,
    browser_url: Option<&str>,
    full_screen: bool,
) -> String {
    let prefix = if full_screen {
        "Full screen capture"
    } else {
        "Active window screenshot"
    };
    match window {
        Some(win) => {
            let mut out = format!("{prefix} — App: {}", win.app_name);
            let title = win.title.trim();
            if !title.is_empty() {
                let short_title: String = title.chars().take(160).collect();
                out.push_str(&format!(", Window: \"{short_title}\""));
            }
            if let Some(url) = browser_url.map(str::trim).filter(|u| !u.is_empty()) {
                out.push_str(&format!(", URL: {url}"));
            }
            out
        }
        None => prefix.to_owned(),
    }
}

fn compact_hud_label(app_name: &str) -> String {
    let trimmed = app_name.trim();
    if trimmed.is_empty() {
        return "Screen".into();
    }
    if trimmed.chars().count() <= 16 {
        trimmed.to_owned()
    } else {
        let mut short: String = trimmed.chars().take(15).collect();
        short.push('…');
        short
    }
}

#[cfg(target_os = "macos")]
fn temp_screen_path() -> PathBuf {
    static SEQ: AtomicU64 = AtomicU64::new(1);
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or_default();
    let seq = SEQ.fetch_add(1, Ordering::Relaxed);
    PathBuf::from(format!(
        "/tmp/chief-screen-{}-{nanos}-{seq}.png",
        std::process::id()
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn visual_intent_matches_ru_and_en_screen_phrases_without_false_positives() {
        // Positive RU cases
        for prompt in [
            "Что у меня на экране?",
            "Видишь экран?",
            "Посмотри на экран, пожалуйста",
            "Посмотри на сайт",
            "Что тут написано?",
            "Что здесь происходит?",
            "Что на странице?",
            "Прочитай это",
            "Что за ошибка в терминале?",
            "Объясни эту ошибку",
            "Что на графике?",
            "Посмотри в этом окне",
        ] {
            assert!(
                should_preattach_screen(prompt),
                "expected visual intent match for: {prompt}"
            );
        }

        // Positive EN cases
        for prompt in [
            "What's on my screen?",
            "What’s on this page?",
            "Look at this",
            "Can you see my screen?",
            "Read this page and summarize it",
            "Fix this error",
            "What is this chart showing?",
            "Check this window",
            "Translate this",
        ] {
            assert!(
                should_preattach_screen(prompt),
                "expected visual intent match for: {prompt}"
            );
        }

        // Negative cases (must NOT unnecessarily capture screen)
        for prompt in [
            "Какая погода?",
            "Какая сегодня погода во Вроцлаве?",
            "Посмотри google chat",
            "Посмотри google chat в чате ai lab sync",
            "Посмотри телеграм",
            "Проверь почту",
            "Что у меня сегодня в календаре?",
            "Напиши Алисе привет",
            "Кто выиграл чемпионат мира по футболу?",
            "What's the weather in Warsaw?",
            "Check Slack for messages from Bob",
            "Open Safari",
            "List my Chrome tabs",
            "Привет",
            "Да",
            "Отмена",
        ] {
            assert!(
                !should_preattach_screen(prompt),
                "unexpected visual intent match for: {prompt}"
            );
        }
    }

    #[test]
    fn selects_frontmost_non_chief_window_and_excludes_chief_and_chrome() {
        let self_pid = 999;
        let windows = vec![
            WindowInfo {
                app_name: "Chief".into(),
                pid: self_pid,
                window_id: 1,
                title: "Chief".into(),
                is_frontmost: true,
                on_current_space: true,
                hidden: false,
                has_window: true,
            },
            WindowInfo {
                app_name: "Control Center".into(),
                pid: 50,
                window_id: 2,
                title: String::new(),
                is_frontmost: false,
                on_current_space: true,
                hidden: false,
                has_window: true,
            },
            WindowInfo {
                app_name: "Google Chrome".into(),
                pid: 200,
                window_id: 42,
                title: "Pricing — Acme".into(),
                is_frontmost: false,
                on_current_space: true,
                hidden: false,
                has_window: true,
            },
            WindowInfo {
                app_name: "Terminal".into(),
                pid: 300,
                window_id: 77,
                title: "zsh".into(),
                is_frontmost: false,
                on_current_space: true,
                hidden: false,
                has_window: true,
            },
        ];

        // When Chief itself was temporarily frontmost, picks topmost visible non-Chief window (Chrome)
        let selected = select_frontmost_non_chief_window(&windows, self_pid).unwrap();
        assert_eq!(selected.window_id, 42);
        assert_eq!(selected.app_name, "Google Chrome");

        // When an external app is explicitly frontmost, prefer it even if another window precedes it
        let mut with_frontmost = windows.clone();
        with_frontmost[3].is_frontmost = true;
        let selected2 = select_frontmost_non_chief_window(&with_frontmost, self_pid).unwrap();
        assert_eq!(selected2.window_id, 77);
        assert_eq!(selected2.app_name, "Terminal");

        // Hidden or windowless external apps are skipped
        let hidden_only = vec![
            WindowInfo {
                app_name: "Chief".into(),
                pid: self_pid,
                window_id: 1,
                title: "Chief".into(),
                is_frontmost: true,
                on_current_space: true,
                hidden: false,
                has_window: true,
            },
            WindowInfo {
                app_name: "Slack".into(),
                pid: 400,
                window_id: 88,
                title: "Slack".into(),
                is_frontmost: true,
                on_current_space: false,
                hidden: true,
                has_window: true,
            },
        ];
        assert!(select_frontmost_non_chief_window(&hidden_only, self_pid).is_none());
    }

    #[test]
    fn downscales_retina_captures_within_1568px_and_keeps_small_windows_native() {
        // Large Retina landscape (3024 x 1964) -> longest edge <= 1568, aspect preserved
        let retina = DynamicImage::ImageRgb8(image::RgbImage::new(3024, 1964));
        let (b64, w, h, bytes) = encode_screen_image(retina).unwrap();
        assert!(w <= MAX_SCREEN_VISION_EDGE && h <= MAX_SCREEN_VISION_EDGE);
        assert_eq!(w, MAX_SCREEN_VISION_EDGE);
        assert!(bytes > 0 && bytes <= TARGET_MAX_JPEG_BYTES);
        let decoded = image::load_from_memory(&STANDARD.decode(&b64).unwrap()).unwrap();
        assert_eq!((decoded.width(), decoded.height()), (w, h));

        // Large portrait window (900 x 2400) -> height capped at 1568
        let tall = DynamicImage::ImageRgb8(image::RgbImage::new(900, 2400));
        let (_, tw, th, _) = encode_screen_image(tall).unwrap();
        assert_eq!(th, MAX_SCREEN_VISION_EDGE);
        assert!(tw < MAX_SCREEN_VISION_EDGE);

        // Smaller window (1024 x 640) -> untouched native dimensions
        let small = DynamicImage::ImageRgb8(image::RgbImage::new(1024, 640));
        let (_, sw, sh, _) = encode_screen_image(small).unwrap();
        assert_eq!((sw, sh), (1024, 640));
    }

    #[test]
    fn temp_screen_file_is_deleted_immediately_on_drop() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("screen.png");
        fs::write(&path, b"png").unwrap();
        {
            let _guard = TempScreenFile(path.clone());
            assert!(path.exists());
        }
        assert!(!path.exists(), "temporary screenshot file must be deleted on drop");
    }

    #[test]
    fn formats_context_with_app_title_and_optional_browser_url() {
        let win = WindowInfo {
            app_name: "Dia".into(),
            pid: 123,
            window_id: 55,
            title: "Anthropic Pricing".into(),
            is_frontmost: true,
            on_current_space: true,
            hidden: false,
            has_window: true,
        };
        let line = format_screen_context(Some(&win), Some("https://anthropic.com/pricing"), false);
        assert!(line.contains("Dia"));
        assert!(line.contains("Anthropic Pricing"));
        assert!(line.contains("https://anthropic.com/pricing"));
    }

    #[test]
    fn message_pane_crop_excludes_left_sidebar_retains_header_and_clamps_safely() {
        let win = crate::os::ax::ScreenRect {
            x: 100.0,
            y: 50.0,
            width: 1200.0,
            height: 800.0,
        };
        // Default crop without AX pane rect: strips left 32% sidebar while preserving y=0 header.
        let default_crop = compute_message_pane_crop_rect(1600, 1000, Some(win), None);
        assert_eq!(default_crop.y, 0);
        assert_eq!(default_crop.height, 1000);
        assert_eq!(default_crop.x, 512);
        assert_eq!(default_crop.width, 1088);
        assert_eq!(default_crop.x + default_crop.width, 1600);

        // AX-assisted crop aligns with right-hand AXScrollArea left edge (30% here), y=0 header intact.
        let ax_pane = crate::os::ax::ScreenRect {
            x: 460.0, // (460 - 100) / 1200 = 0.30
            y: 120.0,
            width: 840.0,
            height: 700.0,
        };
        let ax_crop = compute_message_pane_crop_rect(2000, 1200, Some(win), Some(ax_pane));
        assert_eq!(ax_crop.y, 0);
        assert_eq!(ax_crop.height, 1200);
        assert_eq!(ax_crop.x, 600);
        assert_eq!(ax_crop.width, 1400);

        // Narrow single-pane window does not crop away the sole column.
        let narrow = crate::os::ax::ScreenRect {
            x: 0.0,
            y: 40.0,
            width: 580.0,
            height: 700.0,
        };
        assert_eq!(
            compute_message_pane_crop_rect(1160, 1400, Some(narrow), None),
            PixelCropRect {
                x: 0,
                y: 0,
                width: 1160,
                height: 1400,
            }
        );

        // Tiny/zero dimensions clamp safely without underflow.
        assert_eq!(
            compute_message_pane_crop_rect(0, 0, None, None),
            PixelCropRect {
                x: 0,
                y: 0,
                width: 0,
                height: 0,
            }
        );
    }

    #[test]
    fn grayscale_pane_fingerprint_is_deterministic_and_detects_feed_scroll() {
        let mut base = image::RgbImage::from_pixel(400, 500, image::Rgb([240, 240, 240]));
        for y in 120..220 {
            for x in 40..320 {
                base.put_pixel(x, y, image::Rgb([30, 30, 30]));
            }
        }
        let fp1 = compute_pane_grayscale_fingerprint(&DynamicImage::ImageRgb8(base.clone()));
        let fp2 = compute_pane_grayscale_fingerprint(&DynamicImage::ImageRgb8(base.clone()));
        assert_eq!(fp1, fp2);

        // Mutating only the top header (< 10% height) or right scrollbar (> 97% width) does NOT change feed hash.
        let mut chrome_changed = base.clone();
        for y in 0..30 {
            for x in 0..400 {
                chrome_changed.put_pixel(x, y, image::Rgb([10, 10, 10]));
            }
        }
        for y in 0..500 {
            for x in 392..400 {
                chrome_changed.put_pixel(x, y, image::Rgb([100, 100, 100]));
            }
        }
        assert_eq!(
            fp1,
            compute_pane_grayscale_fingerprint(&DynamicImage::ImageRgb8(chrome_changed))
        );

        // Shifting the dark post bubble downward (simulating an upward scroll) MUST change fingerprint!
        let mut scrolled = image::RgbImage::from_pixel(400, 500, image::Rgb([240, 240, 240]));
        for y in 240..340 {
            for x in 40..320 {
                scrolled.put_pixel(x, y, image::Rgb([30, 30, 30]));
            }
        }
        let fp_scrolled = compute_pane_grayscale_fingerprint(&DynamicImage::ImageRgb8(scrolled));
        assert_ne!(fp1, fp_scrolled);
    }
}
