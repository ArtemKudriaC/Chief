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

pub async fn capture_screen_at_size(
    target: ScreenTarget,
    app: Option<&AppHandle>,
    max_edge: u32,
) -> Result<CapturedScreen> {
    match target {
        ScreenTarget::FullScreen => crate::privacy::guard_screen()?,
        _ => crate::privacy::guard_frontmost()?,
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = (target, app, max_edge);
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
                .and_then(|win| {
                    crate::os::current()
                        .window_bounds_for_window_id(win.window_id)
                        .or_else(|| crate::os::current().window_bounds_for_pid(win.pid))
                })
                .filter(crate::os::ax::ScreenRect::is_valid);
            (chosen, url, bounds)
        })
        .await
        .unwrap_or((None, None, None));

        let (front_window, browser_url, front_window_rect) = front_info;

        let resolution = if max_edge <= crate::os::live_capture::VisionResolution::Medium.max_edge() {
            crate::os::live_capture::VisionResolution::Medium
        } else {
            crate::os::live_capture::VisionResolution::High
        };
        let mut serve = crate::os::live_capture::FrameServe { frame_age_ms: 0, frame_encode_skipped: false };
        let from_ring = match (target, front_window_rect) {
            (ScreenTarget::FrontWindow, Some(rect)) => {
                let crop: crate::os::coords::LogicalRect = rect.into();
                crate::os::live_capture::frame_ring()
                    .encoded(crop, resolution, Instant::now(), |frame| {
                        let (cx, cy) = (crop.x + crop.width / 2.0, crop.y + crop.height / 2.0);
                        let b = frame.display.bounds;
                        if !(cx >= b.x && cx < b.x + b.width && cy >= b.y && cy < b.y + b.height) {
                            bail!("the window is on another display than the held frame");
                        }
                        let (base64, width, height) =
                            crate::os::live_capture::encode_frame_jpeg(frame, Some(crop), max_edge, 82)?;
                        let bytes = base64.len() * 3 / 4;
                        Ok(crate::os::live_capture::EncodedFrame { base64, width, height, bytes })
                    })
                    .and_then(Result::ok)
            }
            _ => None,
        };
        let captured_window = match target {
            _ if from_ring.is_some() => None,
            ScreenTarget::FrontWindow => {
                if let Some(ref win) = front_window {
                    match capture_window_id_to_jpeg(win.window_id, max_edge).await {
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
            if let Some((encoded, ring_serve)) = from_ring {
                serve = ring_serve;
                ((encoded.base64.clone(), encoded.width, encoded.height, encoded.bytes), false)
            } else if let Some((encoded, _)) = captured_window {
                (encoded, false)
            } else {
                let encoded = capture_full_display_to_jpeg(app, max_edge).await?;
                (encoded, true)
            };

        let window_frame = front_window.as_ref().zip(front_window_rect).map(|(win, rect)| {
            crate::tools::gui::WindowFrameMeta {
                app_name: win.app_name.clone(),
                pid: win.pid,
                window_rect: rect,
                image_width: width,
                image_height: height,
                captured_display: used_full_screen.then(crate::os::coords::primary_display),
            }
        });

        let mut context_line = format_screen_context(
            front_window.as_ref(),
            browser_url.as_deref(),
            used_full_screen,
        );
        if window_frame.is_some() {
            context_line.push_str(&format!(
                " (image size: {width}x{height} px; target by screenshot pixel x/y — prior node_id values are stale; invoke ui_act directly with zero text before the tool call)"
            ));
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
            frame_age_ms = serve.frame_age_ms,
            frame_encode_skipped = serve.frame_encode_skipped,
            vision_resolution = resolution.label(),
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
    resolution: crate::os::live_capture::VisionResolution,
) -> Result<(
    Output,
    Option<String>,
    Option<crate::tools::gui::WindowFrameMeta>,
)> {
    match capture_screen_at_size(target, app, resolution.max_edge()).await {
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
async fn capture_window_id_to_jpeg(window_id: u32, max_edge: u32) -> Result<(String, u32, u32, usize)> {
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
    let encoded = tokio::task::spawn_blocking(move || encode_screen_image_at_size(decode_screen_file(&path)?, max_edge)).await??;
    drop(temp);
    Ok(encoded)
}

#[cfg(target_os = "macos")]
async fn capture_full_display_to_jpeg(
    app: Option<&AppHandle>,
    max_edge: u32,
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
    let encoded = tokio::task::spawn_blocking(move || encode_screen_image_at_size(decode_screen_file(&path)?, max_edge)).await??;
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

/// Downscales an image in memory so its longest edge is `<= 1568px` and encodes a compact JPEG
/// targeting `< 400 KB` (starting at quality 82).
pub fn encode_screen_image(img: DynamicImage) -> Result<(String, u32, u32, usize)> {
    encode_screen_image_at_size(img, MAX_SCREEN_VISION_EDGE)
}

fn encode_screen_image_at_size(img: DynamicImage, max_edge: u32) -> Result<(String, u32, u32, usize)> {
    if img.width() == 0 || img.height() == 0 {
        bail!("Screenshot has zero dimensions");
    }
    let resized = if img.width() > max_edge || img.height() > max_edge {
        img.resize(max_edge, max_edge, FilterType::CatmullRom)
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

}
