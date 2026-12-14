use anyhow::{bail, Context, Result};
use serde_json::json;
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::Duration;

use crate::os::ax::{
    self, AppAutomation, AxActionKind, WindowInfo, DEFAULT_MAX_NODES, MAX_AX_OUTPUT_BYTES,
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
            let _ = with_input(move |input| {
                let _ = input.0.move_mouse(x, y, Coordinate::Abs);
                Ok(())
            });
        }
    }
}

pub async fn list_windows() -> Result<Output> {
    let windows = tokio::task::spawn_blocking(|| crate::os::current().list_windows()).await??;
    let text = if windows.is_empty() {
        "No visible application windows found.".into()
    } else {
        serde_json::to_string(&windows)?
    };
    Ok(Output::text(text))
}

pub async fn inspect_app_ui(app_name: String, max_nodes: Option<usize>) -> Result<Output> {
    let limit = max_nodes.unwrap_or(DEFAULT_MAX_NODES);
    let result =
        tokio::task::spawn_blocking(move || crate::os::current().inspect_app_ui(&app_name, limit))
            .await?;
    match result {
        Ok(snapshot) => Ok(Output::text(ax::format_snapshot(
            &snapshot,
            MAX_AX_OUTPUT_BYTES,
        ))),
        Err(error) => {
            if let Some(denied) = error.downcast_ref::<ax::AccessibilityDenied>() {
                let card = crate::hud::Card {
                    id: crate::hud::new_card_id("accessibility"),
                    collapsed: false,
                    source: Some(crate::hud::CardSource {
                        label: "System Settings".into(),
                        url: Some(ax::ACCESSIBILITY_SETTINGS_URL.into()),
                    }),
                    refresh_prompt: None,
                    body: crate::hud::CardBody::Custom(Box::new(crate::hud::CustomCard {
                        title: "Accessibility access needed".into(),
                        subtitle: Some(denied.message.clone()),
                        badge: Some("Permission".into()),
                        metrics: Vec::new(),
                        chart: None,
                        table: None,
                        sections: Vec::new(),
                        actions: vec![crate::hud::CardLinkAction {
                            label: "Open Accessibility Settings".into(),
                            style: crate::hud::ActionStyle::Primary,
                            url: Some(ax::ACCESSIBILITY_SETTINGS_URL.into()),
                            prompt: None,
                        }],
                    })),
                };
                return Ok(Output {
                    content: vec![json!({"type": "text", "text": denied.message})],
                    card: Some(card),
                });
            }
            Err(error)
        }
    }
}

pub async fn ax_action(
    app_name: String,
    element_id: usize,
    action: AxActionKind,
    value: Option<String>,
) -> Result<Output> {
    let result = tokio::task::spawn_blocking(move || {
        crate::os::current().ax_action(&app_name, element_id, action, value.as_deref())
    })
    .await??;
    Ok(Output::text(serde_json::to_string(&result)?))
}

pub async fn capture_window(app_name: String) -> Result<(Output, Option<gui::WindowFrameMeta>)> {
    #[cfg(not(target_os = "macos"))]
    {
        let _ = app_name;
        bail!("Background window capture is available on macOS");
    }

    #[cfg(target_os = "macos")]
    {
        let windows =
            tokio::task::spawn_blocking(|| crate::os::current().list_windows()).await??;
        let target = select_window_for_app(&windows, &app_name)
            .with_context(|| {
                format!("Application “{app_name}” is not running. Call list_windows to check running apps.")
            })?
            .clone();
        if !target.has_window || target.window_id == 0 {
            bail!(
                "{} IS running (pid {}), but has no open window (closed with Cmd+W). Use borrow_focus_read to reopen its window briefly and inspect it.",
                target.app_name,
                target.pid
            );
        }
        if target.hidden {
            bail!(
                "{} IS running (pid {}), but is currently hidden (Cmd+H). Use borrow_focus_read to unhide it briefly and inspect it.",
                target.app_name,
                target.pid
            );
        }
        capture_window_by_info(&target).await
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
        protect_message_pane: ax::is_messaging_app(app_name),
    })
}

#[cfg(target_os = "macos")]
async fn capture_window_by_info(
    target: &WindowInfo,
) -> Result<(Output, Option<gui::WindowFrameMeta>)> {
    let (encoded, width, height) = capture_window_jpeg_by_info(target).await?;
    let frame_meta = build_window_frame_meta(&target.app_name, target.pid, width, height).await;
    let label = if target.title.is_empty() {
        format!(
            "Captured window of {} (image size: {width}x{height} px)",
            target.app_name
        )
    } else {
        format!(
            "Captured window {:?} of {} (image size: {width}x{height} px)",
            target.title, target.app_name
        )
    };
    Ok((
        Output {
            content: vec![
                json!({"type": "text", "text": label}),
                json!({
                    "type": "image",
                    "source": {"type": "base64", "media_type": "image/jpeg", "data": encoded}
                }),
            ],
            card: None,
        },
        frame_meta,
    ))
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

/// Structured outcome of `borrow_focus_read` so `ToolSession` never relies on brittle text
/// substring matching to decide whether `target_chat` was verified or whether scrolling ran.
pub struct BorrowFocusOutcome {
    pub output: Output,
    /// `Some((app_name, target_chat))` ONLY when `target_chat` was positively confirmed active.
    pub verified_target_chat: Option<(String, String)>,
    /// `Some((app_name, target_chat))` when `target_chat` could not be verified and scrolling was
    /// blocked pending vision-guided chat selection or user handoff.
    pub pending_unverified_chat: Option<(String, String)>,
    /// Coordinate frame for the attached `front_window` screenshot, enabling vision-guided clicks.
    pub window_frame: Option<gui::WindowFrameMeta>,
    /// Whether actual scroll steps executed during this call.
    pub scrolled: bool,
}

/// Post-click verification result returned after a vision-guided `desktop_click` inside an app window.
pub struct PostClickWindowCheck {
    pub output: Output,
    pub window_frame: Option<gui::WindowFrameMeta>,
    pub verified_target_chat: Option<(String, String)>,
}

/// Captures a fresh `front_window` screenshot and checks AX chat headers right after a
/// vision-guided `desktop_click` inside an app window so the model verifies the active chat
/// header before starting any scroll batches.
pub async fn capture_post_click_window_check(
    app_name: &str,
    pid: i32,
    clicked_image_pt: (u32, u32),
    pending_target_chat: Option<&str>,
    clicked_top_left_search: bool,
) -> PostClickWindowCheck {
    #[cfg(not(target_os = "macos"))]
    {
        let _ = (pid, pending_target_chat, clicked_top_left_search);
        return PostClickWindowCheck {
            output: Output::text(format!(
                "Clicked ({}, {}) in {app_name}. Capture a fresh screenshot to verify the result.",
                clicked_image_pt.0, clicked_image_pt.1
            )),
            window_frame: None,
            verified_target_chat: None,
        };
    }

    #[cfg(target_os = "macos")]
    {
        tokio::time::sleep(Duration::from_millis(280)).await;
        let (title, snap, headers) = inspect_snapshot_title_and_headers(app_name, pid).await;
        let empty_snap = ax::AxSnapshot {
            app_name: app_name.to_owned(),
            pid,
            hidden: false,
            has_window: true,
            on_current_space: true,
            nodes: Vec::new(),
            truncated: false,
        };
        let snap_ref = snap.as_ref().unwrap_or(&empty_snap);

        let captured = capture_window_jpeg_for_app(app_name).await;
        let (img_b64, img_dims, window_frame) = if let Some((b64, w, h, cap_pid)) = captured {
            let meta = build_window_frame_meta(app_name, cap_pid, w, h).await;
            (Some(b64), Some((w, h)), meta)
        } else {
            (None, None, None)
        };

        let mut verified_target_chat = None;
        let mut status = format!(
            "Clicked ({}, {}) in {app_name}.",
            clicked_image_pt.0, clicked_image_pt.1
        );
        if let Some((w, h)) = img_dims {
            status.push_str(&format!(" Attached post-click front_window screenshot ({w}x{h} px)."));
        }
        if !title.trim().is_empty() {
            status.push_str(&format!("\nActive window title: “{}”", title.trim()));
        }

        if let Some(target) = pending_target_chat.map(str::trim).filter(|s| !s.is_empty()) {
            match ax::evaluate_post_switch_target(app_name, &title, &headers, snap_ref, target) {
                ax::PostSwitchVerification::VerifiedMatch => {
                    verified_target_chat = Some((app_name.to_owned(), target.to_owned()));
                    status.push_str(&format!(
                        "\nPost-click check verified: active chat header now matches “{target}”. You may now start scrolling with borrow_focus_read(app_name: \"{app_name}\", target_chat: \"{target}\", scroll_direction: \"up\", scroll_steps: {DEFAULT_SCROLL_STEPS})."
                    ));
                }
                ax::PostSwitchVerification::ConfirmedMismatch { observed } => {
                    if clicked_top_left_search {
                        status.push_str(&format!(
                            "\nTop-left search bar clicked in {app_name} (active chat is still “{observed}”). Immediately call desktop_type_text(text: \"{target}\") to filter the sidebar (do NOT press Return), then inspect the updated screenshot and click the matching “{target}” row."
                        ));
                    } else {
                        status.push_str(&format!(
                            "\nPost-click check: active chat is still “{observed}” (does NOT match “{target}”). Do NOT scroll yet — inspect the attached screenshot to click the matching chat/search bar in the left sidebar, or ask the user to focus “{target}” / provide its @handle."
                        ));
                    }
                }
                ax::PostSwitchVerification::InconclusiveGenericQt { observed } => {
                    if clicked_top_left_search {
                        status.push_str(&format!(
                            "\nTop-left search bar clicked in {app_name} (AX title: “{observed}”). If the top-left Search input is focused in the attached screenshot, immediately call desktop_type_text(text: \"{target}\") to filter the sidebar (do NOT press Return), then inspect the updated screenshot and click the matching “{target}” chat row before scrolling."
                        ));
                    } else {
                        status.push_str(&format!(
                            "\nPost-click header check (AX exposed only generic title “{observed}”): inspect the right-pane chat header in the attached screenshot BEFORE scrolling. If it now shows “{target}”, immediately call borrow_focus_read(app_name: \"{app_name}\", scroll_direction: \"up\", scroll_steps: {DEFAULT_SCROLL_STEPS}) without target_chat to start scrolling. If a different chat is still open, do NOT scroll it — click the visible matching chat row or top-left Search bar in the left sidebar using desktop_click(x, y), or ask the user to focus “{target}” / share its @handle."
                        ));
                    }
                }
            }
        } else {
            status.push_str(
                "\nInspect the attached post-click screenshot to verify the UI state before continuing.",
            );
        }

        let mut content = vec![json!({"type": "text", "text": status})];
        if let Some(b64) = img_b64 {
            content.push(json!({
                "type": "image",
                "source": {"type": "base64", "media_type": "image/jpeg", "data": b64}
            }));
        }
        PostClickWindowCheck {
            output: Output {
                content,
                card: None,
            },
            window_frame,
            verified_target_chat,
        }
    }
}

/// Captures an updated `front_window` screenshot right after typing `target_chat` into an armed
/// top-left sidebar search bar so the model can see the filtered sidebar results and click the
/// matching chat row (never pressing Return automatically).
pub async fn capture_post_type_window_check(
    app_name: &str,
    typed_text: &str,
    target_chat: &str,
) -> (Output, Option<gui::WindowFrameMeta>) {
    #[cfg(not(target_os = "macos"))]
    {
        let _ = target_chat;
        return (
            Output::text(format!(
                "Typed “{typed_text}” in {app_name}. Capture a fresh screenshot to inspect search results."
            )),
            None,
        );
    }

    #[cfg(target_os = "macos")]
    {
        tokio::time::sleep(Duration::from_millis(380)).await;
        let captured = capture_window_jpeg_for_app(app_name).await;
        let (img_b64, img_dims, window_frame) = if let Some((b64, w, h, cap_pid)) = captured {
            let meta = build_window_frame_meta(app_name, cap_pid, w, h).await;
            (Some(b64), Some((w, h)), meta)
        } else {
            (None, None, None)
        };

        let mut status = format!(
            "Typed “{typed_text}” into the top-left search bar of {app_name} (did NOT press Return)."
        );
        if let Some((w, h)) = img_dims {
            status.push_str(&format!(
                " Attached updated front_window screenshot ({w}x{h} px)."
            ));
        }
        status.push_str(&format!(
            "\nInspect the filtered left sidebar results in the attached screenshot: click the matching “{target_chat}” chat row via desktop_click(x, y) (strictly inside the left sidebar — never click the right-hand message history pane, and do NOT press Return), then verify the opened right-pane chat header before starting scroll batches. If no matching chat appears, ask the user concisely to focus “{target_chat}” or share its @handle."
        ));

        let mut content = vec![json!({"type": "text", "text": status})];
        if let Some(b64) = img_b64 {
            content.push(json!({
                "type": "image",
                "source": {"type": "base64", "media_type": "image/jpeg", "data": b64}
            }));
        }
        (
            Output {
                content,
                card: None,
            },
            window_frame,
        )
    }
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

/// Default number of overlapping scroll steps per `borrow_focus_read` batch.
pub const DEFAULT_SCROLL_STEPS: usize = 2;
/// Maximum scroll steps in a single AX-readable batch.
pub const MAX_SCROLL_STEPS: usize = 6;
/// Maximum scroll steps in a dense visual-checkpoint batch (e.g. Telegram Desktop Qt) so
/// every step produces an overlapping screenshot and zero intermediate posts are skipped.
pub const MAX_VISUAL_SCROLL_STEPS: usize = 3;
/// CoreGraphics scroll-wheel line units per step (~half to two-thirds of a viewport in
/// Telegram/Slack/Electron/AppKit), ensuring visual overlap between consecutive checkpoints.
pub const SCROLL_WHEEL_DELTA_LINES: i32 = 10;
#[cfg(target_os = "macos")]
const SCROLL_STEP_SETTLE_MS: u64 = 220;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ScrollBatchPlan {
    pub steps: usize,
    pub wheel_delta: i32,
    pub max_visual_checkpoints: usize,
}

/// Computes safe, overlapping scroll batch parameters for `borrow_focus_read`.
/// Dense visual feeds (`visual_fallback == true`) cap steps to `MAX_VISUAL_SCROLL_STEPS` so
/// every step captures an overlapping frame instead of jumping over posts or days.
pub fn effective_scroll_plan(
    dir: ScrollDirection,
    requested_steps: usize,
    visual_fallback: bool,
) -> ScrollBatchPlan {
    let step_cap = if visual_fallback {
        MAX_VISUAL_SCROLL_STEPS
    } else {
        MAX_SCROLL_STEPS
    };
    let steps = requested_steps.clamp(1, step_cap);
    let wheel_delta = match dir {
        ScrollDirection::Up => SCROLL_WHEEL_DELTA_LINES,
        ScrollDirection::Down => -SCROLL_WHEEL_DELTA_LINES,
    };
    ScrollBatchPlan {
        steps,
        wheel_delta,
        max_visual_checkpoints: MAX_VISUAL_SCROLL_STEPS + 1,
    }
}

pub struct BorrowFocusRequest {
    pub app_name: String,
    pub target_chat: Option<String>,
    pub shortcut: Option<String>,
    pub query: Option<String>,
    pub press_enter: bool,
    pub scroll_direction: Option<ScrollDirection>,
    pub scroll_steps: usize,
    pub keep_focus: bool,
    /// Set by `ToolSession` when this turn already switched into the same `(app_name, target_chat)`,
    /// preventing `Cmd+K` -> `Return` from resetting the chat's scroll position back to the bottom.
    pub skip_redundant_chat_switch: bool,
    /// Set by `ToolSession` on immediate back-to-back scroll batches in the same app so we avoid
    /// re-attaching the duplicate starting frame that was already returned at the end of the prior batch.
    pub is_continuation_scroll: bool,
}

/// Validates that any shortcut used during `borrow_focus_read` is strictly read-only navigation.
/// Deliberately excludes `Return`/`Enter` so standalone shortcuts cannot submit a chat composer.
pub fn validate_read_shortcut(raw: &str) -> Result<String> {
    let normalized = raw
        .split('+')
        .map(|part| part.trim().to_ascii_lowercase())
        .collect::<Vec<_>>()
        .join("+");
    const ALLOWED: &[&str] = &[
        "cmd+k",
        "cmd+f",
        "cmd+l",
        "escape",
        "tab",
        "down",
        "up",
        "pageup",
        "pagedown",
        "home",
        "end",
    ];
    if !ALLOWED.contains(&normalized.as_str()) {
        bail!("Only safe read/search navigation shortcuts (Cmd+K, Cmd+F, Cmd+L, PageUp, PageDown, Home, End, Up, Down, Escape, Tab) are allowed during focus borrow");
    }
    Ok(raw.trim().to_owned())
}

/// Resolves the safe search shortcut to execute before typing a `query` in `borrow_focus_read`.
/// Returns `None` for Telegram (where `Cmd+K` is hyperlink formatting and MUST NEVER be sent),
/// routing Telegram to verified top-left sidebar search activation instead.
pub fn resolve_safe_query_shortcut(app_name: &str, explicit_shortcut: Option<&str>) -> Option<String> {
    if ax::is_telegram_app(app_name) {
        return None;
    }
    if let Some(sc) = explicit_shortcut.map(str::trim).filter(|s| !s.is_empty()) {
        let lower = sc.to_ascii_lowercase();
        if matches!(lower.as_str(), "cmd+k" | "cmd+f" | "cmd+l") {
            return Some(sc.to_owned());
        }
    }
    ax::default_chat_search_shortcut(app_name).map(str::to_owned)
}

/// Strict fail-closed gate verifying `AXFocusedUIElement` is a chat/sidebar search field
/// (and NOT a message composer) before typing any query or pressing `Return`.
pub fn verify_focused_search_for_typing(
    focused: Option<&ax::FocusedElementInfo>,
    window: Option<ax::ScreenRect>,
    app_name: &str,
    require_sidebar: bool,
) -> Result<()> {
    let Some(win) = window.filter(ax::ScreenRect::is_valid) else {
        bail!(
            "Aborted chat search in {app_name}: could not resolve window bounds to verify search focus (refusing to type or press Return)."
        );
    };
    let Some(el) = focused else {
        bail!(
            "Aborted chat search in {app_name}: could not verify focused AX search input (refusing to type or press Return to avoid sending a message into an open chat)."
        );
    };
    if !ax::is_verified_search_input(el, win, require_sidebar) {
        let region = if require_sidebar {
            "sidebar search"
        } else {
            "search"
        };
        bail!(
            "Aborted chat search in {app_name}: focused element [{} {:?}] is not a verified {region} input (refusing to type or press Return to avoid sending a message into an open chat).",
            el.role,
            el.label
        );
    }
    Ok(())
}

#[cfg(target_os = "macos")]
async fn send_key_combo_mac(combo: String) -> Result<()> {
    use crate::os::desktop::with_input;
    use enigo::{Direction, Keyboard};
    tokio::task::spawn_blocking(move || {
        with_input(move |input| {
            let gui::Action::Keys { modifiers, key } = gui::key_combo(&combo)? else {
                bail!("Expected key combo");
            };
            for m in &modifiers {
                input.0.key(*m, Direction::Press)?;
            }
            input.0.key(key, Direction::Click)?;
            for m in modifiers.iter().rev() {
                let _ = input.0.key(*m, Direction::Release);
            }
            Ok(())
        })
    })
    .await?
}

#[cfg(target_os = "macos")]
async fn send_text_mac(text: String) -> Result<()> {
    use crate::os::desktop::with_input;
    use enigo::Keyboard;
    tokio::task::spawn_blocking(move || {
        with_input(move |input| {
            input.0.text(&text)?;
            Ok(())
        })
    })
    .await?
}

#[cfg(target_os = "macos")]
async fn send_single_key_mac(key: enigo::Key) -> Result<()> {
    use crate::os::desktop::with_input;
    use enigo::{Direction, Keyboard};
    tokio::task::spawn_blocking(move || {
        with_input(move |input| {
            input.0.key(key, Direction::Click)?;
            Ok(())
        })
    })
    .await?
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
async fn send_scroll_wheel_at_mac(point: (i32, i32), total_wheel_delta: i32) -> Result<()> {
    use crate::os::desktop::with_input;
    use enigo::{Coordinate, Mouse};
    tokio::task::spawn_blocking(move || {
        with_input(move |input| {
            input.0.move_mouse(point.0, point.1, Coordinate::Abs)?;
            Ok(())
        })?;
        std::thread::sleep(Duration::from_millis(25));
        ax::macos_impl::post_chunked_scroll_wheel(point, total_wheel_delta)
    })
    .await?
}

#[cfg(target_os = "macos")]
async fn send_focus_click_mac(point: (i32, i32)) -> Result<()> {
    use crate::os::desktop::with_input;
    use enigo::{Button, Coordinate, Direction, Mouse};
    tokio::task::spawn_blocking(move || {
        with_input(move |input| {
            input.0.move_mouse(point.0, point.1, Coordinate::Abs)?;
            input.0.button(Button::Left, Direction::Click)?;
            Ok(())
        })
    })
    .await?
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

#[cfg(target_os = "macos")]
async fn activate_and_verify_search_box(
    resolved_name: &str,
    target_pid: i32,
    shortcut: Option<&str>,
    require_sidebar: bool,
) -> Result<Option<ax::ScreenRect>> {
    let window_rect = tokio::task::spawn_blocking(move || {
        crate::os::current().window_bounds_for_pid(target_pid)
    })
    .await
    .ok()
    .flatten();
    let Some(win_rect) = window_rect.filter(ax::ScreenRect::is_valid) else {
        bail!(
            "Aborted chat switch in {resolved_name}: could not resolve window bounds to verify search focus (refusing to type or press Return)."
        );
    };

    if let Some(sc) = shortcut {
        send_key_combo_mac(sc.to_owned()).await?;
        tokio::time::sleep(Duration::from_millis(160)).await;
        let focused = tokio::task::spawn_blocking(move || {
            crate::os::current().focused_element_for_pid(target_pid)
        })
        .await
        .ok()
        .flatten();
        verify_focused_search_for_typing(
            focused.as_ref(),
            Some(win_rect),
            resolved_name,
            require_sidebar,
        )?;
        Ok(Some(win_rect))
    } else {
        // AX-verified sidebar search only: never click hardcoded guessed sidebar coordinates
        // when custom/Qt UIs do not expose a top-left AX search field.
        let ax_search_rect = tokio::task::spawn_blocking(move || {
            crate::os::current().focus_sidebar_search_field_for_pid(target_pid)
        })
        .await
        .ok()
        .flatten();
        let Some(click_pt) = ax::verified_sidebar_search_point(win_rect, ax_search_rect) else {
            return Ok(None);
        };
        send_focus_click_mac(click_pt).await?;
        tokio::time::sleep(Duration::from_millis(170)).await;
        let focused = tokio::task::spawn_blocking(move || {
            crate::os::current().focused_element_for_pid(target_pid)
        })
        .await
        .ok()
        .flatten();
        verify_focused_search_for_typing(
            focused.as_ref(),
            Some(win_rect),
            resolved_name,
            true,
        )?;
        Ok(Some(win_rect))
    }
}

pub async fn borrow_focus_read(
    request: BorrowFocusRequest,
    cancel: &AtomicBool,
) -> Result<BorrowFocusOutcome> {
    #[cfg(not(target_os = "macos"))]
    {
        let _ = (request, cancel);
        bail!("Focus-borrow app inspection is available on macOS");
    }

    #[cfg(target_os = "macos")]
    {
        use enigo::Key;
        use std::collections::HashSet;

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

        let _restore = FocusRestoreGuard(if request.keep_focus {
            None
        } else {
            prev_pid.filter(|&p| p != target_pid)
        });
        tokio::task::spawn_blocking(move || crate::os::current().activate_pid(target_pid))
            .await??;
        if needs_reopen {
            // Reopen main window of a running app whose windows were closed with Cmd+W.
            let _ = tokio::process::Command::new("/usr/bin/open")
                .args(["-a", &resolved_name])
                .status()
                .await;
            tokio::time::sleep(Duration::from_millis(280)).await;
        } else {
            tokio::time::sleep(Duration::from_millis(200)).await;
        }

        if cancel.load(Ordering::SeqCst) {
            bail!("Turn stopped");
        }

        let mut notes: Vec<String> = Vec::new();
        let (mut current_title, mut latest_snap, mut current_headers) =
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

        // 1. Safe target chat/channel switching with mandatory AX search-focus verification BEFORE
        // typing/Return and mandatory post-switch target verification BEFORE any scrolling.
        // Never sends Cmd+K in Telegram; never types into a bottom message composer; never presses
        // Return blindly; NEVER silently falls through to scrolling an unrelated open chat when
        // `target_chat` could not be confirmed (`VerifiedMatch`).
        let mut switch_verification: Option<ax::PostSwitchVerification> = None;
        let mut switch_context_note: Option<String> = None;

        if let Some(ref target_chat) = request.target_chat {
            let snap_ref = latest_snap.as_ref().unwrap_or(&empty_snap);
            if request.skip_redundant_chat_switch {
                // Still check for a confirmed mismatch in case the user switched chats mid-turn.
                let eval = ax::evaluate_post_switch_target(
                    &resolved_name,
                    &current_title,
                    &current_headers,
                    snap_ref,
                    target_chat,
                );
                switch_verification = Some(eval);
                notes.push(format!(
                    "Continuing in already-verified chat “{}” (skipped switcher to preserve scroll position).",
                    target_chat.trim()
                ));
            } else {
                match ax::plan_chat_switch_with_headers(
                    &resolved_name,
                    &current_title,
                    &current_headers,
                    snap_ref,
                    target_chat,
                    request.shortcut.as_deref(),
                ) {
                    ax::ChatSwitchPlan::AlreadyOnTarget { matched_target } => {
                        switch_verification = Some(ax::PostSwitchVerification::VerifiedMatch);
                        notes.push(format!(
                            "Active chat already matches “{matched_target}” (no switcher needed)."
                        ));
                    }
                    ax::ChatSwitchPlan::SwitchViaTelegramLink {
                        url,
                        target_chat: query_text,
                    } => {
                        let status = tokio::process::Command::new("/usr/bin/open")
                            .args(["-a", &resolved_name, &url])
                            .kill_on_drop(true)
                            .status()
                            .await
                            .context("Could not open Telegram deep link")?;
                        if !status.success() {
                            bail!("macOS could not open {url} in {resolved_name}");
                        }
                        tokio::time::sleep(Duration::from_millis(450)).await;
                        let (new_title, new_snap, new_headers) =
                            inspect_snapshot_title_and_headers(&resolved_name, target_pid).await;
                        current_title = new_title;
                        current_headers = new_headers;
                        latest_snap = new_snap;

                        let verify_snap = latest_snap.as_ref().unwrap_or(&empty_snap);
                        let eval = ax::evaluate_post_switch_target(
                            &resolved_name,
                            &current_title,
                            &current_headers,
                            verify_snap,
                            &query_text,
                        );
                        if matches!(eval, ax::PostSwitchVerification::VerifiedMatch) {
                            notes.push(format!("Opened “{query_text}” directly via {url}."));
                        } else {
                            switch_context_note = Some(format!(
                                "Opened “{query_text}” via {url}, but AX did not confirm the active chat header."
                            ));
                        }
                        switch_verification = Some(eval);
                    }
                    ax::ChatSwitchPlan::SwitchViaSidebarSearch {
                        target_chat: query_text,
                    } => {
                        let _cursor_restore = CursorRestoreGuard(current_cursor_mac().await);
                        if let Some(win_rect) = activate_and_verify_search_box(
                            &resolved_name,
                            target_pid,
                            None,
                            true,
                        )
                        .await?
                        {
                            // Clear any prior search text inside the AX-verified sidebar search field.
                            send_key_combo_mac("Cmd+A".into()).await?;
                            tokio::time::sleep(Duration::from_millis(40)).await;
                            send_text_mac(query_text.clone()).await?;
                            tokio::time::sleep(Duration::from_millis(360)).await;

                            let ax_result_pt = tokio::task::spawn_blocking({
                                let q = query_text.clone();
                                move || {
                                    crate::os::current()
                                        .find_sidebar_result_point_for_pid(target_pid, &q)
                                }
                            })
                            .await
                            .ok()
                            .flatten();
                            if let Some(pt) =
                                ax::verified_sidebar_result_point(win_rect, ax_result_pt)
                            {
                                send_focus_click_mac(pt).await?;
                                tokio::time::sleep(Duration::from_millis(360)).await;
                            } else {
                                // Only press Return when AXFocusedUIElement is STILL verified as the
                                // top-left sidebar search field; never click guessed sidebar pixels.
                                let focused_after = tokio::task::spawn_blocking(move || {
                                    crate::os::current().focused_element_for_pid(target_pid)
                                })
                                .await
                                .ok()
                                .flatten();
                                verify_focused_search_for_typing(
                                    focused_after.as_ref(),
                                    Some(win_rect),
                                    &resolved_name,
                                    true,
                                )?;
                                send_single_key_mac(Key::Return).await?;
                                tokio::time::sleep(Duration::from_millis(360)).await;
                            }
                            drop(_cursor_restore);

                            let (new_title, new_snap, new_headers) =
                                inspect_snapshot_title_and_headers(&resolved_name, target_pid)
                                    .await;
                            current_title = new_title;
                            current_headers = new_headers;
                            latest_snap = new_snap;

                            let verify_snap = latest_snap.as_ref().unwrap_or(&empty_snap);
                            let eval = ax::evaluate_post_switch_target(
                                &resolved_name,
                                &current_title,
                                &current_headers,
                                verify_snap,
                                &query_text,
                            );
                            if matches!(eval, ax::PostSwitchVerification::VerifiedMatch) {
                                notes.push(format!(
                                    "Verified switch to “{query_text}” via AX sidebar search."
                                ));
                            } else {
                                switch_context_note = Some(format!(
                                    "Attempted AX sidebar search for “{query_text}”, but AX did not confirm the active chat header."
                                ));
                            }
                            switch_verification = Some(eval);
                        } else {
                            drop(_cursor_restore);
                            switch_verification = None;
                            switch_context_note = Some(format!(
                                "{resolved_name} did not expose an AX sidebar search field for “{query_text}” (refusing to click guessed sidebar coordinates or scroll an unverified chat)."
                            ));
                            let (new_title, new_snap, new_headers) =
                                inspect_snapshot_title_and_headers(&resolved_name, target_pid)
                                    .await;
                            current_title = new_title;
                            current_headers = new_headers;
                            latest_snap = new_snap;
                        }
                    }
                    ax::ChatSwitchPlan::SwitchViaQuickSearch {
                        shortcut,
                        target_chat: query_text,
                    } => {
                        let _cursor_restore = CursorRestoreGuard(current_cursor_mac().await);
                        if let Some(win_rect) = activate_and_verify_search_box(
                            &resolved_name,
                            target_pid,
                            Some(&shortcut),
                            false,
                        )
                        .await?
                        {
                            send_text_mac(query_text.clone()).await?;
                            tokio::time::sleep(Duration::from_millis(320)).await;

                            let result_pt = tokio::task::spawn_blocking({
                                let q = query_text.clone();
                                move || {
                                    crate::os::current()
                                        .find_sidebar_result_point_for_pid(target_pid, &q)
                                }
                            })
                            .await
                            .ok()
                            .flatten();
                            if let Some(pt) = ax::verified_sidebar_result_point(win_rect, result_pt)
                            {
                                send_focus_click_mac(pt).await?;
                                tokio::time::sleep(Duration::from_millis(360)).await;
                            } else {
                                let focused_after = tokio::task::spawn_blocking(move || {
                                    crate::os::current().focused_element_for_pid(target_pid)
                                })
                                .await
                                .ok()
                                .flatten();
                                verify_focused_search_for_typing(
                                    focused_after.as_ref(),
                                    Some(win_rect),
                                    &resolved_name,
                                    false,
                                )?;
                                send_single_key_mac(Key::Return).await?;
                                tokio::time::sleep(Duration::from_millis(360)).await;
                            }
                            drop(_cursor_restore);

                            let (new_title, new_snap, new_headers) =
                                inspect_snapshot_title_and_headers(&resolved_name, target_pid)
                                    .await;
                            current_title = new_title;
                            current_headers = new_headers;
                            latest_snap = new_snap;

                            let verify_snap = latest_snap.as_ref().unwrap_or(&empty_snap);
                            let eval = ax::evaluate_post_switch_target(
                                &resolved_name,
                                &current_title,
                                &current_headers,
                                verify_snap,
                                &query_text,
                            );
                            if matches!(eval, ax::PostSwitchVerification::VerifiedMatch) {
                                notes.push(format!(
                                    "Verified switch to “{query_text}” via {shortcut}."
                                ));
                            } else {
                                switch_context_note = Some(format!(
                                    "Switched toward “{query_text}” via {shortcut}, but AX did not confirm the active chat header."
                                ));
                            }
                            switch_verification = Some(eval);
                        } else {
                            drop(_cursor_restore);
                            switch_verification = None;
                            switch_context_note = Some(format!(
                                "{resolved_name} did not expose an AX search field after {shortcut} for “{query_text}” (refusing to scroll an unverified chat)."
                            ));
                            let (new_title, new_snap, new_headers) =
                                inspect_snapshot_title_and_headers(&resolved_name, target_pid)
                                    .await;
                            current_title = new_title;
                            current_headers = new_headers;
                            latest_snap = new_snap;
                        }
                    }
                }
            }
        } else if request.shortcut.is_some() || request.query.is_some() {
            if let Some(q) = request.query.clone() {
                let _cursor_restore = CursorRestoreGuard(current_cursor_mac().await);
                let require_sidebar = ax::is_telegram_app(&resolved_name);
                let shortcut_to_send =
                    resolve_safe_query_shortcut(&resolved_name, request.shortcut.as_deref());
                let Some(win_rect) = activate_and_verify_search_box(
                    &resolved_name,
                    target_pid,
                    shortcut_to_send.as_deref(),
                    require_sidebar,
                )
                .await?
                else {
                    bail!(
                        "Aborted search in {resolved_name}: no AX search field was exposed (refusing to click guessed sidebar coordinates or type blindly)."
                    );
                };
                send_text_mac(q.clone()).await?;
                tokio::time::sleep(Duration::from_millis(320)).await;
                if request.press_enter {
                    let result_pt = tokio::task::spawn_blocking({
                        let needle = q.clone();
                        move || {
                            crate::os::current()
                                .find_sidebar_result_point_for_pid(target_pid, &needle)
                        }
                    })
                    .await
                    .ok()
                    .flatten();
                    if let Some(pt) = ax::verified_sidebar_result_point(win_rect, result_pt) {
                        send_focus_click_mac(pt).await?;
                        tokio::time::sleep(Duration::from_millis(320)).await;
                    } else {
                        let focused_after = tokio::task::spawn_blocking(move || {
                            crate::os::current().focused_element_for_pid(target_pid)
                        })
                        .await
                        .ok()
                        .flatten();
                        verify_focused_search_for_typing(
                            focused_after.as_ref(),
                            Some(win_rect),
                            &resolved_name,
                            require_sidebar,
                        )?;
                        send_single_key_mac(Key::Return).await?;
                        tokio::time::sleep(Duration::from_millis(320)).await;
                    }
                }
                drop(_cursor_restore);
            } else if let Some(sc) = request.shortcut.clone() {
                if ax::is_telegram_app(&resolved_name) && sc.eq_ignore_ascii_case("cmd+k") {
                    bail!(
                        "Refused to send Cmd+K in Telegram (Cmd+K formats links instead of opening chat search; use target_chat with @handle or visual inspection)."
                    );
                }
                send_key_combo_mac(sc).await?;
                tokio::time::sleep(Duration::from_millis(140)).await;
            }
            let (new_title, new_snap, new_headers) =
                inspect_snapshot_title_and_headers(&resolved_name, target_pid).await;
            current_title = new_title;
            current_headers = new_headers;
            latest_snap = new_snap;
        }
        let _ = &current_headers;

        // Unified fail-closed scroll gate: when `target_chat` was requested and NOT confirmed
        // (`VerifiedMatch`), refuse to scroll whatever unrelated chat is open and return a
        // `front_window` view for vision-guided sidebar click or user handoff.
        let scroll_gate = ax::decide_target_chat_scroll_gate(
            request.target_chat.as_deref(),
            request.skip_redundant_chat_switch,
            switch_verification.as_ref(),
        );
        let (allow_scroll, verified_target_chat, pending_unverified_chat) = match scroll_gate {
            ax::ScrollGateDecision::AbortWrongChat { observed } => {
                let target = request.target_chat.as_deref().unwrap_or("");
                bail!(
                    "Aborted before scrolling: active chat in {resolved_name} is “{observed}”, which does not match “{}”. Refusing to scroll the wrong chat.",
                    target.trim()
                );
            }
            ax::ScrollGateDecision::BlockScrollUnverified { observed } => {
                let target = request.target_chat.as_deref().unwrap_or("").trim().to_owned();
                if let Some(ctx) = switch_context_note.take() {
                    notes.push(ctx);
                }
                let obs_suffix = observed
                    .as_deref()
                    .filter(|s| !s.is_empty())
                    .map(|o| format!(" (AX observed only generic title “{o}”)"))
                    .unwrap_or_default();
                notes.push(format!(
                    "Scrolling was blocked because “{target}” is NOT confirmed as the active chat in {resolved_name}{obs_suffix}. Inspect the attached front_window screenshot: (1) if the right-pane chat header ALREADY shows “{target}”, immediately call borrow_focus_read(app_name: \"{resolved_name}\", scroll_direction: \"up\", scroll_steps: {DEFAULT_SCROLL_STEPS}) without target_chat; (2) if a DIFFERENT chat is currently open, DO NOT scroll it — click the visible matching “{target}” row or the top-left search bar in the left sidebar using desktop_click(x, y) with coordinates from this screenshot (never click inside the right-hand message history area), or pass target_chat: \"@handle\" if known in memory.md; (3) if “{target}” is not visible and no @handle is known, ask the user concisely to focus “{target}” or share its @handle."
                ));
                (false, None, Some((resolved_name.clone(), target)))
            }
            ax::ScrollGateDecision::AllowScroll {
                verified_target_chat: is_verified,
            } => {
                let verified = if is_verified {
                    request
                        .target_chat
                        .as_deref()
                        .map(|t| (resolved_name.clone(), t.trim().to_owned()))
                } else {
                    None
                };
                (true, verified, None)
            }
        };

        // 2. Optional multi-step foreground scrolling targeted strictly at the right-hand message
        // history pane (>= 55% window width; fallback 72%/50%) using smooth chunked CGEvent wheel
        // bursts ONLY — ZERO clicks inside the message history pane (where hyperlinks/media live).
        let mut collected_digest: Vec<String> = Vec::new();
        let mut visual_checkpoints: Vec<(String, String, u64)> = Vec::new();
        let mut window_frame: Option<gui::WindowFrameMeta> = None;
        let mut did_scroll = false;

        let mut captured_final_frame = false;

        if let Some(dir) = request.scroll_direction.filter(|_| allow_scroll) {
            did_scroll = true;
            let pane_target = tokio::task::spawn_blocking(move || {
                crate::os::current().content_pane_target_for_pid(target_pid)
            })
            .await
            .ok()
            .flatten();
            let _cursor_restore = CursorRestoreGuard(if pane_target.is_some() {
                current_cursor_mac().await
            } else {
                None
            });
            if let Some(pane) = pane_target {
                let source = if pane.from_ax_scroll_area {
                    "AXScrollArea"
                } else {
                    "window 72%/50% right-pane fallback"
                };
                notes.push(format!(
                    "Targeted right-hand message pane at ({}, {}) [{source}] with zero clicks.",
                    pane.scroll_point.0, pane.scroll_point.1
                ));
            }

            let mut seen_lines: HashSet<String> = HashSet::new();
            let initial_lines = latest_snap
                .as_ref()
                .map(ax::extract_snapshot_text_lines)
                .unwrap_or_default();
            for line in &initial_lines {
                seen_lines.insert(line.clone());
            }
            let ax_sparse = latest_snap
                .as_ref()
                .is_none_or(|snap| ax::is_sparse_message_text(snap, &initial_lines));

            let initial_ax_fp = latest_snap
                .as_ref()
                .map(ax::snapshot_content_fingerprint)
                .unwrap_or(0);
            let mut visual_fallback = ax_sparse;
            let mut initial_fp = initial_ax_fp;
            let mut last_visual_fp: Option<u64> = None;
            if visual_fallback {
                if let Some((b64, w, h, cap_pid)) = capture_window_jpeg_for_app(&resolved_name).await
                {
                    let img_fp = ax::bytes_fingerprint(b64.as_bytes());
                    initial_fp = img_fp;
                    last_visual_fp = Some(img_fp);
                    window_frame = build_window_frame_meta(&resolved_name, cap_pid, w, h).await;
                    if !request.is_continuation_scroll {
                        visual_checkpoints.push((
                            "Initial view (before scrolling — extract newest visible posts/dates here first)".into(),
                            b64,
                            img_fp,
                        ));
                    }
                }
            }

            let plan = effective_scroll_plan(dir, request.scroll_steps, visual_fallback);
            let mut tracker = ax::ScrollProgressTracker::new(initial_fp, 2);
            let checkpoint_steps =
                ax::select_visual_checkpoint_steps(plan.steps, plan.steps);
            let page_key = match dir {
                ScrollDirection::Up => Key::PageUp,
                ScrollDirection::Down => Key::PageDown,
            };

            for step_idx in 0..plan.steps {
                if cancel.load(Ordering::SeqCst) {
                    bail!("Turn stopped");
                }
                if let Some(pane) = pane_target {
                    // Cursor positioning + smaller CGEvent scroll wheel bursts (~half to two-thirds
                    // viewport) route directly to the right-hand scroll pane with ZERO clicks.
                    send_scroll_wheel_at_mac(pane.scroll_point, plan.wheel_delta).await?;
                } else {
                    send_single_key_mac(page_key).await?;
                }
                tokio::time::sleep(Duration::from_millis(SCROLL_STEP_SETTLE_MS)).await;

                if visual_fallback {
                    // Skip redundant full AX tree walks on every step once visual fallback is active
                    // to keep dense visual feed scrolling fast and low-latency.
                    if let Some((b64, w, h, cap_pid)) =
                        capture_window_jpeg_for_app(&resolved_name).await
                    {
                        let img_fp = ax::bytes_fingerprint(b64.as_bytes());
                        let changed_visually = last_visual_fp != Some(img_fp);
                        if step_idx + 1 == plan.steps {
                            window_frame =
                                build_window_frame_meta(&resolved_name, cap_pid, w, h).await;
                            captured_final_frame = true;
                        }
                        if changed_visually
                            && (checkpoint_steps.contains(&step_idx)
                                || step_idx + 1 == plan.steps)
                            && visual_checkpoints.len() < plan.max_visual_checkpoints
                        {
                            visual_checkpoints.push((
                                format!("Checkpoint after scroll step {}", step_idx + 1),
                                b64,
                                img_fp,
                            ));
                        }
                        last_visual_fp = Some(img_fp);
                        if !tracker.record_step(img_fp) {
                            break;
                        }
                    }
                    continue;
                }

                let (new_title, new_snap, _) =
                    inspect_snapshot_title_and_headers(&resolved_name, target_pid).await;
                current_title = new_title;
                let mut added_lines_this_step = 0usize;
                if let Some(snap) = new_snap {
                    for line in ax::extract_snapshot_text_lines(&snap) {
                        if seen_lines.insert(line.clone()) && collected_digest.len() < 160 {
                            collected_digest.push(line);
                            added_lines_this_step += 1;
                        }
                    }
                    let ax_fp = ax::snapshot_content_fingerprint(&snap);
                    latest_snap = Some(snap);

                    // If AX unexpectedly produced zero new lines on step 0 even after scrolling,
                    // switch on visual checkpoints so visible messages aren't missed.
                    if step_idx == 0 && added_lines_this_step == 0 {
                        if let Some((b64, w, h, cap_pid)) =
                            capture_window_jpeg_for_app(&resolved_name).await
                        {
                            let img_fp = ax::bytes_fingerprint(b64.as_bytes());
                            visual_fallback = true;
                            last_visual_fp = Some(img_fp);
                            window_frame =
                                build_window_frame_meta(&resolved_name, cap_pid, w, h).await;
                            if step_idx + 1 == plan.steps {
                                captured_final_frame = true;
                            }
                            visual_checkpoints.push((
                                format!("Checkpoint after scroll step {}", step_idx + 1),
                                b64,
                                img_fp,
                            ));
                            continue;
                        }
                    }

                    if !tracker.record_step(ax_fp) {
                        break;
                    }
                }
            }
            drop(_cursor_restore);
            notes.push(tracker.summary(dir.as_str(), plan.steps));
            if !tracker.stopped_early {
                notes.push(
                    "Extract visible dates, text, photo captions/links, and brief media notes from every attached frame (deduplicating overlap). As soon as posts OLDER than the requested start date appear, STOP scrolling immediately and call save_text_file with the complete filtered list; otherwise immediately call borrow_focus_read again to continue from this exact scroll position.".into(),
                );
            }
            if !visual_checkpoints.is_empty() {
                notes.push(format!(
                    "Attached {} overlapping visual checkpoint(s) ({} line-unit steps) — read visible posts, dates, captions/links, and media notes directly from the images.",
                    visual_checkpoints.len(),
                    plan.wheel_delta.abs()
                ));
            }
        }

        let final_captured = if visual_checkpoints.is_empty() {
            let windows =
                tokio::task::spawn_blocking(|| crate::os::current().list_windows()).await??;
            if let Some(win) = select_window_for_app(&windows, &resolved_name)
                .filter(|w| w.has_window && w.window_id != 0)
            {
                match capture_window_by_info(win).await {
                    Ok((out, frame_meta)) => {
                        window_frame = frame_meta;
                        Some(out)
                    }
                    Err(_) => None,
                }
            } else {
                None
            }
        } else if !captured_final_frame {
            // Ensure the final scrolled frame is included if the last step did not already capture it.
            if let Some((b64, w, h, cap_pid)) = capture_window_jpeg_for_app(&resolved_name).await {
                window_frame = build_window_frame_meta(&resolved_name, cap_pid, w, h).await;
                let fp = ax::bytes_fingerprint(b64.as_bytes());
                if visual_checkpoints.last().map(|(_, _, last_fp)| *last_fp) != Some(fp) {
                    if visual_checkpoints.len() > MAX_VISUAL_SCROLL_STEPS {
                        visual_checkpoints.pop();
                    }
                    visual_checkpoints.push(("Final scrolled view".into(), b64, fp));
                }
            }
            None
        } else {
            None
        };
        let ax_text = latest_snap.map(|snap| ax::format_snapshot(&snap, 8 * 1024));

        // Explicitly restore focus to user's previous app unless `keep_focus` was requested.
        drop(_restore);

        let mut content = Vec::new();
        let mut summary = if request.keep_focus {
            format!("Focused and inspected {resolved_name}.")
        } else {
            format!("Briefly inspected {resolved_name} and restored focus.")
        };
        if let Some(ref wf) = window_frame {
            summary.push_str(&format!(
                "\nFront window screenshot: {}x{} px (for vision-guided desktop_click coordinates inside {resolved_name}).",
                wf.image_width, wf.image_height
            ));
        }
        if !current_title.trim().is_empty() {
            summary.push_str(&format!("\nActive window title: “{}”", current_title.trim()));
        }
        for note in &notes {
            summary.push('\n');
            summary.push_str(note);
        }
        if !collected_digest.is_empty() {
            summary.push_str("\nNewly surfaced text across scroll steps:\n");
            let mut digest_bytes = 0usize;
            for line in &collected_digest {
                let entry = format!("- {line}\n");
                if digest_bytes + entry.len() > 6000 {
                    summary.push_str("...more lines omitted\n");
                    break;
                }
                summary.push_str(&entry);
                digest_bytes += entry.len();
            }
        }
        if let Some(ax_dump) = ax_text {
            summary.push('\n');
            summary.push_str(&ax_dump);
        }
        content.push(json!({"type": "text", "text": summary}));
        for (label, b64, _) in visual_checkpoints {
            content.push(json!({"type": "text", "text": label}));
            content.push(json!({
                "type": "image",
                "source": {"type": "base64", "media_type": "image/jpeg", "data": b64}
            }));
        }
        if let Some(out) = final_captured {
            for block in out.content {
                if block["type"] == "image" {
                    content.push(block);
                }
            }
        }
        Ok(BorrowFocusOutcome {
            output: Output {
                content,
                card: None,
            },
            verified_target_chat,
            pending_unverified_chat,
            window_frame,
            scrolled: did_scroll,
        })
    }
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
    fn borrow_focus_allows_only_safe_navigation_shortcuts() {
        assert!(validate_read_shortcut("Cmd+K").is_ok());
        assert!(validate_read_shortcut("Cmd+F").is_ok());
        assert!(validate_read_shortcut("PageUp").is_ok());
        assert!(validate_read_shortcut("PageDown").is_ok());
        assert!(validate_read_shortcut("Home").is_ok());
        assert!(validate_read_shortcut("End").is_ok());
        assert!(validate_read_shortcut("Escape").is_ok());
        // Standalone Return/Enter must be rejected so borrow_focus_read cannot submit a composer.
        assert!(validate_read_shortcut("Return").is_err());
        assert!(validate_read_shortcut("Enter").is_err());
        assert!(validate_read_shortcut("Cmd+Q").is_err());
        assert!(validate_read_shortcut("Cmd+W").is_err());
        assert!(validate_read_shortcut("Cmd+Enter").is_err());
        assert!(validate_read_shortcut("Cmd+V").is_err());
    }

    #[test]
    fn telegram_never_uses_cmd_k_and_search_focus_verification_fails_closed() {
        // Telegram MUST NOT use Cmd+K (routes to verified sidebar search -> None shortcut).
        assert_eq!(resolve_safe_query_shortcut("Telegram", None), None);
        assert_eq!(resolve_safe_query_shortcut("Telegram Desktop", Some("Cmd+K")), None);
        assert_eq!(resolve_safe_query_shortcut("Telegram", Some("Cmd+F")), None);

        // Non-Telegram apps still resolve their safe search shortcuts.
        assert_eq!(
            resolve_safe_query_shortcut("Slack", Some("PageUp")),
            Some("Cmd+K".into())
        );
        assert_eq!(
            resolve_safe_query_shortcut("WhatsApp", None),
            Some("Cmd+F".into())
        );
        assert_eq!(ScrollDirection::parse("up").unwrap(), ScrollDirection::Up);
        assert_eq!(ScrollDirection::parse("DOWN").unwrap(), ScrollDirection::Down);
        assert!(ScrollDirection::parse("left").is_err());

        let win = ax::ScreenRect {
            x: 100.0,
            y: 50.0,
            width: 1200.0,
            height: 800.0,
        };
        let composer = ax::FocusedElementInfo {
            role: "AXTextArea".into(),
            subrole: String::new(),
            label: "Write a message".into(),
            value: None,
            rect: Some(ax::ScreenRect {
                x: 460.0,
                y: 785.0,
                width: 760.0,
                height: 44.0,
            }),
        };
        let sidebar_search = ax::FocusedElementInfo {
            role: "AXSearchField".into(),
            subrole: "AXSearchField".into(),
            label: "Search".into(),
            value: None,
            rect: Some(ax::ScreenRect {
                x: 120.0,
                y: 80.0,
                width: 240.0,
                height: 30.0,
            }),
        };

        // Fail closed when AXFocusedUIElement is missing or is a message composer.
        assert!(verify_focused_search_for_typing(None, Some(win), "Telegram", true).is_err());
        assert!(
            verify_focused_search_for_typing(Some(&composer), Some(win), "Telegram", true).is_err()
        );
        assert!(
            verify_focused_search_for_typing(Some(&sidebar_search), None, "Telegram", true).is_err()
        );
        // Succeeds only when focused element is verified as a sidebar search input.
        assert!(
            verify_focused_search_for_typing(Some(&sidebar_search), Some(win), "Telegram", true)
                .is_ok()
        );
    }

    #[test]
    fn dense_feed_scroll_plan_uses_small_overlapping_steps_and_preserves_right_pane_bounds() {
        // Default scroll step count and line delta are intentionally small for ~50-65% viewport
        // overlap so dense visual feeds never skip posts or days between checkpoints.
        assert_eq!(DEFAULT_SCROLL_STEPS, 2);
        assert_eq!(SCROLL_WHEEL_DELTA_LINES, 10);
        assert_eq!(MAX_VISUAL_SCROLL_STEPS, 3);

        // Visual-fallback batches (e.g. Telegram Qt) cap to MAX_VISUAL_SCROLL_STEPS (3) so EVERY
        // step receives an overlapping checkpoint screenshot without dropping intermediate frames.
        let visual_up = effective_scroll_plan(ScrollDirection::Up, 6, true);
        assert_eq!(visual_up.steps, 3);
        assert_eq!(visual_up.wheel_delta, 10);
        assert!(visual_up.max_visual_checkpoints > visual_up.steps);

        let visual_default = effective_scroll_plan(ScrollDirection::Down, DEFAULT_SCROLL_STEPS, true);
        assert_eq!(visual_default.steps, 2);
        assert_eq!(visual_default.wheel_delta, -10);

        // AX-readable batches allow up to MAX_SCROLL_STEPS (6) with the same controlled step size.
        let ax_plan = effective_scroll_plan(ScrollDirection::Up, 10, false);
        assert_eq!(ax_plan.steps, MAX_SCROLL_STEPS);
        assert_eq!(ax_plan.wheel_delta, 10);

        // Right-pane scroll target remains strictly >= window.x + 0.55 * width (never left sidebar).
        for win in [
            ax::ScreenRect { x: 0.0, y: 40.0, width: 1000.0, height: 700.0 },
            ax::ScreenRect { x: 120.0, y: 60.0, width: 1400.0, height: 900.0 },
        ] {
            let min_right_x = (win.x + win.width * 0.55).round() as i32;
            let fallback_pane = ax::resolve_content_pane_target(win, &[]);
            assert!(
                fallback_pane.scroll_point.0 >= min_right_x,
                "fallback scroll_point {:?} must be >= {min_right_x}",
                fallback_pane.scroll_point
            );
            let full_root_area = ax::resolve_content_pane_target(win, &[win]);
            assert!(
                full_root_area.scroll_point.0 >= min_right_x,
                "wide root AXScrollArea scroll_point {:?} must be >= {min_right_x}",
                full_root_area.scroll_point
            );
        }
    }
}
