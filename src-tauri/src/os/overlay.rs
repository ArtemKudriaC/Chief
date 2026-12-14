//! Non-activating, click-through transparent Tauri overlay window for pixel-exact
//! visual highlights and callouts on macOS (never steals keyboard focus).

use anyhow::Result;
use serde::{Deserialize, Serialize};
use std::sync::atomic::{AtomicU64, Ordering};
use tauri::{AppHandle, Emitter, Manager, Runtime, WebviewUrl, WebviewWindow, WebviewWindowBuilder};

use crate::os::coords::{DisplayGeometry, DisplayLocalRect, LogicalRect};

pub const OVERLAY_LABEL: &str = "overlay";
pub const OVERLAY_EVENT: &str = "chief:overlay";
pub const DEFAULT_OVERLAY_TTL_MS: u64 = 6000;
pub const MIN_OVERLAY_TTL_MS: u64 = 1200;
pub const MAX_OVERLAY_TTL_MS: u64 = 30_000;

static NEXT_ANNOTATION_ID: AtomicU64 = AtomicU64::new(1);

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(tag = "action", rename_all = "snake_case")]
pub enum OverlayCommand {
    Highlight {
        id: String,
        rect: DisplayLocalRect,
        #[serde(skip_serializing_if = "Option::is_none")]
        label: Option<String>,
        color: String,
        ttl_ms: u64,
    },
    Callout {
        id: String,
        rect: DisplayLocalRect,
        text: String,
        color: String,
        ttl_ms: u64,
    },
    Clear,
}

#[cfg(target_os = "macos")]
mod macos_panel {
    use super::*;
    use tauri_nspanel::{
        objc2_app_kit::NSWindowStyleMask, tauri_panel, CollectionBehavior, ManagerExt, PanelLevel,
        WebviewWindowExt,
    };

    tauri_panel! {
        panel!(ChiefOverlayPanel {
            config: {
                // Strictly non-activating & click-through: NEVER becomes key or main window.
                can_become_key_window: false,
                can_become_main_window: false,
                is_floating_panel: true,
                hides_on_deactivate: false
            }
        })
    }

    pub fn configure<R: Runtime>(window: &WebviewWindow<R>) -> Result<()> {
        let panel = window.to_panel::<ChiefOverlayPanel<R>>()?;
        panel.set_level(PanelLevel::Floating.value());
        panel.set_collection_behavior(
            CollectionBehavior::new()
                .can_join_all_spaces()
                .full_screen_auxiliary()
                .stationary()
                .ignores_cycle()
                .into(),
        );
        panel
            .add_style_mask(NSWindowStyleMask::NonactivatingPanel)
            .map_err(|e| anyhow::anyhow!("overlay style mask: {e}"))?;
        panel.set_has_shadow(false);
        panel.set_hides_on_deactivate(false);
        panel.set_works_when_modal(true);

        // Enforce complete click-through at both Tauri and native NSWindow layers.
        let _ = window.set_ignore_cursor_events(true);
        if let Ok(ns_win) = window.ns_window() {
            let obj = ns_win as *mut AnyObject;
            if !obj.is_null() {
                unsafe {
                    let _: () = msg_send![obj, setIgnoresMouseEvents: Bool::YES];
                    let _: () = msg_send![obj, setOpaque: Bool::NO];
                }
            }
        }
        Ok(())
    }

    pub fn align_and_show<R: Runtime>(window: &WebviewWindow<R>, display: &DisplayGeometry) {
        let ns_frame = display.ns_frame();
        if let Ok(ns_win) = window.ns_window() {
            let obj = ns_win as *mut AnyObject;
            if !obj.is_null() {
                let frame = NSRect::new(
                    NSPoint::new(ns_frame.x, ns_frame.y),
                    NSSize::new(ns_frame.width, ns_frame.height),
                );
                unsafe {
                    let _: () = msg_send![obj, setFrame: frame, display: Bool::YES];
                    let _: () = msg_send![obj, setIgnoresMouseEvents: Bool::YES];
                }
            }
        }
        if let Ok(panel) = window.app_handle().get_webview_panel(window.label()) {
            panel.order_front_regardless();
        }
    }

    pub fn hide<R: Runtime>(window: &WebviewWindow<R>) {
        if let Ok(panel) = window.app_handle().get_webview_panel(window.label()) {
            panel.hide();
        } else {
            let _ = window.hide();
        }
    }
}

/// Creates the dedicated transparent, borderless, non-activating click-through overlay window.
pub fn create_overlay_window<R: Runtime>(app: &AppHandle<R>) -> Result<()> {
    if app.get_webview_window(OVERLAY_LABEL).is_some() {
        return Ok(());
    }
    let primary = crate::os::coords::primary_display();
    let window = WebviewWindowBuilder::new(
        app,
        OVERLAY_LABEL,
        WebviewUrl::App("overlay.html".into()),
    )
    .title("Chief Overlay")
    .inner_size(primary.bounds.width, primary.bounds.height)
    .position(primary.bounds.x, primary.bounds.y)
    .decorations(false)
    .transparent(true)
    .shadow(false)
    .resizable(false)
    .always_on_top(true)
    .skip_taskbar(true)
    .visible_on_all_workspaces(true)
    .focused(false)
    .visible(false)
    .build()?;

    #[cfg(target_os = "macos")]
    macos_panel::configure(&window)?;
    #[cfg(not(target_os = "macos"))]
    {
        let _ = window.set_ignore_cursor_events(true);
    }
    Ok(())
}

pub fn sanitize_overlay_color(raw: Option<&str>) -> String {
    match raw.map(str::trim).unwrap_or("cyan").to_ascii_lowercase().as_str() {
        "amber" | "orange" | "yellow" | "warn" => "#F59E0B".into(),
        "red" | "error" | "danger" => "#EF4444".into(),
        "green" | "emerald" | "success" => "#10B981".into(),
        "violet" | "purple" => "#8B5CF6".into(),
        "blue" | "indigo" => "#3B82F6".into(),
        hex if hex.starts_with('#')
            && (hex.len() == 4 || hex.len() == 7)
            && hex[1..].bytes().all(|b| b.is_ascii_hexdigit()) =>
        {
            hex.to_owned()
        }
        _ => "#38BDF8".into(),
    }
}

pub fn clamp_ttl_ms(raw: Option<u64>) -> u64 {
    raw.unwrap_or(DEFAULT_OVERLAY_TTL_MS)
        .clamp(MIN_OVERLAY_TTL_MS, MAX_OVERLAY_TTL_MS)
}

/// Shows a pixel-exact click-through highlight box + optional pill label on the target display
/// without stealing keyboard focus.
pub fn show_highlight<R: Runtime>(
    app: &AppHandle<R>,
    rect: LogicalRect,
    display: DisplayGeometry,
    label: Option<String>,
    color: Option<&str>,
    ttl_ms: Option<u64>,
) -> Result<String> {
    let local = rect.to_display_local(&display);
    let id = format!("hl-{}", NEXT_ANNOTATION_ID.fetch_add(1, Ordering::Relaxed));
    let cmd = OverlayCommand::Highlight {
        id: id.clone(),
        rect: local,
        label: label.map(|s| s.trim().to_owned()).filter(|s| !s.is_empty()),
        color: sanitize_overlay_color(color),
        ttl_ms: clamp_ttl_ms(ttl_ms),
    };
    dispatch_to_overlay(app, display, cmd)?;
    Ok(id)
}

/// Shows a directional pointer/callout badge anchored cleanly outside `rect` without covering it.
pub fn show_callout<R: Runtime>(
    app: &AppHandle<R>,
    rect: LogicalRect,
    display: DisplayGeometry,
    text: String,
    color: Option<&str>,
    ttl_ms: Option<u64>,
) -> Result<String> {
    let local = rect.to_display_local(&display);
    let id = format!("co-{}", NEXT_ANNOTATION_ID.fetch_add(1, Ordering::Relaxed));
    let cmd = OverlayCommand::Callout {
        id: id.clone(),
        rect: local,
        text: text.trim().to_owned(),
        color: sanitize_overlay_color(color),
        ttl_ms: clamp_ttl_ms(ttl_ms),
    };
    dispatch_to_overlay(app, display, cmd)?;
    Ok(id)
}

/// Immediately clears all active overlay annotations and hides the overlay window.
pub fn clear_overlay<R: Runtime>(app: &AppHandle<R>) {
    let _ = app.emit_to(OVERLAY_LABEL, OVERLAY_EVENT, &OverlayCommand::Clear);
    let handle = app.clone();
    let _ = app.run_on_main_thread(move || {
        if let Some(w) = handle.get_webview_window(OVERLAY_LABEL) {
            #[cfg(target_os = "macos")]
            macos_panel::hide(&w);
            #[cfg(not(target_os = "macos"))]
            let _ = w.hide();
        }
    });
}

fn dispatch_to_overlay<R: Runtime>(
    app: &AppHandle<R>,
    display: DisplayGeometry,
    cmd: OverlayCommand,
) -> Result<()> {
    let handle = app.clone();
    let _ = app.run_on_main_thread(move || {
        if handle.get_webview_window(OVERLAY_LABEL).is_none() {
            if let Err(err) = create_overlay_window(&handle) {
                tracing::warn!(%err, "Failed to lazily create overlay window");
                return;
            }
        }
        if let Some(w) = handle.get_webview_window(OVERLAY_LABEL) {
            #[cfg(target_os = "macos")]
            macos_panel::align_and_show(&w, &display);
            #[cfg(not(target_os = "macos"))]
            {
                let _ = display;
                let _ = w.show();
            }
        }
    });
    app.emit_to(OVERLAY_LABEL, OVERLAY_EVENT, &cmd)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sanitizes_colors_and_clamps_ttl() {
        assert_eq!(sanitize_overlay_color(None), "#38BDF8");
        assert_eq!(sanitize_overlay_color(Some("amber")), "#F59E0B");
        assert_eq!(sanitize_overlay_color(Some("red")), "#EF4444");
        assert_eq!(sanitize_overlay_color(Some("#22d3ee")), "#22d3ee");
        assert_eq!(sanitize_overlay_color(Some("javascript:alert(1)")), "#38BDF8");

        assert_eq!(clamp_ttl_ms(None), DEFAULT_OVERLAY_TTL_MS);
        assert_eq!(clamp_ttl_ms(Some(100)), MIN_OVERLAY_TTL_MS);
        assert_eq!(clamp_ttl_ms(Some(999_999)), MAX_OVERLAY_TTL_MS);
    }
}
