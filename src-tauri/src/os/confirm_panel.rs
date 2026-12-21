//! Compact near-cursor confirmation popover panel (`ChiefConfirmPanel`).
//!
//! Pre-created hidden at startup so approval popups open right beside Chief's virtual cursor
//! with zero delay, clamped strictly within the active monitor's `visibleFrame`, accepting
//! button clicks, `Return` / `Esc` keys, and zero-delay voice confirmation.

use anyhow::Result;
use serde::Serialize;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, OnceLock};
use tauri::{AppHandle, Emitter, Manager, Runtime, WebviewUrl, WebviewWindow, WebviewWindowBuilder};

use crate::os::coords::{
    place_confirm_near_cursor, visible_frame_for_point, DisplayGeometry, LogicalPoint, LogicalRect,
};

pub const CONFIRM_LABEL: &str = "confirm";
pub const CONFIRM_EVENT: &str = "chief:confirm";
pub const CONFIRM_WIDTH: f64 = 312.0;
pub const CONFIRM_INITIAL_HEIGHT: f64 = 128.0;
pub const CONFIRM_MAX_HEIGHT: f64 = 260.0;

#[derive(Clone, Debug, Serialize)]
#[serde(tag = "action", rename_all = "snake_case")]
pub enum ConfirmPanelEvent {
    Show {
        id: String,
        title: String,
        summary: String,
        #[serde(skip_serializing_if = "Option::is_none")]
        detail: Option<String>,
        primary_label: String,
        primary_style: String,
        secondary_label: String,
        voice_listening: bool,
    },
    VoiceStatus {
        id: String,
        listening: bool,
        #[serde(skip_serializing_if = "Option::is_none")]
        hint: Option<String>,
    },
    Hide,
}

#[derive(Default)]
struct ConfirmPanelState {
    ready: AtomicBool,
    visible: AtomicBool,
    pending: Mutex<Option<ConfirmPanelEvent>>,
    last_anchor: Mutex<Option<(LogicalPoint, DisplayGeometry, LogicalRect)>>,
}

fn state() -> &'static ConfirmPanelState {
    static STATE: OnceLock<ConfirmPanelState> = OnceLock::new();
    STATE.get_or_init(ConfirmPanelState::default)
}

pub fn is_visible() -> bool {
    state().visible.load(Ordering::Acquire)
}

pub fn mark_ready<R: Runtime>(app: &AppHandle<R>) {
    let st = state();
    st.ready.store(true, Ordering::Release);
    let pending = st.pending.lock().unwrap_or_else(|e| e.into_inner()).take();
    if let Some(ev) = pending {
        let _ = app.emit_to(CONFIRM_LABEL, CONFIRM_EVENT, &ev);
    }
}

#[cfg(target_os = "macos")]
mod macos_panel {
    use super::*;
    use tauri_nspanel::{
        objc2_app_kit::NSWindowStyleMask, tauri_panel, CollectionBehavior, ManagerExt, PanelLevel,
        WebviewWindowExt,
    };

    tauri_panel! {
        panel!(ChiefConfirmPanel {
            config: {
                can_become_key_window: true,
                can_become_main_window: false,
                is_floating_panel: true,
                hides_on_deactivate: false
            }
        })
    }

    pub fn configure<R: Runtime>(window: &WebviewWindow<R>) -> Result<()> {
        let panel = window.to_panel::<ChiefConfirmPanel<R>>()?;
        panel.set_level(PanelLevel::Status.value() + 1);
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
            .map_err(|e| anyhow::anyhow!("confirm panel style mask: {e}"))?;
        panel.set_has_shadow(false);
        panel.set_becomes_key_only_if_needed(false);
        panel.set_hides_on_deactivate(false);
        panel.set_works_when_modal(true);
        if let Ok(ns_win) = window.ns_window() {
            let obj = ns_win as *mut AnyObject;
            if !obj.is_null() {
                unsafe {
                    let _: () = msg_send![obj, setOpaque: Bool::NO];
                    let _: () = msg_send![obj, setSharingType: crate::os::NS_WINDOW_SHARING_NONE];
                }
            }
        }
        Ok(())
    }

    pub fn set_frame_and_show<R: Runtime>(
        window: &WebviewWindow<R>,
        rect: LogicalRect,
        primary_height: f64,
        make_key: bool,
    ) {
        let ns_rect = rect.to_ns_rect(primary_height);
        if let Ok(ns_win) = window.ns_window() {
            let obj = ns_win as *mut AnyObject;
            if !obj.is_null() {
                let frame = NSRect::new(
                    NSPoint::new(ns_rect.x, ns_rect.y),
                    NSSize::new(ns_rect.width, ns_rect.height),
                );
                unsafe {
                    let _: () = msg_send![obj, setFrame: frame, display: Bool::YES];
                }
            }
        }
        if let Ok(panel) = window.app_handle().get_webview_panel(window.label()) {
            panel.set_level(PanelLevel::Status.value() + 1);
            if make_key {
                panel.show_and_make_key();
            } else {
                panel.order_front_regardless();
            }
        }
    }

    pub fn hide<R: Runtime>(window: &WebviewWindow<R>) {
        if let Ok(panel) = window.app_handle().get_webview_panel(window.label()) {
            panel.resign_key_window();
            panel.hide();
        } else {
            let _ = window.hide();
        }
    }
}

pub fn create_confirm_window<R: Runtime>(app: &AppHandle<R>) -> Result<()> {
    if app.get_webview_window(CONFIRM_LABEL).is_some() {
        return Ok(());
    }
    let window = WebviewWindowBuilder::new(
        app,
        CONFIRM_LABEL,
        WebviewUrl::App("confirm.html".into()),
    )
    .title("Chief Confirm")
    .inner_size(CONFIRM_WIDTH, CONFIRM_INITIAL_HEIGHT)
    .decorations(false)
    .transparent(true)
    .shadow(false)
    .resizable(false)
    .always_on_top(true)
    .skip_taskbar(true)
    .visible_on_all_workspaces(true)
    .accept_first_mouse(true)
    .focused(false)
    .visible(false)
    .build()?;

    #[cfg(target_os = "macos")]
    macos_panel::configure(&window)?;
    Ok(())
}

/// Immediately shows the compact confirmation popover directly beside `anchor` (with virtual
/// cursor aligned on `anchor`), clamped strictly inside the active monitor's `visibleFrame`.
pub fn show_confirm<R: Runtime>(
    app: &AppHandle<R>,
    event: ConfirmPanelEvent,
    anchor: LogicalPoint,
) {
    let _ = crate::os::overlay::show_cursor(app, anchor, false);
    let (display, visible_frame) = visible_frame_for_point(anchor);
    let placement = place_confirm_near_cursor(anchor, CONFIRM_WIDTH, CONFIRM_INITIAL_HEIGHT, visible_frame);
    let st = state();
    st.visible.store(true, Ordering::Release);
    *st.last_anchor.lock().unwrap_or_else(|e| e.into_inner()) = Some((anchor, display, visible_frame));
    if !st.ready.load(Ordering::Acquire) {
        *st.pending.lock().unwrap_or_else(|e| e.into_inner()) = Some(event.clone());
    }
    let _ = app.emit_to(CONFIRM_LABEL, CONFIRM_EVENT, &event);
    let handle = app.clone();
    let rect = placement.rect;
    let primary_h = display.primary_height;
    let _ = app.run_on_main_thread(move || {
        if handle.get_webview_window(CONFIRM_LABEL).is_none() {
            if let Err(err) = create_confirm_window(&handle) {
                tracing::warn!(%err, "Failed to lazily create confirm window");
                return;
            }
        }
        if let Some(w) = handle.get_webview_window(CONFIRM_LABEL) {
            #[cfg(target_os = "macos")]
            macos_panel::set_frame_and_show(&w, rect, primary_h, true);
            #[cfg(not(target_os = "macos"))]
            {
                let _ = (rect, primary_h);
                let _ = w.show();
            }
        }
    });
}

/// Re-clamps the visible confirm popover to its exact rendered height so detail previews never clip.
pub fn resize_confirm<R: Runtime>(app: &AppHandle<R>, height: f64) {
    if !is_visible() || !height.is_finite() {
        return;
    }
    let clamped_h = height.ceil().clamp(84.0, CONFIRM_MAX_HEIGHT);
    let saved = *state().last_anchor.lock().unwrap_or_else(|e| e.into_inner());
    let Some((anchor, display, visible_frame)) = saved else {
        return;
    };
    let placement = place_confirm_near_cursor(anchor, CONFIRM_WIDTH, clamped_h, visible_frame);
    let handle = app.clone();
    let rect = placement.rect;
    let primary_h = display.primary_height;
    let _ = app.run_on_main_thread(move || {
        if let Some(w) = handle.get_webview_window(CONFIRM_LABEL) {
            #[cfg(target_os = "macos")]
            macos_panel::set_frame_and_show(&w, rect, primary_h, false);
            #[cfg(not(target_os = "macos"))]
            {
                let _ = (rect, primary_h);
                let _ = w.set_size(tauri::LogicalSize::new(CONFIRM_WIDTH, clamped_h));
            }
        }
    });
}

pub fn update_status<R: Runtime>(app: &AppHandle<R>, id: &str, listening: bool, hint: Option<String>) {
    if !is_visible() {
        return;
    }
    let _ = app.emit_to(
        CONFIRM_LABEL,
        CONFIRM_EVENT,
        &ConfirmPanelEvent::VoiceStatus {
            id: id.to_owned(),
            listening,
            hint,
        },
    );
}

pub fn hide_confirm<R: Runtime>(app: &AppHandle<R>) {
    let st = state();
    st.visible.store(false, Ordering::Release);
    *st.pending.lock().unwrap_or_else(|e| e.into_inner()) = None;
    let _ = app.emit_to(CONFIRM_LABEL, CONFIRM_EVENT, &ConfirmPanelEvent::Hide);
    let handle = app.clone();
    let _ = app.run_on_main_thread(move || {
        if let Some(w) = handle.get_webview_window(CONFIRM_LABEL) {
            #[cfg(target_os = "macos")]
            macos_panel::hide(&w);
            #[cfg(not(target_os = "macos"))]
            let _ = w.hide();
        }
    });
}
