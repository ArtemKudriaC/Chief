//! OS abstraction. Everything platform-specific sits behind these traits;
//! `current()` returns the implementation for the compile target.

use tauri::{Runtime, WebviewWindow};

pub mod desktop;

#[cfg(target_os = "linux")]
mod linux;
#[cfg(target_os = "macos")]
mod macos;
#[cfg(target_os = "windows")]
mod windows;

pub const NS_WINDOW_SHARING_NONE: usize = 0;

pub fn excluded_from_capture(label: &str) -> bool {
    label == crate::hud::HUD_LABEL
        || label == overlay::OVERLAY_LABEL
        || label == confirm_panel::CONFIRM_LABEL
}

#[cfg(test)]
mod capture_tests {
    #[test]
    fn hud_and_overlay_are_excluded_from_capture_but_settings_is_not() {
        assert_eq!(super::NS_WINDOW_SHARING_NONE, 0, "AppKit NSWindowSharingNone");
        assert!(super::excluded_from_capture(crate::hud::HUD_LABEL));
        assert!(super::excluded_from_capture(super::overlay::OVERLAY_LABEL));
        assert!(super::excluded_from_capture(super::confirm_panel::CONFIRM_LABEL));
        assert!(!super::excluded_from_capture("settings"));
        assert!(!super::excluded_from_capture("onboarding"));
    }
}

/// Turns a plain Tauri window into a floating, non-activating, translucent overlay.
pub trait WindowOverlay {
    fn make_overlay<R: Runtime>(&self, window: &WebviewWindow<R>) -> anyhow::Result<()>;
    /// Shows the overlay without taking keyboard focus from the frontmost app.
    fn show<R: Runtime>(&self, window: &WebviewWindow<R>);
    fn hide<R: Runtime>(&self, window: &WebviewWindow<R>);
    /// Allows the overlay to receive keyboard focus while inline text input is open.
    fn focus_input<R: Runtime>(&self, window: &WebviewWindow<R>) {
        self.show(window);
        let _ = window.set_focus();
    }
    /// Resigns keyboard focus so input returns immediately to the previous app.
    fn release_input<R: Runtime>(&self, _window: &WebviewWindow<R>) {}
    fn is_visible<R: Runtime>(&self, window: &WebviewWindow<R>) -> bool {
        window.is_visible().unwrap_or(false)
    }
}

/// Synthetic input for the CUA loop (Phase 2, backed by `enigo`).
pub trait InputControl {
    fn cursor_position(&self) -> anyhow::Result<(i32, i32)>;
}

#[cfg(target_os = "macos")]
pub fn current() -> macos::MacOs {
    macos::MacOs
}

#[cfg(target_os = "windows")]
pub fn current() -> windows::Windows {
    windows::Windows
}

#[cfg(target_os = "linux")]
pub fn current() -> linux::Linux {
    linux::Linux
}

#[cfg(target_os = "macos")]
pub use macos::{cue, microphone_transport};

#[cfg(not(target_os = "macos"))]
pub fn cue(_accept: bool) {}

pub mod ax;
pub mod confirm_panel;
pub mod context;
pub mod coords;
pub mod live_capture;
pub mod overlay;
pub mod permissions;
pub mod pointer_guard;
pub mod vision_ocr;

#[cfg(target_os = "macos")]
mod event_kit;

#[cfg(target_os = "macos")]
impl ax::AppAutomation for macos::MacOs {
    fn list_windows(&self) -> anyhow::Result<Vec<ax::WindowInfo>> {
        ax::macos_impl::list_windows()
    }

    fn inspect_app_ui(&self, app_name: &str, max_nodes: usize) -> anyhow::Result<ax::AxSnapshot> {
        ax::macos_impl::inspect_app_ui(app_name, max_nodes)
    }

    fn frontmost_app(&self) -> Option<(i32, String)> {
        ax::macos_impl::frontmost_app()
    }

    fn find_app_pid(&self, app_name: &str) -> anyhow::Result<(i32, String)> {
        ax::macos_impl::find_app_pid(app_name)
    }

    fn activate_pid(&self, pid: i32) -> anyhow::Result<()> {
        ax::macos_impl::activate_pid(pid)
    }

    fn on_screen_windows_ordered(&self) -> anyhow::Result<Vec<ax::WindowInfo>> {
        ax::macos_impl::on_screen_windows_ordered()
    }

    fn active_window_url(&self, pid: i32) -> Option<String> {
        ax::macos_impl::active_window_url(pid)
    }

    fn window_bounds_for_pid(&self, pid: i32) -> Option<ax::ScreenRect> {
        ax::macos_impl::window_bounds_for_pid(pid)
    }

    fn window_bounds_for_window_id(&self, window_id: u32) -> Option<ax::ScreenRect> {
        ax::macos_impl::window_bounds_for_window_id(window_id)
    }

    fn focused_element_for_pid(&self, pid: i32) -> Option<ax::FocusedElementInfo> {
        ax::macos_impl::focused_element_for_pid(pid)
    }

    fn active_chat_header_texts_for_pid(&self, pid: i32) -> Vec<String> {
        ax::macos_impl::active_chat_header_texts_for_pid(pid)
    }
}

#[cfg(target_os = "windows")]
impl ax::AppAutomation for windows::Windows {}

#[cfg(target_os = "linux")]
impl ax::AppAutomation for linux::Linux {}

#[cfg(target_os = "macos")]
impl context::NativeContext for macos::MacOs {
    fn events(
        &self,
        from: chrono::DateTime<chrono::Utc>,
        to: chrono::DateTime<chrono::Utc>,
    ) -> anyhow::Result<Vec<context::CalendarEvent>> {
        event_kit::events(from, to)
    }

    fn reminders(&self, include_completed: bool) -> anyhow::Result<Vec<context::Reminder>> {
        event_kit::reminders(include_completed)
    }
}

#[cfg(target_os = "windows")]
impl context::NativeContext for windows::Windows {}

#[cfg(target_os = "linux")]
impl context::NativeContext for linux::Linux {}
