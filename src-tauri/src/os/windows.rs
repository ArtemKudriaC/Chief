//! Windows (stub): Mica/Acrylic backdrop. TODO: set WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW
//! via `windows-sys` on the HWND so the HUD never steals focus.

use tauri::{Runtime, WebviewWindow};

use super::WindowOverlay;

pub struct Windows;

impl WindowOverlay for Windows {
    fn make_overlay<R: Runtime>(&self, window: &WebviewWindow<R>) -> anyhow::Result<()> {
        if window_vibrancy::apply_mica(window, Some(true)).is_err() {
            let _ = window_vibrancy::apply_acrylic(window, Some((18, 18, 22, 160)));
        }
        let _ = window.set_always_on_top(true);
        let _ = window.set_skip_taskbar(true);
        Ok(())
    }

    fn show<R: Runtime>(&self, window: &WebviewWindow<R>) {
        let _ = window.show();
    }

    fn hide<R: Runtime>(&self, window: &WebviewWindow<R>) {
        let _ = window.hide();
    }
}
