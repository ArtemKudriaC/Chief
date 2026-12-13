//! Linux (stub): transparent, frameless, always-on-top window. Blur depends on
//! the compositor; CSS supplies a solid translucent fallback.

use tauri::{Runtime, WebviewWindow};

use super::WindowOverlay;

pub struct Linux;

impl WindowOverlay for Linux {
    fn make_overlay<R: Runtime>(&self, window: &WebviewWindow<R>) -> anyhow::Result<()> {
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
