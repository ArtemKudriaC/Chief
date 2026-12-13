//! macOS: NSPanel (non-activating, floating, all Spaces, fullscreen auxiliary)
//! + NSVisualEffectView vibrancy.

use tauri::{Manager, Runtime, WebviewWindow};
use tauri_nspanel::{
    objc2_app_kit::NSWindowStyleMask, tauri_panel, CollectionBehavior, ManagerExt, PanelLevel,
    WebviewWindowExt,
};
use window_vibrancy::{apply_vibrancy, NSVisualEffectMaterial, NSVisualEffectState};

use super::{WindowOverlay, HUD_RADIUS};

tauri_panel! {
    panel!(ChiefPanel {
        config: {
            // Never key: clicks reach the webview (accept_first_mouse) but the
            // user's IDE / browser keeps keyboard focus.
            can_become_key_window: false,
            can_become_main_window: false,
            is_floating_panel: true,
            hides_on_deactivate: false
        }
    })
}

pub struct MacOs;

impl WindowOverlay for MacOs {
    fn make_overlay<R: Runtime>(&self, window: &WebviewWindow<R>) -> anyhow::Result<()> {
        apply_vibrancy(window, NSVisualEffectMaterial::HudWindow, Some(NSVisualEffectState::Active), Some(HUD_RADIUS))
            .map_err(|e| anyhow::anyhow!("vibrancy: {e}"))?;

        let panel = window.to_panel::<ChiefPanel<R>>()?;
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
            .map_err(|e| anyhow::anyhow!("style mask: {e}"))?;
        panel.set_has_shadow(true);
        panel.set_hides_on_deactivate(false);
        panel.set_works_when_modal(true);
        Ok(())
    }

    fn show<R: Runtime>(&self, window: &WebviewWindow<R>) {
        match window.app_handle().get_webview_panel(window.label()) {
            // orderFrontRegardless: visible without activating Chief.
            Ok(p) => p.order_front_regardless(),
            Err(_) => {
                let _ = window.show();
            }
        }
    }

    fn hide<R: Runtime>(&self, window: &WebviewWindow<R>) {
        match window.app_handle().get_webview_panel(window.label()) {
            Ok(p) => p.hide(),
            Err(_) => {
                let _ = window.hide();
            }
        }
    }

    fn is_visible<R: Runtime>(&self, window: &WebviewWindow<R>) -> bool {
        window
            .app_handle()
            .get_webview_panel(window.label())
            .map(|p| p.is_visible())
            .unwrap_or_else(|_| window.is_visible().unwrap_or(false))
    }
}
