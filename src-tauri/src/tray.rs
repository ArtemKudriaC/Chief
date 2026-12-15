//! Menu-bar tray: template icon + today's spend as title, quick actions.

use tauri::menu::{Menu, MenuItem, PredefinedMenuItem};
use tauri::tray::TrayIconBuilder;
use tauri::{AppHandle, Manager, Wry};

use crate::state::AppState;

pub const TRAY_ID: &str = "chief";

pub struct TrayItems {
    status: MenuItem<Wry>,
    mic: MenuItem<Wry>,
    hud: MenuItem<Wry>,
}

pub fn build(app: &AppHandle) -> tauri::Result<()> {
    let status = MenuItem::with_id(app, "status", "Chief · Idle", false, None::<&str>)?;
    let hud = MenuItem::with_id(app, "hud", "Hide HUD", true, None::<&str>)?;
    let mic = MenuItem::with_id(app, "mic", "Mute Mic", true, None::<&str>)?;
    let samples = MenuItem::with_id(app, "samples", "Show Sample Cards", true, None::<&str>)?;
    let settings = MenuItem::with_id(app, "settings", "Settings...", true, Some("CmdOrCtrl+,"))?;
    let quit = MenuItem::with_id(app, "quit", "Quit Chief", true, Some("CmdOrCtrl+Q"))?;
    let sep = || PredefinedMenuItem::separator(app);
    let menu = Menu::with_items(app, &[&status, &sep()?, &hud, &mic, &samples, &sep()?, &settings, &quit])?;

    let icon = tauri::image::Image::from_bytes(include_bytes!("../icons/tray.png"))?;
    TrayIconBuilder::with_id(TRAY_ID)
        .icon_templated(icon)
        .title("0¢")
        .tooltip("Chief")
        .menu(&menu)
        .show_menu_on_left_click(true)
        .on_menu_event(|app, ev| match ev.id().as_ref() {
            "hud" => crate::toggle_hud(app),
            "mic" => crate::toggle_mic(app),
            "samples" => crate::push_samples(app),
            "settings" => {
                if let Err(error) = crate::settings::open(app) {
                    tracing::warn!(%error, "Cannot open Chief Settings");
                }
            }
            "quit" => app.exit(0),
            _ => {}
        })
        .build(app)?;

    app.manage(TrayItems { status, mic, hud });
    refresh(app);
    Ok(())
}

/// Re-renders tray title + menu labels from `AppState`. Safe from any thread:
/// the work is queued onto the main thread (AppKit requirement).
pub fn refresh(app: &AppHandle) {
    let h = app.clone();
    let _ = app.run_on_main_thread(move || refresh_now(&h));
}

fn refresh_now(app: &AppHandle) {
    let st = app.state::<AppState>();
    let cents = st.spend_today_cents();
    let mic_on = st.mic_enabled();
    let phase = st.phase();

    if let Some(tray) = app.tray_by_id(TRAY_ID) {
        let title = if mic_on { format_cents(cents) } else { format!("{} · muted", format_cents(cents)) };
        let _ = tray.set_title(Some(title));
        let _ = tray.set_tooltip(Some(format!("Chief · {} · today {}", phase.label(), format_cents(cents))));
    }
    if let Some(items) = app.try_state::<TrayItems>() {
        let _ = items.status.set_text(format!("Chief · {} · today {}", phase.label(), format_cents(cents)));
        let _ = items.mic.set_text(if mic_on { "Mute Mic" } else { "Unmute Mic" });
        let visible = crate::hud_visible(app);
        let _ = items.hud.set_text(if visible { "Hide HUD" } else { "Show HUD" });
    }
}

pub fn format_cents(cents: f64) -> String {
    if cents < 10.0 && cents.fract() != 0.0 {
        format!("{cents:.1}¢")
    } else {
        format!("{}¢", cents.round() as i64)
    }
}

#[cfg(test)]
mod tests {
    use super::format_cents;

    #[test]
    fn cents_formatting() {
        assert_eq!(format_cents(0.0), "0¢");
        assert_eq!(format_cents(3.25), "3.2¢");
        assert_eq!(format_cents(42.6), "43¢");
    }
}
