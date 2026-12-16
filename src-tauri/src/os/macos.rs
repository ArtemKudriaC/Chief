//! macOS: NSPanel (non-activating, floating, all Spaces, fullscreen auxiliary)
//! + NSVisualEffectView vibrancy.

use tauri::{Manager, Runtime, WebviewWindow};
use tauri_nspanel::{
    objc2_app_kit::NSWindowStyleMask, tauri_panel, CollectionBehavior, ManagerExt, PanelLevel,
    WebviewWindowExt,
};
use super::WindowOverlay;

tauri_panel! {
    panel!(ChiefPanel {
        config: {
            // Non-activating floating panel: becomes key only when inline text
            // input is explicitly focused, and resigns key immediately on submit/Esc.
            can_become_key_window: true,
            can_become_main_window: false,
            is_floating_panel: true,
            hides_on_deactivate: false
        }
    })
}

fn apply_panel_visibility<R: Runtime>(window: &WebviewWindow<R>) {
    use objc2::msg_send;
    use objc2::runtime::{AnyObject, Bool};
    if let Ok(ns_win) = window.ns_window() {
        let obj = ns_win as *mut AnyObject;
        if !obj.is_null() {
            unsafe {
                let _: () = msg_send![obj, setHidesOnDeactivate: Bool::NO];
                let _: () = msg_send![obj, setLevel: 25_i64];
                let _: () = msg_send![obj, setCollectionBehavior: 1_usize | (1 << 4) | (1 << 6) | (1 << 8)];
            }
        }
    }
    exclude_from_capture(window);
}

fn exclude_from_capture<R: Runtime>(window: &WebviewWindow<R>) {
    use objc2::msg_send;
    use objc2::runtime::AnyObject;
    if !super::excluded_from_capture(window.label()) {
        return;
    }
    if let Ok(ns_win) = window.ns_window() {
        let obj = ns_win as *mut AnyObject;
        if !obj.is_null() {
            unsafe {
                let _: () = msg_send![obj, setSharingType: super::NS_WINDOW_SHARING_NONE];
            }
        }
    }
}

pub struct MacOs;

impl WindowOverlay for MacOs {
    fn make_overlay<R: Runtime>(&self, window: &WebviewWindow<R>) -> anyhow::Result<()> {
        let panel = window.to_panel::<ChiefPanel<R>>()?;
        panel.set_level(PanelLevel::Status.value());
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
        panel.set_has_shadow(false);
        panel.set_becomes_key_only_if_needed(true);
        panel.set_hides_on_deactivate(false);
        panel.set_works_when_modal(true);
        apply_panel_visibility(window);
        Ok(())
    }

    fn show<R: Runtime>(&self, window: &WebviewWindow<R>) {
        apply_panel_visibility(window);
        if let Ok(panel) = window.app_handle().get_webview_panel(window.label()) {
            panel.order_front_regardless();
        }
    }

    fn focus_input<R: Runtime>(&self, window: &WebviewWindow<R>) {
        if let Ok(panel) = window.app_handle().get_webview_panel(window.label()) {
            panel.show_and_make_key();
        }
    }

    fn release_input<R: Runtime>(&self, window: &WebviewWindow<R>) {
        if let Ok(panel) = window.app_handle().get_webview_panel(window.label()) {
            panel.resign_key_window();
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

/// Returns suitability and whether this device is built in. CPAL's CoreAudio
/// description does not expose a physical transport, so resolve its public UID.
pub fn microphone_transport(device: &cpal::Device) -> (bool, bool) {
    use cpal::traits::DeviceTrait;
    use objc2_core_audio::{
        AudioObjectGetPropertyData, AudioObjectPropertyAddress, kAudioDevicePropertyTransportType,
        kAudioDeviceTransportTypeBuiltIn, kAudioDeviceTransportTypeFireWire,
        kAudioDeviceTransportTypePCI, kAudioDeviceTransportTypeThunderbolt,
        kAudioDeviceTransportTypeUSB, kAudioHardwarePropertyTranslateUIDToDevice,
        kAudioObjectPropertyElementMain, kAudioObjectPropertyScopeGlobal, kAudioObjectSystemObject,
    };
    use objc2_core_foundation::CFString;
    use std::{ffi::c_void, ptr::NonNull};

    let Ok(id) = device.id() else { return (false, false) };
    let uid = CFString::from_str(id.id());
    let uid_ref: *const CFString = &*uid;
    let mut audio_id = 0u32;
    let mut size = size_of::<u32>() as u32;
    let mut address = AudioObjectPropertyAddress {
        mSelector: kAudioHardwarePropertyTranslateUIDToDevice,
        mScope: kAudioObjectPropertyScopeGlobal,
        mElement: kAudioObjectPropertyElementMain,
    };

    // The translate property takes a CFStringRef qualifier and writes an AudioDeviceID.
    let status = unsafe {
        AudioObjectGetPropertyData(
            kAudioObjectSystemObject as u32,
            NonNull::from(&address),
            size_of::<*const CFString>() as u32,
            (&uid_ref as *const *const CFString).cast::<c_void>(),
            NonNull::from(&mut size),
            NonNull::from(&mut audio_id).cast(),
        )
    };
    if status != 0 || audio_id == 0 { return (false, false); }

    let mut transport = 0u32;
    address.mSelector = kAudioDevicePropertyTransportType;
    // The transport property writes a UInt32 for the resolved device.
    let status = unsafe {
        AudioObjectGetPropertyData(
            audio_id, NonNull::from(&address), 0, std::ptr::null(),
            NonNull::from(&mut size), NonNull::from(&mut transport).cast(),
        )
    };
    if status != 0 { return (false, false); }
    let built_in = transport == kAudioDeviceTransportTypeBuiltIn;
    let wired = [
        kAudioDeviceTransportTypeUSB, kAudioDeviceTransportTypePCI,
        kAudioDeviceTransportTypeThunderbolt, kAudioDeviceTransportTypeFireWire,
    ].contains(&transport);
    (built_in || wired, built_in)
}

pub fn cue(accept: bool) {
    let name = if accept { "Pop" } else { "Tink" };
    // Small native system cues. Tokio reaps the child without blocking capture.
    tauri::async_runtime::spawn(async move {
        let _ = tokio::process::Command::new("/usr/bin/afplay")
            .args(["-v", "0.25", &format!("/System/Library/Sounds/{name}.aiff")])
            .status().await;
    });
}
