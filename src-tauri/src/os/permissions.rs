//! Live macOS TCC permission checks & native prompts (cleanly stubbed on non-macOS).

use anyhow::{bail, Result};
use serde::{Deserialize, Serialize};

pub const PRIVACY_MICROPHONE_URL: &str =
    "x-apple.systempreferences:com.apple.preference.security?Privacy_Microphone";
pub const PRIVACY_ACCESSIBILITY_URL: &str =
    "x-apple.systempreferences:com.apple.preference.security?Privacy_Accessibility";
pub const PRIVACY_SCREEN_CAPTURE_URL: &str =
    "x-apple.systempreferences:com.apple.preference.security?Privacy_ScreenCapture";

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum MicStatus {
    Granted,
    NotDetermined,
    Denied,
    Restricted,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
pub struct PermissionsSnapshot {
    pub microphone: MicStatus,
    pub accessibility: bool,
    pub screen_recording: bool,
}

pub fn check_permissions() -> PermissionsSnapshot {
    #[cfg(target_os = "macos")]
    {
        macos_impl::check_permissions()
    }
    #[cfg(not(target_os = "macos"))]
    {
        PermissionsSnapshot {
            microphone: MicStatus::Granted,
            accessibility: true,
            screen_recording: true,
        }
    }
}

pub fn request_permission(kind: &str) -> Result<PermissionsSnapshot> {
    match kind {
        "microphone" | "accessibility" | "screen_recording" => {}
        other => bail!("Unknown permission kind: {other}"),
    }
    #[cfg(target_os = "macos")]
    {
        macos_impl::request_permission(kind)
    }
    #[cfg(not(target_os = "macos"))]
    {
        Ok(check_permissions())
    }
}

/// Triggers the native macOS Screen Recording registration prompt at most once per app session
/// (without forcibly opening System Settings).
pub fn prompt_screen_recording_once() {
    #[cfg(target_os = "macos")]
    {
        macos_impl::prompt_screen_recording_once();
    }
}

#[cfg(target_os = "macos")]
mod macos_impl {
    use super::*;
    use block2::RcBlock;
    use objc2::msg_send;
    use objc2::runtime::{AnyClass, Bool};
    use objc2_foundation::NSString;
    use std::ffi::c_void;
    use std::ptr;

    type CFTypeRef = *const c_void;
    type CFStringRef = *const c_void;
    type CFDictionaryRef = *const c_void;

    #[link(name = "AVFoundation", kind = "framework")]
    extern "C" {}

    #[link(name = "CoreFoundation", kind = "framework")]
    extern "C" {
        static kCFBooleanTrue: CFTypeRef;
        static kCFTypeDictionaryKeyCallBacks: c_void;
        static kCFTypeDictionaryValueCallBacks: c_void;
        fn CFDictionaryCreate(
            allocator: CFTypeRef,
            keys: *const CFTypeRef,
            values: *const CFTypeRef,
            num_values: isize,
            key_callbacks: *const c_void,
            value_callbacks: *const c_void,
        ) -> CFDictionaryRef;
        fn CFRelease(cf: CFTypeRef);
    }

    #[link(name = "CoreGraphics", kind = "framework")]
    extern "C" {
        fn CGPreflightScreenCaptureAccess() -> bool;
        fn CGRequestScreenCaptureAccess() -> bool;
    }

    #[link(name = "ApplicationServices", kind = "framework")]
    extern "C" {
        static kAXTrustedCheckOptionPrompt: CFStringRef;
        fn AXIsProcessTrusted() -> bool;
        fn AXIsProcessTrustedWithOptions(options: CFDictionaryRef) -> bool;
    }

    fn mic_status() -> MicStatus {
        let Some(cls) = AnyClass::get(c"AVCaptureDevice") else {
            return MicStatus::NotDetermined;
        };
        let media = NSString::from_str("soun");
        // AVAuthorizationStatus: 0 = NotDetermined, 1 = Restricted, 2 = Denied, 3 = Authorized
        let status: isize =
            unsafe { msg_send![cls, authorizationStatusForMediaType: &*media] };
        match status {
            3 => MicStatus::Granted,
            1 => MicStatus::Restricted,
            2 => MicStatus::Denied,
            _ => MicStatus::NotDetermined,
        }
    }

    fn request_mic() {
        let current = mic_status();
        match current {
            MicStatus::Granted => {}
            MicStatus::Denied | MicStatus::Restricted => {
                let _ = open::that_detached(PRIVACY_MICROPHONE_URL);
            }
            MicStatus::NotDetermined => {
                let Some(cls) = AnyClass::get(c"AVCaptureDevice") else {
                    let _ = open::that_detached(PRIVACY_MICROPHONE_URL);
                    return;
                };
                let media = NSString::from_str("soun");
                let handler = RcBlock::new(|_granted: Bool| {});
                unsafe {
                    let _: () = msg_send![
                        cls,
                        requestAccessForMediaType: &*media,
                        completionHandler: RcBlock::as_ptr(&handler)
                    ];
                }
            }
        }
    }

    fn request_accessibility() {
        unsafe {
            let keys = [kAXTrustedCheckOptionPrompt as CFTypeRef];
            let values = [kCFBooleanTrue];
            let dict = CFDictionaryCreate(
                ptr::null(),
                keys.as_ptr(),
                values.as_ptr(),
                1,
                &kCFTypeDictionaryKeyCallBacks as *const c_void,
                &kCFTypeDictionaryValueCallBacks as *const c_void,
            );
            if !dict.is_null() {
                let _ = AXIsProcessTrustedWithOptions(dict);
                CFRelease(dict);
            }
        }
        let _ = open::that_detached(PRIVACY_ACCESSIBILITY_URL);
    }

    fn request_screen_recording() {
        unsafe {
            let _ = CGRequestScreenCaptureAccess();
        }
        let _ = open::that_detached(PRIVACY_SCREEN_CAPTURE_URL);
    }

    pub fn prompt_screen_recording_once() {
        use std::sync::atomic::{AtomicBool, Ordering};
        static PROMPTED: AtomicBool = AtomicBool::new(false);
        if !PROMPTED.swap(true, Ordering::AcqRel) {
            unsafe {
                let _ = CGRequestScreenCaptureAccess();
            }
        }
    }

    pub fn check_permissions() -> PermissionsSnapshot {
        PermissionsSnapshot {
            microphone: mic_status(),
            accessibility: unsafe { AXIsProcessTrusted() },
            screen_recording: unsafe { CGPreflightScreenCaptureAccess() },
        }
    }

    pub fn request_permission(kind: &str) -> Result<PermissionsSnapshot> {
        match kind {
            "microphone" => request_mic(),
            "accessibility" => request_accessibility(),
            "screen_recording" => request_screen_recording(),
            other => bail!("Unknown permission kind: {other}"),
        }
        Ok(check_permissions())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_unknown_permission_kind() {
        assert!(request_permission("camera").is_err());
    }

    #[test]
    fn serializes_permissions_snapshot_with_snake_case_mic_status() {
        let snap = PermissionsSnapshot {
            microphone: MicStatus::NotDetermined,
            accessibility: false,
            screen_recording: true,
        };
        let val = serde_json::to_value(snap).unwrap();
        assert_eq!(val["microphone"], "not_determined");
        assert_eq!(val["accessibility"], false);
        assert_eq!(val["screen_recording"], true);
    }
}
