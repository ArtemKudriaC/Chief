use anyhow::{bail, Result};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::sync::Mutex;

pub const MAX_AX_OUTPUT_BYTES: usize = 16 * 1024;
pub const DEFAULT_MAX_NODES: usize = 160;
pub const MAX_NODES_CAP: usize = 200;
pub const ACCESSIBILITY_SETTINGS_URL: &str =
    "x-apple.systempreferences:com.apple.preference.security?Privacy_Accessibility";

#[derive(Debug)]
pub struct AccessibilityDenied {
    pub message: String,
}

impl std::fmt::Display for AccessibilityDenied {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for AccessibilityDenied {}

#[derive(Clone, Debug, Serialize, PartialEq, Eq)]
pub struct WindowInfo {
    pub app_name: String,
    pub pid: i32,
    pub window_id: u32,
    pub title: String,
    pub is_frontmost: bool,
}

#[derive(Clone, Debug, Serialize, PartialEq, Eq)]
pub struct AxNode {
    pub id: usize,
    pub role: String,
    pub label: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub value: Option<String>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub actions: Vec<String>,
}

#[derive(Clone, Debug, Serialize)]
pub struct AxSnapshot {
    pub app_name: String,
    pub pid: i32,
    pub nodes: Vec<AxNode>,
    pub truncated: bool,
}

#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum AxActionKind {
    Press,
    SetValue,
    Focus,
    Confirm,
}

#[derive(Clone, Debug, Serialize)]
pub struct AxActionResult {
    pub accepted: bool,
    pub detail: String,
}

/// Platform-agnostic background app inspection and interaction trait.
pub trait AppAutomation {
    fn list_windows(&self) -> Result<Vec<WindowInfo>> {
        bail!("Window inspection is available on macOS")
    }

    fn inspect_app_ui(&self, _app_name: &str, _max_nodes: usize) -> Result<AxSnapshot> {
        bail!("Background app UI inspection is available on macOS")
    }

    fn cached_node(&self, _app_name: &str, _element_id: usize) -> Option<AxNode> {
        None
    }

    fn ax_action(
        &self,
        _app_name: &str,
        _element_id: usize,
        _action: AxActionKind,
        _value: Option<&str>,
    ) -> Result<AxActionResult> {
        bail!("Background app actions are available on macOS")
    }

    fn frontmost_app(&self) -> Option<(i32, String)> {
        None
    }

    fn find_app_pid(&self, _app_name: &str) -> Result<(i32, String)> {
        bail!("App lookup is available on macOS")
    }

    fn activate_pid(&self, _pid: i32) -> Result<()> {
        bail!("App activation is available on macOS")
    }
}

/// Formats an `AxSnapshot` into a compact, token-efficient numbered list capped to `max_bytes`.
pub fn format_snapshot(snapshot: &AxSnapshot, max_bytes: usize) -> String {
    let mut out = format!(
        "App: {} (pid {})\n",
        snapshot.app_name, snapshot.pid
    );
    if snapshot.nodes.is_empty() {
        out.push_str(
            "(No accessible UI elements exposed in background. The app may use custom rendering such as Qt/Canvas — try capture_window or borrow_focus_read.)",
        );
        return out;
    }
    let marker = "\n...truncated";
    let budget = max_bytes.saturating_sub(marker.len());
    let mut cut = snapshot.truncated;
    for node in &snapshot.nodes {
        let mut line = format!("#{} [{}]", node.id, short_role(&node.role));
        if !node.label.is_empty() {
            line.push_str(&format!(" {:?}", truncate_chars(&node.label, 120)));
        }
        if let Some(val) = node.value.as_deref().filter(|v| !v.is_empty() && *v != node.label) {
            line.push_str(&format!(" value={:?}", truncate_chars(val, 140)));
        }
        line.push('\n');
        if out.len() + line.len() > budget {
            cut = true;
            break;
        }
        out.push_str(&line);
    }
    if cut {
        out.push_str(marker);
    }
    out
}

pub fn short_role(role: &str) -> &str {
    role.strip_prefix("AX").unwrap_or(role)
}

/// Returns `true` when an AX element looks destructive or commits an external action
/// (e.g., Send, Delete, Submit, Pay) and should require user confirmation.
pub fn is_destructive_ax_element(node: &AxNode, action: AxActionKind) -> bool {
    if matches!(action, AxActionKind::Focus) {
        return false;
    }
    let combined = format!(
        "{} {}",
        node.label.to_lowercase(),
        node.value.as_deref().unwrap_or("").to_lowercase()
    );
    if matches!(action, AxActionKind::Confirm) {
        let is_search = node.role == "AXSearchField"
            || combined.contains("search")
            || combined.contains("find")
            || combined.contains("поиск");
        return !is_search;
    }
    const DANGEROUS: &[&str] = &[
        "send",
        "delete",
        "remove",
        "trash",
        "erase",
        "submit",
        "pay",
        "purchase",
        "buy",
        "checkout",
        "order",
        "transfer",
        "confirm",
        "publish",
        "post",
        "merge",
        "deploy",
        "отправить",
        "удалить",
        "очистить",
        "оплатить",
        "купить",
        "подтвердить",
        "опубликовать",
    ];
    for word in combined.split(|c: char| !c.is_alphanumeric()) {
        if !word.is_empty() && DANGEROUS.contains(&word) {
            return true;
        }
    }
    false
}

fn truncate_chars(s: &str, max: usize) -> String {
    let trimmed = s.split_whitespace().collect::<Vec<_>>().join(" ");
    if trimmed.chars().count() <= max {
        trimmed
    } else {
        let mut out: String = trimmed.chars().take(max.saturating_sub(1)).collect();
        out.push('…');
        out
    }
}

#[cfg(target_os = "macos")]
pub mod macos_impl {
    use super::*;
    use anyhow::Context;
    use objc2::runtime::AnyObject;
    use objc2::{class, msg_send};
    use objc2_foundation::{NSArray, NSString};
    use std::collections::VecDeque;
    use std::ffi::c_void;
    use std::ptr;
    use std::sync::{
        atomic::{AtomicBool, Ordering},
        OnceLock,
    };

    static AX_PROMPTED: AtomicBool = AtomicBool::new(false);

    type CFTypeRef = *const c_void;
    type CFStringRef = *const c_void;
    type CFArrayRef = *const c_void;
    type CFDictionaryRef = *const c_void;

    const K_CF_STRING_ENCODING_UTF8: u32 = 0x0800_0100;
    const K_CF_NUMBER_SINT32_TYPE: isize = 3;
    const K_CF_NUMBER_FLOAT64_TYPE: isize = 6;
    const K_CG_WINDOW_LIST_OPTION_ON_SCREEN_ONLY: u32 = 1 << 0;
    const K_CG_WINDOW_LIST_EXCLUDE_DESKTOP_ELEMENTS: u32 = 1 << 4;
    const K_AX_ERROR_SUCCESS: i32 = 0;

    #[link(name = "CoreFoundation", kind = "framework")]
    extern "C" {
        static kCFBooleanTrue: CFTypeRef;
        static kCFTypeDictionaryKeyCallBacks: c_void;
        static kCFTypeDictionaryValueCallBacks: c_void;
        fn CFRetain(cf: CFTypeRef) -> CFTypeRef;
        fn CFRelease(cf: CFTypeRef);
        fn CFGetTypeID(cf: CFTypeRef) -> usize;
        fn CFStringGetTypeID() -> usize;
        fn CFArrayGetTypeID() -> usize;
        fn CFNumberGetTypeID() -> usize;
        fn CFDictionaryGetTypeID() -> usize;
        fn CFDictionaryCreate(
            allocator: *const c_void,
            keys: *const CFTypeRef,
            values: *const CFTypeRef,
            num_values: isize,
            key_callbacks: *const c_void,
            value_callbacks: *const c_void,
        ) -> CFDictionaryRef;
        fn CFStringCreateWithBytes(
            alloc: *const c_void,
            bytes: *const u8,
            num_bytes: isize,
            encoding: u32,
            is_external_representation: bool,
        ) -> CFStringRef;
        fn CFStringGetLength(the_string: CFStringRef) -> isize;
        fn CFStringGetMaximumSizeForEncoding(length: isize, encoding: u32) -> isize;
        fn CFStringGetCString(
            the_string: CFStringRef,
            buffer: *mut u8,
            buffer_size: isize,
            encoding: u32,
        ) -> bool;
        fn CFArrayGetCount(the_array: CFArrayRef) -> isize;
        fn CFArrayGetValueAtIndex(the_array: CFArrayRef, idx: isize) -> CFTypeRef;
        fn CFDictionaryGetValue(the_dict: CFDictionaryRef, key: CFTypeRef) -> CFTypeRef;
        fn CFNumberGetValue(
            number: CFTypeRef,
            the_type: isize,
            value_ptr: *mut c_void,
        ) -> bool;
    }

    #[link(name = "CoreGraphics", kind = "framework")]
    extern "C" {
        fn CGWindowListCopyWindowInfo(option: u32, relative_to_window: u32) -> CFArrayRef;
    }

    #[link(name = "ApplicationServices", kind = "framework")]
    extern "C" {
        static kAXTrustedCheckOptionPrompt: CFStringRef;
        fn AXIsProcessTrusted() -> bool;
        fn AXIsProcessTrustedWithOptions(options: CFDictionaryRef) -> bool;
        fn AXUIElementGetTypeID() -> usize;
        fn AXUIElementCreateApplication(pid: i32) -> CFTypeRef;
        fn AXUIElementCopyAttributeValue(
            element: CFTypeRef,
            attribute: CFStringRef,
            value: *mut CFTypeRef,
        ) -> i32;
        fn AXUIElementSetAttributeValue(
            element: CFTypeRef,
            attribute: CFStringRef,
            value: CFTypeRef,
        ) -> i32;
        fn AXUIElementPerformAction(element: CFTypeRef, action: CFStringRef) -> i32;
        fn AXUIElementCopyActionNames(element: CFTypeRef, names: *mut CFTypeRef) -> i32;
        fn AXUIElementSetMessagingTimeout(element: CFTypeRef, timeout_in_seconds: f32) -> i32;
    }

    /// Owned CoreFoundation / AXUIElement reference released automatically on drop.
    struct CfRef(CFTypeRef);

    unsafe impl Send for CfRef {}

    impl CfRef {
        unsafe fn wrap_owned(ptr: CFTypeRef) -> Option<Self> {
            if ptr.is_null() {
                None
            } else {
                Some(Self(ptr))
            }
        }

        unsafe fn retain(ptr: CFTypeRef) -> Option<Self> {
            if ptr.is_null() {
                None
            } else {
                CFRetain(ptr);
                Some(Self(ptr))
            }
        }

        fn as_ptr(&self) -> CFTypeRef {
            self.0
        }
    }

    impl Drop for CfRef {
        fn drop(&mut self) {
            unsafe {
                CFRelease(self.0);
            }
        }
    }

    fn cf_str(text: &str) -> CfRef {
        unsafe {
            let ptr = CFStringCreateWithBytes(
                ptr::null(),
                text.as_ptr(),
                text.len() as isize,
                K_CF_STRING_ENCODING_UTF8,
                false,
            );
            CfRef(ptr)
        }
    }

    unsafe fn cf_to_string(ptr: CFTypeRef) -> Option<String> {
        if ptr.is_null() || CFGetTypeID(ptr) != CFStringGetTypeID() {
            return None;
        }
        let len = CFStringGetLength(ptr);
        if len == 0 {
            return Some(String::new());
        }
        let max_bytes = CFStringGetMaximumSizeForEncoding(len, K_CF_STRING_ENCODING_UTF8) + 1;
        if max_bytes <= 0 || max_bytes > 1024 * 1024 {
            return None;
        }
        let mut buf = vec![0u8; max_bytes as usize];
        if CFStringGetCString(ptr, buf.as_mut_ptr(), max_bytes, K_CF_STRING_ENCODING_UTF8) {
            let nul = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
            buf.truncate(nul);
            Some(String::from_utf8_lossy(&buf).into_owned())
        } else {
            None
        }
    }

    unsafe fn cf_to_i32(ptr: CFTypeRef) -> Option<i32> {
        if ptr.is_null() || CFGetTypeID(ptr) != CFNumberGetTypeID() {
            return None;
        }
        let mut val: i32 = 0;
        if CFNumberGetValue(ptr, K_CF_NUMBER_SINT32_TYPE, (&mut val as *mut i32).cast()) {
            Some(val)
        } else {
            None
        }
    }

    unsafe fn cf_to_f64(ptr: CFTypeRef) -> Option<f64> {
        if ptr.is_null() || CFGetTypeID(ptr) != CFNumberGetTypeID() {
            return None;
        }
        let mut val: f64 = 0.0;
        if CFNumberGetValue(ptr, K_CF_NUMBER_FLOAT64_TYPE, (&mut val as *mut f64).cast()) {
            Some(val)
        } else {
            None
        }
    }

    unsafe fn dict_val(dict: CFDictionaryRef, key: &str) -> CFTypeRef {
        let k = cf_str(key);
        CFDictionaryGetValue(dict, k.as_ptr())
    }

    unsafe fn ax_copy_attr(el: CFTypeRef, attr: &str) -> Option<CfRef> {
        let key = cf_str(attr);
        let mut out: CFTypeRef = ptr::null();
        let err = AXUIElementCopyAttributeValue(el, key.as_ptr(), &mut out);
        if err == K_AX_ERROR_SUCCESS {
            CfRef::wrap_owned(out)
        } else {
            None
        }
    }

    unsafe fn ax_string_attr(el: CFTypeRef, attr: &str) -> Option<String> {
        let val = ax_copy_attr(el, attr)?;
        cf_to_string(val.as_ptr()).filter(|s| !s.trim().is_empty())
    }

    unsafe fn ax_actions(el: CFTypeRef) -> Vec<String> {
        let mut out: CFTypeRef = ptr::null();
        if AXUIElementCopyActionNames(el, &mut out) != K_AX_ERROR_SUCCESS {
            return Vec::new();
        }
        let Some(arr) = CfRef::wrap_owned(out) else {
            return Vec::new();
        };
        if CFGetTypeID(arr.as_ptr()) != CFArrayGetTypeID() {
            return Vec::new();
        }
        let count = CFArrayGetCount(arr.as_ptr());
        let mut result = Vec::new();
        for i in 0..count {
            if let Some(name) = cf_to_string(CFArrayGetValueAtIndex(arr.as_ptr(), i)) {
                result.push(name);
            }
        }
        result
    }

    struct CachedApp {
        app_name: String,
        elements: HashMap<usize, (AxNode, CfRef)>,
    }

    fn cache() -> &'static Mutex<HashMap<i32, CachedApp>> {
        static CACHE: OnceLock<Mutex<HashMap<i32, CachedApp>>> = OnceLock::new();
        CACHE.get_or_init(|| Mutex::new(HashMap::new()))
    }

    pub fn frontmost_app() -> Option<(i32, String)> {
        objc2::rc::autoreleasepool(|_| unsafe {
            let ws: *mut AnyObject = msg_send![class!(NSWorkspace), sharedWorkspace];
            if ws.is_null() {
                return None;
            }
            let app: *mut AnyObject = msg_send![ws, frontmostApplication];
            if app.is_null() {
                return None;
            }
            let pid: i32 = msg_send![app, processIdentifier];
            let name: *mut NSString = msg_send![app, localizedName];
            let name_str = if name.is_null() {
                String::new()
            } else {
                (&*name).to_string()
            };
            Some((pid, name_str))
        })
    }

    pub fn activate_pid(pid: i32) -> Result<()> {
        objc2::rc::autoreleasepool(|_| unsafe {
            let app: *mut AnyObject = msg_send![
                class!(NSRunningApplication),
                runningApplicationWithProcessIdentifier: pid
            ];
            if app.is_null() {
                bail!("No running application with pid {pid}");
            }
            // NSApplicationActivateIgnoringOtherApps = 1 << 1
            let ok: bool = msg_send![app, activateWithOptions: 2usize];
            if !ok {
                bail!("macOS refused to activate pid {pid}");
            }
            Ok(())
        })
    }

    pub fn list_windows() -> Result<Vec<WindowInfo>> {
        let front_pid = frontmost_app().map(|(pid, _)| pid).unwrap_or(-1);
        let self_pid = std::process::id() as i32;
        unsafe {
            let raw = CGWindowListCopyWindowInfo(
                K_CG_WINDOW_LIST_OPTION_ON_SCREEN_ONLY | K_CG_WINDOW_LIST_EXCLUDE_DESKTOP_ELEMENTS,
                0,
            );
            let Some(arr) = CfRef::wrap_owned(raw) else {
                return Ok(Vec::new());
            };
            let count = CFArrayGetCount(arr.as_ptr());
            let mut windows = Vec::new();
            for i in 0..count {
                let dict = CFArrayGetValueAtIndex(arr.as_ptr(), i);
                if dict.is_null() || CFGetTypeID(dict) != CFDictionaryGetTypeID() {
                    continue;
                }
                let layer = cf_to_i32(dict_val(dict, "kCGWindowLayer")).unwrap_or(-1);
                if layer != 0 {
                    continue;
                }
                let pid = cf_to_i32(dict_val(dict, "kCGWindowOwnerPID")).unwrap_or(0);
                if pid <= 0 || pid == self_pid {
                    continue;
                }
                let Some(app_name) = cf_to_string(dict_val(dict, "kCGWindowOwnerName")) else {
                    continue;
                };
                if app_name.is_empty() {
                    continue;
                }
                let window_id = cf_to_i32(dict_val(dict, "kCGWindowNumber")).unwrap_or(0) as u32;
                if window_id == 0 {
                    continue;
                }
                let bounds = dict_val(dict, "kCGWindowBounds");
                if !bounds.is_null() && CFGetTypeID(bounds) == CFDictionaryGetTypeID() {
                    let w = cf_to_f64(dict_val(bounds, "Width")).unwrap_or(0.0);
                    let h = cf_to_f64(dict_val(bounds, "Height")).unwrap_or(0.0);
                    if w < 50.0 || h < 50.0 {
                        continue;
                    }
                }
                let title = cf_to_string(dict_val(dict, "kCGWindowName")).unwrap_or_default();
                windows.push(WindowInfo {
                    app_name,
                    pid,
                    window_id,
                    title,
                    is_frontmost: pid == front_pid,
                });
            }
            Ok(windows)
        }
    }

    pub fn find_app_pid(app_name: &str) -> Result<(i32, String)> {
        let needle = app_name.trim().to_lowercase();
        if needle.is_empty() {
            bail!("Provide an application name");
        }
        // Prefer visible windows first so we pick the exact GUI process.
        if let Ok(windows) = list_windows() {
            if let Some(w) = windows
                .iter()
                .find(|w| w.app_name.to_lowercase() == needle)
                .or_else(|| {
                    windows
                        .iter()
                        .find(|w| w.app_name.to_lowercase().contains(&needle))
                })
            {
                return Ok((w.pid, w.app_name.clone()));
            }
        }
        // Fall back to NSWorkspace runningApplications (e.g., app on another Space or minimized).
        let found = objc2::rc::autoreleasepool(|_| unsafe {
            let ws: *mut AnyObject = msg_send![class!(NSWorkspace), sharedWorkspace];
            if ws.is_null() {
                return None;
            }
            let apps: *mut NSArray<AnyObject> = msg_send![ws, runningApplications];
            if apps.is_null() {
                return None;
            }
            let mut partial = None;
            for app in (&*apps).iter() {
                let name: *mut NSString = msg_send![&*app, localizedName];
                if name.is_null() {
                    continue;
                }
                let name_str = (&*name).to_string();
                let pid: i32 = msg_send![&*app, processIdentifier];
                if name_str.to_lowercase() == needle {
                    return Some((pid, name_str));
                }
                if partial.is_none() && name_str.to_lowercase().contains(&needle) {
                    partial = Some((pid, name_str));
                }
            }
            partial
        });
        found.with_context(|| format!("Application “{app_name}” is not running"))
    }

    fn host_app_hint() -> String {
        let exe = std::env::current_exe()
            .ok()
            .map(|p| p.display().to_string())
            .unwrap_or_default();
        if exe.contains("Chief.app/Contents/MacOS/") {
            return "Chief.app".into();
        }
        if let Ok(term) = std::env::var("TERM_PROGRAM") {
            let trimmed = term.trim();
            if !trimmed.is_empty() {
                return format!("your terminal/IDE ({trimmed}) or Chief.app");
            }
        }
        if std::env::var_os("TERM").is_some() {
            return "your terminal/IDE host app or Chief.app".into();
        }
        "Chief.app".into()
    }

    fn ensure_accessibility_trusted() -> Result<()> {
        unsafe {
            if AXIsProcessTrusted() {
                return Ok(());
            }
            // Prompt natively via macOS at most once per app session so the OS
            // dialog appears and registers this process in Accessibility settings.
            if !AX_PROMPTED.swap(true, Ordering::AcqRel) {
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
                if let Some(options) = CfRef::wrap_owned(dict) {
                    if AXIsProcessTrustedWithOptions(options.as_ptr()) {
                        return Ok(());
                    }
                }
            }
        }
        let host = host_app_hint();
        Err(AccessibilityDenied {
            message: format!(
                "Accessibility permission is required to read app UI. Enable {host} in macOS System Settings → Privacy & Security → Accessibility."
            ),
        }
        .into())
    }

    pub fn inspect_app_ui(app_name: &str, max_nodes: usize) -> Result<AxSnapshot> {
        ensure_accessibility_trusted()?;
        let (pid, resolved_name) = find_app_pid(app_name)?;
        let limit = max_nodes.clamp(20, MAX_NODES_CAP);

        unsafe {
            let app_el = CfRef::wrap_owned(AXUIElementCreateApplication(pid))
                .context("Could not create AX handle for target app")?;
            let _ = AXUIElementSetMessagingTimeout(app_el.as_ptr(), 1.5);
            // Unlock Electron/Chromium background AX trees without activating the app.
            let manual_key = cf_str("AXManualAccessibility");
            let _ = AXUIElementSetAttributeValue(
                app_el.as_ptr(),
                manual_key.as_ptr(),
                kCFBooleanTrue,
            );

            let ax_type_id = AXUIElementGetTypeID();
            let mut queue: VecDeque<(CfRef, usize)> = VecDeque::new();
            let push_children = |parent: CFTypeRef, attr: &str, depth: usize, q: &mut VecDeque<(CfRef, usize)>| {
                if let Some(arr) = ax_copy_attr(parent, attr) {
                    if CFGetTypeID(arr.as_ptr()) == CFArrayGetTypeID() {
                        let count = CFArrayGetCount(arr.as_ptr()).min(200);
                        for i in 0..count {
                            let child = CFArrayGetValueAtIndex(arr.as_ptr(), i);
                            if !child.is_null() && CFGetTypeID(child) == ax_type_id {
                                if let Some(retained) = CfRef::retain(child) {
                                    q.push_back((retained, depth));
                                }
                            }
                        }
                    }
                }
            };

            // Start from app windows (preferring focused/main window first).
            if let Some(focused) = ax_copy_attr(app_el.as_ptr(), "AXFocusedWindow") {
                if CFGetTypeID(focused.as_ptr()) == ax_type_id {
                    queue.push_back((focused, 0));
                }
            }
            push_children(app_el.as_ptr(), "AXWindows", 0, &mut queue);
            if queue.is_empty() {
                push_children(app_el.as_ptr(), "AXChildren", 0, &mut queue);
            }

            let mut nodes = Vec::new();
            let mut cached = HashMap::new();
            let mut visited = 0usize;
            let mut truncated = false;
            const MAX_VISITED: usize = 2200;
            const MAX_DEPTH: usize = 16;

            while let Some((el, depth)) = queue.pop_front() {
                visited += 1;
                if visited > MAX_VISITED {
                    truncated = true;
                    break;
                }
                let role = ax_string_attr(el.as_ptr(), "AXRole").unwrap_or_default();
                let title = ax_string_attr(el.as_ptr(), "AXTitle");
                let desc = ax_string_attr(el.as_ptr(), "AXDescription");
                let placeholder = ax_string_attr(el.as_ptr(), "AXPlaceholderValue");
                let value = ax_string_attr(el.as_ptr(), "AXValue");

                let label = title
                    .or(desc)
                    .or(placeholder)
                    .unwrap_or_default();
                let actions = ax_actions(el.as_ptr());
                let interactive = is_interactive_role(&role)
                    || actions.iter().any(|a| a == "AXPress" || a == "AXConfirm");
                let informative = !label.is_empty() || value.as_deref().is_some_and(|v| !v.is_empty());

                if is_relevant_role(&role) && (informative || interactive) {
                    let id = nodes.len() + 1;
                    let node = AxNode {
                        id,
                        role: role.clone(),
                        label: truncate_chars(&label, 140),
                        value: value.map(|v| truncate_chars(&v, 200)),
                        actions,
                    };
                    if let Some(retained) = CfRef::retain(el.as_ptr()) {
                        cached.insert(id, (node.clone(), retained));
                    }
                    nodes.push(node);
                    if nodes.len() >= limit {
                        truncated = true;
                        break;
                    }
                }

                if depth < MAX_DEPTH {
                    push_children(el.as_ptr(), "AXChildren", depth + 1, &mut queue);
                }
            }

            let mut map = cache().lock().unwrap_or_else(|e| e.into_inner());
            map.insert(
                pid,
                CachedApp {
                    app_name: resolved_name.clone(),
                    elements: cached,
                },
            );
            Ok(AxSnapshot {
                app_name: resolved_name,
                pid,
                nodes,
                truncated,
            })
        }
    }

    pub fn cached_node(app_name: &str, element_id: usize) -> Option<AxNode> {
        let needle = app_name.trim().to_lowercase();
        let map = cache().lock().unwrap_or_else(|e| e.into_inner());
        map.values()
            .find(|app| {
                let lower = app.app_name.to_lowercase();
                lower == needle || lower.contains(&needle)
            })
            .and_then(|app| app.elements.get(&element_id))
            .map(|(node, _)| node.clone())
    }

    pub fn ax_action(
        app_name: &str,
        element_id: usize,
        action: AxActionKind,
        value: Option<&str>,
    ) -> Result<AxActionResult> {
        let needle = app_name.trim().to_lowercase();
        let retained = {
            let map = cache().lock().unwrap_or_else(|e| e.into_inner());
            let app = map
                .values()
                .find(|app| {
                    let lower = app.app_name.to_lowercase();
                    lower == needle || lower.contains(&needle)
                })
                .with_context(|| {
                    format!(
                        "No cached UI snapshot for “{app_name}”. Call inspect_app_ui first."
                    )
                })?;
            let (node, el) = app.elements.get(&element_id).with_context(|| {
                format!("Element #{element_id} not found in latest snapshot for “{}”", app.app_name)
            })?;
            let handle = unsafe { CfRef::retain(el.as_ptr()) }
                .context("Cached AX handle was null")?;
            (app.app_name.clone(), node.clone(), handle)
        };
        let (resolved_name, node, el) = retained;

        unsafe {
            let _ = AXUIElementSetMessagingTimeout(el.as_ptr(), 1.5);
            let err = match action {
                AxActionKind::Press => {
                    let act = cf_str("AXPress");
                    AXUIElementPerformAction(el.as_ptr(), act.as_ptr())
                }
                AxActionKind::Confirm => {
                    let act = cf_str("AXConfirm");
                    AXUIElementPerformAction(el.as_ptr(), act.as_ptr())
                }
                AxActionKind::Focus => {
                    let attr = cf_str("AXFocused");
                    AXUIElementSetAttributeValue(el.as_ptr(), attr.as_ptr(), kCFBooleanTrue)
                }
                AxActionKind::SetValue => {
                    let text = value.context("Provide a text value for set_value")?;
                    let attr = cf_str("AXValue");
                    let val = cf_str(text);
                    AXUIElementSetAttributeValue(el.as_ptr(), attr.as_ptr(), val.as_ptr())
                }
            };
            if err == K_AX_ERROR_SUCCESS {
                let mut detail = format!(
                    "Background {:?} accepted by {} on #{} [{}] {:?}",
                    action,
                    resolved_name,
                    node.id,
                    short_role(&node.role),
                    node.label
                );
                if matches!(action, AxActionKind::SetValue) {
                    detail.push_str(
                        ". Note: dynamic buttons (such as a Send button) may now be visible — call inspect_app_ui to find and press them in the background.",
                    );
                }
                Ok(AxActionResult {
                    accepted: true,
                    detail,
                })
            } else {
                Ok(AxActionResult {
                    accepted: false,
                    detail: format!(
                        "{} ignored/rejected background {:?} on #{} [{}] {:?} (AXError {}). The app may require capture_window or borrow_focus_read.",
                        resolved_name,
                        action,
                        node.id,
                        short_role(&node.role),
                        node.label,
                        err
                    ),
                })
            }
        }
    }

    fn is_interactive_role(role: &str) -> bool {
        matches!(
            role,
            "AXButton"
                | "AXTextField"
                | "AXTextArea"
                | "AXSearchField"
                | "AXComboBox"
                | "AXPopUpButton"
                | "AXCheckBox"
                | "AXRadioButton"
                | "AXLink"
                | "AXMenuItem"
                | "AXTab"
                | "AXRow"
                | "AXOutlineRow"
                | "AXCell"
        )
    }

    fn is_relevant_role(role: &str) -> bool {
        is_interactive_role(role)
            || matches!(
                role,
                "AXStaticText" | "AXHeading" | "AXWindow" | "AXGroup" | "AXWebArea" | "AXList"
            )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn formats_ax_nodes_compactly_and_truncates_at_byte_cap() {
        let nodes: Vec<AxNode> = (1..=80)
            .map(|id| AxNode {
                id,
                role: if id % 2 == 0 {
                    "AXButton".into()
                } else {
                    "AXStaticText".into()
                },
                label: format!("Message item number {id} with enough text to test truncation cleanly"),
                value: None,
                actions: vec!["AXPress".into()],
            })
            .collect();
        let snap = AxSnapshot {
            app_name: "Slack".into(),
            pid: 4242,
            nodes,
            truncated: false,
        };
        let full = format_snapshot(&snap, MAX_AX_OUTPUT_BYTES);
        assert!(full.contains("App: Slack (pid 4242)"));
        assert!(full.contains("#1 [StaticText]"));
        assert!(full.contains("#2 [Button]"));
        assert!(full.len() <= MAX_AX_OUTPUT_BYTES);

        let small = format_snapshot(&snap, 300);
        assert!(small.ends_with("...truncated"));
        assert!(small.len() <= 300);
    }

    #[test]
    fn destructive_ax_detection_gates_send_delete_pay_but_allows_search_and_navigation() {
        let send = AxNode {
            id: 1,
            role: "AXButton".into(),
            label: "Send message".into(),
            value: None,
            actions: vec!["AXPress".into()],
        };
        assert!(is_destructive_ax_element(&send, AxActionKind::Press));
        assert!(!is_destructive_ax_element(&send, AxActionKind::Focus));

        let ru_del = AxNode {
            id: 2,
            role: "AXButton".into(),
            label: "Удалить чат".into(),
            value: None,
            actions: vec!["AXPress".into()],
        };
        assert!(is_destructive_ax_element(&ru_del, AxActionKind::Press));

        let search = AxNode {
            id: 3,
            role: "AXSearchField".into(),
            label: "Search".into(),
            value: None,
            actions: vec![],
        };
        assert!(!is_destructive_ax_element(&search, AxActionKind::SetValue));

        let chat = AxNode {
            id: 4,
            role: "AXRow".into(),
            label: "Alice".into(),
            value: None,
            actions: vec!["AXPress".into()],
        };
        assert!(!is_destructive_ax_element(&chat, AxActionKind::Press));

        // AXConfirm is non-destructive on search fields, but gated on message inputs
        assert!(!is_destructive_ax_element(&search, AxActionKind::Confirm));
        let msg_input = AxNode {
            id: 5,
            role: "AXTextArea".into(),
            label: "Write a message".into(),
            value: None,
            actions: vec!["AXConfirm".into()],
        };
        assert!(is_destructive_ax_element(&msg_input, AxActionKind::Confirm));
    }
}
