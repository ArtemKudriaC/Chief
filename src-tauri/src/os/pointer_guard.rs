//! Hardware-delta passive `CGEventTap` pointer-takeover monitor and global `Esc × 2` kill switch.
//!
//! Replaces absolute `CGEventGetLocation` polling (which raced with `CGWarpMouseCursorPosition`
//! and Retina scaling) with relative hardware mouse-delta accumulation:
//! - Events tagged with [`CHIEF_EVENT_TAG`] (`kCGEventSourceUserData`) are ignored completely.
//! - Zero-delta events (`deltaX == 0 && deltaY == 0`, as emitted by `CGWarpMouseCursorPosition`
//!   and synthetic moves) contribute zero movement.
//! - Real hardware mouse/trackpad movement only trips takeover when accumulated deltas exceed
//!   [`HARDWARE_DELTA_THRESHOLD_PX`] (28 px) within a [`HARDWARE_DELTA_WINDOW_MS`] (350 ms)
//!   sliding window.
//! - Pressing `Esc` (`keyCode == 53`) twice within [`DOUBLE_ESC_WINDOW_MS`] (450 ms) immediately
//!   aborts active desktop control and invokes the registered kill/overlay-clear callback.
//!
//! Uses `kCGEventTapOptionDefault` (pass-through, returning the event unmodified) under the
//! existing Accessibility TCC permission — never requires Input Monitoring TCC.

use std::collections::VecDeque;
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

/// Magic tag written into `kCGEventSourceUserData` on Chief's own synthetic CoreGraphics events.
pub const CHIEF_EVENT_TAG: i64 = 0x4348_4945_465F_5359;
/// Minimum accumulated hardware delta (logical px) within [`HARDWARE_DELTA_WINDOW_MS`] to trip takeover.
pub const HARDWARE_DELTA_THRESHOLD_PX: f64 = 28.0;
/// Sliding window duration (ms) over which hardware mouse deltas accumulate.
pub const HARDWARE_DELTA_WINDOW_MS: u64 = 350;
/// Maximum interval (ms) between two `Esc` key presses to trigger the global kill switch.
pub const DOUBLE_ESC_WINDOW_MS: u64 = 450;
/// macOS virtual key code for Escape.
pub const ESC_KEY_CODE: i64 = 53;
/// Grace window (ms) after the user clicks Approve in the HUD before arming hardware-delta detection.
pub const POST_APPROVAL_GRACE_MS: u64 = 250;
/// Short suppression window (ms) around non-tagged third-party synthetic input helpers (e.g. enigo).
pub const SYNTHETIC_OP_SUPPRESS_MS: u64 = 120;
/// Tight window (ms) after a synthetic warp-and-restore click during which a macOS echo event
/// matching Chief's own warp/restore delta vector is filtered out while real user movement
/// still immediately trips `UserPointerTakeover`.
pub const POST_RESTORE_ECHO_MS: u64 = 45;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AbortReason {
    UserPointerTakeover,
    DoubleEscape,
}

impl AbortReason {
    pub fn message(self) -> &'static str {
        match self {
            Self::UserPointerTakeover => "You moved the pointer. Chief stopped desktop control.",
            Self::DoubleEscape => "Double-Esc pressed. Chief stopped desktop control.",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum TapEventKind {
    MouseMoved { delta_x: f64, delta_y: f64 },
    LeftMouseDragged { delta_x: f64, delta_y: f64 },
    RightMouseDragged { delta_x: f64, delta_y: f64 },
    ScrollWheel { delta_y: f64, delta_x: f64 },
    KeyDown { key_code: i64 },
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TapEvent {
    pub kind: TapEventKind,
    pub user_data: i64,
}

/// Pure, deterministic state machine for hardware-delta pointer takeover & double-Esc detection.
#[derive(Clone, Debug, Default)]
pub struct PointerSafetyState {
    deltas: VecDeque<(Instant, f64)>,
    scroll_deltas: VecDeque<(Instant, f64)>,
    last_esc_at: Option<Instant>,
    approval_grace_until: Option<Instant>,
    synthetic_suppress_until: Option<Instant>,
    synthetic_warp_active: bool,
    recent_restore: Option<(Instant, (f64, f64))>,
    tripped: Option<AbortReason>,
}

impl PointerSafetyState {
    pub fn new() -> Self {
        Self::default()
    }

    /// Resets tripped state and clears accumulated deltas for a fresh desktop-control session.
    pub fn reset(&mut self) {
        self.deltas.clear();
        self.scroll_deltas.clear();
        self.synthetic_warp_active = false;
        self.recent_restore = None;
        self.tripped = None;
    }

    pub fn tripped(&self) -> Option<AbortReason> {
        self.tripped
    }

    pub fn note_user_approval(&mut self, now: Instant) {
        self.deltas.clear();
        self.scroll_deltas.clear();
        self.tripped = None;
        self.approval_grace_until = Some(now + Duration::from_millis(POST_APPROVAL_GRACE_MS));
    }

    pub fn begin_synthetic_op(&mut self, now: Instant) {
        self.synthetic_suppress_until = Some(now + Duration::from_millis(SYNTHETIC_OP_SUPPRESS_MS));
    }

    pub fn finish_synthetic_op(&mut self, now: Instant) {
        self.synthetic_suppress_until = Some(now + Duration::from_millis(80));
    }

    /// Marks the start of Chief's own warp -> synthetic click -> instant cursor restore sequence.
    pub fn begin_cursor_roundtrip(&mut self, from: (f64, f64), to: (f64, f64), now: Instant) {
        self.synthetic_warp_active = true;
        self.recent_restore = Some((
            now + Duration::from_millis(POST_RESTORE_ECHO_MS),
            (to.0 - from.0, to.1 - from.1),
        ));
    }

    /// Marks the completion of Chief's instant cursor restore. Real user movement right after this
    /// still trips `UserPointerTakeover`, while a single macOS echo matching Chief's own warp or
    /// restore jump vector within [`POST_RESTORE_ECHO_MS`] is filtered out.
    pub fn finish_cursor_roundtrip(&mut self, from: (f64, f64), to: (f64, f64), now: Instant) {
        self.synthetic_warp_active = false;
        self.synthetic_suppress_until = None;
        self.recent_restore = Some((
            now + Duration::from_millis(POST_RESTORE_ECHO_MS),
            (to.0 - from.0, to.1 - from.1),
        ));
    }

    fn matches_recent_restore_echo(&self, delta_x: f64, delta_y: f64, now: Instant) -> bool {
        let Some((until, (wx, wy))) = self.recent_restore else {
            return false;
        };
        if now > until {
            return false;
        }
        let warp_mag = wx.hypot(wy);
        if warp_mag < 1.0 {
            return false;
        }
        let tol = (warp_mag * 0.25).max(12.0);
        let matches_forward = (delta_x - wx).hypot(delta_y - wy) <= tol;
        let matches_return = (delta_x + wx).hypot(delta_y + wy) <= tol;
        matches_forward || matches_return
    }

    /// Processes a single event observed by the passive `CGEventTap`.
    /// Returns `Some(AbortReason)` the instant takeover or double-Esc trips.
    pub fn on_event(&mut self, ev: TapEvent, now: Instant) -> Option<AbortReason> {
        // 1. Always ignore Chief's own synthetic events tagged with CHIEF_EVENT_TAG.
        if ev.user_data == CHIEF_EVENT_TAG {
            return None;
        }

        // 2. Global double-Esc kill switch (active even during grace/suppression windows).
        if let TapEventKind::KeyDown { key_code } = ev.kind {
            if key_code == ESC_KEY_CODE {
                if let Some(prev) = self.last_esc_at {
                    if now.saturating_duration_since(prev)
                        <= Duration::from_millis(DOUBLE_ESC_WINDOW_MS)
                    {
                        self.last_esc_at = None;
                        self.tripped = Some(AbortReason::DoubleEscape);
                        return Some(AbortReason::DoubleEscape);
                    }
                }
                self.last_esc_at = Some(now);
            }
            return None;
        }

        if self.tripped.is_some() {
            return self.tripped;
        }

        // Ignore pointer/scroll noise during post-approval grace or an in-flight synthetic helper call.
        if self.synthetic_warp_active
            || self.approval_grace_until.is_some_and(|until| now <= until)
            || self
                .synthetic_suppress_until
                .is_some_and(|until| now <= until)
        {
            return None;
        }

        let window = Duration::from_millis(HARDWARE_DELTA_WINDOW_MS);
        match ev.kind {
            TapEventKind::MouseMoved { delta_x, delta_y }
            | TapEventKind::LeftMouseDragged { delta_x, delta_y }
            | TapEventKind::RightMouseDragged { delta_x, delta_y } => {
                if !delta_x.is_finite() || !delta_y.is_finite() {
                    return None;
                }
                let mag = delta_x.hypot(delta_y);
                // `CGWarpMouseCursorPosition` and synthetic absolute moves emit zero hardware delta.
                if mag <= 1e-6 {
                    return None;
                }
                // Filter out Chief's own warp/restore jump echo right after click-and-restore.
                if self.matches_recent_restore_echo(delta_x, delta_y, now) {
                    return None;
                }
                while self
                    .deltas
                    .front()
                    .is_some_and(|(ts, _)| now.saturating_duration_since(*ts) > window)
                {
                    self.deltas.pop_front();
                }
                self.deltas.push_back((now, mag));
                let total: f64 = self.deltas.iter().map(|(_, m)| *m).sum();
                if total > HARDWARE_DELTA_THRESHOLD_PX {
                    self.tripped = Some(AbortReason::UserPointerTakeover);
                    return Some(AbortReason::UserPointerTakeover);
                }
            }
            TapEventKind::ScrollWheel { delta_y, delta_x } => {
                if !delta_x.is_finite() || !delta_y.is_finite() {
                    return None;
                }
                let mag = delta_y.abs() + delta_x.abs();
                if mag <= 1e-6 {
                    return None;
                }
                while self
                    .scroll_deltas
                    .front()
                    .is_some_and(|(ts, _)| now.saturating_duration_since(*ts) > window)
                {
                    self.scroll_deltas.pop_front();
                }
                self.scroll_deltas.push_back((now, mag));
                let total: f64 = self.scroll_deltas.iter().map(|(_, m)| *m).sum();
                if total >= 4.0 {
                    self.tripped = Some(AbortReason::UserPointerTakeover);
                    return Some(AbortReason::UserPointerTakeover);
                }
            }
            TapEventKind::KeyDown { .. } => {}
        }

        None
    }
}

type DoubleEscCallback = Arc<dyn Fn() + Send + Sync + 'static>;

struct SharedGuardRuntime {
    state: Mutex<PointerSafetyState>,
    active_sessions: Mutex<usize>,
    double_esc_cb: Mutex<Option<DoubleEscCallback>>,
    esc_interrupt_cb: Mutex<Option<DoubleEscCallback>>,
    #[cfg(target_os = "macos")]
    tap_handle: Mutex<Option<macos_tap::TapThread>>,
    #[cfg(target_os = "macos")]
    esc_tap_handle: Mutex<Option<macos_tap::TapThread>>,
}

impl SharedGuardRuntime {
    fn new() -> Self {
        Self {
            state: Mutex::new(PointerSafetyState::new()),
            active_sessions: Mutex::new(0),
            double_esc_cb: Mutex::new(None),
            esc_interrupt_cb: Mutex::new(None),
            #[cfg(target_os = "macos")]
            tap_handle: Mutex::new(None),
            #[cfg(target_os = "macos")]
            esc_tap_handle: Mutex::new(None),
        }
    }
}

fn runtime() -> &'static SharedGuardRuntime {
    static RT: OnceLock<SharedGuardRuntime> = OnceLock::new();
    RT.get_or_init(SharedGuardRuntime::new)
}

/// Registers a global handler invoked immediately when the user presses `Esc` twice within 450 ms
/// (typically wired in `main.rs` to trigger `kill_switch` and clear the overlay).
pub fn set_double_esc_handler(cb: impl Fn() + Send + Sync + 'static) {
    *runtime()
        .double_esc_cb
        .lock()
        .unwrap_or_else(|e| e.into_inner()) = Some(Arc::new(cb));
}

pub fn set_esc_interrupt_handler(cb: impl Fn() + Send + Sync + 'static) {
    *runtime()
        .esc_interrupt_cb
        .lock()
        .unwrap_or_else(|e| e.into_inner()) = Some(Arc::new(cb));
}

pub fn start_esc_monitor() {
    #[cfg(target_os = "macos")]
    {
        let mut slot = runtime()
            .esc_tap_handle
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if slot.is_none() {
            *slot = macos_tap::TapThread::start_key_down();
        }
    }
}

pub fn note_user_approval() {
    runtime()
        .state
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .note_user_approval(Instant::now());
}

pub fn begin_synthetic_op() {
    runtime()
        .state
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .begin_synthetic_op(Instant::now());
}

pub fn finish_synthetic_op() {
    runtime()
        .state
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .finish_synthetic_op(Instant::now());
}

pub fn begin_cursor_roundtrip(from: (f64, f64), to: (f64, f64)) {
    runtime()
        .state
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .begin_cursor_roundtrip(from, to, Instant::now());
}

pub fn finish_cursor_roundtrip(from: (f64, f64), to: (f64, f64)) {
    runtime()
        .state
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .finish_cursor_roundtrip(from, to, Instant::now());
}

pub fn tripped_reason() -> Option<AbortReason> {
    runtime()
        .state
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .tripped()
}

/// Cleanly tears down the active `CGEventTap` thread (called on app exit).
pub fn shutdown() {
    #[cfg(target_os = "macos")]
    {
        if let Some(tap) = runtime()
            .tap_handle
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take()
        {
            tap.stop();
        }
        if let Some(tap) = runtime()
            .esc_tap_handle
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take()
        {
            tap.stop();
        }
    }
}

/// RAII guard that activates the passive hardware-delta + double-`Esc` `CGEventTap` for the
/// lifetime of an active desktop automation operation (scroll scan, GUI click/scroll session,
/// or live overlay) and tears it down automatically when the last guard drops.
pub struct PointerGuardHandle {
    _private: (),
}

impl PointerGuardHandle {
    /// Arms the hardware-delta + double-Esc monitor. Resets any stale tripped flag if this is
    /// the outermost active desktop automation guard.
    pub fn acquire(reset_state: bool) -> Self {
        let rt = runtime();
        let mut count = rt
            .active_sessions
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if *count == 0 && reset_state {
            rt.state.lock().unwrap_or_else(|e| e.into_inner()).reset();
        }
        *count += 1;
        #[cfg(target_os = "macos")]
        {
            let mut tap_slot = rt.tap_handle.lock().unwrap_or_else(|e| e.into_inner());
            if tap_slot.is_none() {
                *tap_slot = macos_tap::TapThread::start();
            }
        }
        Self { _private: () }
    }

    pub fn check(&self) -> anyhow::Result<()> {
        if let Some(reason) = tripped_reason() {
            anyhow::bail!("{}", reason.message());
        }
        Ok(())
    }
}

impl Drop for PointerGuardHandle {
    fn drop(&mut self) {
        let rt = runtime();
        let mut count = rt
            .active_sessions
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        *count = count.saturating_sub(1);
        if *count == 0 {
            #[cfg(target_os = "macos")]
            {
                if let Some(tap) = rt.tap_handle.lock().unwrap_or_else(|e| e.into_inner()).take() {
                    tap.stop();
                }
            }
        }
    }
}

#[cfg(target_os = "macos")]
mod macos_tap {
    use super::*;
    use std::ffi::c_void;
    use std::ptr;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::thread::JoinHandle;

    type CFTypeRef = *const c_void;
    type CFMachPortRef = *const c_void;
    type CFRunLoopSourceRef = *const c_void;
    type CFRunLoopRef = *const c_void;
    type CFStringRef = *const c_void;
    type CGEventTapProxy = *const c_void;
    type CGEventRef = *const c_void;

    const K_CG_SESSION_EVENT_TAP: u32 = 1;
    const K_CG_HEAD_INSERT_EVENT_TAP: u32 = 0;
    // `Default` tap returning the event unmodified (passive pass-through) uses the existing
    // Accessibility permission (`AXIsProcessTrusted`) and does NOT trigger Input Monitoring TCC.
    const K_CG_EVENT_TAP_OPTION_DEFAULT: u32 = 0;
    const K_CG_KEYBOARD_EVENT_AUTOREPEAT: u32 = 8;

    const K_CG_EVENT_MOUSE_MOVED: u32 = 5;
    const K_CG_EVENT_LEFT_MOUSE_DRAGGED: u32 = 6;
    const K_CG_EVENT_RIGHT_MOUSE_DRAGGED: u32 = 7;
    const K_CG_EVENT_KEY_DOWN: u32 = 10;
    const K_CG_EVENT_SCROLL_WHEEL: u32 = 22;
    const K_CG_EVENT_TAP_DISABLED_BY_TIMEOUT: u32 = 0xFFFF_FFFE;
    const K_CG_EVENT_TAP_DISABLED_BY_USER_INPUT: u32 = 0xFFFF_FFFF;

    const K_CG_MOUSE_EVENT_DELTA_X: u32 = 4;
    const K_CG_MOUSE_EVENT_DELTA_Y: u32 = 5;
    const K_CG_KEYBOARD_EVENT_KEYCODE: u32 = 9;
    const K_CG_SCROLL_WHEEL_EVENT_DELTA_AXIS_1: u32 = 11;
    const K_CG_SCROLL_WHEEL_EVENT_DELTA_AXIS_2: u32 = 12;
    const K_CG_EVENT_SOURCE_USER_DATA: u32 = 42;

    type CGEventTapCallBack = extern "C" fn(
        proxy: CGEventTapProxy,
        event_type: u32,
        event: CGEventRef,
        user_info: *mut c_void,
    ) -> CGEventRef;

    #[link(name = "ApplicationServices", kind = "framework")]
    extern "C" {
        fn AXIsProcessTrusted() -> bool;
    }

    #[link(name = "CoreGraphics", kind = "framework")]
    extern "C" {
        fn CGEventTapCreate(
            tap: u32,
            place: u32,
            options: u32,
            events_of_interest: u64,
            callback: CGEventTapCallBack,
            user_info: *mut c_void,
        ) -> CFMachPortRef;
        fn CGEventTapEnable(tap: CFMachPortRef, enable: bool);
        fn CGEventGetIntegerValueField(event: CGEventRef, field: u32) -> i64;
        fn CGEventGetDoubleValueField(event: CGEventRef, field: u32) -> f64;
    }

    #[link(name = "CoreFoundation", kind = "framework")]
    extern "C" {
        static kCFRunLoopCommonModes: CFStringRef;
        fn CFMachPortCreateRunLoopSource(
            allocator: CFTypeRef,
            port: CFMachPortRef,
            order: isize,
        ) -> CFRunLoopSourceRef;
        fn CFMachPortInvalidate(port: CFMachPortRef);
        fn CFRunLoopGetCurrent() -> CFRunLoopRef;
        fn CFRunLoopAddSource(rl: CFRunLoopRef, source: CFRunLoopSourceRef, mode: CFStringRef);
        fn CFRunLoopRun();
        fn CFRunLoopStop(rl: CFRunLoopRef);
        fn CFRetain(cf: CFTypeRef) -> CFTypeRef;
        fn CFRelease(cf: CFTypeRef);
    }

    struct TapContext {
        port: CFMachPortRef,
    }

    extern "C" fn esc_tap_callback(
        _proxy: CGEventTapProxy,
        event_type: u32,
        event: CGEventRef,
        user_info: *mut c_void,
    ) -> CGEventRef {
        if event_type == K_CG_EVENT_TAP_DISABLED_BY_TIMEOUT
            || event_type == K_CG_EVENT_TAP_DISABLED_BY_USER_INPUT
        {
            if !user_info.is_null() {
                let ctx = unsafe { &*(user_info as *const TapContext) };
                if !ctx.port.is_null() {
                    unsafe { CGEventTapEnable(ctx.port, true) };
                }
            }
            return event;
        }
        if event.is_null() || event_type != K_CG_EVENT_KEY_DOWN {
            return event;
        }
        let user_data = unsafe { CGEventGetIntegerValueField(event, K_CG_EVENT_SOURCE_USER_DATA) };
        if user_data == super::CHIEF_EVENT_TAG {
            return event;
        }
        let key_code = unsafe { CGEventGetIntegerValueField(event, K_CG_KEYBOARD_EVENT_KEYCODE) };
        if key_code != super::ESC_KEY_CODE {
            return event;
        }
        let repeat = unsafe {
            CGEventGetIntegerValueField(event, K_CG_KEYBOARD_EVENT_AUTOREPEAT)
        };
        if repeat != 0 {
            return event;
        }
        let cb = super::runtime()
            .esc_interrupt_cb
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        if let Some(cb) = cb {
            std::thread::spawn(move || cb());
        }
        event
    }

    extern "C" fn tap_callback(
        _proxy: CGEventTapProxy,
        event_type: u32,
        event: CGEventRef,
        user_info: *mut c_void,
    ) -> CGEventRef {
        if event_type == K_CG_EVENT_TAP_DISABLED_BY_TIMEOUT
            || event_type == K_CG_EVENT_TAP_DISABLED_BY_USER_INPUT
        {
            if !user_info.is_null() {
                let ctx = unsafe { &*(user_info as *const TapContext) };
                if !ctx.port.is_null() {
                    unsafe { CGEventTapEnable(ctx.port, true) };
                }
            }
            return event;
        }
        if event.is_null() {
            return event;
        }

        let user_data = unsafe { CGEventGetIntegerValueField(event, K_CG_EVENT_SOURCE_USER_DATA) };
        let kind = match event_type {
            K_CG_EVENT_MOUSE_MOVED => TapEventKind::MouseMoved {
                delta_x: unsafe { CGEventGetDoubleValueField(event, K_CG_MOUSE_EVENT_DELTA_X) },
                delta_y: unsafe { CGEventGetDoubleValueField(event, K_CG_MOUSE_EVENT_DELTA_Y) },
            },
            K_CG_EVENT_LEFT_MOUSE_DRAGGED => TapEventKind::LeftMouseDragged {
                delta_x: unsafe { CGEventGetDoubleValueField(event, K_CG_MOUSE_EVENT_DELTA_X) },
                delta_y: unsafe { CGEventGetDoubleValueField(event, K_CG_MOUSE_EVENT_DELTA_Y) },
            },
            K_CG_EVENT_RIGHT_MOUSE_DRAGGED => TapEventKind::RightMouseDragged {
                delta_x: unsafe { CGEventGetDoubleValueField(event, K_CG_MOUSE_EVENT_DELTA_X) },
                delta_y: unsafe { CGEventGetDoubleValueField(event, K_CG_MOUSE_EVENT_DELTA_Y) },
            },
            K_CG_EVENT_SCROLL_WHEEL => TapEventKind::ScrollWheel {
                delta_y: unsafe {
                    CGEventGetDoubleValueField(event, K_CG_SCROLL_WHEEL_EVENT_DELTA_AXIS_1)
                },
                delta_x: unsafe {
                    CGEventGetDoubleValueField(event, K_CG_SCROLL_WHEEL_EVENT_DELTA_AXIS_2)
                },
            },
            K_CG_EVENT_KEY_DOWN => TapEventKind::KeyDown {
                key_code: unsafe {
                    CGEventGetIntegerValueField(event, K_CG_KEYBOARD_EVENT_KEYCODE)
                },
            },
            _ => return event,
        };

        let triggered = runtime()
            .state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .on_event(TapEvent { kind, user_data }, Instant::now());

        if triggered == Some(AbortReason::DoubleEscape) {
            let cb = runtime()
                .double_esc_cb
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .clone();
            if let Some(cb) = cb {
                std::thread::spawn(move || cb());
            }
        }

        // Passive pass-through: always return the event unchanged.
        event
    }

    pub struct TapThread {
        stop_flag: Arc<AtomicBool>,
        run_loop: Arc<Mutex<usize>>,
        handle: Option<JoinHandle<()>>,
    }

    impl TapThread {
        pub fn start() -> Option<Self> {
            // Only create an Accessibility tap when Accessibility is already trusted so we
            // never prompt for Input Monitoring or unexpected permissions.
            if !unsafe { AXIsProcessTrusted() } {
                return None;
            }
            let stop_flag = Arc::new(AtomicBool::new(false));
            let run_loop = Arc::new(Mutex::new(0usize));
            let (ready_tx, ready_rx) = std::sync::mpsc::channel::<bool>();

            let thread_stop = stop_flag.clone();
            let thread_rl = run_loop.clone();

            let handle = std::thread::Builder::new()
                .name("chief-pointer-guard".into())
                .spawn(move || {
                    let full_mask: u64 = 1u64 << K_CG_EVENT_MOUSE_MOVED
                        | (1u64 << K_CG_EVENT_LEFT_MOUSE_DRAGGED)
                        | (1u64 << K_CG_EVENT_RIGHT_MOUSE_DRAGGED)
                        | (1u64 << K_CG_EVENT_SCROLL_WHEEL)
                        | (1u64 << K_CG_EVENT_KEY_DOWN);
                    let mouse_only_mask: u64 = 1u64 << K_CG_EVENT_MOUSE_MOVED
                        | (1u64 << K_CG_EVENT_LEFT_MOUSE_DRAGGED)
                        | (1u64 << K_CG_EVENT_RIGHT_MOUSE_DRAGGED)
                        | (1u64 << K_CG_EVENT_SCROLL_WHEEL);

                    let mut ctx = Box::new(TapContext { port: ptr::null() });
                    let ctx_ptr = (&mut *ctx as *mut TapContext).cast::<c_void>();

                    let mut port = unsafe {
                        CGEventTapCreate(
                            K_CG_SESSION_EVENT_TAP,
                            K_CG_HEAD_INSERT_EVENT_TAP,
                            K_CG_EVENT_TAP_OPTION_DEFAULT,
                            full_mask,
                            tap_callback,
                            ctx_ptr,
                        )
                    };
                    if port.is_null() {
                        port = unsafe {
                            CGEventTapCreate(
                                K_CG_SESSION_EVENT_TAP,
                                K_CG_HEAD_INSERT_EVENT_TAP,
                                K_CG_EVENT_TAP_OPTION_DEFAULT,
                                mouse_only_mask,
                                tap_callback,
                                ctx_ptr,
                            )
                        };
                    }
                    if port.is_null() {
                        let _ = ready_tx.send(false);
                        return;
                    }
                    ctx.port = port;

                    let source = unsafe { CFMachPortCreateRunLoopSource(ptr::null(), port, 0) };
                    if source.is_null() {
                        unsafe {
                            CFMachPortInvalidate(port);
                            CFRelease(port);
                        }
                        let _ = ready_tx.send(false);
                        return;
                    }

                    let rl = unsafe { CFRunLoopGetCurrent() };
                    unsafe {
                        CFRetain(rl);
                        CFRunLoopAddSource(rl, source, kCFRunLoopCommonModes);
                        CGEventTapEnable(port, true);
                    }
                    *thread_rl.lock().unwrap_or_else(|e| e.into_inner()) = rl as usize;
                    let _ = ready_tx.send(true);

                    if !thread_stop.load(Ordering::Acquire) {
                        unsafe { CFRunLoopRun() };
                    }

                    *thread_rl.lock().unwrap_or_else(|e| e.into_inner()) = 0;
                    unsafe {
                        CGEventTapEnable(port, false);
                        CFMachPortInvalidate(port);
                        CFRelease(source);
                        CFRelease(port);
                        CFRelease(rl);
                    }
                })
                .ok()?;

            let started = ready_rx
                .recv_timeout(Duration::from_millis(250))
                .unwrap_or(false);
            if !started {
                let _ = handle.join();
                return None;
            }

            Some(Self {
                stop_flag,
                run_loop,
                handle: Some(handle),
            })
        }

        pub fn start_key_down() -> Option<Self> {
            if !unsafe { AXIsProcessTrusted() } {
                return None;
            }
            let stop_flag = Arc::new(AtomicBool::new(false));
            let run_loop = Arc::new(Mutex::new(0usize));
            let (ready_tx, ready_rx) = std::sync::mpsc::channel::<bool>();
            let thread_stop = stop_flag.clone();
            let thread_rl = run_loop.clone();

            let handle = std::thread::Builder::new()
                .name("chief-esc-monitor".into())
                .spawn(move || {
                    let mask: u64 = 1u64 << K_CG_EVENT_KEY_DOWN;
                    let mut ctx = Box::new(TapContext { port: ptr::null() });
                    let ctx_ptr = (&mut *ctx as *mut TapContext).cast::<c_void>();
                    let port = unsafe {
                        CGEventTapCreate(
                            K_CG_SESSION_EVENT_TAP,
                            K_CG_HEAD_INSERT_EVENT_TAP,
                            K_CG_EVENT_TAP_OPTION_DEFAULT,
                            mask,
                            esc_tap_callback,
                            ctx_ptr,
                        )
                    };
                    if port.is_null() {
                        let _ = ready_tx.send(false);
                        return;
                    }
                    ctx.port = port;
                    let source = unsafe { CFMachPortCreateRunLoopSource(ptr::null(), port, 0) };
                    if source.is_null() {
                        unsafe {
                            CFMachPortInvalidate(port);
                            CFRelease(port);
                        }
                        let _ = ready_tx.send(false);
                        return;
                    }
                    let rl = unsafe { CFRunLoopGetCurrent() };
                    unsafe {
                        CFRetain(rl);
                        CFRunLoopAddSource(rl, source, kCFRunLoopCommonModes);
                        CGEventTapEnable(port, true);
                    }
                    *thread_rl.lock().unwrap_or_else(|e| e.into_inner()) = rl as usize;
                    let _ = ready_tx.send(true);
                    if !thread_stop.load(Ordering::Acquire) {
                        unsafe { CFRunLoopRun() };
                    }
                    *thread_rl.lock().unwrap_or_else(|e| e.into_inner()) = 0;
                    unsafe {
                        CGEventTapEnable(port, false);
                        CFMachPortInvalidate(port);
                        CFRelease(source);
                        CFRelease(port);
                        CFRelease(rl);
                    }
                })
                .ok()?;

            let started = ready_rx
                .recv_timeout(Duration::from_millis(250))
                .unwrap_or(false);
            if !started {
                let _ = handle.join();
                return None;
            }
            Some(Self {
                stop_flag,
                run_loop,
                handle: Some(handle),
            })
        }

        pub fn stop(mut self) {
            self.stop_flag.store(true, Ordering::Release);
            let rl_ptr = *self.run_loop.lock().unwrap_or_else(|e| e.into_inner());
            if rl_ptr != 0 {
                unsafe { CFRunLoopStop(rl_ptr as CFRunLoopRef) };
            }
            if let Some(handle) = self.handle.take() {
                let _ = handle.join();
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ignores_zero_delta_warp_and_chief_tagged_events_trips_on_real_hardware_deltas() {
        let mut state = PointerSafetyState::new();
        let t0 = Instant::now();

        // 1. Chief's own tagged synthetic MouseMoved / ScrollWheel events are ALWAYS ignored,
        //    even with large deltas.
        assert_eq!(
            state.on_event(
                TapEvent {
                    kind: TapEventKind::MouseMoved {
                        delta_x: 120.0,
                        delta_y: -80.0,
                    },
                    user_data: CHIEF_EVENT_TAG,
                },
                t0,
            ),
            None
        );
        assert_eq!(
            state.on_event(
                TapEvent {
                    kind: TapEventKind::ScrollWheel {
                        delta_y: 25.0,
                        delta_x: 0.0,
                    },
                    user_data: CHIEF_EVENT_TAG,
                },
                t0 + Duration::from_millis(10),
            ),
            None
        );

        // 2. Zero-delta events (emitted by CGWarpMouseCursorPosition) never trip takeover.
        for i in 0..10 {
            assert_eq!(
                state.on_event(
                    TapEvent {
                        kind: TapEventKind::MouseMoved {
                            delta_x: 0.0,
                            delta_y: 0.0,
                        },
                        user_data: 0,
                    },
                    t0 + Duration::from_millis(20 + i * 5),
                ),
                None
            );
        }

        // 3. Small hardware jitter <= 28px within 350ms does not trip.
        assert_eq!(
            state.on_event(
                TapEvent {
                    kind: TapEventKind::MouseMoved {
                        delta_x: 10.0,
                        delta_y: 0.0,
                    },
                    user_data: 0,
                },
                t0 + Duration::from_millis(100),
            ),
            None
        );
        assert_eq!(
            state.on_event(
                TapEvent {
                    kind: TapEventKind::MouseMoved {
                        delta_x: 10.0,
                        delta_y: 0.0,
                    },
                    user_data: 0,
                },
                t0 + Duration::from_millis(150),
            ),
            None
        );

        // 4. Sliding window expiration (> 350ms later) drops earlier 20px, so another 15px stays safe.
        assert_eq!(
            state.on_event(
                TapEvent {
                    kind: TapEventKind::MouseMoved {
                        delta_x: 15.0,
                        delta_y: 0.0,
                    },
                    user_data: 0,
                },
                t0 + Duration::from_millis(600),
            ),
            None
        );

        // 5. Real user move accumulating > 28px within 350ms trips UserPointerTakeover immediately!
        assert_eq!(
            state.on_event(
                TapEvent {
                    kind: TapEventKind::MouseMoved {
                        delta_x: 14.0,
                        delta_y: 4.0,
                    },
                    user_data: 0,
                },
                t0 + Duration::from_millis(650),
            ),
            Some(AbortReason::UserPointerTakeover)
        );
        assert_eq!(state.tripped(), Some(AbortReason::UserPointerTakeover));
    }

    #[test]
    fn double_esc_within_450ms_trips_kill_switch_and_slow_esc_does_not() {
        let mut state = PointerSafetyState::new();
        let t0 = Instant::now();

        // Single Esc does not trip.
        assert_eq!(
            state.on_event(
                TapEvent {
                    kind: TapEventKind::KeyDown {
                        key_code: ESC_KEY_CODE,
                    },
                    user_data: 0,
                },
                t0,
            ),
            None
        );

        // Second Esc after > 450ms does not trip; resets timestamp.
        assert_eq!(
            state.on_event(
                TapEvent {
                    kind: TapEventKind::KeyDown {
                        key_code: ESC_KEY_CODE,
                    },
                    user_data: 0,
                },
                t0 + Duration::from_millis(500),
            ),
            None
        );

        // Second Esc within 450ms trips DoubleEscape immediately!
        assert_eq!(
            state.on_event(
                TapEvent {
                    kind: TapEventKind::KeyDown {
                        key_code: ESC_KEY_CODE,
                    },
                    user_data: 0,
                },
                t0 + Duration::from_millis(720),
            ),
            Some(AbortReason::DoubleEscape)
        );
    }

    #[test]
    fn post_approval_grace_ignores_hand_lift_then_arms_takeover() {
        let mut state = PointerSafetyState::new();
        let t0 = Instant::now();
        state.note_user_approval(t0);

        // Residual movement right after clicking Approve is ignored during 250ms grace.
        assert_eq!(
            state.on_event(
                TapEvent {
                    kind: TapEventKind::MouseMoved {
                        delta_x: 45.0,
                        delta_y: 20.0,
                    },
                    user_data: 0,
                },
                t0 + Duration::from_millis(120),
            ),
            None
        );

        // Once grace expires, real user pointer movement > 28px trips immediately.
        assert_eq!(
            state.on_event(
                TapEvent {
                    kind: TapEventKind::MouseMoved {
                        delta_x: 35.0,
                        delta_y: 0.0,
                    },
                    user_data: 0,
                },
                t0 + Duration::from_millis(POST_APPROVAL_GRACE_MS + 30),
            ),
            Some(AbortReason::UserPointerTakeover)
        );
    }

    #[test]
    fn confirm_click_approval_clears_prior_movement_and_protects_immediate_action() {
        let mut state = PointerSafetyState::new();
        let t0 = Instant::now();
        // Moving the mouse to click `confirm.yes` on the approval popover accumulates >28px deltas.
        let _ = state.on_event(
            TapEvent {
                kind: TapEventKind::MouseMoved {
                    delta_x: 80.0,
                    delta_y: -40.0,
                },
                user_data: 0,
            },
            t0,
        );
        assert_eq!(state.tripped(), Some(AbortReason::UserPointerTakeover));

        // Clicking `confirm.yes` calls `note_user_approval`, clearing prior deltas & tripped state
        // and ignoring residual mouse drift for ~200ms while the approved action runs.
        let t_click = t0 + Duration::from_millis(20);
        state.note_user_approval(t_click);
        assert_eq!(state.tripped(), None);
        assert_eq!(
            state.on_event(
                TapEvent {
                    kind: TapEventKind::MouseMoved {
                        delta_x: 30.0,
                        delta_y: 15.0,
                    },
                    user_data: 0,
                },
                t_click + Duration::from_millis(180),
            ),
            None
        );
        assert_eq!(state.tripped(), None);
    }

    #[test]
    fn cursor_roundtrip_filters_own_warp_and_restore_echoes_but_trips_on_real_user_motion() {
        let mut state = PointerSafetyState::new();
        let t0 = Instant::now();
        let user_pos = (120.0, 180.0);
        let click_target = (920.0, 680.0);

        // 1. During the atomic warp -> click -> restore roundtrip, untagged warp deltas are ignored.
        state.begin_cursor_roundtrip(user_pos, click_target, t0);
        assert_eq!(
            state.on_event(
                TapEvent {
                    kind: TapEventKind::MouseMoved {
                        delta_x: 800.0,
                        delta_y: 500.0,
                    },
                    user_data: 0,
                },
                t0 + Duration::from_millis(1),
            ),
            None
        );

        // 2. Immediately after restore completes, a delayed macOS echo matching the return vector
        //    (-800, -500) within POST_RESTORE_ECHO_MS is filtered out so Chief never self-aborts.
        let t_done = t0 + Duration::from_millis(3);
        state.finish_cursor_roundtrip(user_pos, click_target, t_done);
        assert_eq!(
            state.on_event(
                TapEvent {
                    kind: TapEventKind::MouseMoved {
                        delta_x: -800.0,
                        delta_y: -500.0,
                    },
                    user_data: 0,
                },
                t_done + Duration::from_millis(8),
            ),
            None,
            "return warp echo must be filtered out"
        );
        assert_eq!(state.tripped(), None);

        // 3. Real user hardware movement (different vector, > 28 px) right after restore STILL
        //    immediately trips UserPointerTakeover!
        assert_eq!(
            state.on_event(
                TapEvent {
                    kind: TapEventKind::MouseMoved {
                        delta_x: 18.0,
                        delta_y: 12.0,
                    },
                    user_data: 0,
                },
                t_done + Duration::from_millis(12),
            ),
            None
        );
        assert_eq!(
            state.on_event(
                TapEvent {
                    kind: TapEventKind::MouseMoved {
                        delta_x: 18.0,
                        delta_y: 12.0,
                    },
                    user_data: 0,
                },
                t_done + Duration::from_millis(20),
            ),
            Some(AbortReason::UserPointerTakeover),
            "genuine user pointer motion right after restore must still stop the batch"
        );
    }
}
