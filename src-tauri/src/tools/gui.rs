use anyhow::{bail, Context, Result};
use base64::{engine::general_purpose::STANDARD, Engine};
use enigo::{Axis, Button, Coordinate, Direction, Key, Keyboard, Mouse};
use image::{
    codecs::jpeg::JpegEncoder,
    imageops::{self, FilterType},
    Rgb, RgbImage, RgbaImage,
};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

use crate::os::{
    ax::{self, AppAutomation, PaneTarget, ScreenRect},
    desktop::{self, Desktop},
    InputControl, ScreenCapture,
};

const WIDTH: u32 = 1280;
const HEIGHT: u32 = 800;
const MAX_STEPS: u8 = 15;
/// Suppression window (ms) covering Chief's own programmatic `CGWarpMouseCursorPosition` /
/// synthetic `MouseMoved` calls so Chief never mistakes its own cursor movement for user takeover.
pub const PROGRAMMATIC_MOVE_SUPPRESS_MS: u64 = 140;
/// Grace/settle window (ms) immediately after the user approves a confirmation card so lifting a
/// hand off the trackpad/mouse after clicking Approve never self-aborts the approved action.
pub const POST_APPROVAL_GRACE_MS: u64 = 250;

/// Result of evaluating live cursor position against Chief's baseline and programmatic move tracker.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CursorCheckOutcome {
    /// Cursor stayed within jitter threshold of baseline (or baseline initialized for first time).
    Ok {
        baseline: (i32, i32),
        generation: u64,
    },
    /// Chief itself moved the pointer programmatically or post-approval grace is active;
    /// baseline refreshed cleanly without tripping pointer takeover.
    Refreshed {
        baseline: (i32, i32),
        generation: u64,
    },
    /// Unscheduled hardware user pointer movement beyond jitter threshold — stop desktop control.
    UserTakeover,
}

/// Shared tracker distinguishing Chief's own programmatic pointer warps/moves and post-approval
/// settle windows from genuine user pointer takeover.
#[derive(Clone, Debug, Default)]
pub struct ProgrammaticPointerTracker {
    last_programmatic_target: Option<(i32, i32)>,
    suppress_until: Option<Instant>,
    approval_grace_until: Option<Instant>,
    generation: u64,
}

impl ProgrammaticPointerTracker {
    pub fn begin_programmatic_move(&mut self, target: (i32, i32), now: Instant) {
        self.last_programmatic_target = Some(target);
        self.suppress_until = Some(now + Duration::from_millis(PROGRAMMATIC_MOVE_SUPPRESS_MS));
        self.generation = self.generation.wrapping_add(1);
    }

    pub fn finish_programmatic_move(&mut self, actual: (i32, i32), now: Instant) {
        self.last_programmatic_target = Some(actual);
        self.suppress_until = Some(now + Duration::from_millis(120));
        self.generation = self.generation.wrapping_add(1);
    }

    pub fn note_user_approval(&mut self, now: Instant) {
        self.last_programmatic_target = None;
        self.suppress_until = None;
        self.approval_grace_until = Some(now + Duration::from_millis(POST_APPROVAL_GRACE_MS));
        self.generation = self.generation.wrapping_add(1);
    }

    pub fn generation(&self) -> u64 {
        self.generation
    }

    pub fn evaluate_cursor(
        &self,
        expected: Option<(i32, i32)>,
        expected_gen: u64,
        actual: (i32, i32),
        now: Instant,
    ) -> CursorCheckOutcome {
        // 1. Post-approval grace window (user clicked Approve and is lifting hand off trackpad).
        if self.approval_grace_until.is_some_and(|until| now <= until) {
            return CursorCheckOutcome::Refreshed {
                baseline: actual,
                generation: self.generation,
            };
        }

        // 2. Active programmatic-move suppression window (warp / synthetic MouseMoved in flight).
        if self.suppress_until.is_some_and(|until| now <= until) {
            let near_target = self
                .last_programmatic_target
                .is_some_and(|target| !moved(target, actual));
            let near_origin = expected.is_some_and(|exp| !moved(exp, actual));
            if near_target || near_origin || (self.last_programmatic_target.is_none() && expected.is_none())
            {
                return CursorCheckOutcome::Refreshed {
                    baseline: actual,
                    generation: self.generation,
                };
            }
            return CursorCheckOutcome::UserTakeover;
        }

        // 3. Chief performed a programmatic move (e.g. scan_scroll_ocr / borrow_focus_read /
        //    CursorRestoreGuard) or post-approval reset since `Gui` last synced `expected_gen`.
        if self.generation != expected_gen {
            if let Some(target) = self.last_programmatic_target {
                if moved(target, actual) {
                    return CursorCheckOutcome::UserTakeover;
                }
            }
            return CursorCheckOutcome::Refreshed {
                baseline: actual,
                generation: self.generation,
            };
        }

        // 4. Steady state: any movement > 20px away from expected baseline is real user takeover.
        if let Some(exp) = expected {
            if moved(exp, actual) {
                CursorCheckOutcome::UserTakeover
            } else {
                CursorCheckOutcome::Ok {
                    baseline: exp,
                    generation: expected_gen,
                }
            }
        } else {
            CursorCheckOutcome::Ok {
                baseline: actual,
                generation: expected_gen,
            }
        }
    }
}

fn global_pointer_tracker() -> &'static Mutex<ProgrammaticPointerTracker> {
    static TRACKER: OnceLock<Mutex<ProgrammaticPointerTracker>> = OnceLock::new();
    TRACKER.get_or_init(|| Mutex::new(ProgrammaticPointerTracker::default()))
}

pub fn record_programmatic_move_start(target: (i32, i32)) {
    let mut guard = global_pointer_tracker()
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    guard.begin_programmatic_move(target, Instant::now());
}

pub fn record_programmatic_move_finish(actual: (i32, i32)) {
    let mut guard = global_pointer_tracker()
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    guard.finish_programmatic_move(actual, Instant::now());
}

pub fn record_user_approval_grace() -> u64 {
    let mut guard = global_pointer_tracker()
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    guard.note_user_approval(Instant::now());
    guard.generation()
}

pub fn current_pointer_generation() -> u64 {
    global_pointer_tracker()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .generation()
}

fn evaluate_global_cursor(
    expected: Option<(i32, i32)>,
    expected_gen: u64,
    actual: (i32, i32),
) -> CursorCheckOutcome {
    global_pointer_tracker()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .evaluate_cursor(expected, expected_gen, actual, Instant::now())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Viewport {
    left: u32,
    top: u32,
    width: u32,
    height: u32,
}

impl Viewport {
    fn contains(self, x: u32, y: u32) -> bool {
        x >= self.left && y >= self.top && x < self.left + self.width && y < self.top + self.height
    }

    fn project(self, x: u32, y: u32, display: (i32, i32)) -> Result<(i32, i32)> {
        if !self.contains(x, y) || display.0 <= 0 || display.1 <= 0 {
            bail!("The coordinates are outside the visible display in the screenshot");
        }
        let x = i64::from(x - self.left) * i64::from(display.0) / i64::from(self.width);
        let y = i64::from(y - self.top) * i64::from(display.1) / i64::from(self.height);
        Ok((x as i32, y as i32))
    }
}

/// Coordinate mapping for a `front_window` / `capture_window` / `borrow_focus_read` screenshot.
/// Maps pixel coordinates `(x, y)` inside the captured window image directly onto the window's
/// logical macOS screen bounds, enforcing window containment and messaging-pane click protection.
#[derive(Clone, Debug, PartialEq)]
pub struct WindowFrameMeta {
    pub app_name: String,
    pub pid: i32,
    pub window_rect: ScreenRect,
    pub image_width: u32,
    pub image_height: u32,
    pub protect_message_pane: bool,
}

impl WindowFrameMeta {
    pub fn project_point(&self, x: u32, y: u32) -> Result<(i32, i32)> {
        if !self.window_rect.is_valid() || self.image_width == 0 || self.image_height == 0 {
            bail!(
                "Window geometry for {} is unavailable for coordinate projection",
                self.app_name
            );
        }
        if x >= self.image_width || y >= self.image_height {
            bail!(
                "Coordinates ({x}, {y}) are outside the {} window screenshot ({}x{} px)",
                self.app_name,
                self.image_width,
                self.image_height
            );
        }
        let raw_x =
            self.window_rect.x + f64::from(x) * self.window_rect.width / f64::from(self.image_width);
        let raw_y = self.window_rect.y
            + f64::from(y) * self.window_rect.height / f64::from(self.image_height);
        let min_x = (self.window_rect.x + 1.0).round() as i32;
        let max_x = (self.window_rect.right() - 1.0)
            .round()
            .max(f64::from(min_x)) as i32;
        let min_y = (self.window_rect.y + 1.0).round() as i32;
        let max_y = (self.window_rect.bottom() - 1.0)
            .round()
            .max(f64::from(min_y)) as i32;
        Ok((
            (raw_x.round() as i32).clamp(min_x, max_x),
            (raw_y.round() as i32).clamp(min_y, max_y),
        ))
    }

    pub fn project_safe_click(&self, x: u32, y: u32) -> Result<(i32, i32)> {
        let pt = self.project_point(x, y)?;
        if self.protect_message_pane && ax::is_in_protected_message_pane(pt, self.window_rect) {
            bail!(
                "Refused to click inside the message history or composer pane of {} (screenshot x={x}, y={y}). Only click visible sidebar chat rows or the sidebar search bar.",
                self.app_name
            );
        }
        Ok(pt)
    }

    pub fn is_safe_sidebar_click(&self, x: u32, y: u32) -> bool {
        self.protect_message_pane
            && self
                .project_point(x, y)
                .is_ok_and(|pt| ax::is_safe_sidebar_navigation_point(pt, self.window_rect))
    }

    pub fn is_top_left_search_bar_click(&self, x: u32, y: u32) -> bool {
        self.protect_message_pane
            && self
                .project_point(x, y)
                .is_ok_and(|pt| ax::is_top_left_search_bar_point(pt, self.window_rect))
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum ClickFrame {
    FullDisplay(Viewport),
    Window(WindowFrameMeta),
}

pub enum Action {
    Click { x: u32, y: u32, double: bool },
    Text(String),
    Keys { modifiers: Vec<Key>, key: Key },
    Scroll {
        lines: i32,
        x: Option<i32>,
        y: Option<i32>,
    },
}

/// Resolves target screen coordinates for `desktop_scroll`.
///
/// - When explicit `(x, y)` coordinates are supplied: projects them through `frame` if a
///   `see_screen` or `front_window` capture frame is active and contains `(x, y)`, otherwise
///   treats them as logical screen coordinates clamped inside `display`.
/// - When `(x, y)` are omitted: defaults to the frontmost window's main content pane center
///   (`frontmost_pane.scroll_point`) rather than wherever the mouse cursor happened to sit.
pub fn resolve_desktop_scroll_point(
    explicit: Option<(i32, i32)>,
    frame: Option<&ClickFrame>,
    display: (i32, i32),
    frontmost_pane: Option<PaneTarget>,
) -> Option<(i32, i32)> {
    if let Some((x, y)) = explicit {
        if let Some(active_frame) = frame {
            if x >= 0 && y >= 0 {
                let projected = match active_frame {
                    ClickFrame::FullDisplay(vp) => vp.project(x as u32, y as u32, display),
                    ClickFrame::Window(meta) => meta.project_point(x as u32, y as u32),
                };
                if let Ok(pt) = projected {
                    return Some(pt);
                }
            }
        }
        if display.0 > 0 && display.1 > 0 {
            return Some((
                x.clamp(0, display.0.saturating_sub(1)),
                y.clamp(0, display.1.saturating_sub(1)),
            ));
        }
        return Some((x.max(0), y.max(0)));
    }
    frontmost_pane.map(|pane| pane.scroll_point)
}

#[derive(Default)]
pub struct Gui {
    cursor: Option<(i32, i32)>,
    cursor_generation: u64,
    frame: Option<ClickFrame>,
    app_grounded: bool,
    steps: u8,
    pub interrupted: bool,
}

impl Gui {
    pub fn mark_app_grounded(&mut self) {
        self.app_grounded = true;
    }

    /// Resets the pointer-takeover baseline and starts a short post-approval grace window
    /// immediately after the user approves a confirmation card in the HUD.
    pub fn note_user_approval(&mut self) {
        self.cursor = None;
        self.interrupted = false;
        self.cursor_generation = record_user_approval_grace();
    }

    pub fn set_window_frame(&mut self, meta: WindowFrameMeta) {
        self.frame = Some(ClickFrame::Window(meta));
        self.app_grounded = true;
    }

    pub fn window_frame(&self) -> Option<&WindowFrameMeta> {
        match self.frame.as_ref() {
            Some(ClickFrame::Window(meta)) => Some(meta),
            _ => None,
        }
    }

    pub fn is_safe_sidebar_click(&self, x: u32, y: u32) -> bool {
        self.window_frame()
            .is_some_and(|meta| meta.is_safe_sidebar_click(x, y))
    }

    fn check_grounding(&self, action: &Action) -> Result<()> {
        if self.steps >= MAX_STEPS {
            bail!("The desktop action limit for this turn was reached");
        }
        match action {
            Action::Click { x, y, .. } => {
                let Some(ref frame) = self.frame else {
                    bail!("Capture the current screen or active window before requesting a pointer click");
                };
                match frame {
                    ClickFrame::FullDisplay(vp) => {
                        if !vp.contains(*x, *y) {
                            bail!("The coordinates are outside the visible display in the screenshot");
                        }
                    }
                    ClickFrame::Window(meta) => {
                        let _ = meta.project_safe_click(*x, *y)?;
                    }
                }
            }
            Action::Keys { .. } | Action::Text(_) | Action::Scroll { .. } => {
                if self.frame.is_none() && !self.app_grounded {
                    bail!(
                        "Inspect the app UI or capture the screen before requesting desktop input"
                    );
                }
            }
        }
        Ok(())
    }

    pub async fn capture(&mut self) -> Result<String> {
        if self.cursor.is_some() {
            self.check_cursor()?;
        }
        let (data, frame) = tokio::task::spawn_blocking(|| {
            let (width, height, rgba) = Desktop.capture_main()?;
            let image =
                RgbaImage::from_raw(width, height, rgba).context("Invalid screen pixels")?;
            jpeg(image)
        })
        .await??;
        self.frame = Some(ClickFrame::FullDisplay(frame));
        Ok(data)
    }

    pub fn preflight(&mut self, action: &Action) -> Result<()> {
        self.check_grounding(action)?;
        self.check_cursor()
    }

    pub fn act(&mut self, action: Action, cancel: &AtomicBool) -> Result<String> {
        self.check_grounding(&action)?;
        let mut frame = self.frame.clone();
        self.check_cursor()?;
        check_cancel(cancel)?;
        let is_scroll = matches!(action, Action::Scroll { .. });
        self.steps += 1;
        self.frame = None;
        if !is_scroll {
            self.app_grounded = false;
        }

        // When clicking coordinates from a `front_window` / `borrow_focus_read` screenshot,
        // bring that exact app window to the front and refresh its bounds before clicking so
        // the pointer never clicks an unrelated foreground window.
        if matches!(action, Action::Click { .. }) {
            if let Some(ClickFrame::Window(ref mut meta)) = frame {
                if crate::os::current().activate_pid(meta.pid).is_ok() {
                    std::thread::sleep(std::time::Duration::from_millis(120));
                }
                if let Some(live_rect) = crate::os::current()
                    .window_bounds_for_pid(meta.pid)
                    .filter(ScreenRect::is_valid)
                {
                    meta.window_rect = live_rect;
                }
            }
        }

        let frontmost_pane = match &action {
            Action::Scroll { x: None, y: None, .. } => {
                crate::os::current().frontmost_content_pane_target()
            }
            _ => None,
        };
        let scroll_lines_for_mac = match &action {
            Action::Scroll { lines, .. } => Some(*lines),
            _ => None,
        };

        let expected_cursor = self.cursor;
        let expected_gen = self.cursor_generation;
        let result = desktop::with_input(move |input| -> Result<Option<(i32, i32)>> {
            let actual = input.cursor_position()?;
            if matches!(
                evaluate_global_cursor(expected_cursor, expected_gen, actual),
                CursorCheckOutcome::UserTakeover
            ) {
                bail!("You moved the pointer. Chief stopped desktop control.");
            }
            match action {
                Action::Click { x, y, double } => {
                    let active_frame = frame
                        .as_ref()
                        .context("Capture a fresh screenshot before another pointer click")?;
                    let (sx, sy) = match active_frame {
                        ClickFrame::FullDisplay(vp) => {
                            vp.project(x, y, input.0.main_display()?)?
                        }
                        ClickFrame::Window(meta) => meta.project_safe_click(x, y)?,
                    };
                    record_programmatic_move_start((sx, sy));
                    input.0.move_mouse(sx, sy, Coordinate::Abs)?;
                    for _ in 0..(if double { 2 } else { 1 }) {
                        input.0.button(Button::Left, Direction::Click)?;
                    }
                    let landed = input.cursor_position().unwrap_or((sx, sy));
                    record_programmatic_move_finish(landed);
                    return Ok(Some(landed));
                }
                Action::Text(text) => input.0.text(&text)?,
                Action::Keys { modifiers, key } => {
                    let mut held = Vec::new();
                    let run = (|| -> Result<()> {
                        for modifier in modifiers {
                            input.0.key(modifier, Direction::Press)?;
                            held.push(modifier);
                        }
                        input.0.key(key, Direction::Click)?;
                        Ok(())
                    })();
                    for modifier in held.into_iter().rev() {
                        let _ = input.0.key(modifier, Direction::Release);
                    }
                    run?;
                }
                Action::Scroll { lines, x, y } => {
                    let display = input.0.main_display().unwrap_or((0, 0));
                    let explicit = x.zip(y);
                    let target = resolve_desktop_scroll_point(
                        explicit,
                        frame.as_ref(),
                        display,
                        frontmost_pane,
                    );
                    if let Some((tx, ty)) = target {
                        record_programmatic_move_start((tx, ty));
                        input.0.move_mouse(tx, ty, Coordinate::Abs)?;
                        #[cfg(not(target_os = "macos"))]
                        {
                            input.0.scroll(lines, Axis::Vertical)?;
                        }
                        let landed = input.cursor_position().unwrap_or((tx, ty));
                        record_programmatic_move_finish(landed);
                        return Ok(Some(landed));
                    }
                    input.0.scroll(lines, Axis::Vertical)?;
                }
            }
            Ok(None)
        });

        match result {
            Ok(Some(pos)) => {
                self.cursor = Some(pos);
                self.cursor_generation = current_pointer_generation();
                #[cfg(target_os = "macos")]
                if let Some(lines) = scroll_lines_for_mac {
                    std::thread::sleep(std::time::Duration::from_millis(20));
                    // CoreGraphics wheel1 sign is inverted relative to desktop_scroll `lines`
                    // (negative `lines` = scroll up / earlier -> positive `wheel1`).
                    crate::os::ax::macos_impl::post_chunked_scroll_wheel(pos, -lines)?;
                }
                #[cfg(not(target_os = "macos"))]
                let _ = scroll_lines_for_mac;
            }
            Ok(None) => {
                let _ = scroll_lines_for_mac;
            }
            Err(err) => {
                if err.to_string().contains("You moved the pointer") {
                    self.interrupted = true;
                }
                return Err(err);
            }
        }
        if is_scroll {
            return Ok(
                "Scroll completed. Inspect the app UI or capture the window to check whether new content appeared; stop if content is unchanged."
                    .into(),
            );
        }
        Ok("Desktop action completed. Capture a fresh screenshot before another step.".into())
    }

    fn check_cursor(&mut self) -> Result<()> {
        let actual = desktop::with_input(|input| input.cursor_position())?;
        match evaluate_global_cursor(self.cursor, self.cursor_generation, actual) {
            CursorCheckOutcome::Ok {
                baseline,
                generation,
            }
            | CursorCheckOutcome::Refreshed {
                baseline,
                generation,
            } => {
                self.cursor = Some(baseline);
                self.cursor_generation = generation;
            }
            CursorCheckOutcome::UserTakeover => {
                self.interrupted = true;
            }
        }
        if self.interrupted {
            bail!("You moved the pointer. Chief stopped desktop control.");
        }
        Ok(())
    }
}

pub(crate) fn moved(expected: (i32, i32), actual: (i32, i32)) -> bool {
    let dx = f64::from(actual.0) - f64::from(expected.0);
    let dy = f64::from(actual.1) - f64::from(expected.1);
    dx.hypot(dy) > 20.0
}

fn check_cancel(cancel: &AtomicBool) -> Result<()> {
    if cancel.load(Ordering::SeqCst) {
        bail!("Turn stopped");
    }
    Ok(())
}

/// Returns `true` for strictly read-only/navigation keyboard shortcuts that cannot send
/// messages, delete data, submit forms, or mutate state (e.g. PageUp/PageDown, arrows, quick search).
pub fn is_read_navigation_key_combo(raw: &str) -> bool {
    let normalized = raw
        .split('+')
        .map(|part| part.trim().to_ascii_lowercase())
        .collect::<Vec<_>>()
        .join("+");
    matches!(
        normalized.as_str(),
        "pageup"
            | "pagedown"
            | "up"
            | "down"
            | "home"
            | "end"
            | "escape"
            | "cmd+k"
            | "cmd+f"
            | "cmd+l"
    )
}

pub fn key_combo(raw: &str) -> Result<Action> {
    let mut parts: Vec<_> = raw.split('+').map(str::trim).collect();
    let key = parts.pop().context("Missing key")?;
    if parts.len() > 3 {
        bail!("Use at most three modifiers");
    }
    let mut modifiers = Vec::new();
    for modifier in parts {
        let modifier = match modifier.to_ascii_lowercase().as_str() {
            "cmd" | "meta" => Key::Meta,
            "ctrl" => Key::Control,
            "alt" | "option" => Key::Alt,
            "shift" => Key::Shift,
            _ => bail!("Unknown modifier"),
        };
        if modifiers.contains(&modifier) {
            bail!("Duplicate modifier");
        }
        modifiers.push(modifier);
    }
    let key = match key.to_ascii_lowercase().as_str() {
        "return" | "enter" => Key::Return,
        "escape" => Key::Escape,
        "tab" => Key::Tab,
        "space" => Key::Space,
        "backspace" => Key::Backspace,
        "delete" => Key::Delete,
        "up" => Key::UpArrow,
        "down" => Key::DownArrow,
        "left" => Key::LeftArrow,
        "right" => Key::RightArrow,
        "pageup" => Key::PageUp,
        "pagedown" => Key::PageDown,
        "home" => Key::Home,
        "end" => Key::End,
        other if other.len() == 1 && other.as_bytes()[0].is_ascii_alphanumeric() => {
            Key::Unicode(char::from(other.as_bytes()[0]))
        }
        _ => bail!("Unknown shortcut key"),
    };
    Ok(Action::Keys { modifiers, key })
}

fn jpeg(raw: RgbaImage) -> Result<(String, Viewport)> {
    if raw.width() == 0 || raw.height() == 0 {
        bail!("The capture contains no pixels");
    }
    let scale = (f64::from(WIDTH) / f64::from(raw.width()))
        .min(f64::from(HEIGHT) / f64::from(raw.height()));
    let width = ((f64::from(raw.width()) * scale).round() as u32).clamp(1, WIDTH);
    let height = ((f64::from(raw.height()) * scale).round() as u32).clamp(1, HEIGHT);
    let viewport = Viewport {
        left: (WIDTH - width) / 2,
        top: (HEIGHT - height) / 2,
        width,
        height,
    };
    let scaled = imageops::resize(&raw, width, height, FilterType::Triangle);
    let mut canvas = RgbImage::new(WIDTH, HEIGHT);
    for (x, y, pixel) in scaled.enumerate_pixels() {
        canvas.put_pixel(
            x + viewport.left,
            y + viewport.top,
            Rgb([pixel[0], pixel[1], pixel[2]]),
        );
    }
    let mut bytes = Vec::new();
    JpegEncoder::new_with_quality(&mut bytes, 75).encode_image(&canvas)?;
    Ok((STANDARD.encode(bytes), viewport))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn letterboxes_to_exact_size_and_maps_only_display_pixels() {
        let (encoded, viewport) = jpeg(RgbaImage::new(1920, 1080)).unwrap();
        let image = image::load_from_memory(&STANDARD.decode(encoded).unwrap()).unwrap();
        assert_eq!((image.width(), image.height()), (1280, 800));
        assert_eq!(
            viewport.project(640, 400, (1920, 1080)).unwrap(),
            (960, 540)
        );
        assert!(viewport.project(640, 39, (1920, 1080)).is_err());
    }

    #[test]
    fn human_priority_uses_radial_display_distance() {
        assert!(!moved((10, 10), (22, 26)));
        assert!(moved((10, 10), (25, 25)));
    }

    #[test]
    fn relaxed_grounding_allows_desktop_key_after_app_inspect_without_see_screen() {
        let mut gui = Gui::default();
        let ret = key_combo("Return").unwrap();
        let click = Action::Click {
            x: 100,
            y: 100,
            double: false,
        };
        // Neither allowed when ungrounded
        assert!(gui.check_grounding(&ret).is_err());
        assert!(gui.check_grounding(&click).is_err());

        // After inspect_app_ui / capture_window, desktop keys succeed without full see_screen,
        // while coordinate clicks still require a viewport frame.
        gui.mark_app_grounded();
        assert!(gui.check_grounding(&ret).is_ok());
        assert!(gui.check_grounding(&click).is_err());
    }

    #[test]
    fn desktop_scroll_defaults_to_active_window_content_pane_and_projects_explicit_coords() {
        let pane = PaneTarget {
            scroll_point: (980, 440),
            from_ax_scroll_area: true,
        };

        // Omitting x/y targets the frontmost window's main content pane center.
        assert_eq!(
            resolve_desktop_scroll_point(None, None, (1920, 1080), Some(pane)),
            Some((980, 440))
        );
        assert_eq!(
            resolve_desktop_scroll_point(None, None, (1920, 1080), None),
            None
        );

        // Explicit coordinates without a letterboxed frame clamp directly into display bounds.
        assert_eq!(
            resolve_desktop_scroll_point(Some((1100, 520)), None, (1920, 1080), Some(pane)),
            Some((1100, 520))
        );

        // Explicit coordinates with an active 1280x800 viewport frame project onto the display.
        let (_, viewport) = jpeg(RgbaImage::new(1920, 1080)).unwrap();
        let full_frame = ClickFrame::FullDisplay(viewport);
        assert_eq!(
            resolve_desktop_scroll_point(
                Some((640, 400)),
                Some(&full_frame),
                (1920, 1080),
                Some(pane)
            ),
            Some((960, 540))
        );
    }

    #[test]
    fn front_window_click_frame_projects_sidebar_clicks_and_rejects_message_pane_clicks() {
        let meta = WindowFrameMeta {
            app_name: "Telegram".into(),
            pid: 4242,
            window_rect: ScreenRect {
                x: 100.0,
                y: 50.0,
                width: 1200.0,
                height: 800.0,
            },
            image_width: 1500,
            image_height: 1000,
            protect_message_pane: true,
        };

        // Left-sidebar chat row (x=250 in 1500px image -> logical x = 100 + 250.5*1200/1500 = 300)
        let projected = meta.project_safe_click(250, 300).unwrap();
        assert_eq!(projected, (300, 290));
        assert!(meta.is_safe_sidebar_click(250, 300));

        // Right-hand message history pane (x=1000 in 1500px image -> logical x = 900) MUST be rejected!
        assert!(meta.project_safe_click(1000, 500).is_err());
        assert!(!meta.is_safe_sidebar_click(1000, 500));

        // Bottom-right composer area MUST also be rejected!
        assert!(meta.project_safe_click(950, 940).is_err());

        // Out-of-bounds image coordinates are rejected.
        assert!(meta.project_safe_click(1500, 300).is_err());

        // Gui::check_grounding accepts left-sidebar click and rejects message-pane click.
        let mut gui = Gui::default();
        gui.set_window_frame(meta);
        assert!(gui
            .check_grounding(&Action::Click {
                x: 250,
                y: 300,
                double: false
            })
            .is_ok());
        assert!(gui
            .check_grounding(&Action::Click {
                x: 1000,
                y: 500,
                double: false
            })
            .is_err());

        // Non-messaging app allows clicks anywhere inside the captured window bounds.
        let browser_meta = WindowFrameMeta {
            app_name: "Google Chrome".into(),
            pid: 5151,
            window_rect: ScreenRect {
                x: 0.0,
                y: 40.0,
                width: 1400.0,
                height: 900.0,
            },
            image_width: 1400,
            image_height: 900,
            protect_message_pane: false,
        };
        assert_eq!(browser_meta.project_safe_click(1000, 500).unwrap(), (1000, 540));
        assert!(!browser_meta.is_safe_sidebar_click(200, 300));
        assert!(!browser_meta.is_top_left_search_bar_click(150, 50));

        // Top-left search bar zone in Telegram (rel_x < 45% of 1200 = 540, rel_y < 90):
        // Image is 1500x1000 -> window is 1200x800 (scale x=0.8, y=0.8).
        let tg_meta = WindowFrameMeta {
            app_name: "Telegram".into(),
            pid: 4242,
            window_rect: ScreenRect {
                x: 100.0,
                y: 50.0,
                width: 1200.0,
                height: 800.0,
            },
            image_width: 1500,
            image_height: 1000,
            protect_message_pane: true,
        };
        // (200, 60) -> rel (160, 48) -> inside top-left search bar!
        assert!(tg_meta.is_top_left_search_bar_click(200, 60));
        // (200, 200) -> rel (160, 160) -> chat row below search bar (rel_y >= 90) -> NOT search bar!
        assert!(!tg_meta.is_top_left_search_bar_click(200, 200));
        // (750, 60) -> rel (600, 48) -> right pane header (rel_x >= 45%) -> NOT search bar!
        assert!(!tg_meta.is_top_left_search_bar_click(750, 60));
    }

    #[test]
    fn pointer_takeover_tracker_ignores_chief_warps_and_post_approval_grace_but_trips_on_user_move() {
        let mut tracker = ProgrammaticPointerTracker::default();
        let t0 = Instant::now();

        // 1. Steady state: initial baseline recorded; tiny jitter <= 20px stays Ok; >20px trips UserTakeover.
        assert_eq!(
            tracker.evaluate_cursor(None, 0, (400, 400), t0),
            CursorCheckOutcome::Ok {
                baseline: (400, 400),
                generation: 0,
            }
        );
        assert_eq!(
            tracker.evaluate_cursor(Some((400, 400)), 0, (410, 410), t0),
            CursorCheckOutcome::Ok {
                baseline: (400, 400),
                generation: 0,
            }
        );
        assert_eq!(
            tracker.evaluate_cursor(Some((400, 400)), 0, (460, 400), t0),
            CursorCheckOutcome::UserTakeover
        );

        // 2. Chief programmatic warp to (920, 460) (e.g. scan_scroll_ocr / position_cursor_for_scroll):
        //    during active suppression window and right after finish, tracker refreshes baseline to (920, 460)
        //    instead of falsely self-aborting!
        tracker.begin_programmatic_move((920, 460), t0);
        assert_eq!(
            tracker.evaluate_cursor(
                Some((400, 400)),
                0,
                (920, 460),
                t0 + Duration::from_millis(30)
            ),
            CursorCheckOutcome::Refreshed {
                baseline: (920, 460),
                generation: tracker.generation(),
            }
        );
        tracker.finish_programmatic_move((920, 460), t0 + Duration::from_millis(30));
        let post_warp_gen = tracker.generation();

        // Even AFTER suppression window expires, cursor sitting at Chief's warped destination refreshes cleanly.
        let t_settled = t0 + Duration::from_millis(500);
        assert_eq!(
            tracker.evaluate_cursor(Some((400, 400)), 0, (920, 460), t_settled),
            CursorCheckOutcome::Refreshed {
                baseline: (920, 460),
                generation: post_warp_gen,
            }
        );

        // Once settled after Chief's warp, REAL user pointer movement away from (920, 460) trips immediately!
        assert_eq!(
            tracker.evaluate_cursor(Some((920, 460)), post_warp_gen, (700, 460), t_settled),
            CursorCheckOutcome::UserTakeover
        );
        assert_eq!(
            tracker.evaluate_cursor(Some((400, 400)), 0, (700, 460), t_settled),
            CursorCheckOutcome::UserTakeover
        );

        // 3. Post-approval grace window (250ms after clicking Approve action in HUD):
        //    residual hand movement during grace refreshes baseline instead of self-aborting,
        //    then real user movement after grace expires still trips UserTakeover.
        let t_approve = t0 + Duration::from_secs(1);
        tracker.note_user_approval(t_approve);
        let approve_gen = tracker.generation();
        assert_eq!(
            tracker.evaluate_cursor(
                Some((920, 460)),
                post_warp_gen,
                (1180, 120),
                t_approve + Duration::from_millis(120)
            ),
            CursorCheckOutcome::Refreshed {
                baseline: (1180, 120),
                generation: approve_gen,
            }
        );
        // After grace expires, moving away from the refreshed baseline (1180, 120) trips UserTakeover!
        assert_eq!(
            tracker.evaluate_cursor(
                Some((1180, 120)),
                approve_gen,
                (900, 300),
                t_approve + Duration::from_millis(POST_APPROVAL_GRACE_MS + 50)
            ),
            CursorCheckOutcome::UserTakeover
        );
    }
}
