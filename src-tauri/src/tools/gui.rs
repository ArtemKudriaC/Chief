use anyhow::{bail, Context, Result};
use base64::{engine::general_purpose::STANDARD, Engine};
use enigo::{Axis, Button, Coordinate, Direction, Key, Keyboard, Mouse};
use image::{
    codecs::jpeg::JpegEncoder,
    imageops::{self, FilterType},
    Rgb, RgbImage, RgbaImage,
};
use std::sync::atomic::{AtomicBool, Ordering};

use crate::os::{
    ax::{AppAutomation, PaneTarget},
    desktop::{self, Desktop},
    InputControl, ScreenCapture,
};

const WIDTH: u32 = 1280;
const HEIGHT: u32 = 800;
const MAX_STEPS: u8 = 15;

#[derive(Clone, Copy)]
pub struct Viewport {
    left: u32,
    top: u32,
    width: u32,
    height: u32,
}

impl Viewport {
    fn project(self, x: u32, y: u32, display: (i32, i32)) -> Result<(i32, i32)> {
        if x < self.left
            || y < self.top
            || x >= self.left + self.width
            || y >= self.top + self.height
            || display.0 <= 0
            || display.1 <= 0
        {
            bail!("The coordinates are outside the visible display in the screenshot");
        }
        let x = i64::from(x - self.left) * i64::from(display.0) / i64::from(self.width);
        let y = i64::from(y - self.top) * i64::from(display.1) / i64::from(self.height);
        Ok((x as i32, y as i32))
    }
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
///   1280×800 `see_screen` viewport is active and contains `(x, y)`, otherwise treats them as
///   logical screen coordinates clamped inside `display`.
/// - When `(x, y)` are omitted: defaults to the frontmost window's main content pane center
///   (`frontmost_pane.scroll_point`) rather than wherever the mouse cursor happened to sit.
pub fn resolve_desktop_scroll_point(
    explicit: Option<(i32, i32)>,
    frame: Option<Viewport>,
    display: (i32, i32),
    frontmost_pane: Option<PaneTarget>,
) -> Option<(i32, i32)> {
    if let Some((x, y)) = explicit {
        if let Some(vp) = frame {
            if x >= 0 && y >= 0 {
                if let Ok(projected) = vp.project(x as u32, y as u32, display) {
                    return Some(projected);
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
    frame: Option<Viewport>,
    app_grounded: bool,
    steps: u8,
    pub interrupted: bool,
}

impl Gui {
    pub fn mark_app_grounded(&mut self) {
        self.app_grounded = true;
    }

    fn check_grounding(&self, action: &Action) -> Result<()> {
        if self.steps >= MAX_STEPS {
            bail!("The desktop action limit for this turn was reached");
        }
        match action {
            Action::Click { .. } => {
                if self.frame.is_none() {
                    bail!("Capture the current screen before requesting a pointer click");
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
        self.frame = Some(frame);
        Ok(data)
    }

    pub fn preflight(&mut self, action: &Action) -> Result<()> {
        self.check_grounding(action)?;
        self.check_cursor()
    }

    pub fn act(&mut self, action: Action, cancel: &AtomicBool) -> Result<String> {
        self.check_grounding(&action)?;
        let frame = self.frame;
        self.check_cursor()?;
        check_cancel(cancel)?;
        let is_scroll = matches!(action, Action::Scroll { .. });
        self.steps += 1;
        self.frame = None;
        if !is_scroll {
            self.app_grounded = false;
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
        let result = desktop::with_input(move |input| -> Result<Option<(i32, i32)>> {
            let actual = input.cursor_position()?;
            if expected_cursor.is_some_and(|exp| moved(exp, actual)) {
                bail!("You moved the pointer. Chief stopped desktop control.");
            }
            match action {
                Action::Click { x, y, double } => {
                    let frame = frame
                        .context("Capture a fresh screenshot before another pointer click")?;
                    let (x, y) = frame.project(x, y, input.0.main_display()?)?;
                    input.0.move_mouse(x, y, Coordinate::Abs)?;
                    for _ in 0..(if double { 2 } else { 1 }) {
                        input.0.button(Button::Left, Direction::Click)?;
                    }
                    return Ok(Some((x, y)));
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
                    let target =
                        resolve_desktop_scroll_point(explicit, frame, display, frontmost_pane);
                    if let Some((tx, ty)) = target {
                        input.0.move_mouse(tx, ty, Coordinate::Abs)?;
                        #[cfg(not(target_os = "macos"))]
                        {
                            input.0.scroll(lines, Axis::Vertical)?;
                        }
                        return Ok(Some((tx, ty)));
                    }
                    input.0.scroll(lines, Axis::Vertical)?;
                }
            }
            Ok(None)
        });

        match result {
            Ok(Some(pos)) => {
                self.cursor = Some(pos);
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
        if self.cursor.is_some_and(|expected| moved(expected, actual)) {
            self.interrupted = true;
        }
        if self.interrupted {
            bail!("You moved the pointer. Chief stopped desktop control.");
        }
        if self.cursor.is_none() {
            self.cursor = Some(actual);
        }
        Ok(())
    }
}

fn moved(expected: (i32, i32), actual: (i32, i32)) -> bool {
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
            focus_click_point: (1260, 440),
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
        assert_eq!(
            resolve_desktop_scroll_point(Some((640, 400)), Some(viewport), (1920, 1080), Some(pane)),
            Some((960, 540))
        );
    }
}
