#![allow(dead_code)]
//! Strongly-typed coordinate system for macOS multi-monitor, Retina, Vision, AppKit, and Tauri overlay math.
//!
//! Coordinate spaces:
//! - [`LogicalPoint`] / [`LogicalRect`]: CoreGraphics global display space in points (top-left origin of primary display, +Y downward).
//! - [`PhysicalRect`]: Backing pixel coordinates (`logical * backing_scale_factor`).
//! - [`NormalizedBottomLeftRect`]: Apple Vision `[0..1]` normalized rect (bottom-left origin, +Y upward).
//! - [`NormalizedTopLeftRect`]: Normalized `[0..1]` rect with top-left origin (+Y downward), e.g. for tool inputs.
//! - [`DisplayLocalRect`]: Tauri overlay CSS logical pixels relative to the target display's top-left origin.
//! - [`NsRect`]: AppKit `NSWindow` global screen coordinates in points (bottom-left origin of primary display, +Y upward).

use serde::{Deserialize, Serialize};

use crate::os::ax::ScreenRect;

/// Default highlight box width/height (in logical points) when projecting a single `image_point`.
pub const DEFAULT_POINT_HIGHLIGHT_LOGICAL_PX: f64 = 44.0;

/// Pixel point `(x, y)` inside an attached screenshot image (top-left origin, in image pixels).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct ImagePoint {
    pub x: f64,
    pub y: f64,
}

impl ImagePoint {
    pub const fn new(x: f64, y: f64) -> Self {
        Self { x, y }
    }
}

/// Pixel rectangle `(x, y, width, height)` inside an attached screenshot image (top-left origin).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct ImageRect {
    pub x: f64,
    pub y: f64,
    pub width: f64,
    pub height: f64,
}

impl ImageRect {
    pub const fn new(x: f64, y: f64, width: f64, height: f64) -> Self {
        Self {
            x,
            y,
            width,
            height,
        }
    }
}

/// Exact mapping between an attached screenshot's pixel dimensions (`image_width x image_height`)
/// and the logical screen rectangle + target display it represents.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct ImageFrameGeometry {
    pub container: LogicalRect,
    pub image_width: u32,
    pub image_height: u32,
    pub display: DisplayGeometry,
}

impl ImageFrameGeometry {
    pub fn is_valid(&self) -> bool {
        self.container.is_valid() && self.image_width > 0 && self.image_height > 0
    }

    pub fn image_point_to_logical(&self, point: ImagePoint) -> Option<LogicalPoint> {
        let width = f64::from(self.image_width);
        let height = f64::from(self.image_height);
        if !self.is_valid() || !(0.0..width).contains(&point.x) || !(0.0..height).contains(&point.y) {
            return None;
        }
        Some(LogicalPoint::new(
            self.container.x + point.x / width * self.container.width,
            self.container.y + point.y / height * self.container.height,
        ))
    }

    /// Projects a pixel point `(x, y)` inside the attached screenshot into a crisp centered
    /// logical rectangle (default `44×44` logical px) in global CoreGraphics coordinates.
    pub fn project_image_point(&self, pt: ImagePoint, box_logical_size: f64) -> Option<LogicalRect> {
        if !self.is_valid() || !pt.x.is_finite() || !pt.y.is_finite() {
            return None;
        }
        let w_px = f64::from(self.image_width);
        let h_px = f64::from(self.image_height);
        let clamped_x = pt.x.clamp(0.0, w_px);
        let clamped_y = pt.y.clamp(0.0, h_px);
        let cx = self.container.x + (clamped_x / w_px) * self.container.width;
        let cy = self.container.y + (clamped_y / h_px) * self.container.height;
        let side = if box_logical_size.is_finite() && box_logical_size >= 16.0 {
            box_logical_size
        } else {
            DEFAULT_POINT_HIGHLIGHT_LOGICAL_PX
        };
        let half = side * 0.5;
        let rect = LogicalRect::new(cx - half, cy - half, side, side).clamp_to(self.container);
        rect.is_valid().then_some(rect)
    }

    /// Projects a pixel rectangle inside the attached screenshot into global CoreGraphics
    /// logical coordinates, enforcing a minimum 16×16 logical px highlight box.
    pub fn project_image_rect(&self, rect: ImageRect) -> Option<LogicalRect> {
        if !self.is_valid()
            || !rect.x.is_finite()
            || !rect.y.is_finite()
            || !rect.width.is_finite()
            || !rect.height.is_finite()
            || rect.width <= 0.0
            || rect.height <= 0.0
        {
            return None;
        }
        let w_px = f64::from(self.image_width);
        let h_px = f64::from(self.image_height);
        let x0 = rect.x.clamp(0.0, w_px);
        let y0 = rect.y.clamp(0.0, h_px);
        let x1 = (rect.x + rect.width).clamp(x0, w_px);
        let y1 = (rect.y + rect.height).clamp(y0, h_px);

        let lx = self.container.x + (x0 / w_px) * self.container.width;
        let ly = self.container.y + (y0 / h_px) * self.container.height;
        let lw = (((x1 - x0) / w_px) * self.container.width).max(16.0);
        let lh = (((y1 - y0) / h_px) * self.container.height).max(16.0);
        let out = LogicalRect::new(lx, ly, lw, lh).clamp_to(self.container);
        out.is_valid().then_some(out)
    }

    pub fn project_image_point_display_local(
        &self,
        pt: ImagePoint,
        box_logical_size: f64,
    ) -> Option<DisplayLocalRect> {
        self.project_image_point(pt, box_logical_size)
            .map(|r| r.to_display_local(&self.display))
    }

    pub fn project_image_rect_display_local(&self, rect: ImageRect) -> Option<DisplayLocalRect> {
        self.project_image_rect(rect)
            .map(|r| r.to_display_local(&self.display))
    }
}

/// CoreGraphics global point in logical points (primary display top-left origin, +Y downward).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct LogicalPoint {
    pub x: f64,
    pub y: f64,
}

impl LogicalPoint {
    pub const fn new(x: f64, y: f64) -> Self {
        Self { x, y }
    }

    pub fn is_finite(self) -> bool {
        self.x.is_finite() && self.y.is_finite()
    }

    pub fn to_i32_pair(self) -> (i32, i32) {
        (self.x.round() as i32, self.y.round() as i32)
    }

    pub fn to_display_local(self, display: &DisplayGeometry) -> (f64, f64) {
        (self.x - display.bounds.x, self.y - display.bounds.y)
    }

    pub fn to_ns_point(self, primary_height: f64) -> (f64, f64) {
        (self.x, primary_height - self.y)
    }
}

/// CoreGraphics global rectangle in logical points (primary display top-left origin, +Y downward).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct LogicalRect {
    pub x: f64,
    pub y: f64,
    pub width: f64,
    pub height: f64,
}

impl LogicalRect {
    pub const fn new(x: f64, y: f64, width: f64, height: f64) -> Self {
        Self {
            x,
            y,
            width,
            height,
        }
    }

    pub fn is_valid(self) -> bool {
        self.x.is_finite()
            && self.y.is_finite()
            && self.width.is_finite()
            && self.height.is_finite()
            && self.width > 0.0
            && self.height > 0.0
    }

    pub fn right(self) -> f64 {
        self.x + self.width
    }

    pub fn bottom(self) -> f64 {
        self.y + self.height
    }

    pub fn center(self) -> LogicalPoint {
        LogicalPoint::new(self.x + self.width * 0.5, self.y + self.height * 0.5)
    }

    pub fn area(self) -> f64 {
        (self.width.max(0.0)) * (self.height.max(0.0))
    }

    pub fn contains_point(self, pt: LogicalPoint) -> bool {
        pt.x >= self.x && pt.x <= self.right() && pt.y >= self.y && pt.y <= self.bottom()
    }

    /// Intersection-over-union (IoU) in `[0.0..=1.0]`.
    pub fn iou(self, other: Self) -> f64 {
        let ix1 = self.x.max(other.x);
        let iy1 = self.y.max(other.y);
        let ix2 = self.right().min(other.right());
        let iy2 = self.bottom().min(other.bottom());
        let iw = (ix2 - ix1).max(0.0);
        let ih = (iy2 - iy1).max(0.0);
        let inter = iw * ih;
        if inter <= 0.0 {
            return 0.0;
        }
        let union = self.area() + other.area() - inter;
        if union <= 0.0 {
            0.0
        } else {
            (inter / union).clamp(0.0, 1.0)
        }
    }

    /// Converts logical points to backing physical pixels using `backing_scale`.
    pub fn to_physical(self, backing_scale: f64) -> PhysicalRect {
        let scale = sanitize_scale(backing_scale);
        PhysicalRect {
            x: self.x * scale,
            y: self.y * scale,
            width: self.width * scale,
            height: self.height * scale,
        }
    }

    /// Converts global CoreGraphics logical rect into display-local CSS logical pixels
    /// relative to `display.bounds` top-left origin.
    pub fn to_display_local(self, display: &DisplayGeometry) -> DisplayLocalRect {
        DisplayLocalRect {
            x: self.x - display.bounds.x,
            y: self.y - display.bounds.y,
            width: self.width,
            height: self.height,
        }
    }

    /// Converts global CoreGraphics logical rect (top-left primary origin) into AppKit `NSRect`
    /// (bottom-left primary origin, +Y upward).
    pub fn to_ns_rect(self, primary_height: f64) -> NsRect {
        NsRect {
            x: self.x,
            y: primary_height - (self.y + self.height),
            width: self.width,
            height: self.height,
        }
    }

    /// Converts a logical rect inside `container` to Apple Vision normalized bottom-left `[0..1]`.
    pub fn to_normalized_bottom_left_in(self, container: LogicalRect) -> NormalizedBottomLeftRect {
        if !container.is_valid() {
            return NormalizedBottomLeftRect::new(0.0, 0.0, 0.0, 0.0);
        }
        let nx = ((self.x - container.x) / container.width).clamp(0.0, 1.0);
        let nw = (self.width / container.width).clamp(0.0, 1.0 - nx);
        let y_top = ((self.y - container.y) / container.height).clamp(0.0, 1.0);
        let nh = (self.height / container.height).clamp(0.0, 1.0 - y_top);
        let ny = (1.0 - y_top - nh).clamp(0.0, 1.0);
        NormalizedBottomLeftRect::new(nx, ny, nw, nh)
    }

    /// Clamps this rectangle to stay inside `bounds` (preserving non-negative dimensions).
    pub fn clamp_to(self, bounds: LogicalRect) -> LogicalRect {
        if !bounds.is_valid() {
            return self;
        }
        let x1 = self.x.clamp(bounds.x, bounds.right());
        let y1 = self.y.clamp(bounds.y, bounds.bottom());
        let x2 = self.right().clamp(x1, bounds.right());
        let y2 = self.bottom().clamp(y1, bounds.bottom());
        LogicalRect::new(x1, y1, (x2 - x1).max(0.0), (y2 - y1).max(0.0))
    }
}

impl From<ScreenRect> for LogicalRect {
    fn from(r: ScreenRect) -> Self {
        Self {
            x: r.x,
            y: r.y,
            width: r.width,
            height: r.height,
        }
    }
}

impl From<LogicalRect> for ScreenRect {
    fn from(r: LogicalRect) -> Self {
        Self {
            x: r.x,
            y: r.y,
            width: r.width,
            height: r.height,
        }
    }
}

/// Backing pixel rectangle (`logical * backing_scale_factor`).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct PhysicalRect {
    pub x: f64,
    pub y: f64,
    pub width: f64,
    pub height: f64,
}

impl PhysicalRect {
    pub const fn new(x: f64, y: f64, width: f64, height: f64) -> Self {
        Self {
            x,
            y,
            width,
            height,
        }
    }

    pub fn to_logical(self, backing_scale: f64) -> LogicalRect {
        let scale = sanitize_scale(backing_scale);
        LogicalRect {
            x: self.x / scale,
            y: self.y / scale,
            width: self.width / scale,
            height: self.height / scale,
        }
    }
}

/// Apple Vision normalized bounding box (`[0.0..=1.0]`, bottom-left origin, +Y upward).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct NormalizedBottomLeftRect {
    pub x: f64,
    pub y: f64,
    pub width: f64,
    pub height: f64,
}

impl NormalizedBottomLeftRect {
    pub const fn new(x: f64, y: f64, width: f64, height: f64) -> Self {
        Self {
            x,
            y,
            width,
            height,
        }
    }

    /// Converts Vision bottom-left `[0..1]` box to top-left `[0..1]`.
    pub fn to_top_left(self) -> NormalizedTopLeftRect {
        let x = self.x.clamp(0.0, 1.0);
        let width = self.width.clamp(0.0, 1.0 - x);
        let height = self.height.clamp(0.0, 1.0);
        let y = (1.0 - (self.y + height)).clamp(0.0, 1.0);
        let clamped_h = height.min(1.0 - y);
        NormalizedTopLeftRect::new(x, y, width, clamped_h)
    }

    /// Projects this Vision normalized box inside `container` into global CoreGraphics [`LogicalRect`].
    pub fn to_logical_in(self, container: LogicalRect) -> LogicalRect {
        self.to_top_left().to_logical_in(container)
    }
}

/// Normalized `[0.0..=1.0]` rectangle with top-left origin (+Y downward).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct NormalizedTopLeftRect {
    pub x: f64,
    pub y: f64,
    pub width: f64,
    pub height: f64,
}

impl NormalizedTopLeftRect {
    pub const fn new(x: f64, y: f64, width: f64, height: f64) -> Self {
        Self {
            x,
            y,
            width,
            height,
        }
    }

    /// Projects this top-left normalized rect inside `container` into global CoreGraphics [`LogicalRect`].
    pub fn to_logical_in(self, container: LogicalRect) -> LogicalRect {
        let x = self.x.clamp(0.0, 1.0);
        let y = self.y.clamp(0.0, 1.0);
        let w = self.width.clamp(0.0, 1.0 - x);
        let h = self.height.clamp(0.0, 1.0 - y);
        LogicalRect {
            x: container.x + x * container.width,
            y: container.y + y * container.height,
            width: w * container.width,
            height: h * container.height,
        }
    }

    /// Converts top-left `[0..1]` box into Vision bottom-left `[0..1]`.
    pub fn to_bottom_left(self) -> NormalizedBottomLeftRect {
        let x = self.x.clamp(0.0, 1.0);
        let y = self.y.clamp(0.0, 1.0);
        let w = self.width.clamp(0.0, 1.0 - x);
        let h = self.height.clamp(0.0, 1.0 - y);
        NormalizedBottomLeftRect::new(x, (1.0 - y - h).clamp(0.0, 1.0), w, h)
    }
}

/// Tauri overlay CSS logical pixels relative to the target display's top-left origin.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct DisplayLocalRect {
    pub x: f64,
    pub y: f64,
    pub width: f64,
    pub height: f64,
}

impl DisplayLocalRect {
    pub const fn new(x: f64, y: f64, width: f64, height: f64) -> Self {
        Self {
            x,
            y,
            width,
            height,
        }
    }

    pub fn to_logical(self, display: &DisplayGeometry) -> LogicalRect {
        LogicalRect {
            x: display.bounds.x + self.x,
            y: display.bounds.y + self.y,
            width: self.width,
            height: self.height,
        }
    }
}

/// AppKit `NSWindow` / `NSScreen` global rectangle (primary display bottom-left origin, +Y upward).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct NsRect {
    pub x: f64,
    pub y: f64,
    pub width: f64,
    pub height: f64,
}

impl NsRect {
    pub const fn new(x: f64, y: f64, width: f64, height: f64) -> Self {
        Self {
            x,
            y,
            width,
            height,
        }
    }

    /// Converts AppKit `NSRect` (bottom-left primary origin) into CoreGraphics [`LogicalRect`].
    pub fn to_logical(self, primary_height: f64) -> LogicalRect {
        LogicalRect {
            x: self.x,
            y: primary_height - (self.y + self.height),
            width: self.width,
            height: self.height,
        }
    }
}

/// Geometry of one active display in CoreGraphics global logical space.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct DisplayGeometry {
    pub display_id: u32,
    pub bounds: LogicalRect,
    pub backing_scale: f64,
    /// Height of the primary display in logical points (needed for AppKit bottom-left Y-flips).
    pub primary_height: f64,
}

impl DisplayGeometry {
    pub fn new(display_id: u32, bounds: LogicalRect, backing_scale: f64, primary_height: f64) -> Self {
        Self {
            display_id,
            bounds,
            backing_scale: sanitize_scale(backing_scale),
            primary_height: if primary_height.is_finite() && primary_height > 0.0 {
                primary_height
            } else {
                bounds.height.max(1.0)
            },
        }
    }

    pub fn physical_size(&self) -> (u32, u32) {
        let p = self.bounds.to_physical(self.backing_scale);
        (p.width.round().max(1.0) as u32, p.height.round().max(1.0) as u32)
    }

    pub fn ns_frame(&self) -> NsRect {
        self.bounds.to_ns_rect(self.primary_height)
    }
}

fn sanitize_scale(scale: f64) -> f64 {
    if scale.is_finite() && scale > 0.0 {
        scale
    } else {
        1.0
    }
}

/// Selects the display that best contains `rect` (largest intersection area, falling back to
/// center-point containment or the first display).
pub fn display_for_rect(displays: &[DisplayGeometry], rect: LogicalRect) -> Option<DisplayGeometry> {
    if displays.is_empty() {
        return None;
    }
    let best_overlap = displays
        .iter()
        .copied()
        .max_by(|a, b| {
            let area = |d: DisplayGeometry| {
                let x1 = d.bounds.x.max(rect.x);
                let y1 = d.bounds.y.max(rect.y);
                let x2 = d.bounds.right().min(rect.right());
                let y2 = d.bounds.bottom().min(rect.bottom());
                (x2 - x1).max(0.0) * (y2 - y1).max(0.0)
            };
            area(*a).total_cmp(&area(*b))
        })?;
    let x1 = best_overlap.bounds.x.max(rect.x);
    let y1 = best_overlap.bounds.y.max(rect.y);
    let x2 = best_overlap.bounds.right().min(rect.right());
    let y2 = best_overlap.bounds.bottom().min(rect.bottom());
    if (x2 - x1) > 0.0 && (y2 - y1) > 0.0 {
        return Some(best_overlap);
    }
    display_for_point(displays, rect.center()).or_else(|| displays.first().copied())
}

/// Selects the display containing `pt`, or nearest display if outside all bounds.
pub fn display_for_point(displays: &[DisplayGeometry], pt: LogicalPoint) -> Option<DisplayGeometry> {
    if let Some(found) = displays.iter().copied().find(|d| d.bounds.contains_point(pt)) {
        return Some(found);
    }
    displays.iter().copied().min_by(|a, b| {
        let dist = |d: DisplayGeometry| {
            let cx = pt.x.clamp(d.bounds.x, d.bounds.right());
            let cy = pt.y.clamp(d.bounds.y, d.bounds.bottom());
            (pt.x - cx).hypot(pt.y - cy)
        };
        dist(*a).total_cmp(&dist(*b))
    })
}

/// Queries live active display geometries on macOS (or returns a default 1440x900 display elsewhere).
pub fn active_displays() -> Vec<DisplayGeometry> {
    #[cfg(target_os = "macos")]
    {
        macos_impl::active_displays()
    }
    #[cfg(not(target_os = "macos"))]
    {
        vec![DisplayGeometry::new(
            0,
            LogicalRect::new(0.0, 0.0, 1440.0, 900.0),
            1.0,
            900.0,
        )]
    }
}

pub fn primary_display() -> DisplayGeometry {
    active_displays()
        .into_iter()
        .next()
        .unwrap_or_else(|| DisplayGeometry::new(0, LogicalRect::new(0.0, 0.0, 1440.0, 900.0), 1.0, 900.0))
}

/// Gap (logical pts) between Chief's virtual cursor tip and the confirmation popover edge.
pub const CONFIRM_CURSOR_GAP: f64 = 14.0;
/// Minimum margin (logical pts) kept between the confirmation popover and `visibleFrame` edges.
pub const CONFIRM_EDGE_PAD: f64 = 10.0;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HorizontalSide {
    Right,
    Left,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VerticalSide {
    Below,
    Above,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ConfirmPlacement {
    pub rect: LogicalRect,
    pub horizontal: HorizontalSide,
    pub vertical: VerticalSide,
}

/// Places a compact confirmation popover `(card_w, card_h)` directly next to the agent's virtual
/// cursor `anchor`, flipping right -> left and below -> above near display edges and clamping
/// strictly inside `visible_frame` (including negative and positive multi-monitor offsets).
pub fn place_confirm_near_cursor(
    anchor: LogicalPoint,
    card_w: f64,
    card_h: f64,
    visible_frame: LogicalRect,
) -> ConfirmPlacement {
    let w = card_w.max(1.0);
    let h = card_h.max(1.0);
    let vf = if visible_frame.is_valid() {
        visible_frame
    } else {
        LogicalRect::new(0.0, 0.0, 1440.0, 900.0)
    };
    let pad_x = CONFIRM_EDGE_PAD.min((vf.width - w).max(0.0) * 0.5);
    let pad_y = CONFIRM_EDGE_PAD.min((vf.height - h).max(0.0) * 0.5);
    let min_x = vf.x + pad_x;
    let max_x = (vf.right() - pad_x - w).max(min_x);
    let min_y = vf.y + pad_y;
    let max_y = (vf.bottom() - pad_y - h).max(min_y);

    let right_x = anchor.x + CONFIRM_CURSOR_GAP;
    let left_x = anchor.x - CONFIRM_CURSOR_GAP - w;
    let (raw_x, horizontal) = if right_x + w <= vf.right() - pad_x {
        (right_x, HorizontalSide::Right)
    } else if left_x >= min_x {
        (left_x, HorizontalSide::Left)
    } else if (vf.right() - anchor.x) >= (anchor.x - vf.x) {
        (right_x, HorizontalSide::Right)
    } else {
        (left_x, HorizontalSide::Left)
    };

    let below_y = anchor.y + CONFIRM_CURSOR_GAP;
    let above_y = anchor.y - CONFIRM_CURSOR_GAP - h;
    let (raw_y, vertical) = if below_y + h <= vf.bottom() - pad_y {
        (below_y, VerticalSide::Below)
    } else if above_y >= min_y {
        (above_y, VerticalSide::Above)
    } else if (vf.bottom() - anchor.y) >= (anchor.y - vf.y) {
        (below_y, VerticalSide::Below)
    } else {
        (above_y, VerticalSide::Above)
    };

    ConfirmPlacement {
        rect: LogicalRect::new(raw_x.clamp(min_x, max_x), raw_y.clamp(min_y, max_y), w, h),
        horizontal,
        vertical,
    }
}

/// Returns the `(DisplayGeometry, visible_frame)` (excluding menu bar & Dock) for the monitor
/// containing `pt` in CoreGraphics logical space.
pub fn visible_frame_for_point(pt: LogicalPoint) -> (DisplayGeometry, LogicalRect) {
    let displays = active_displays();
    let display = display_for_point(&displays, pt).unwrap_or_else(primary_display);
    #[cfg(target_os = "macos")]
    {
        if let Some(vf) = macos_impl::visible_frame_for_display(display) {
            return (display, vf);
        }
    }
    (display, display.bounds)
}

#[cfg(target_os = "macos")]
mod macos_impl {
    use super::*;
    use std::ffi::c_void;

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct CGPoint {
        x: f64,
        y: f64,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct CGSize {
        width: f64,
        height: f64,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct CGRect {
        origin: CGPoint,
        size: CGSize,
    }

    #[link(name = "CoreGraphics", kind = "framework")]
    extern "C" {
        fn CGMainDisplayID() -> u32;
        fn CGGetActiveDisplayList(max_displays: u32, active_displays: *mut u32, display_count: *mut u32) -> i32;
        fn CGDisplayBounds(display: u32) -> CGRect;
        fn CGDisplayCopyDisplayMode(display: u32) -> *const c_void;
        fn CGDisplayModeGetPixelWidth(mode: *const c_void) -> usize;
        fn CGDisplayModeGetWidth(mode: *const c_void) -> usize;
        fn CGDisplayModeRelease(mode: *const c_void);
    }

    fn display_scale(display_id: u32, logical_w: f64) -> f64 {
        unsafe {
            let mode = CGDisplayCopyDisplayMode(display_id);
            if mode.is_null() {
                return 1.0;
            }
            let px_w = CGDisplayModeGetPixelWidth(mode) as f64;
            let pt_w = CGDisplayModeGetWidth(mode) as f64;
            CGDisplayModeRelease(mode);
            let denom = if pt_w > 0.0 { pt_w } else { logical_w };
            if px_w > 0.0 && denom > 0.0 {
                (px_w / denom).clamp(1.0, 4.0)
            } else {
                1.0
            }
        }
    }

    pub fn active_displays() -> Vec<DisplayGeometry> {
        let main_id = unsafe { CGMainDisplayID() };
        let main_rect = unsafe { CGDisplayBounds(main_id) };
        let primary_height = if main_rect.size.height > 0.0 {
            main_rect.size.height
        } else {
            900.0
        };

        let mut ids = [0u32; 16];
        let mut count = 0u32;
        let err = unsafe { CGGetActiveDisplayList(ids.len() as u32, ids.as_mut_ptr(), &mut count) };
        if err != 0 || count == 0 {
            let bounds = LogicalRect::new(
                main_rect.origin.x,
                main_rect.origin.y,
                main_rect.size.width.max(1.0),
                primary_height,
            );
            let scale = display_scale(main_id, bounds.width);
            return vec![DisplayGeometry::new(main_id, bounds, scale, primary_height)];
        }

        let mut out = Vec::with_capacity(count as usize);
        for &id in &ids[..(count as usize).min(ids.len())] {
            let r = unsafe { CGDisplayBounds(id) };
            let bounds = LogicalRect::new(
                r.origin.x,
                r.origin.y,
                r.size.width.max(1.0),
                r.size.height.max(1.0),
            );
            let scale = display_scale(id, bounds.width);
            out.push(DisplayGeometry::new(id, bounds, scale, primary_height));
        }
        // Keep primary display first for deterministic fallback.
        if let Some(pos) = out.iter().position(|d| d.display_id == main_id) {
            if pos != 0 {
                out.swap(0, pos);
            }
        }
        out
    }

    /// Queries AppKit `NSScreen.screens` for the `visibleFrame` (excluding menu bar & Dock)
    /// matching `display.display_id`, converted into CoreGraphics logical coordinates.
    pub fn visible_frame_for_display(display: DisplayGeometry) -> Option<LogicalRect> {
        use objc2::rc::autoreleasepool;
        use objc2::runtime::AnyObject;
        use objc2::{class, msg_send};
        use objc2_foundation::{NSRect, NSString};

        autoreleasepool(|_| unsafe {
            let screens: *mut AnyObject = msg_send![class!(NSScreen), screens];
            if screens.is_null() {
                return None;
            }
            let count: usize = msg_send![screens, count];
            let key = NSString::from_str("NSScreenNumber");
            for idx in 0..count {
                let screen: *mut AnyObject = msg_send![screens, objectAtIndex: idx];
                if screen.is_null() {
                    continue;
                }
                let desc: *mut AnyObject = msg_send![screen, deviceDescription];
                if desc.is_null() {
                    continue;
                }
                let num: *mut AnyObject = msg_send![desc, objectForKey: &*key];
                if num.is_null() {
                    continue;
                }
                let screen_id: u32 = msg_send![num, unsignedIntValue];
                if screen_id == display.display_id {
                    let vf: NSRect = msg_send![screen, visibleFrame];
                    let rect = NsRect::new(vf.origin.x, vf.origin.y, vf.size.width, vf.size.height)
                        .to_logical(display.primary_height);
                    if rect.is_valid() {
                        return Some(rect);
                    }
                }
            }
            None
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn retina_2x_logical_and_physical_roundtrip() {
        let logical = LogicalRect::new(120.0, 80.0, 300.0, 44.0);
        let physical = logical.to_physical(2.0);
        assert_eq!(physical, PhysicalRect::new(240.0, 160.0, 600.0, 88.0));
        assert_eq!(physical.to_logical(2.0), logical);
    }

    #[test]
    fn vision_bottom_left_to_cg_top_left_and_roundtrip() {
        let window = LogicalRect::new(100.0, 50.0, 1000.0, 800.0);
        // Vision box near top-left: x=0.10, width=0.25, height=0.05, bottom y=0.85 -> top y = 0.10
        let vision = NormalizedBottomLeftRect::new(0.10, 0.85, 0.25, 0.05);
        let cg = vision.to_logical_in(window);
        assert!((cg.x - 200.0).abs() < 1e-6);
        assert!((cg.y - 130.0).abs() < 1e-6);
        assert!((cg.width - 250.0).abs() < 1e-6);
        assert!((cg.height - 40.0).abs() < 1e-6);

        let back = cg.to_normalized_bottom_left_in(window);
        assert!((back.x - vision.x).abs() < 1e-6);
        assert!((back.y - vision.y).abs() < 1e-6);
        assert!((back.width - vision.width).abs() < 1e-6);
        assert!((back.height - vision.height).abs() < 1e-6);
    }

    #[test]
    fn cg_top_left_and_nswindow_bottom_left_y_flip() {
        let primary_h = 982.0;
        let cg = LogicalRect::new(200.0, 100.0, 400.0, 60.0);
        let ns = cg.to_ns_rect(primary_h);
        // Bottom edge in CG is 160 -> NS y = 982 - 160 = 822
        assert_eq!(ns, NsRect::new(200.0, 822.0, 400.0, 60.0));
        assert_eq!(ns.to_logical(primary_h), cg);
    }

    #[test]
    fn secondary_monitor_negative_and_positive_offsets_map_to_display_local() {
        let primary = DisplayGeometry::new(
            1,
            LogicalRect::new(0.0, 0.0, 1512.0, 982.0),
            2.0,
            982.0,
        );
        // Secondary monitor positioned to the left of primary (negative X) and shifted vertically.
        let left_monitor = DisplayGeometry::new(
            2,
            LogicalRect::new(-1920.0, -100.0, 1920.0, 1080.0),
            1.0,
            982.0,
        );
        // Secondary monitor to the right of primary.
        let right_monitor = DisplayGeometry::new(
            3,
            LogicalRect::new(1512.0, 0.0, 2560.0, 1440.0),
            2.0,
            982.0,
        );
        let displays = [primary, left_monitor, right_monitor];

        // Target control on the left monitor at global (-1500, 200) -> local (420, 300).
        let target_left = LogicalRect::new(-1500.0, 200.0, 140.0, 32.0);
        let chosen = display_for_rect(&displays, target_left).unwrap();
        assert_eq!(chosen.display_id, 2);
        let local = target_left.to_display_local(&chosen);
        assert_eq!(local, DisplayLocalRect::new(420.0, 300.0, 140.0, 32.0));
        assert_eq!(local.to_logical(&chosen), target_left);

        // Target control on the right monitor at global (1812, 120) -> local (300, 120).
        let target_right = LogicalRect::new(1812.0, 120.0, 200.0, 40.0);
        let chosen_r = display_for_rect(&displays, target_right).unwrap();
        assert_eq!(chosen_r.display_id, 3);
        let local_r = target_right.to_display_local(&chosen_r);
        assert_eq!(local_r, DisplayLocalRect::new(300.0, 120.0, 200.0, 40.0));
        assert_eq!(local_r.to_logical(&chosen_r), target_right);

        // AppKit NS frame for right monitor (CG y=0..1440, primary_h=982 -> NS y = 982 - 1440 = -458)
        let ns_right = right_monitor.ns_frame();
        assert_eq!(ns_right, NsRect::new(1512.0, -458.0, 2560.0, 1440.0));
        assert_eq!(ns_right.to_logical(982.0), right_monitor.bounds);
    }

    #[test]
    fn image_point_and_image_rect_project_accurately_across_retina_and_downscaled_screenshots() {
        // Retina 2x secondary display at x=1512, y=0, logical 1920x1080.
        let disp = DisplayGeometry::new(
            2,
            LogicalRect::new(1512.0, 0.0, 1920.0, 1080.0),
            2.0,
            982.0,
        );
        // Browser window on secondary display at global (1612, 60) sized 1200x800 logical pts.
        // Screenshot was downscaled to 1440x960 px (scale 1.2 px per logical pt).
        let frame = ImageFrameGeometry {
            container: LogicalRect::new(1612.0, 60.0, 1200.0, 800.0),
            image_width: 1440,
            image_height: 960,
            display: disp,
        };

        // Search icon spotted in screenshot at (240, 84) px -> logical offset (200, 70) inside window
        // -> global (1812, 130) -> display-local (300, 130), centered 44x44 box -> (278, 108, 44, 44).
        let local_pt = frame
            .project_image_point_display_local(
                ImagePoint::new(240.0, 84.0),
                DEFAULT_POINT_HIGHLIGHT_LOGICAL_PX,
            )
            .unwrap();
        assert!((local_pt.x - 278.0).abs() < 1e-6);
        assert!((local_pt.y - 108.0).abs() < 1e-6);
        assert!((local_pt.width - 44.0).abs() < 1e-6);
        assert!((local_pt.height - 44.0).abs() < 1e-6);

        // Explicit image_rect (120, 60, 240, 48) px -> logical offset (100, 50, 200, 40) inside window
        // -> global (1712, 110, 200, 40) -> display-local (200, 110, 200, 40).
        let local_rect = frame
            .project_image_rect_display_local(ImageRect::new(120.0, 60.0, 240.0, 48.0))
            .unwrap();
        assert!((local_rect.x - 200.0).abs() < 1e-6);
        assert!((local_rect.y - 110.0).abs() < 1e-6);
        assert!((local_rect.width - 200.0).abs() < 1e-6);
        assert!((local_rect.height - 40.0).abs() < 1e-6);
    }

    #[test]
    fn active_window_960px_tight_crop_round_trips_zero_offset_on_retina() {
        // Retina 2x primary MacBook display (1512x982 logical pts).
        let disp = DisplayGeometry::new(1, LogicalRect::new(0.0, 0.0, 1512.0, 982.0), 2.0, 982.0);
        // Active browser window at non-zero origin (120, 48), logical 1280x800,
        // tightly cropped and downscaled to max_edge=960 -> 960x600 px (scale 0.75 px/pt).
        let frame = ImageFrameGeometry {
            container: LogicalRect::new(120.0, 48.0, 1280.0, 800.0),
            image_width: 960,
            image_height: 600,
            display: disp,
        };
        // Icon at global logical (320, 128), size 32x32 -> window-local (200, 80) -> image (150, 60), size 24x24.
        let projected = frame
            .project_image_rect_display_local(ImageRect::new(150.0, 60.0, 24.0, 24.0))
            .unwrap();
        assert!((projected.x - 320.0).abs() < 1e-6);
        assert!((projected.y - 128.0).abs() < 1e-6);
        assert!((projected.width - 32.0).abs() < 1e-6);
        assert!((projected.height - 32.0).abs() < 1e-6);

        // Image point at center (162, 72) -> global logical center (336, 144) -> 44x44 box at (314, 122).
        let pt_box = frame
            .project_image_point_display_local(ImagePoint::new(162.0, 72.0), 44.0)
            .unwrap();
        assert!((pt_box.x - 314.0).abs() < 1e-6);
        assert!((pt_box.y - 122.0).abs() < 1e-6);
    }

    #[test]
    fn confirm_card_clamps_and_flips_cleanly_at_all_four_edges_and_multimonitor_offsets() {
        let card_w = 312.0;
        let card_h = 124.0;
        // Primary display visibleFrame (menu bar 25pt at top, Dock 52pt at bottom).
        let primary_vf = LogicalRect::new(0.0, 25.0, 1512.0, 905.0);

        let assert_inside = |placed: ConfirmPlacement, vf: LogicalRect, label: &str| {
            assert!(
                placed.rect.x >= vf.x + CONFIRM_EDGE_PAD - 1e-6,
                "{label}: left clipped ({} < {})",
                placed.rect.x,
                vf.x + CONFIRM_EDGE_PAD
            );
            assert!(
                placed.rect.right() <= vf.right() - CONFIRM_EDGE_PAD + 1e-6,
                "{label}: right clipped ({} > {})",
                placed.rect.right(),
                vf.right() - CONFIRM_EDGE_PAD
            );
            assert!(
                placed.rect.y >= vf.y + CONFIRM_EDGE_PAD - 1e-6,
                "{label}: top clipped ({} < {})",
                placed.rect.y,
                vf.y + CONFIRM_EDGE_PAD
            );
            assert!(
                placed.rect.bottom() <= vf.bottom() - CONFIRM_EDGE_PAD + 1e-6,
                "{label}: bottom clipped ({} > {})",
                placed.rect.bottom(),
                vf.bottom() - CONFIRM_EDGE_PAD
            );
        };

        // Center of screen: defaults to Right & Below cursor tip.
        let center = place_confirm_near_cursor(LogicalPoint::new(600.0, 400.0), card_w, card_h, primary_vf);
        assert_eq!(center.horizontal, HorizontalSide::Right);
        assert_eq!(center.vertical, VerticalSide::Below);
        assert_inside(center, primary_vf, "center");

        // Right edge: flips Left.
        let right = place_confirm_near_cursor(LogicalPoint::new(1495.0, 400.0), card_w, card_h, primary_vf);
        assert_eq!(right.horizontal, HorizontalSide::Left);
        assert_eq!(right.vertical, VerticalSide::Below);
        assert_inside(right, primary_vf, "right edge");

        // Left edge: stays Right and clamped inside left pad.
        let left = place_confirm_near_cursor(LogicalPoint::new(4.0, 400.0), card_w, card_h, primary_vf);
        assert_eq!(left.horizontal, HorizontalSide::Right);
        assert_inside(left, primary_vf, "left edge");

        // Bottom edge (near Dock): flips Above.
        let bottom = place_confirm_near_cursor(LogicalPoint::new(600.0, 915.0), card_w, card_h, primary_vf);
        assert_eq!(bottom.vertical, VerticalSide::Above);
        assert_inside(bottom, primary_vf, "bottom edge");

        // Top edge (near menu bar): stays Below and never overlaps menu bar.
        let top = place_confirm_near_cursor(LogicalPoint::new(600.0, 26.0), card_w, card_h, primary_vf);
        assert_eq!(top.vertical, VerticalSide::Below);
        assert_inside(top, primary_vf, "top edge");

        // Secondary left monitor with negative X & Y offsets: bottom-right corner flips Left + Above!
        let left_monitor_vf = LogicalRect::new(-1920.0, -100.0, 1920.0, 1055.0);
        for (label, pt, exp_h, exp_v) in [
            ("neg-mon top-left", LogicalPoint::new(-1915.0, -96.0), HorizontalSide::Right, VerticalSide::Below),
            ("neg-mon top-right", LogicalPoint::new(-8.0, -96.0), HorizontalSide::Left, VerticalSide::Below),
            ("neg-mon bottom-left", LogicalPoint::new(-1915.0, 945.0), HorizontalSide::Right, VerticalSide::Above),
            ("neg-mon bottom-right", LogicalPoint::new(-8.0, 945.0), HorizontalSide::Left, VerticalSide::Above),
        ] {
            let placed = place_confirm_near_cursor(pt, card_w, card_h, left_monitor_vf);
            assert_eq!(placed.horizontal, exp_h, "{label}");
            assert_eq!(placed.vertical, exp_v, "{label}");
            assert_inside(placed, left_monitor_vf, label);
        }

        // Secondary right monitor with positive X offset.
        let right_monitor_vf = LogicalRect::new(1512.0, 25.0, 2560.0, 1415.0);
        let br_right = place_confirm_near_cursor(LogicalPoint::new(4060.0, 1430.0), card_w, card_h, right_monitor_vf);
        assert_eq!(br_right.horizontal, HorizontalSide::Left);
        assert_eq!(br_right.vertical, VerticalSide::Above);
        assert_inside(br_right, right_monitor_vf, "pos-mon bottom-right");
    }
}
