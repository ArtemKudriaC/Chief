use crate::os::{ax::ScreenRect, coords::DisplayGeometry, pointer_guard};

pub fn record_programmatic_move_start(_target: (i32, i32)) {
    pointer_guard::begin_synthetic_op();
}

pub fn record_programmatic_move_finish(_actual: (i32, i32)) {
    pointer_guard::finish_synthetic_op();
}

#[derive(Clone, Debug, PartialEq)]
pub struct WindowFrameMeta {
    pub app_name: String,
    pub pid: i32,
    pub window_rect: ScreenRect,
    pub image_width: u32,
    pub image_height: u32,
    pub captured_display: Option<DisplayGeometry>,
}
