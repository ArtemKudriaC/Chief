use anyhow::{Context, Result};
use enigo::{Enigo, Mouse, Settings};

use super::{InputControl, ScreenCapture};

pub struct Desktop;

impl ScreenCapture for Desktop {
    fn capture_main(&self) -> Result<(u32, u32, Vec<u8>)> {
        let monitor = xcap::Monitor::all()?
            .into_iter()
            .find(|monitor| monitor.is_primary().unwrap_or(false))
            .context("No primary display is available")?;
        let image = monitor
            .capture_image()
            .context("Cannot capture the primary display")?;
        Ok((image.width(), image.height(), image.into_raw()))
    }
}

pub struct NativeInput(pub Enigo);

impl NativeInput {
    pub fn new() -> Result<Self> {
        let settings = Settings {
            open_prompt_to_get_permissions: false,
            ..Settings::default()
        };
        Ok(Self(
            Enigo::new(&settings).context("Desktop input is unavailable")?,
        ))
    }
}

impl InputControl for NativeInput {
    fn cursor_position(&self) -> Result<(i32, i32)> {
        Ok(self.0.location()?)
    }
}
