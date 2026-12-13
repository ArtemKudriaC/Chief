use anyhow::{Context, Result};
use enigo::{Enigo, Mouse, Settings};
use std::sync::OnceLock;

use super::{InputControl, ScreenCapture};

static MAIN_APP: OnceLock<tauri::AppHandle> = OnceLock::new();

/// Registers the Tauri `AppHandle` so macOS HIToolbox (`enigo`) calls from worker
/// threads safely dispatch onto the AppKit main thread.
pub fn init_main_thread(app: tauri::AppHandle) {
    let _ = MAIN_APP.set(app);
}

/// Runs an `enigo` input closure on the macOS main thread to avoid HIToolbox
/// `dispatch_assert_queue(main_queue)` SIGTRAP crashes on worker threads.
pub fn with_input<T: Send + 'static>(
    f: impl FnOnce(&mut NativeInput) -> Result<T> + Send + 'static,
) -> Result<T> {
    #[cfg(target_os = "macos")]
    {
        extern "C" {
            fn pthread_main_np() -> i32;
        }
        if unsafe { pthread_main_np() } == 0 {
            if let Some(app) = MAIN_APP.get() {
                let (tx, rx) = std::sync::mpsc::sync_channel(1);
                app.run_on_main_thread(move || {
                    let res = NativeInput::new().and_then(|mut input| f(&mut input));
                    let _ = tx.send(res);
                })
                .map_err(|e| anyhow::anyhow!("Could not dispatch input to main thread: {e}"))?;
                return rx
                    .recv()
                    .map_err(|_| anyhow::anyhow!("Main thread input worker dropped"))?;
            }
        }
    }
    let mut input = NativeInput::new()?;
    f(&mut input)
}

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
