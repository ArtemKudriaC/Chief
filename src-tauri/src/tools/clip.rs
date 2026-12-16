use anyhow::{bail, Context, Result};
use serde_json::Value;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use crate::os::ax::ScreenRect;

const KEEP_CLIPS: usize = 10;

pub fn clip_seconds(input: &Value) -> Result<Option<u64>> {
    match input.get("clip_seconds") {
        None | Some(Value::Null) => Ok(None),
        Some(value) => {
            let seconds = value
                .as_f64()
                .filter(|seconds| seconds.is_finite())
                .context("clip_seconds must be a number from 1 to 5")?;
            Ok(Some((seconds.round() as i64).clamp(1, 5) as u64))
        }
    }
}

pub fn clips_dir() -> PathBuf {
    crate::config::Config::chief_dir().join("clips")
}

pub fn screencapture_args(rect: Option<ScreenRect>, seconds: u64, out: &Path) -> Vec<String> {
    let mut args = vec!["-v".into(), "-V".into(), seconds.to_string(), "-x".into()];
    if let Some(rect) = rect.filter(|rect| rect.width >= 1.0 && rect.height >= 1.0) {
        args.push("-R".into());
        args.push(format!(
            "{},{},{},{}",
            rect.x.round(),
            rect.y.round(),
            rect.width.round(),
            rect.height.round()
        ));
    }
    args.push(out.display().to_string());
    args
}

pub async fn record(rect: Option<ScreenRect>, seconds: u64, cancel: &AtomicBool) -> Result<PathBuf> {
    let dir = clips_dir();
    std::fs::create_dir_all(&dir)?;
    let millis = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis())
        .unwrap_or(0);
    let raw = dir.join(format!(".clip-{millis:013}.mov"));
    let clip = dir.join(format!("clip-{millis:013}.mp4"));
    let mut child = tokio::process::Command::new("/usr/sbin/screencapture")
        .args(screencapture_args(rect, seconds, &raw))
        .kill_on_drop(true)
        .spawn()
        .context("Could not start screencapture")?;
    let status = loop {
        if cancel.load(Ordering::Acquire) {
            let _ = child.kill().await;
            let _ = std::fs::remove_file(&raw);
            bail!("Turn stopped");
        }
        if let Some(status) = child.try_wait()? {
            break status;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    };
    if !status.success() || !raw.exists() {
        let _ = std::fs::remove_file(&raw);
        bail!("Screen recording failed; check Screen Recording permission for Chief");
    }
    let converted = tokio::process::Command::new("/usr/bin/avconvert")
        .args(["--source"])
        .arg(&raw)
        .args(["--preset", "PresetPassthrough", "--output"])
        .arg(&clip)
        .output()
        .await
        .context("Could not start avconvert")?;
    let _ = std::fs::remove_file(&raw);
    if !converted.status.success() || !clip.exists() {
        bail!("Could not convert the screen clip to MP4");
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&clip, std::fs::Permissions::from_mode(0o600))?;
    }
    rotate(&dir, KEEP_CLIPS)?;
    Ok(clip)
}

pub fn rotate(dir: &Path, keep: usize) -> Result<()> {
    let mut clips: Vec<PathBuf> = std::fs::read_dir(dir)?
        .filter_map(Result::ok)
        .map(|entry| entry.path())
        .filter(|path| {
            path.extension().is_some_and(|ext| ext == "mp4")
                && path
                    .file_name()
                    .and_then(|name| name.to_str())
                    .is_some_and(|name| name.starts_with("clip-"))
        })
        .collect();
    clips.sort();
    let excess = clips.len().saturating_sub(keep);
    for old in clips.drain(..excess) {
        let _ = std::fs::remove_file(old);
    }
    Ok(())
}

#[cfg(target_os = "macos")]
pub fn copy_file_url(path: &Path) -> Result<()> {
    use objc2::runtime::AnyObject;
    use objc2::{class, msg_send};
    use objc2_foundation::NSString;
    let path = NSString::from_str(&path.display().to_string());
    unsafe {
        let url: *mut AnyObject = msg_send![class!(NSURL), fileURLWithPath: &*path];
        let objects: *mut AnyObject = msg_send![class!(NSArray), arrayWithObject: url];
        let pasteboard: *mut AnyObject = msg_send![class!(NSPasteboard), generalPasteboard];
        if url.is_null() || objects.is_null() || pasteboard.is_null() {
            bail!("Could not access the clipboard");
        }
        let _: isize = msg_send![pasteboard, clearContents];
        let written: bool = msg_send![pasteboard, writeObjects: objects];
        if !written {
            bail!("Could not put the clip on the clipboard");
        }
    }
    Ok(())
}

#[cfg(not(target_os = "macos"))]
pub fn copy_file_url(_path: &Path) -> Result<()> {
    bail!("Screen clips are available on macOS")
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn clip_seconds_is_optional_and_clamped_to_one_to_five() {
        assert_eq!(clip_seconds(&json!({"mode": "front_window"})).unwrap(), None);
        assert_eq!(clip_seconds(&json!({"clip_seconds": 3})).unwrap(), Some(3));
        assert_eq!(clip_seconds(&json!({"clip_seconds": 0})).unwrap(), Some(1));
        assert_eq!(clip_seconds(&json!({"clip_seconds": 60})).unwrap(), Some(5));
        assert!(clip_seconds(&json!({"clip_seconds": "three"})).is_err());
    }

    #[test]
    fn window_clips_record_only_the_window_rect() {
        let out = Path::new("/tmp/x.mov");
        let rect = ScreenRect { x: 10.4, y: 20.0, width: 800.0, height: 600.6 };
        assert_eq!(
            screencapture_args(Some(rect), 3, out),
            ["-v", "-V", "3", "-x", "-R", "10,20,800,601", "/tmp/x.mov"]
        );
        assert_eq!(screencapture_args(None, 2, out), ["-v", "-V", "2", "-x", "/tmp/x.mov"]);
    }

    #[test]
    fn keeps_only_the_last_ten_clips() {
        let dir = tempfile::tempdir().unwrap();
        for index in 0..12 {
            std::fs::write(dir.path().join(format!("clip-{index:013}.mp4")), b"x").unwrap();
        }
        std::fs::write(dir.path().join("notes.txt"), b"x").unwrap();
        rotate(dir.path(), 10).unwrap();
        let mut left: Vec<String> = std::fs::read_dir(dir.path())
            .unwrap()
            .map(|entry| entry.unwrap().file_name().into_string().unwrap())
            .collect();
        left.sort();
        assert_eq!(left.len(), 11);
        assert_eq!(left[0], "clip-0000000000002.mp4");
        assert!(left.contains(&"notes.txt".to_string()));
    }

    #[tokio::test]
    #[ignore = "records the real screen; needs Screen Recording permission"]
    async fn records_a_real_three_second_mp4_and_copies_its_url() {
        let clip = record(None, 3, &AtomicBool::new(false)).await.unwrap();
        let bytes = std::fs::read(&clip).unwrap();
        assert_eq!(&bytes[4..8], b"ftyp");
        assert_ne!(&bytes[8..12], b"qt  ");
        copy_file_url(&clip).unwrap();
        println!("clip: {} ({} bytes)", clip.display(), bytes.len());
    }
}
