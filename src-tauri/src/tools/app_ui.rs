use anyhow::{bail, Context, Result};
use serde_json::json;
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::Duration;

use crate::os::ax::{
    self, AppAutomation, AxActionKind, WindowInfo, DEFAULT_MAX_NODES, MAX_AX_OUTPUT_BYTES,
};
use crate::tools::{gui, Output};

/// RAII temp-file guard ensuring `/tmp/chief-win-<uuid>.png` is always deleted.
pub struct TempWindowFile(pub PathBuf);

impl Drop for TempWindowFile {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

/// RAII focus-restore guard ensuring focus always returns to the user's previous app.
struct FocusRestoreGuard(Option<i32>);

impl Drop for FocusRestoreGuard {
    fn drop(&mut self) {
        if let Some(pid) = self.0 {
            let _ = crate::os::current().activate_pid(pid);
        }
    }
}

pub async fn list_windows() -> Result<Output> {
    let windows = tokio::task::spawn_blocking(|| crate::os::current().list_windows()).await??;
    let text = if windows.is_empty() {
        "No visible application windows found.".into()
    } else {
        serde_json::to_string(&windows)?
    };
    Ok(Output::text(text))
}

pub async fn inspect_app_ui(app_name: String, max_nodes: Option<usize>) -> Result<Output> {
    let limit = max_nodes.unwrap_or(DEFAULT_MAX_NODES);
    let result =
        tokio::task::spawn_blocking(move || crate::os::current().inspect_app_ui(&app_name, limit))
            .await?;
    match result {
        Ok(snapshot) => Ok(Output::text(ax::format_snapshot(
            &snapshot,
            MAX_AX_OUTPUT_BYTES,
        ))),
        Err(error) => {
            if let Some(denied) = error.downcast_ref::<ax::AccessibilityDenied>() {
                let card = crate::hud::Card {
                    id: crate::hud::new_card_id("accessibility"),
                    collapsed: false,
                    source: Some(crate::hud::CardSource {
                        label: "System Settings".into(),
                        url: Some(ax::ACCESSIBILITY_SETTINGS_URL.into()),
                    }),
                    refresh_prompt: None,
                    body: crate::hud::CardBody::Custom(Box::new(crate::hud::CustomCard {
                        title: "Accessibility access needed".into(),
                        subtitle: Some(denied.message.clone()),
                        badge: Some("Permission".into()),
                        metrics: Vec::new(),
                        chart: None,
                        table: None,
                        sections: Vec::new(),
                        actions: vec![crate::hud::CardLinkAction {
                            label: "Open Accessibility Settings".into(),
                            style: crate::hud::ActionStyle::Primary,
                            url: Some(ax::ACCESSIBILITY_SETTINGS_URL.into()),
                            prompt: None,
                        }],
                    })),
                };
                return Ok(Output {
                    content: vec![json!({"type": "text", "text": denied.message})],
                    card: Some(card),
                });
            }
            Err(error)
        }
    }
}

pub async fn ax_action(
    app_name: String,
    element_id: usize,
    action: AxActionKind,
    value: Option<String>,
) -> Result<Output> {
    let result = tokio::task::spawn_blocking(move || {
        crate::os::current().ax_action(&app_name, element_id, action, value.as_deref())
    })
    .await??;
    Ok(Output::text(serde_json::to_string(&result)?))
}

pub async fn capture_window(app_name: String) -> Result<Output> {
    #[cfg(not(target_os = "macos"))]
    {
        let _ = app_name;
        bail!("Background window capture is available on macOS");
    }

    #[cfg(target_os = "macos")]
    {
        let windows =
            tokio::task::spawn_blocking(|| crate::os::current().list_windows()).await??;
        let target = select_window_for_app(&windows, &app_name)
            .with_context(|| {
                format!("Application “{app_name}” is not running. Call list_windows to check running apps.")
            })?
            .clone();
        if !target.has_window || target.window_id == 0 {
            bail!(
                "{} IS running (pid {}), but has no open window (closed with Cmd+W). Use borrow_focus_read to reopen its window briefly and inspect it.",
                target.app_name,
                target.pid
            );
        }
        if target.hidden {
            bail!(
                "{} IS running (pid {}), but is currently hidden (Cmd+H). Use borrow_focus_read to unhide it briefly and inspect it.",
                target.app_name,
                target.pid
            );
        }
        capture_window_by_info(&target).await
    }
}

#[cfg(target_os = "macos")]
async fn capture_window_by_info(target: &WindowInfo) -> Result<Output> {
    let temp = TempWindowFile(temp_window_path());
    let status = tokio::process::Command::new("/usr/sbin/screencapture")
        .args(["-x", "-l", &target.window_id.to_string()])
        .arg(&temp.0)
        .kill_on_drop(true)
        .status()
        .await
        .context("Could not run macOS screencapture")?;
    if !status.success() || !temp.0.is_file() {
        bail!(
            "Could not capture window {} of {} (grant Screen Recording permission in macOS Privacy & Security)",
            target.window_id,
            target.app_name
        );
    }
    let path = temp.0.clone();
    let encoded =
        tokio::task::spawn_blocking(move || crate::region::encode_for_vision(&path)).await??;
    // Drop guard immediately deletes /tmp/chief-win-<uuid>.png.
    drop(temp);
    let label = if target.title.is_empty() {
        format!("Captured window of {}", target.app_name)
    } else {
        format!("Captured window {:?} of {}", target.title, target.app_name)
    };
    Ok(Output {
        content: vec![
            json!({"type": "text", "text": label}),
            json!({
                "type": "image",
                "source": {"type": "base64", "media_type": "image/jpeg", "data": encoded}
            }),
        ],
        card: None,
    })
}

pub struct BorrowFocusRequest {
    pub app_name: String,
    pub shortcut: Option<String>,
    pub query: Option<String>,
    pub press_enter: bool,
}

/// Validates that any shortcut used during `borrow_focus_read` is strictly read-only navigation.
pub fn validate_read_shortcut(raw: &str) -> Result<String> {
    let normalized = raw.trim().to_ascii_lowercase();
    const ALLOWED: &[&str] = &[
        "cmd+k",
        "cmd+f",
        "cmd+l",
        "escape",
        "tab",
        "down",
        "up",
        "return",
        "enter",
    ];
    if !ALLOWED.contains(&normalized.as_str()) {
        bail!("Only safe read/search navigation shortcuts (Cmd+K, Cmd+F, Cmd+L, Up, Down, Escape, Return, Tab) are allowed during focus borrow");
    }
    Ok(raw.trim().to_owned())
}

pub async fn borrow_focus_read(
    request: BorrowFocusRequest,
    cancel: &AtomicBool,
) -> Result<Output> {
    #[cfg(not(target_os = "macos"))]
    {
        let _ = (request, cancel);
        bail!("Focus-borrow app inspection is available on macOS");
    }

    #[cfg(target_os = "macos")]
    {
        use enigo::{Direction, Key, Keyboard};

        let (prev_pid, target_pid, resolved_name, needs_reopen) = tokio::task::spawn_blocking({
            let name = request.app_name.clone();
            move || -> Result<(Option<i32>, i32, String, bool)> {
                let prev = crate::os::current().frontmost_app().map(|(pid, _)| pid);
                let (pid, resolved) = crate::os::current().find_app_pid(&name)?;
                let wins = crate::os::current().list_windows().unwrap_or_default();
                let has_win = wins.iter().any(|w| w.pid == pid && w.has_window);
                Ok((prev, pid, resolved, !has_win))
            }
        })
        .await??;

        let _restore = FocusRestoreGuard(prev_pid.filter(|&p| p != target_pid));
        tokio::task::spawn_blocking(move || crate::os::current().activate_pid(target_pid))
            .await??;
        if needs_reopen {
            // Reopen main window of a running app whose windows were closed with Cmd+W.
            let _ = tokio::process::Command::new("/usr/bin/open")
                .args(["-a", &resolved_name])
                .status()
                .await;
            tokio::time::sleep(Duration::from_millis(250)).await;
        } else {
            tokio::time::sleep(Duration::from_millis(200)).await;
        }

        if cancel.load(Ordering::SeqCst) {
            bail!("Turn stopped");
        }

        if request.shortcut.is_some() || request.query.is_some() {
            use crate::os::desktop::with_input;
            if let Some(sc) = request.shortcut.clone() {
                tokio::task::spawn_blocking(move || {
                    with_input(move |input| {
                        let gui::Action::Keys { modifiers, key } = gui::key_combo(&sc)? else {
                            bail!("Expected key combo");
                        };
                        for m in &modifiers {
                            input.0.key(*m, Direction::Press)?;
                        }
                        input.0.key(key, Direction::Click)?;
                        for m in modifiers.iter().rev() {
                            let _ = input.0.key(*m, Direction::Release);
                        }
                        Ok(())
                    })
                })
                .await??;
                tokio::time::sleep(Duration::from_millis(120)).await;
            }
            if let Some(q) = request.query.clone() {
                tokio::task::spawn_blocking(move || {
                    with_input(move |input| {
                        input.0.text(&q)?;
                        Ok(())
                    })
                })
                .await??;
                tokio::time::sleep(Duration::from_millis(220)).await;
                if request.press_enter {
                    tokio::task::spawn_blocking(move || {
                        with_input(move |input| {
                            input.0.key(Key::Return, Direction::Click)?;
                            Ok(())
                        })
                    })
                    .await??;
                    tokio::time::sleep(Duration::from_millis(250)).await;
                }
            }
        }

        let windows =
            tokio::task::spawn_blocking(|| crate::os::current().list_windows()).await??;
        let captured = if let Some(win) = select_window_for_app(&windows, &resolved_name)
            .filter(|w| w.has_window && w.window_id != 0)
        {
            capture_window_by_info(win).await.ok()
        } else {
            None
        };
        let ax_text = tokio::task::spawn_blocking({
            let name = resolved_name.clone();
            move || crate::os::current().inspect_app_ui(&name, 80)
        })
        .await
        .ok()
        .and_then(Result::ok)
        .map(|snap| ax::format_snapshot(&snap, 8 * 1024));

        // Explicitly restore focus to user's previous app right away.
        drop(_restore);

        let mut content = Vec::new();
        let mut summary = format!("Briefly inspected {resolved_name} and restored focus.");
        if let Some(ax_dump) = ax_text {
            summary.push('\n');
            summary.push_str(&ax_dump);
        }
        content.push(json!({"type": "text", "text": summary}));
        if let Some(out) = captured {
            for block in out.content {
                if block["type"] == "image" {
                    content.push(block);
                }
            }
        }
        Ok(Output {
            content,
            card: None,
        })
    }
}

pub fn select_window_for_app<'a>(
    windows: &'a [WindowInfo],
    app_name: &str,
) -> Option<&'a WindowInfo> {
    let needle = app_name.trim().to_lowercase();
    if needle.is_empty() {
        return None;
    }
    let aliases: Vec<&str> = match needle.as_str() {
        "telegram" | "telegram desktop" => vec!["telegram", "telegram desktop", "telegram lite"],
        "vscode" | "vs code" | "code" => vec!["visual studio code", "code", "vscode"],
        "chrome" | "google chrome" => vec!["google chrome", "chrome"],
        "iterm" | "iterm2" => vec!["iterm2", "iterm"],
        _ => vec![needle.as_str()],
    };
    let best = |mut list: Vec<&'a WindowInfo>| -> Option<&'a WindowInfo> {
        list.sort_by(|a, b| {
            b.has_window
                .cmp(&a.has_window)
                .then_with(|| b.on_current_space.cmp(&a.on_current_space))
                .then_with(|| (!b.title.trim().is_empty()).cmp(&(!a.title.trim().is_empty())))
        });
        list.into_iter().next()
    };
    for alias in &aliases {
        let exact: Vec<_> = windows
            .iter()
            .filter(|w| w.app_name.to_lowercase() == *alias)
            .collect();
        if let Some(found) = best(exact) {
            return Some(found);
        }
    }
    for alias in &aliases {
        let partial: Vec<_> = windows
            .iter()
            .filter(|w| w.app_name.to_lowercase().contains(alias))
            .collect();
        if let Some(found) = best(partial) {
            return Some(found);
        }
    }
    None
}

#[cfg(target_os = "macos")]
fn temp_window_path() -> PathBuf {
    static SEQ: AtomicU64 = AtomicU64::new(1);
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or_default();
    let seq = SEQ.fetch_add(1, Ordering::Relaxed);
    PathBuf::from(format!(
        "/tmp/chief-win-{}-{nanos}-{seq}.png",
        std::process::id()
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn temp_window_file_is_deleted_on_drop() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("win.png");
        fs::write(&path, b"png").unwrap();
        {
            let _guard = TempWindowFile(path.clone());
            assert!(path.exists());
        }
        assert!(!path.exists(), "window capture temp PNG must be removed on drop");
    }

    #[test]
    fn select_window_prefers_exact_and_titled_window() {
        let windows = vec![
            WindowInfo {
                app_name: "Telegram Lite".into(),
                pid: 1,
                window_id: 10,
                title: "Chats".into(),
                is_frontmost: false,
                on_current_space: true,
                hidden: false,
                has_window: true,
            },
            WindowInfo {
                app_name: "Telegram".into(),
                pid: 2,
                window_id: 20,
                title: String::new(),
                is_frontmost: false,
                on_current_space: true,
                hidden: false,
                has_window: true,
            },
            WindowInfo {
                app_name: "Telegram".into(),
                pid: 2,
                window_id: 21,
                title: "Telegram (3)".into(),
                is_frontmost: false,
                on_current_space: true,
                hidden: false,
                has_window: true,
            },
        ];
        assert_eq!(select_window_for_app(&windows, "telegram").unwrap().window_id, 21);
        assert_eq!(select_window_for_app(&windows, "lite").unwrap().window_id, 10);
        assert!(select_window_for_app(&windows, "NonExistent").is_none());
    }

    #[test]
    fn borrow_focus_allows_only_safe_navigation_shortcuts() {
        assert!(validate_read_shortcut("Cmd+K").is_ok());
        assert!(validate_read_shortcut("Cmd+F").is_ok());
        assert!(validate_read_shortcut("Escape").is_ok());
        assert!(validate_read_shortcut("Cmd+Q").is_err());
        assert!(validate_read_shortcut("Cmd+W").is_err());
        assert!(validate_read_shortcut("Cmd+Enter").is_err());
    }
}
