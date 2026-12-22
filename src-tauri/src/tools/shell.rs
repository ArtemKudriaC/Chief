use anyhow::{bail, Context, Result};
use reqwest::Url;
use std::{path::PathBuf, process::Stdio, time::Duration};
use tokio::{
    io::{AsyncRead, AsyncReadExt},
    process::Command,
};

pub fn web_url(raw: &str) -> Result<Url> {
    let url = Url::parse(raw).context("Expected an absolute HTTP or HTTPS URL")?;
    if !matches!(url.scheme(), "http" | "https")
        || url.host_str().is_none()
        || !url.username().is_empty()
        || url.password().is_some()
    {
        bail!("Only HTTP or HTTPS URLs without embedded credentials are supported");
    }
    Ok(url)
}

fn open_in_browser_args<'a>(url: &'a Url, front_app: Option<&'a str>) -> Option<[&'a str; 3]> {
    front_app.filter(|app| super::sequence::is_browser(app)).map(|app| ["-a", app, url.as_str()])
}

pub async fn open_url(url: Url) -> Result<String> {
    #[cfg(target_os = "macos")]
    {
        use crate::os::ax::AppAutomation;
        let front = crate::os::current().frontmost_app().map(|(_, name)| name);
        if let Some(args) = open_in_browser_args(&url, front.as_deref()) {
            let opened = Command::new("/usr/bin/open").args(args).kill_on_drop(true).status().await;
            if opened.is_ok_and(|status| status.success()) {
                return Ok(format!("Opened the URL in {}", args[1]));
            }
        }
    }
    open::that_detached(url.as_str())?;
    Ok("Opened the URL".into())
}

pub async fn open_app(name: String, background: bool) -> Result<String> {
    #[cfg(target_os = "macos")]
    {
        use crate::os::ax::AppAutomation;
        let mut cmd = Command::new("/usr/bin/open");
        if background {
            cmd.arg("-g");
        }
        let status = cmd
            .args(["-a", &name])
            .kill_on_drop(true)
            .status()
            .await?;
        if !status.success() {
            bail!("The OS launcher could not open {name}");
        }
        // Poll briefly (up to 3s in 200ms steps) until the app's PID and at least one window appear.
        let mut last_pid = None;
        for _ in 0..15 {
            let probe_name = name.clone();
            let check = tokio::task::spawn_blocking(move || {
                let os = crate::os::current();
                let pid = os.find_app_pid(&probe_name).ok();
                let has_window = pid.as_ref().is_some_and(|(p, _)| {
                    os.list_windows()
                        .unwrap_or_default()
                        .iter()
                        .any(|w| w.pid == *p && w.has_window)
                });
                (pid, has_window)
            })
            .await?;
            if let Some((pid, resolved)) = check.0 {
                last_pid = Some((pid, resolved.clone()));
                if check.1 {
                    return Ok(if background {
                        format!("Opened {resolved} in the background (pid {pid}, window ready)")
                    } else {
                        format!("Opened {resolved} (pid {pid}, window ready)")
                    });
                }
            }
            tokio::time::sleep(Duration::from_millis(200)).await;
        }
        if let Some((pid, resolved)) = last_pid {
            return Ok(if background {
                format!("Opened {resolved} in the background (pid {pid}; window still initializing)")
            } else {
                format!("Opened {resolved} (pid {pid}; window still initializing)")
            });
        }
        Ok(if background {
            format!("Opened {name} in the background")
        } else {
            format!("Opened {name}")
        })
    }
    #[cfg(target_os = "linux")]
    {
        let _ = background;
        let status = Command::new("gtk-launch")
            .arg(&name)
            .kill_on_drop(true)
            .status()
            .await?;
        if !status.success() {
            bail!("The OS launcher could not open {name}");
        }
        Ok(format!("Opened {name}"))
    }
    #[cfg(not(any(target_os = "macos", target_os = "linux")))]
    {
        let _ = (name, background);
        bail!("Open app is unavailable on this platform")
    }
}

pub struct CommandLine {
    pub program: PathBuf,
    pub args: Vec<String>,
}

impl CommandLine {
    pub fn preview(&self) -> String {
        let program = self.program.display().to_string();
        std::iter::once(program.as_str())
            .chain(self.args.iter().map(String::as_str))
            .map(|part| format!("{part:?}"))
            .collect::<Vec<_>>()
            .join(" ")
    }

    pub async fn run(self) -> Result<String> {
        let mut command = Command::new(&self.program);
        command
            .args(&self.args)
            .env_clear()
            .env("PATH", "/usr/bin:/bin:/usr/sbin:/sbin")
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true);
        if let Some(home) = dirs::home_dir() {
            command.current_dir(&home).env("HOME", home);
        }
        let mut child = command
            .spawn()
            .context("Could not start the configured command")?;
        let stdout = child.stdout.take().context("Missing stdout pipe")?;
        let stderr = child.stderr.take().context("Missing stderr pipe")?;
        let (status, stdout, stderr) = tokio::time::timeout(Duration::from_secs(25), async {
            tokio::try_join!(child.wait(), bounded_output(stdout), bounded_output(stderr))
        })
        .await
        .context("Configured command timed out")??;
        if !status.success() {
            bail!("Command exited with {status}\n{stderr}");
        }
        Ok(if stdout.trim().is_empty() {
            "Command completed".into()
        } else {
            stdout
        })
    }
}

async fn bounded_output(mut pipe: impl AsyncRead + Unpin) -> std::io::Result<String> {
    const LIMIT: usize = 8 * 1024;
    let mut buffer = [0; 4096];
    let mut output = Vec::new();
    let mut truncated = false;
    loop {
        let n = pipe.read(&mut buffer).await?;
        if n == 0 {
            break;
        }
        let keep = n.min(LIMIT - output.len());
        output.extend_from_slice(&buffer[..keep]);
        truncated |= keep < n;
    }
    let mut text = String::from_utf8_lossy(&output).into_owned();
    if truncated {
        text.push_str("\nOutput truncated");
    }
    Ok(text)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_link_opens_in_the_browser_in_front_and_otherwise_in_the_default_one() {
        let url = web_url("https://example.com/shop?a=1").unwrap();
        assert_eq!(
            open_in_browser_args(&url, Some("Google Chrome")),
            Some(["-a", "Google Chrome", "https://example.com/shop?a=1"])
        );
        assert_eq!(open_in_browser_args(&url, Some("Telegram")), None);
        assert_eq!(open_in_browser_args(&url, None), None);
    }
}
