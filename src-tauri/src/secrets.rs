use anyhow::{bail, Context, Result};

#[cfg(target_os = "macos")]
fn entry() -> Result<keyring::Entry> {
    Ok(keyring::Entry::new("dev.chief.app", "ANTHROPIC_API_KEY")?)
}

fn keychain() -> Result<Option<String>> {
    #[cfg(target_os = "macos")]
    return match entry()?.get_password() {
        Ok(key) => Ok(Some(key)),
        Err(keyring::Error::NoEntry) => Ok(None),
        Err(error) => Err(error).context("Cannot read the Chief Keychain entry"),
    };
    #[cfg(not(target_os = "macos"))]
    Ok(None)
}

pub fn store(key: String) -> Result<()> {
    #[cfg(target_os = "macos")]
    {
        let key = key.trim();
        if key.is_empty()
            || key.len() > 4096
            || reqwest::header::HeaderValue::from_str(key).is_err()
        {
            bail!("Enter a valid Anthropic API key");
        }
        entry()?
            .set_password(key)
            .context("Cannot save the Chief Keychain entry")
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = key;
        bail!("Keychain storage is available on macOS");
    }
}

pub fn remove() -> Result<()> {
    #[cfg(target_os = "macos")]
    match entry()?.delete_credential() {
        Ok(()) | Err(keyring::Error::NoEntry) => {}
        Err(error) => return Err(error).context("Cannot remove the Chief Keychain entry"),
    }
    Ok(())
}

pub fn status() -> &'static str {
    match keychain() {
        Ok(Some(_)) => "Keychain",
        Err(_) => "Keychain unavailable",
        Ok(None) if environment().is_some() => "Environment",
        Ok(None) if dotenv().is_some() => "Local .env",
        Ok(None) => "Missing",
    }
}

pub fn anthropic_key() -> Result<String> {
    let saved = keychain();
    if let Some(key) = saved
        .as_ref()
        .ok()
        .and_then(|value| value.clone())
        .or_else(environment)
        .or_else(dotenv)
    {
        return Ok(key);
    }
    saved?;
    bail!("Save the Anthropic API key in Settings or set ANTHROPIC_API_KEY")
}

fn environment() -> Option<String> {
    clean(std::env::var("ANTHROPIC_API_KEY").ok()?)
}

fn dotenv() -> Option<String> {
    let path = crate::config::Config::chief_dir().join(".env");
    dotenvy::from_path_iter(path)
        .ok()?
        .filter_map(Result::ok)
        .find_map(|(name, value)| {
            if name == "ANTHROPIC_API_KEY" {
                clean(value)
            } else {
                None
            }
        })
}

fn clean(value: String) -> Option<String> {
    let value = value.trim();
    (!value.is_empty()).then(|| value.to_owned())
}

pub fn elevenlabs_key() -> Option<String> {
    #[cfg(target_os = "macos")]
    if let Ok(key) = keyring::Entry::new("dev.chief.app", "ELEVENLABS_API_KEY")
        .and_then(|entry| entry.get_password())
    {
        if let Some(key) = clean(key) {
            return Some(key);
        }
    }
    clean(std::env::var("ELEVENLABS_API_KEY").ok()?)
}
