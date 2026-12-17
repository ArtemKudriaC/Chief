use std::cell::Cell;
use std::sync::RwLock;

const SENSITIVE_BUNDLE_PREFIXES: &[&str] = &[
    "com.1password",
    "com.agilebits",
    "com.bitwarden",
    "com.lastpass",
    "com.dashlane",
    "org.keepassxc",
    "com.apple.keychainaccess",
    "com.apple.passwords",
];

const SENSITIVE_APP_NAMES: &[&str] = &[
    "1password",
    "bitwarden",
    "lastpass",
    "dashlane",
    "keepassxc",
    "keychain access",
    "passwords",
    "связка ключей",
    "пароли",
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Block {
    SensitiveApp,
    ExcludedApp,
    SecureInput,
    SecureField,
}

impl Block {
    pub fn message(self) -> &'static str {
        match self {
            Self::SensitiveApp => "Protected window: Chief does not read or act in password managers or Keychain.",
            Self::ExcludedApp => "Protected window: this app is in Chief's privacy exclusions.",
            Self::SecureInput => "Protected window: macOS secure keyboard input is on, so a password prompt is active.",
            Self::SecureField => "Protected window: a password field has focus.",
        }
    }
}

impl std::fmt::Display for Block {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.message())
    }
}

impl std::error::Error for Block {}

#[derive(Clone, Copy, Debug, Default)]
pub struct Target<'a> {
    pub bundle_id: &'a str,
    pub app_name: &'a str,
}

fn norm(text: &str) -> String {
    text.trim().to_lowercase()
}

fn is_sensitive(target: Target) -> bool {
    let bundle = norm(target.bundle_id);
    let name = norm(target.app_name);
    SENSITIVE_BUNDLE_PREFIXES.iter().any(|prefix| bundle.starts_with(prefix))
        || SENSITIVE_APP_NAMES.contains(&name.as_str())
        || name.starts_with("1password")
}

fn is_excluded(target: Target, excluded: &[String]) -> bool {
    let bundle = norm(target.bundle_id);
    let name = norm(target.app_name);
    excluded.iter().map(|entry| norm(entry)).any(|entry| {
        let bundle_prefix = entry.contains('.') && !bundle.is_empty() && bundle.starts_with(&entry);
        !entry.is_empty() && (bundle_prefix || entry == name)
    })
}

pub fn app_verdict(target: Target, excluded: &[String]) -> Option<Block> {
    if is_sensitive(target) {
        Some(Block::SensitiveApp)
    } else if is_excluded(target, excluded) {
        Some(Block::ExcludedApp)
    } else {
        None
    }
}

pub fn verdict(
    target: Target,
    excluded: &[String],
    secure_input: bool,
    focused_secure: bool,
) -> Option<Block> {
    app_verdict(target, excluded)
        .or(secure_input.then_some(Block::SecureInput))
        .or(focused_secure.then_some(Block::SecureField))
}

pub fn is_secure_ax(role: &str, subrole: &str) -> bool {
    role == "AXSecureTextField" || subrole.to_ascii_lowercase().contains("secure")
}

static EXCLUDED: RwLock<Vec<String>> = RwLock::new(Vec::new());

pub fn set_excluded_apps(list: &[String]) {
    *EXCLUDED.write().unwrap_or_else(|e| e.into_inner()) = list.to_vec();
}

fn excluded_apps() -> Vec<String> {
    EXCLUDED.read().unwrap_or_else(|e| e.into_inner()).clone()
}

thread_local! {
    static FORCE_SECURE_INPUT: Cell<bool> = const { Cell::new(false) };
}

#[cfg(test)]
pub fn force_secure_input(on: bool) {
    FORCE_SECURE_INPUT.with(|flag| flag.set(on));
}

pub fn secure_input_enabled() -> bool {
    if FORCE_SECURE_INPUT.with(Cell::get) {
        return true;
    }
    #[cfg(target_os = "macos")]
    {
        #[link(name = "Carbon", kind = "framework")]
        extern "C" {
            fn IsSecureEventInputEnabled() -> u8;
        }
        unsafe { IsSecureEventInputEnabled() != 0 }
    }
    #[cfg(not(target_os = "macos"))]
    false
}

pub fn is_protected_target(pid: i32, app_name: &str) -> Option<Block> {
    let bundle = crate::os::ax::bundle_id_for_pid(pid).unwrap_or_default();
    let target = Target { bundle_id: &bundle, app_name };
    let excluded = excluded_apps();
    if let Some(block) = app_verdict(target, &excluded) {
        return Some(block);
    }
    verdict(target, &excluded, secure_input_enabled(), crate::os::ax::focused_is_secure(pid))
}

pub fn guard_frontmost() -> Result<(), Block> {
    use crate::os::ax::AppAutomation;
    let own = std::process::id() as i32;
    match crate::os::current().frontmost_app() {
        Some((pid, name)) if pid != own => is_protected_target(pid, &name).map_or(Ok(()), Err),
        _ if secure_input_enabled() => Err(Block::SecureInput),
        _ => Ok(()),
    }
}

pub fn guard_screen() -> Result<(), Block> {
    use crate::os::ax::AppAutomation;
    guard_frontmost()?;
    let excluded = excluded_apps();
    for win in crate::os::current().on_screen_windows_ordered().unwrap_or_default() {
        let bundle = crate::os::ax::bundle_id_for_pid(win.pid).unwrap_or_default();
        let target = Target { bundle_id: &bundle, app_name: &win.app_name };
        if let Some(block) = app_verdict(target, &excluded) {
            return Err(block);
        }
    }
    Ok(())
}

pub fn guard_app_name(name: &str) -> Result<(), Block> {
    let wanted = norm(name);
    let bundle = crate::os::ax::running_regular_apps()
        .into_iter()
        .find(|app| norm(&app.app_name) == wanted)
        .map(|app| app.bundle_id)
        .unwrap_or_default();
    match app_verdict(Target { bundle_id: &bundle, app_name: name }, &excluded_apps()) {
        Some(block) => Err(block),
        None if secure_input_enabled() => Err(Block::SecureInput),
        None => Ok(()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn target<'a>(bundle_id: &'a str, app_name: &'a str) -> Target<'a> {
        Target { bundle_id, app_name }
    }

    #[test]
    fn sensitive_apps_match_by_bundle_prefix_or_name() {
        for (bundle, name) in [
            ("com.1password.1password", "1Password"),
            ("com.agilebits.onepassword7", "1Password 7"),
            ("com.bitwarden.desktop", "Bitwarden"),
            ("com.lastpass.LastPass", "LastPass"),
            ("com.dashlane.dashlanephonefinal", "Dashlane"),
            ("org.keepassxc.keepassxc", "KeePassXC"),
            ("com.apple.keychainaccess", "Keychain Access"),
            ("com.apple.Passwords", "Passwords"),
            ("", "Связка ключей"),
            ("", "1Password"),
        ] {
            assert_eq!(app_verdict(target(bundle, name), &[]), Some(Block::SensitiveApp), "{bundle} {name}");
        }
        for (bundle, name) in [
            ("ru.keepcoder.Telegram", "Telegram"),
            ("company.thebrowser.dia", "Dia"),
            ("com.apple.Safari", "Safari"),
            ("com.apple.finder", "Finder"),
        ] {
            assert_eq!(app_verdict(target(bundle, name), &[]), None, "{bundle} {name}");
        }
    }

    #[test]
    fn user_exclusions_match_bundle_prefix_or_exact_name() {
        let excluded = vec!["com.tinyspeck.".into(), "Banking App".into(), "  ".into()];
        assert_eq!(
            app_verdict(target("com.tinyspeck.slackmacgap", "Slack"), &excluded),
            Some(Block::ExcludedApp)
        );
        assert_eq!(app_verdict(target("", "banking app"), &excluded), Some(Block::ExcludedApp));
        assert_eq!(app_verdict(target("", "Banking"), &excluded), None);
        assert_eq!(app_verdict(target("ru.keepcoder.Telegram", "Telegram"), &excluded), None);
    }

    #[test]
    fn secure_input_and_secure_field_block_any_app() {
        let telegram = target("ru.keepcoder.Telegram", "Telegram");
        assert_eq!(verdict(telegram, &[], false, false), None);
        assert_eq!(verdict(telegram, &[], true, false), Some(Block::SecureInput));
        assert_eq!(verdict(telegram, &[], false, true), Some(Block::SecureField));
        assert_eq!(
            verdict(target("com.bitwarden.desktop", "Bitwarden"), &[], true, true),
            Some(Block::SensitiveApp)
        );
    }

    #[test]
    fn secure_ax_roles_and_subroles() {
        assert!(is_secure_ax("AXSecureTextField", ""));
        assert!(is_secure_ax("AXTextField", "AXSecureTextField"));
        assert!(!is_secure_ax("AXTextField", ""));
        assert!(!is_secure_ax("AXTextArea", "AXSearchField"));
    }

    #[test]
    fn refusals_never_carry_window_contents() {
        for block in [Block::SensitiveApp, Block::ExcludedApp, Block::SecureInput, Block::SecureField] {
            assert!(block.message().starts_with("Protected window:"));
            assert!(block.message().len() < 120);
        }
    }

    #[test]
    fn open_app_refuses_sensitive_excluded_and_secure_input() {
        set_excluded_apps(&["Zz Excluded Test App".into()]);
        assert_eq!(guard_app_name("Zz Excluded Test App"), Err(Block::ExcludedApp));
        assert_eq!(guard_app_name("1Password"), Err(Block::SensitiveApp));
        force_secure_input(true);
        assert_eq!(guard_app_name("Zz Unlisted Test Editor"), Err(Block::SecureInput));
        force_secure_input(false);
        set_excluded_apps(&[]);
    }
}
