//! Deterministic Rust Fast-Path (`< 5ms` match, `0` cloud tokens).
//!
//! Handles unambiguous direct screen/window commands locally using the pre-staged `ScreenIndex`,
//! `CGWindowList` map, and `AXMenuBar` — delivering `20–60ms` response latency without touching
//! Anthropic. Whenever there is any ambiguity, multiple competing matches, an icon-only target,
//! or compound multi-step reasoning, returns `None` immediately so the turn falls through cleanly
//! to Claude with zero wasted latency.

use anyhow::Result;
use tauri::AppHandle;

use crate::os::ax::{self, AppAutomation, OpenWindowSummary, RunningAppRecord};
use crate::os::coords::{DisplayGeometry, LogicalRect};
use crate::os::overlay;
use crate::tools::screen_index::{self, NodeSource, ScreenIndex, ScreenNode};

#[derive(Clone, Debug, PartialEq)]
pub enum FastPathPlan {
    ClearOverlay,
    UndoLastAction,
    ForgetMemory,
    Highlight {
        node_id: usize,
        pid: i32,
        from_ax: bool,
        role: String,
        label: String,
        rect: LogicalRect,
        display: DisplayGeometry,
        score: f64,
    },
    SwitchApp {
        pid: i32,
        app_name: String,
        /// `true` when matched from `running_regular_apps()` (hidden/minimized/other-Space)
        /// rather than `ON_SCREEN_ONLY` windows, so execution also reopens if 0 windows are visible.
        from_background_apps: bool,
    },
    InvokeMenu {
        pid: i32,
        app_name: String,
        menu_candidates: Vec<Vec<String>>,
        spoken_reply: String,
    },
    /// "Открой Notes" when Notes is installed but not running.
    LaunchApp {
        app_name: String,
        path: std::path::PathBuf,
    },
}

/// One `.app` bundle found in the system application folders.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InstalledApp {
    pub name: String,
    pub path: std::path::PathBuf,
}

const APP_DIRS: &[&str] = &[
    "/Applications",
    "/Applications/Utilities",
    "/System/Applications",
    "/System/Applications/Utilities",
];

/// Lists `.app` bundles in the standard folders (and `~/Applications`), one level deep.
/// Names come from the bundle file name, so nothing from the prompt ever becomes a path.
pub fn installed_apps() -> Vec<InstalledApp> {
    let mut dirs: Vec<std::path::PathBuf> = APP_DIRS.iter().map(std::path::PathBuf::from).collect();
    if let Some(home) = dirs::home_dir() {
        dirs.push(home.join("Applications"));
    }
    let mut apps = Vec::new();
    for dir in dirs {
        let Ok(entries) = std::fs::read_dir(&dir) else { continue };
        for entry in entries.flatten() {
            let path = entry.path();
            if path.extension().is_some_and(|ext| ext == "app") {
                if let Some(name) = path.file_stem().and_then(|stem| stem.to_str()) {
                    apps.push(InstalledApp { name: name.to_owned(), path });
                }
            }
        }
    }
    apps
}

const LAUNCH_PREFIXES: &[&str] = &["открой ", "запусти ", "open ", "launch ", "start "];

/// Matches "открой <App>" against installed apps by exact name or a known alias; a prefix or
/// fuzzy hit is not enough to start a program the user did not clearly name.
pub fn match_launch_installed(prompt: &str, installed: &[InstalledApp]) -> Option<FastPathPlan> {
    let norm = clean_prompt(prompt);
    if is_compound_or_long(&norm, 5) {
        return None;
    }
    let target = strip_leading_fillers(extract_after_prefix(&norm, LAUNCH_PREFIXES)?);
    let mut needles = vec![target.clone()];
    for (canonical, aliases) in APP_ALIASES {
        if target == *canonical || aliases.iter().any(|alias| target == *alias) {
            needles.push((*canonical).to_owned());
        }
    }
    let mut hits: Vec<&InstalledApp> = installed
        .iter()
        .filter(|app| needles.iter().any(|needle| app.name.to_lowercase() == *needle))
        .collect();
    hits.dedup_by(|a, b| a.name == b.name);
    match hits.as_slice() {
        [only] => Some(FastPathPlan::LaunchApp {
            app_name: only.name.clone(),
            path: only.path.clone(),
        }),
        _ => None,
    }
}

impl FastPathPlan {
    pub fn tool_name(&self) -> &'static str {
        match self {
            Self::ClearOverlay | Self::Highlight { .. } => "overlay",
            Self::SwitchApp { .. } | Self::LaunchApp { .. } => "open_app",
            Self::UndoLastAction | Self::InvokeMenu { .. } => "ui_act",
            Self::ForgetMemory => "propose_memory",
        }
    }
}

const COMPOUND_BLOCKERS: &[&str] = &[
    " и ",
    " потом ",
    " затем ",
    " чтобы ",
    " собери ",
    " сохрани в файл",
    " прокрути ",
    " пролистай ",
    " прочитай ",
    " найди в ",
    " напиши ",
    " отправь ",
    " удали ",
    " and ",
    " then ",
    " after ",
    " collect ",
    " scroll ",
    " save to ",
    " write ",
    " send ",
    " delete ",
];

const UI_SYNONYMS: &[(&str, &[&str])] = &[
    ("поиск", &["search", "find"]),
    ("поиска", &["search", "find"]),
    ("искать", &["search", "find"]),
    ("настройки", &["settings", "preferences", "config"]),
    ("настройках", &["settings", "preferences"]),
    ("настройку", &["settings", "preferences"]),
    ("параметры", &["settings", "preferences"]),
    ("экспорт", &["export"]),
    ("экспортировать", &["export"]),
    ("закрыть", &["close"]),
    ("отправить", &["send", "submit"]),
    ("сохранить", &["save"]),
    ("назад", &["back"]),
    ("вперед", &["forward"]),
    ("вперёд", &["forward"]),
    ("обновить", &["refresh", "reload"]),
    ("меню", &["menu"]),
    ("вкладка", &["tab", "tabs"]),
    ("вкладку", &["tab", "tabs"]),
    ("фильтр", &["filter", "filters"]),
    ("фильтры", &["filter", "filters"]),
    ("профиль", &["profile", "account"]),
    ("уведомления", &["notifications"]),
    ("скачать", &["download"]),
    ("поделиться", &["share"]),
    ("удалить", &["delete", "remove", "trash"]),
    ("добавить", &["add", "new"]),
    ("search", &["поиск", "найти"]),
    ("settings", &["настройки", "параметры", "preferences"]),
    ("preferences", &["настройки", "settings"]),
    ("export", &["экспорт", "экспортировать"]),
    ("close", &["закрыть"]),
    ("send", &["отправить"]),
    ("save", &["сохранить"]),
];

pub(crate) const APP_ALIASES: &[(&str, &[&str])] = &[
    (
        "telegram",
        &["телеграм", "телеграмм", "телегу", "телеге", "телега", "тг", "tg"],
    ),
    ("google chrome", &["chrome", "хром", "хроме", "гугл хром"]),
    (
        "dia",
        &["диа", "дия", "дія", "d.u.", "d.u", "du", "diyu", "diu", "браузер"],
    ),
    ("safari", &["сафари"]),
    ("arc", &["арк"]),
    ("slack", &["слак", "слаке", "слэк", "слэке"]),
    ("terminal", &["терминал", "терминале", "консоль"]),
    ("iterm", &["айтерм", "iterm2"]),
    ("finder", &["файндер"]),
    ("visual studio code", &["vscode", "vs code", "вс код", "код"]),
    ("cursor", &["курсор", "курсоре"]),
    ("intellij idea", &["idea", "intellij", "идея", "идею"]),
    ("notion", &["ноушн", "ноушен"]),
    ("mail", &["почта", "почту", "мейл"]),
    ("discord", &["дискорд"]),
    ("notes", &["заметки", "заметках"]),
    ("calendar", &["календарь"]),
    ("messages", &["сообщения"]),
    ("whatsapp", &["ватсап", "вотсап"]),
    ("spotify", &["спотифай"]),
];

fn clean_prompt(raw: &str) -> String {
    raw.trim()
        .trim_matches(|c: char| matches!(c, '.' | '!' | '?' | ',' | '«' | '»' | '"' | '\''))
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_lowercase()
}

fn is_compound_or_long(norm: &str, max_words: usize) -> bool {
    let words = norm.split_whitespace().count();
    if words == 0 || words > max_words {
        return true;
    }
    let padded = format!(" {norm} ");
    COMPOUND_BLOCKERS.iter().any(|b| padded.contains(b))
}

fn extract_after_prefix<'a>(norm: &'a str, prefixes: &[&str]) -> Option<&'a str> {
    for p in prefixes {
        if let Some(rest) = norm.strip_prefix(p) {
            let trimmed = rest.trim().trim_matches(|c: char| {
                matches!(c, ',' | ':' | '?' | '!' | '.' | '"' | '\'' | '«' | '»')
            });
            if !trimmed.is_empty() {
                return Some(trimmed);
            }
        }
    }
    None
}

fn strip_leading_fillers(raw: &str) -> String {
    const FILLERS: &[&str] = &[
        "пожалуйста",
        "плиз",
        "мне",
        "здесь",
        "тут",
        "на экране",
        "кнопку",
        "кнопка",
        "поле",
        "раздел",
        "вкладку",
        "the",
        "me",
        "please",
        "button",
        "icon",
        "field",
        "here",
        "on screen",
    ];
    let mut cur = raw.trim().to_owned();
    loop {
        let mut changed = false;
        for f in FILLERS {
            if let Some(rest) = cur.strip_prefix(f) {
                let next = rest.trim_start_matches(|c: char| c.is_whitespace() || c == ',');
                if !next.is_empty() && next.len() < cur.len() {
                    cur = next.to_owned();
                    changed = true;
                    break;
                }
            }
        }
        if !changed {
            break;
        }
    }
    for suffix in [" пожалуйста", " please", " тут", " здесь", " на экране", " here", " on screen"] {
        if let Some(trimmed) = cur.strip_suffix(suffix) {
            if !trimmed.trim().is_empty() {
                cur = trimmed.trim().to_owned();
            }
        }
    }
    cur
}

fn expand_query_terms(target: &str) -> Vec<String> {
    let mut out = vec![target.to_owned()];
    for (k, syns) in UI_SYNONYMS {
        if target == *k {
            for s in *syns {
                if !out.iter().any(|e| e == s) {
                    out.push((*s).to_owned());
                }
            }
        }
    }
    out
}

fn is_tier1_interactive_ui_control(
    node: &crate::tools::screen_index::ScreenNode,
    window_rect: LogicalRect,
) -> bool {
    if node.source == NodeSource::Ocr {
        return false;
    }
    match node.role.as_str() {
        "button" | "input" | "searchfield" | "menu" | "tab" | "dropdown" | "checkbox" | "radio" => true,
        "link" => {
            if !window_rect.is_valid() {
                return true;
            }
            let in_header = node.rect.y <= window_rect.y + 150.0;
            let in_sidebar = node.rect.x <= window_rect.x + window_rect.width * 0.28;
            (in_header || in_sidebar) && node.text.chars().count() <= 48
        }
        _ => false,
    }
}

fn score_node_against_terms(
    node_text: &str,
    node_role: &str,
    source: NodeSource,
    terms: &[String],
) -> f64 {
    let norm_node = node_text
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_lowercase();
    if norm_node.is_empty() {
        return 0.0;
    }
    let mut best = 0.0f64;
    for (idx, term) in terms.iter().enumerate() {
        if term.chars().count() < 2 {
            continue;
        }
        let synonym_penalty = if idx == 0 { 0.0 } else { 2.0 };
        let base = if norm_node == *term {
            100.0
        } else if norm_node.starts_with(term.as_str())
            && norm_node.chars().count() <= term.chars().count() + 14
        {
            90.0
        } else if norm_node
            .split(|c: char| !c.is_alphanumeric())
            .any(|w| w == term.as_str())
            && norm_node.chars().count() <= 36
        {
            86.0
        } else if term.chars().count() >= 4
            && norm_node.contains(term.as_str())
            && norm_node.chars().count() <= 32
        {
            80.0
        } else {
            0.0
        };
        if base > 0.0 {
            let interactive_bonus = if source != NodeSource::Ocr { 3.0 } else { 0.0 };
            let control_bonus = if matches!(node_role, "button" | "input" | "searchfield" | "menu" | "tab") {
                6.0
            } else {
                0.0
            };
            best = best.max(base + interactive_bonus + control_bonus - synonym_penalty);
        }
    }
    best
}

impl FastPathPlan {
    /// Stable deduplication key for Partial-STT Fast-Path debouncing (`>= 80ms`, 2 identical frames).
    pub fn dedup_key(&self) -> String {
        match self {
            Self::ClearOverlay => "clear_overlay".into(),
            Self::UndoLastAction => "undo_last_action".into(),
            Self::ForgetMemory => "forget_memory".into(),
            Self::Highlight { node_id, .. } => format!("highlight:{node_id}"),
            Self::SwitchApp { pid, app_name, .. } => {
                format!("switch_app:{pid}:{}", app_name.to_lowercase())
            }
            Self::InvokeMenu { pid, spoken_reply, .. } => {
                format!("invoke_menu:{pid}:{}", spoken_reply.to_lowercase())
            }
            Self::LaunchApp { app_name, .. } => format!("launch_app:{}", app_name.to_lowercase()),
        }
    }
}

fn match_window_app(target: &str, windows: &[OpenWindowSummary]) -> Option<(i32, String)> {
    let cleaned = strip_leading_fillers(target);
    if cleaned.chars().count() < 2 {
        return None;
    }
    let mut canonical_needles: Vec<String> = vec![cleaned.clone()];
    let allow_prefix_alias = cleaned.chars().count() >= 4;
    for (canonical, aliases) in APP_ALIASES {
        if cleaned == *canonical
            || aliases.iter().any(|a| cleaned == *a)
            || (allow_prefix_alias
                && (canonical.starts_with(cleaned.as_str())
                    || aliases.iter().any(|a| a.starts_with(cleaned.as_str()))))
        {
            canonical_needles.push((*canonical).to_owned());
        }
    }

    let mut matched_pids: Vec<(i32, String, u8)> = Vec::new();
    for win in windows {
        let app_low = win.app_name.to_lowercase();
        let mut rank: u8 = 0;
        for needle in &canonical_needles {
            if app_low == *needle {
                rank = rank.max(3);
            } else if app_low.starts_with(needle.as_str()) || app_low.contains(needle.as_str()) {
                rank = rank.max(2);
            }
        }
        if rank > 0 && !matched_pids.iter().any(|(pid, _, _)| *pid == win.pid) {
            matched_pids.push((win.pid, win.app_name.clone(), rank));
        }
    }
    if matched_pids.is_empty() {
        return None;
    }
    matched_pids.sort_by_key(|a| std::cmp::Reverse(a.2));
    if matched_pids.len() == 1 || matched_pids[0].2 > matched_pids[1].2 {
        return Some((matched_pids[0].0, matched_pids[0].1.clone()));
    }
    None
}

fn match_running_regular_app(
    target: &str,
    running_apps: &[RunningAppRecord],
) -> Option<(i32, String)> {
    let cleaned = strip_leading_fillers(target);
    if cleaned.chars().count() < 2 {
        return None;
    }
    let mut canonical_needles: Vec<String> = vec![cleaned.clone()];
    let allow_prefix_alias = cleaned.chars().count() >= 4;
    for (canonical, aliases) in APP_ALIASES {
        if cleaned == *canonical
            || aliases.iter().any(|a| cleaned == *a)
            || (allow_prefix_alias
                && (canonical.starts_with(cleaned.as_str())
                    || aliases.iter().any(|a| a.starts_with(cleaned.as_str()))))
        {
            canonical_needles.push((*canonical).to_owned());
        }
    }

    let mut matched: Vec<(i32, String, u8)> = Vec::new();
    for app in running_apps {
        let app_low = app.app_name.to_lowercase();
        let bundle_tail = app
            .bundle_id
            .rsplit('.')
            .next()
            .unwrap_or("")
            .to_lowercase();
        let mut rank: u8 = 0;
        for needle in &canonical_needles {
            if app_low == *needle || (!bundle_tail.is_empty() && bundle_tail == *needle) {
                rank = rank.max(3);
            } else if app_low.starts_with(needle.as_str()) || app_low.contains(needle.as_str()) {
                rank = rank.max(2);
            }
        }
        if rank > 0 && !matched.iter().any(|(pid, _, _)| *pid == app.pid) {
            matched.push((app.pid, app.app_name.clone(), rank));
        }
    }
    if matched.is_empty() {
        return None;
    }
    matched.sort_by_key(|a| std::cmp::Reverse(a.2));
    if matched.len() == 1 || matched[0].2 > matched[1].2 {
        return Some((matched[0].0, matched[0].1.clone()));
    }
    None
}

/// Pure, `< 5ms`, zero-token local intent matcher over pre-staged `ScreenIndex`, `CGWindowList`,
/// and running regular GUI applications (`NSWorkspace.runningApplications`).
/// Returns `Some(FastPathPlan)` ONLY for unambiguous high-confidence direct commands; returns
/// `None` on any ambiguity, multi-step phrasing, or missing match so Claude handles it cleanly.
pub(super) fn is_undo_command(norm: &str) -> bool {
    matches!(norm, "откати" | "откатить" | "отмени" | "откат" | "верни назад" | "отмени действие" | "undo")
}

pub(super) fn is_forget_memory_command(norm: &str) -> bool {
    matches!(
        norm,
        "забудь" | "забудь это" | "забудь последнее" | "откати память" | "отмени запоминание" | "forget that" | "forget it"
    )
}

pub fn match_fast_path_with_running(
    prompt: &str,
    index: Option<&ScreenIndex>,
    open_windows: &[OpenWindowSummary],
    running_apps: &[RunningAppRecord],
) -> Option<FastPathPlan> {
    let norm = clean_prompt(prompt);
    if norm.is_empty() {
        return None;
    }
    if is_undo_command(&norm) {
        return Some(FastPathPlan::UndoLastAction);
    }
    if is_forget_memory_command(&norm) {
        return Some(FastPathPlan::ForgetMemory);
    }

    // 1. Instant overlay clear (< 1ms).
    const CLEAR_EXACT: &[&str] = &[
        "убери рамку",
        "убери подсветку",
        "удали подсветку",
        "очисти экран",
        "clear overlay",
        "clear highlight",
        "remove highlight",
        "clear",
    ];
    if CLEAR_EXACT.contains(&norm.as_str()) {
        return Some(FastPathPlan::ClearOverlay);
    }

    // Reject multi-step or verbose prompts immediately.
    if is_compound_or_long(&norm, 8) {
        return None;
    }

    // 2. Direct safe menu commands ("открой настройки", "open settings", "open preferences").
    if let Some(idx) = index.filter(|i| i.pid > 0) {
        const SETTINGS_CMDS: &[&str] = &[
            "открой настройки",
            "открыть настройки",
            "open settings",
            "open preferences",
        ];
        if SETTINGS_CMDS.contains(&norm.as_str()) {
            return Some(FastPathPlan::InvokeMenu {
                pid: idx.pid,
                app_name: idx.app_name.clone(),
                menu_candidates: vec![
                    vec!["Settings".into()],
                    vec!["Preferences".into()],
                    vec!["Настройки".into()],
                ],
                spoken_reply: "Открыл настройки.".into(),
            });
        }
    }

    // 3. Direct App / Window switch ("переключись в Telegram", "открой Дія", "перейдёшь в D.U.").
    const SWITCH_PREFIXES: &[&str] = &[
        "переключись в ",
        "переключись на ",
        "переключи в ",
        "переключи на ",
        "перейди в ",
        "перейди на ",
        "перейдёшь в ",
        "перейдешь в ",
        "перейдёшь на ",
        "перейдешь на ",
        "открой ",
        "switch to ",
        "focus ",
        "open ",
    ];
    if norm.split_whitespace().count() <= 5 {
        if let Some(target_app) = extract_after_prefix(&norm, SWITCH_PREFIXES) {
            let windows_src: &[OpenWindowSummary] = if !open_windows.is_empty() {
                open_windows
            } else if let Some(idx) = index {
                &idx.open_windows
            } else {
                &[]
            };
            if let Some((pid, app_name)) = match_window_app(target_app, windows_src) {
                return Some(FastPathPlan::SwitchApp {
                    pid,
                    app_name,
                    from_background_apps: false,
                });
            }
            if let Some((pid, app_name)) = match_running_regular_app(target_app, running_apps) {
                return Some(FastPathPlan::SwitchApp {
                    pid,
                    app_name,
                    from_background_apps: true,
                });
            }
        }
    }

    // 4. Direct Point / Highlight over pre-staged ScreenIndex (single clear high-confidence winner).
    let idx = index?;
    if idx.nodes.is_empty() {
        return None;
    }
    let terms = highlight_terms(&norm)?;
    let (has_interactive_match, best) = rank_highlight(
        idx.nodes.iter().filter(|node| is_tier1_interactive_ui_control(node, idx.window_rect)),
        &terms,
    );
    let (winner, score) = if has_interactive_match {
        best?
    } else {
        rank_highlight(idx.nodes.iter(), &terms).1?
    };

    Some(FastPathPlan::Highlight {
        node_id: winner.id,
        pid: idx.pid,
        from_ax: winner.source != NodeSource::Ocr,
        role: winner.role.clone(),
        label: winner.text.clone(),
        rect: winner.rect,
        display: idx.display,
        score,
    })
}

fn highlight_terms(norm: &str) -> Option<Vec<String>> {
    const HIGHLIGHT_PREFIXES: &[&str] = &[
        "подсвети ",
        "покажи где тут ",
        "покажи где здесь ",
        "покажи где ",
        "покажи ",
        "где тут ",
        "где здесь ",
        "где кнопка ",
        "где ",
        "найди на экране ",
        "where is the ",
        "where is ",
        "where's the ",
        "where's ",
        "highlight the ",
        "highlight ",
        "point to the ",
        "point to ",
        "show me where ",
        "show me ",
    ];
    let raw_target = extract_after_prefix(norm, HIGHLIGHT_PREFIXES)?;
    let target = strip_leading_fillers(raw_target);
    if target.chars().count() < 2 || target.split_whitespace().count() > 4 {
        return None;
    }
    Some(expand_query_terms(&target))

}

fn rank_highlight<'a>(
    nodes: impl Iterator<Item = &'a ScreenNode>,
    terms: &[String],
) -> (bool, Option<(&'a ScreenNode, f64)>) {
    let mut scored: Vec<_> = nodes.filter_map(|node| {
        let score = score_node_against_terms(&node.text, &node.role, node.source, terms);
        (score > 0.0).then_some((node, score))
    }).collect();
    scored.sort_by(|a, b| b.1.total_cmp(&a.1));
    let Some(&(winner, score)) = scored.first() else {
        return (false, None);
    };
    let unambiguous = score >= 82.0 && scored.get(1).is_none_or(|(_, next)| score - next >= 12.0);
    (true, unambiguous.then_some((winner, score)))
}

/// Finds a visible, unambiguous AX control without waiting for capture or OCR.
pub async fn match_live_ax_highlight(prompt: &str) -> Option<FastPathPlan> {
    let norm = clean_prompt(prompt);
    if is_compound_or_long(&norm, 8) {
        return None;
    }
    let terms = highlight_terms(&norm)?;
    tokio::task::spawn_blocking(move || {
        let (pid, _) = crate::os::current().frontmost_app()?;
        if pid == std::process::id() as i32 {
            return None;
        }
        let query = ax::query_interactive_elements_budgeted(
            pid, 21, screen_index::AX_MAX_DEPTH, screen_index::AX_MAX_ELEMENTS,
            |label| score_node_against_terms(label, "", NodeSource::Ax, &terms) > 0.0,
        );
        let window: LogicalRect = query.window_rect?.into();
        let nodes = screen_index::merge_and_deduplicate_nodes(
            &[], &query.elements, window, screen_index::AX_MAX_ELEMENTS,
        );
        let (winner, score) = rank_highlight(
            nodes.iter().filter(|node| is_tier1_interactive_ui_control(node, window)),
            &terms,
        ).1?;
        let ax_role = query.elements.iter().find(|element| {
            LogicalRect::from(element.rect) == winner.rect
                && element.label.eq_ignore_ascii_case(&winner.text)
        }).map(|element| element.role.clone()).unwrap_or_else(|| winner.role.clone());
        let displays = crate::os::coords::active_displays();
        let display = crate::os::coords::display_for_rect(&displays, winner.rect)?;
        Some(FastPathPlan::Highlight {
            node_id: winner.id,
            pid,
            from_ax: true,
            role: ax_role,
            label: winner.text.clone(),
            rect: winner.rect,
            display,
            score,
        })
    }).await.ok().flatten()
}

/// Safe subset of Fast-Path allowed on partial (in-flight) voice transcripts:
/// strictly reversible read-only actions (`ClearOverlay`, `SwitchApp`, `Highlight`) — never
/// menu invocations or anything state-mutating.
pub fn match_partial_fast_path_safe(
    partial_text: &str,
    index: Option<&ScreenIndex>,
    open_windows: &[OpenWindowSummary],
    running_apps: &[RunningAppRecord],
) -> Option<FastPathPlan> {
    let plan = match_fast_path_with_running(partial_text, index, open_windows, running_apps)?;
    match plan {
        FastPathPlan::ClearOverlay
        | FastPathPlan::SwitchApp { .. }
        | FastPathPlan::Highlight { .. } => Some(plan),
        FastPathPlan::UndoLastAction
        | FastPathPlan::ForgetMemory
        | FastPathPlan::InvokeMenu { .. }
        | FastPathPlan::LaunchApp { .. } => None,
    }
}

#[cfg(test)]
pub fn match_fast_path(
    prompt: &str,
    index: Option<&ScreenIndex>,
    open_windows: &[OpenWindowSummary],
) -> Option<FastPathPlan> {
    match_fast_path_with_running(prompt, index, open_windows, &[])
}

/// Executes a matched [`FastPathPlan`] locally in `~10–40ms` with zero cloud calls.
/// Returns `Ok(Some(brief_reply))` on success, or `Ok(None)` if execution could not complete
/// (e.g., menu item unavailable) so the caller can fall through seamlessly to Claude.
pub async fn execute_fast_path(plan: FastPathPlan, app: &AppHandle) -> Result<Option<String>> {
    match plan {
        FastPathPlan::UndoLastAction => {
            let reply = tokio::task::spawn_blocking(crate::tools::sequence::undo_last_action).await;
            match reply {
                Ok(Ok(reply)) => Ok(Some(reply)),
                failure => {
                    tracing::warn!(?failure, "Local undo did not complete");
                    Ok(Some("Не удалось откатить последнее действие.".into()))
                }
            }
        }
        FastPathPlan::ForgetMemory => {
            let reply = tokio::task::spawn_blocking(crate::memory::forget_last_auto_save).await;
            match reply {
                Ok(Ok(reply)) => {
                    if reply.starts_with("Забыл") {
                        crate::hud::emit(app, crate::hud::ChiefEvent::Notice { text: reply.clone() });
                    }
                    Ok(Some(reply))
                }
                failure => {
                    tracing::warn!(?failure, "Memory rollback did not complete");
                    Ok(Some("Не удалось откатить память.".into()))
                }
            }
        }
        FastPathPlan::ClearOverlay => {
            overlay::clear_overlay(app);
            Ok(Some("Убрал подсветку.".into()))
        }
        FastPathPlan::Highlight {
            node_id,
            pid,
            from_ax,
            role,
            label,
            rect,
            display,
            score,
        } => {
            if from_ax && pid > 0 {
                let check_rect = rect.into();
                let not_occluded = tokio::task::spawn_blocking(move || {
                    ax::verify_ax_point_not_occluded(pid, check_rect)
                })
                .await
                .unwrap_or(true);
                if !not_occluded {
                    tracing::warn!(
                        node_id,
                        label = %label,
                        "Fast-Path highlight aborted: Web-AX candidate failed hit-test occlusion check"
                    );
                    return Ok(None);
                }
            }
            tracing::info!(
                node_id,
                label = %label,
                role = %role,
                score,
                x = rect.x,
                y = rect.y,
                width = rect.width,
                height = rect.height,
                "Rust Fast-Path executing local overlay (0 tokens)"
            );
            let _ = overlay::show_highlight(
                app,
                rect,
                display,
                Some(label.clone()),
                None,
                Some(overlay::DEFAULT_OVERLAY_TTL_MS),
            )?;
            Ok(Some(format!("Подсветил «{label}».")))
        }
        FastPathPlan::SwitchApp {
            pid,
            app_name,
            from_background_apps,
        } => {
            tracing::info!(
                pid,
                app_name = %app_name,
                from_background_apps,
                "Rust Fast-Path switching active window (0 tokens)"
            );
            let name_for_reopen = app_name.clone();
            let res = tokio::task::spawn_blocking(move || -> Result<bool> {
                crate::os::current().activate_pid(pid)?;
                if from_background_apps {
                    let has_visible = crate::os::current()
                        .window_bounds_for_pid(pid)
                        .is_some_and(|r| r.is_valid());
                    return Ok(!has_visible);
                }
                Ok(false)
            })
            .await?;
            match res {
                Ok(needs_reopen) => {
                    tokio::task::spawn_blocking(move || {
                        ax::query_interactive_elements_budgeted(
                            pid, 100, screen_index::AX_MAX_DEPTH, screen_index::AX_MAX_ELEMENTS, |_| false,
                        )
                    });
                    if needs_reopen {
                        let _ = tokio::process::Command::new("/usr/bin/open")
                            .args(["-a", &name_for_reopen])
                            .status()
                            .await;
                    }
                    Ok(Some(format!("Переключил на {app_name}.")))
                }
                Err(_) => Ok(None),
            }
        }
        FastPathPlan::LaunchApp { app_name, path } => {
            tracing::info!(app_name = %app_name, path = %path.display(), "Rust Fast-Path launching installed app (0 tokens)");
            // Reply as soon as `open` starts; waiting for it to exit cost ~70 ms in the live run.
            let mut child = match tokio::process::Command::new("/usr/bin/open").arg("-a").arg(&path).spawn() {
                Ok(child) => child,
                Err(_) => return Ok(None),
            };
            tokio::spawn(async move {
                if !child.wait().await.is_ok_and(|status| status.success()) {
                    tracing::warn!(path = %path.display(), "open -a failed after the fast-path reply");
                }
            });
            Ok(Some(format!("Открыл {app_name}.")))
        }
        FastPathPlan::InvokeMenu {
            pid,
            app_name,
            menu_candidates,
            spoken_reply,
        } => {
            let invoked = tokio::task::spawn_blocking(move || {
                for path in &menu_candidates {
                    if let Ok(matched) = ax::ax_menu_invoke(pid, path) {
                        return Some(matched);
                    }
                }
                None
            })
            .await?;
            if let Some(matched) = invoked {
                tracing::info!(
                    pid,
                    app_name = %app_name,
                    menu = %matched,
                    "Rust Fast-Path invoked AXMenuBar item (0 tokens)"
                );
                Ok(Some(spoken_reply))
            } else {
                Ok(None)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::os::ax::ScreenRect;
    use crate::tools::screen_index::{ScreenDelta, ScreenNode};
    use std::time::Instant;

    #[test]
    fn forget_matches_a_local_memory_rollback_but_not_partial_speech() {
        for prompt in ["Забудь", "забудь это.", "Откати память", "Forget that!"] {
            assert_eq!(match_fast_path_with_running(prompt, None, &[], &[]), Some(FastPathPlan::ForgetMemory), "{prompt}");
            assert!(match_partial_fast_path_safe(prompt, None, &[], &[]).is_none());
        }
        assert_eq!(match_fast_path_with_running("Откати", None, &[], &[]), Some(FastPathPlan::UndoLastAction));
        assert!(match_fast_path_with_running("забудь про встречу с Машей", None, &[], &[]).is_none());
    }

    #[test]
    fn typed_undo_matches_local_fast_path_without_a_screen_or_model() {
        for prompt in ["Откати", "откатить", "отмени", "Undo!"] {
            let plan = match_fast_path_with_running(prompt, None, &[], &[]);
            assert_eq!(plan, Some(FastPathPlan::UndoLastAction), "{prompt}");
            assert_eq!(plan.unwrap().tool_name(), "ui_act");
        }
        assert!(match_fast_path_with_running("отмени встречу", None, &[], &[]).is_none());
    }

    fn sample_index(nodes: Vec<ScreenNode>, open_windows: Vec<OpenWindowSummary>) -> ScreenIndex {
        let display = DisplayGeometry::new(1, LogicalRect::new(0.0, 0.0, 1512.0, 982.0), 2.0, 982.0);
        ScreenIndex {
            captured_at: Instant::now(),
            app_name: "Dia".into(),
            pid: 555,
            window_title: "GitHub".into(),
            display,
            window_rect: LogicalRect::new(0.0, 25.0, 1512.0, 957.0),
            frame_fingerprint: 7,
            nodes,
            ax_elapsed_ms: 8,
            ax_timed_out: false,
            ocr_elapsed_ms: 42,
            delta: ScreenDelta::default(),
            cursor: None,
            hovered_node_id: None,
            selected_text: None,
            active_url: None,
            screen_text: None,
            open_windows,
        }
    }

    #[test]
    fn fast_path_highlights_unambiguous_ru_en_synonym_match_with_zero_tokens() {
        let idx = sample_index(
            vec![
                ScreenNode {
                    id: 1,
                    role: "input".into(),
                    text: "Search".into(),
                    rect: LogicalRect::new(180.0, 60.0, 220.0, 32.0),
                    source: NodeSource::Merged,
                },
                ScreenNode {
                    id: 2,
                    role: "button".into(),
                    text: "Export".into(),
                    rect: LogicalRect::new(1120.0, 60.0, 90.0, 32.0),
                    source: NodeSource::Merged,
                },
            ],
            vec![],
        );

        match match_fast_path("Где тут поиск?", Some(&idx), &[]) {
            Some(FastPathPlan::Highlight { node_id, label, .. }) => {
                assert_eq!(node_id, 1);
                assert_eq!(label, "Search");
            }
            other => panic!("expected Highlight for Search, got {other:?}"),
        }

        match match_fast_path("Highlight Export", Some(&idx), &[]) {
            Some(FastPathPlan::Highlight { node_id, label, .. }) => {
                assert_eq!(node_id, 2);
                assert_eq!(label, "Export");
            }
            other => panic!("expected Highlight for Export, got {other:?}"),
        }
    }

    #[test]
    fn fast_path_falls_through_on_ambiguous_duplicate_targets_or_multi_step_commands() {
        let idx = sample_index(
            vec![
                ScreenNode {
                    id: 1,
                    role: "button".into(),
                    text: "Save".into(),
                    rect: LogicalRect::new(100.0, 60.0, 80.0, 28.0),
                    source: NodeSource::Merged,
                },
                ScreenNode {
                    id: 2,
                    role: "button".into(),
                    text: "Save".into(),
                    rect: LogicalRect::new(500.0, 420.0, 80.0, 28.0),
                    source: NodeSource::Merged,
                },
            ],
            vec![OpenWindowSummary {
                pid: 900,
                app_name: "Telegram".into(),
                title: "Wishes".into(),
                rect: ScreenRect {
                    x: 0.0,
                    y: 25.0,
                    width: 1200.0,
                    height: 800.0,
                },
            }],
        );

        // Two equally scored "Save" buttons -> ambiguous -> MUST fall through to Claude (`None`).
        assert_eq!(match_fast_path("Подсвети Save", Some(&idx), &[]), None);

        // Compound multi-step request -> MUST fall through to Claude (`None`).
        assert_eq!(
            match_fast_path("Открой Telegram и собери вишлист", Some(&idx), &idx.open_windows),
            None
        );

        // Simple unambiguous app switch -> matches instantly!
        assert_eq!(
            match_fast_path("Переключись в Телеграм", Some(&idx), &idx.open_windows),
            Some(FastPathPlan::SwitchApp {
                pid: 900,
                app_name: "Telegram".into(),
                from_background_apps: false,
            })
        );
    }

    #[test]
    fn code_switched_ru_en_transcripts_route_cleanly() {
        let running = vec![
            RunningAppRecord {
                app_name: "Notes".into(),
                bundle_id: "com.apple.Notes".into(),
                pid: 501,
                hidden: false,
            },
            RunningAppRecord {
                app_name: "Slack".into(),
                bundle_id: "com.tinyspeck.slackmacgap".into(),
                pid: 502,
                hidden: true,
            },
        ];
        let notes = Some(FastPathPlan::SwitchApp {
            pid: 501,
            app_name: "Notes".into(),
            from_background_apps: true,
        });
        for prompt in ["Открой Notes", "Открой Notes.", "открой notes"] {
            assert_eq!(match_fast_path_with_running(prompt, None, &[], &running), notes, "{prompt}");
            assert_eq!(match_partial_fast_path_safe(prompt, None, &[], &running), notes, "{prompt}");
        }
        let installed = vec![
            InstalledApp { name: "Notes".into(), path: "/System/Applications/Notes.app".into() },
            InstalledApp { name: "Calendar".into(), path: "/System/Applications/Calendar.app".into() },
        ];
        let launch = Some(FastPathPlan::LaunchApp {
            app_name: "Notes".into(),
            path: "/System/Applications/Notes.app".into(),
        });
        for prompt in ["Открой Notes", "Открой Notes.", "открой заметки", "запусти notes"] {
            assert_eq!(match_fast_path_with_running(prompt, None, &[], &[]), None, "not running: {prompt}");
            assert_eq!(match_launch_installed(prompt, &installed), launch, "installed: {prompt}");
            assert_eq!(match_partial_fast_path_safe(prompt, None, &[], &[]), None, "{prompt}");
        }
        for prompt in ["Открой Swag", "открой no", "открой notes и напиши привет", "переключись на notes"] {
            assert_eq!(match_launch_installed(prompt, &installed), None, "{prompt}");
        }
        for multi_step in ["Напиши привет в Slack", "Push в Git"] {
            assert_eq!(match_fast_path_with_running(multi_step, None, &[], &running), None, "{multi_step}");
            assert_eq!(match_partial_fast_path_safe(multi_step, None, &[], &running), None, "{multi_step}");
        }
    }

    #[test]
    fn fast_path_switches_to_hidden_or_minimized_running_app_absent_from_on_screen_windows() {
        let running = vec![
            RunningAppRecord {
                app_name: "Telegram".into(),
                bundle_id: "ru.keepcoder.Telegram".into(),
                pid: 65877,
                hidden: true,
            },
            RunningAppRecord {
                app_name: "Dia".into(),
                bundle_id: "company.thebrowser.dia".into(),
                pid: 39575,
                hidden: false,
            },
        ];

        // Even with empty `open_windows` (ON_SCREEN_ONLY), hidden/other-Space Telegram matches!
        assert_eq!(
            match_fast_path_with_running("Переключись в Telegram", None, &[], &running),
            Some(FastPathPlan::SwitchApp {
                pid: 65877,
                app_name: "Telegram".into(),
                from_background_apps: true,
            })
        );
        for prompt in [
            "Переключись в Дія",
            "Переключись в Дия",
            "Переключись в Диа",
            "Перейди в D.U.",
            "Перейди в D.U",
            "Switch to diyu",
            "Switch to браузер",
        ] {
            assert_eq!(
                match_fast_path_with_running(prompt, None, &[], &running),
                Some(FastPathPlan::SwitchApp {
                    pid: 39575,
                    app_name: "Dia".into(),
                    from_background_apps: true,
                }),
                "{prompt}"
            );
        }
    }

    #[test]
    fn fast_path_matches_clear_overlay_and_direct_settings_menu() {
        let idx = sample_index(vec![], vec![]);
        assert_eq!(
            match_fast_path("Убери рамку", Some(&idx), &[]),
            Some(FastPathPlan::ClearOverlay)
        );
        assert!(matches!(
            match_fast_path("Открой настройки", Some(&idx), &[]),
            Some(FastPathPlan::InvokeMenu { pid: 555, .. })
        ));
    }

    #[test]
    fn tier1_interactive_role_priority_highlights_search_button_despite_body_text_matches() {
        let idx = sample_index(
            vec![
                ScreenNode {
                    id: 1,
                    role: "link".into(),
                    text: "Gemini – new chat".into(),
                    rect: LogicalRect::new(20.0, 93.0, 96.0, 32.0),
                    source: NodeSource::Merged,
                },
                ScreenNode {
                    id: 2,
                    role: "button".into(),
                    text: "Search chats".into(),
                    rect: LogicalRect::new(208.0, 89.0, 36.0, 36.0),
                    source: NodeSource::Ax,
                },
                // Multiple document body text nodes mentioning "поиск" / "Search" must NOT block Tier 1!
                ScreenNode {
                    id: 3,
                    role: "text".into(),
                    text: "Где тут поиск?".into(),
                    rect: LogicalRect::new(520.0, 320.0, 260.0, 22.0),
                    source: NodeSource::Ocr,
                },
                ScreenNode {
                    id: 4,
                    role: "text".into(),
                    text: "Подсвети поиск".into(),
                    rect: LogicalRect::new(520.0, 380.0, 240.0, 22.0),
                    source: NodeSource::Ocr,
                },
                ScreenNode {
                    id: 5,
                    role: "text".into(),
                    text: "Поиск".into(),
                    rect: LogicalRect::new(520.0, 440.0, 90.0, 22.0),
                    source: NodeSource::Ocr,
                },
            ],
            vec![],
        );

        match match_fast_path("Подсвети поиск", Some(&idx), &[]) {
            Some(FastPathPlan::Highlight {
                node_id,
                label,
                rect,
                ..
            }) => {
                assert_eq!(node_id, 2);
                assert_eq!(label, "Search chats");
                assert!((rect.x - 208.0).abs() < 1e-6);
                assert!((rect.y - 89.0).abs() < 1e-6);
            }
            other => panic!("expected Tier-1 Highlight for Search chats button, got {other:?}"),
        }

        match match_fast_path("Где тут поиск?", Some(&idx), &[]) {
            Some(FastPathPlan::Highlight { node_id, label, .. }) => {
                assert_eq!(node_id, 2);
                assert_eq!(label, "Search chats");
            }
            other => panic!("expected Tier-1 Highlight for Search chats on Где тут поиск?, got {other:?}"),
        }
    }
}
