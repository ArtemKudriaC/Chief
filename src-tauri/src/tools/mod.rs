mod app_ui;
mod calendar;
pub mod clip;
mod cards;
mod page_text;
pub mod code;
pub mod custom;
pub mod gui;
pub mod screen;
pub mod screen_index;
pub mod sequence;
pub mod shell;
mod weather;

use anyhow::{bail, Context, Result};
use chrono::{DateTime, Utc};
use reqwest::Url;
use serde_json::{json, Map, Value};
use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
    sync::{atomic::AtomicBool, Mutex, RwLock},
};

use crate::brain::long_turn::FileSave;
use crate::hud::{Card, Section, SectionFormat};
use crate::memory::{self, MemoryEdit, WriteProposal};

/// High-level safety classification separating read/navigation actions (no confirmation gate)
/// from destructive, external, or state-mutating actions (confirmation required).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ActionClass {
    ReadNavigation,
    MutatingExternal,
}

pub struct Approval {
    pub summary: String,
    pub detail: Option<String>,
    pub section: Option<Section>,
    /// Target logical screen coordinates `(x, y)` where Chief's virtual cursor parks and the
    /// compact approval popover appears beside it. Falls back to focused field / window center.
    pub anchor: Option<crate::os::coords::LogicalPoint>,
}

pub struct Prepared {
    pub operation: Operation,
    pub approval: Option<Approval>,
}

impl Prepared {
    pub fn action_class(&self) -> ActionClass {
        if self.approval.is_some() {
            ActionClass::MutatingExternal
        } else {
            ActionClass::ReadNavigation
        }
    }
}

pub trait Tool: Send + Sync {
    fn definition(&self) -> Value;
    fn prepare(&self, arguments: &Value) -> Result<Prepared>;
}

pub struct Registry {
    custom_dir: PathBuf,
    tools: RwLock<BTreeMap<String, Box<dyn Tool>>>,
    clipboard: Mutex<Option<arboard::Clipboard>>,
}

#[derive(Clone, Debug)]
pub enum CaptureMode {
    FrontWindow,
    FullScreen,
    Region(crate::os::coords::NormalizedTopLeftRect),
}

#[derive(Clone, Debug)]
pub enum OverlayMode {
    Highlight,
    Callout,
    Clear,
}

#[derive(Clone, Debug)]
pub struct OverlayRequest {
    pub mode: OverlayMode,
    pub node_id: Option<usize>,
    pub text_query: Option<String>,
    pub image_point: Option<crate::os::coords::ImagePoint>,
    pub image_rect: Option<crate::os::coords::ImageRect>,
    pub rect_norm: Option<crate::os::coords::NormalizedTopLeftRect>,
    pub label: Option<String>,
    pub color: Option<String>,
    pub ttl_ms: Option<u64>,
}

pub enum Operation {
    OpenUrl(Url),
    OpenApp {
        name: String,
        background: bool,
    },
    ReadClipboard,
    WriteClipboard(String),
    Command(shell::CommandLine),
    CaptureScreen(CaptureMode),
    CaptureClip { mode: CaptureMode, seconds: u64 },
    Overlay(OverlayRequest),
    UiAct(Vec<sequence::UiStep>),
    ScanScrollOcr(app_ui::ScanScrollOcrRequest),
    SaveTextFile {
        path: PathBuf,
        content: String,
        append: bool,
        must_be_new: bool,
    },
    GetWeather(Option<String>),
    ShowCard(Box<Card>),
    CalendarEvents {
        from: DateTime<Utc>,
        to: DateTime<Utc>,
    },
    Reminders {
        include_completed: bool,
    },
    ProposeMemory(WriteProposal),
    AutoMemory(memory::AutoSave),
    RunScript(code::PreparedScript),
    Escalate { long_task: bool },
}

impl Operation {
    pub fn privacy_guard(&self) -> Result<(), crate::privacy::Block> {
        match self {
            Operation::OpenApp { name, .. } => crate::privacy::guard_app_name(name),
            Operation::ScanScrollOcr(req) => crate::privacy::guard_app_name(&req.app_name),
            Operation::CaptureScreen(CaptureMode::FullScreen)
            | Operation::CaptureClip { mode: CaptureMode::FullScreen, .. } => crate::privacy::guard_screen(),
            Operation::CaptureScreen(_)
            | Operation::CaptureClip { .. }
            | Operation::Overlay(_)
            | Operation::UiAct(_) => crate::privacy::guard_frontmost(),
            _ => Ok(()),
        }
    }
}

pub type PendingScreenText = tokio::task::JoinHandle<Result<Vec<screen_index::ScreenNode>>>;

#[derive(Clone, Debug)]
pub struct AnchoredReplyBinding {
    pub id: String,
}

#[derive(Default)]
pub struct ToolSession {
    vision_captures: usize,
    pending_screen_text: Option<PendingScreenText>,
    live_screen_index: Option<screen_index::ScreenIndex>,
    attached_image_frame: Option<crate::os::coords::ImageFrameGeometry>,
    last_window_grid: Option<(crate::os::coords::LogicalRect, Vec<u8>)>,
    som_tags: Vec<screen_index::SomTag>,
    approved_write_paths: std::collections::HashSet<PathBuf>,
    last_file_save: Option<FileSave>,
    long_task: bool,
    unasked_search_steps_from_end: Vec<usize>,
    search_focus_was_lost: bool,
    user_requested_text_entry: bool,
    user_requested_submit: bool,
    user_requested_file: bool,
    file_save_requested: bool,
    input_source: crate::audio::always_on::InputSource,
    explicit_wake_word: bool,
    active_chat_target: Option<(String, String)>,
    pending_unverified_chat: Option<(String, String)>,
    last_scan_scrolled: bool,
    untrusted_content: bool,
    anchored_reply: Option<AnchoredReplyBinding>,
}

pub struct Output {
    pub content: Vec<Value>,
    pub card: Option<Card>,
}

impl Output {
    fn text(value: impl Into<String>) -> Self {
        Self {
            content: vec![json!({"type": "text", "text": value.into()})],
            card: None,
        }
    }
}

impl Registry {
    pub fn new(custom_dir: &Path) -> Result<Self> {
        let tools = build_tool_map(custom_dir);
        Ok(Self {
            custom_dir: custom_dir.to_path_buf(),
            tools: RwLock::new(tools),
            clipboard: Mutex::new(None),
        })
    }

    pub fn reload(&self) {
        let rebuilt = build_tool_map(&self.custom_dir);
        let mut guard = self.tools.write().unwrap_or_else(|e| e.into_inner());
        *guard = rebuilt;
    }

    pub fn definitions(&self) -> Vec<Value> {
        let guard = self.tools.read().unwrap_or_else(|e| e.into_inner());
        guard.values().map(|tool| tool.definition()).collect()
    }

    pub const WEB_SEARCH_MAX_USES: u64 = 3;

    pub fn definitions_for_model(
        &self,
        model: crate::brain::Model,
        web_search: bool,
    ) -> (Vec<Value>, u64) {
        let _ = model;
        let mut tools = self.definitions();
        let max_searches = if web_search { Self::WEB_SEARCH_MAX_USES } else { 0 };
        if max_searches != 0 {
            tools.insert(0, json!({
                "type": "web_search_20250305",
                "name": "web_search",
                "max_uses": max_searches,
            }));
        }
        (tools, max_searches)
    }

    pub fn prepare(
        &self,
        name: &str,
        input: &Value,
        session: &mut ToolSession,
    ) -> Result<Prepared> {
        if !brings_no_outside_content(name) {
            session.mark_untrusted_content();
        }
        if name == "propose_memory" {
            let edit = MemoryEdit::from_input(input)?;
            if memory::auto_commit_allowed(&edit, session.untrusted_content) {
                return Ok(Prepared {
                    operation: Operation::AutoMemory(memory::plan_auto_save(std::slice::from_ref(&edit))?),
                    approval: None,
                });
            }
        }
        let by_label = match name {
            "ui_act" => sequence::resolve_click_labels(input, session.live_screen_index.as_ref())
                .map_err(|error| sequence::UiActBlocked::before(input, format!("{error:#}")))?,
            _ => None,
        };
        let input = by_label.as_ref().unwrap_or(input);
        let mut prepared = {
            let guard = self.tools.read().unwrap_or_else(|e| e.into_inner());
            guard
                .get(name)
                .context("Unknown Chief tool")?
                .prepare(input)
                .map_err(|error| {
                    if name == "ui_act" {
                        sequence::UiActBlocked::before(input, format!("{error:#}")).into()
                    } else {
                        error
                    }
                })?
        };
        prepared.operation.privacy_guard()?;
        if let Operation::ScanScrollOcr(ref mut req) = prepared.operation {
            if let Some(ref target_chat) = req.target_chat {
                if session.already_switched_to_chat(&req.app_name, target_chat) {
                    req.skip_redundant_chat_switch = true;
                }
            }
        }
        if let Operation::UiAct(ref steps) = prepared.operation {
            let judge = |search_steps: &[usize]| {
                sequence::classify_beyond_search(
                    steps,
                    search_steps,
                    session.live_screen_index.as_ref(),
                    &session.som_tags,
                    session.attached_image_frame.as_ref(),
                    session.user_requested_text_entry,
                    session.user_requested_submit,
                )
                .map_err(|error| anyhow::Error::from(sequence::UiActBlocked::before(input, format!("{error:#}"))))
            };
            let mut class = judge(&[])?;
            let needs_a_card = class != ActionClass::ReadNavigation;
            let search_steps = if needs_a_card && session.long_task && !session.search_focus_was_lost {
                sequence::search_entry_steps(
                    steps,
                    session.live_screen_index.as_ref(),
                    &session.som_tags,
                    session.attached_image_frame.as_ref(),
                )
            } else {
                Vec::new()
            };
            if !search_steps.is_empty() {
                class = judge(&search_steps)?;
            }
            let target_app = session
                .live_screen_index
                .as_ref()
                .map(|idx| idx.app_name.as_str());
            let has_mutating_step = steps.iter().any(|step| {
                matches!(
                    step,
                    sequence::UiStep::TypeText { .. }
                        | sequence::UiStep::Drag { .. }
                        | sequence::UiStep::Hotkey { .. }
                        | sequence::UiStep::AxMenuInvoke { .. }
                )
            });
            if crate::audio::always_on::always_on_requires_confirmation(
                session.input_source,
                session.explicit_wake_word,
                target_app,
                has_mutating_step,
            ) {
                class = ActionClass::MutatingExternal;
            }
            session.unasked_search_steps_from_end.clear();
            if class == ActionClass::ReadNavigation {
                prepared.approval = None;
                session.unasked_search_steps_from_end = search_steps.iter().map(|at| steps.len() - at).collect();
            } else {
                if steps.iter().any(|step| matches!(step, sequence::UiStep::TypeText { .. })) {
                    session.search_focus_was_lost = false;
                }
                let summary_steps = steps
                    .iter()
                    .map(|step| sequence::step_label(step, session.live_screen_index.as_ref()))
                    .collect::<Vec<_>>()
                    .join(" → ");
                // A control can be named "Confirm" and read "Delete": show the word that matters.
                let on_screen: Vec<String> = sequence::risky_texts(
                    steps,
                    session.live_screen_index.as_ref(),
                    &session.som_tags,
                    session.attached_image_frame.as_ref(),
                )
                .into_iter()
                .map(|text| format!("\"{text}\""))
                .collect();
                let summary_steps = if on_screen.is_empty() {
                    summary_steps
                } else {
                    format!("{summary_steps}, on screen: {}", on_screen.join(", "))
                };
                let anchor = steps
                    .iter()
                    .find_map(|step| match step {
                        sequence::UiStep::Click { target }
                        | sequence::UiStep::DoubleClick { target }
                        | sequence::UiStep::Hover { target }
                        | sequence::UiStep::ScrollAt { target, .. } => {
                            sequence::resolve_step_target_with_frame(
                                target,
                                session.live_screen_index.as_ref(),
                                &session.som_tags,
                                session.attached_image_frame.as_ref(),
                            )
                            .ok()
                            .map(|r| r.point)
                        }
                        sequence::UiStep::Drag { from, .. } => {
                            sequence::resolve_step_target_with_frame(
                                from,
                                session.live_screen_index.as_ref(),
                                &session.som_tags,
                                session.attached_image_frame.as_ref(),
                            )
                            .ok()
                            .map(|r| r.point)
                        }
                        _ => None,
                    })
                    .or_else(|| {
                        session
                            .live_screen_index
                            .as_ref()
                            .filter(|i| i.window_rect.is_valid())
                            .map(|i| i.window_rect.center())
                    });
                prepared.approval = Some(Approval {
                    summary: format!("Run GUI action ({} steps): {summary_steps}", steps.len()),
                    detail: None,
                    section: None,
                    anchor,
                });
            }
        }
        if let Operation::SaveTextFile { path, append, must_be_new, .. } = &mut prepared.operation {
            if session.write_already_approved(path, *append) {
                prepared.approval = None;
            } else if dirs::home_dir().is_some_and(|home| session.may_create_without_a_card(path, &home)) {
                *must_be_new = true;
                prepared.approval = None;
            }
        }
        Ok(prepared)
    }

    pub async fn run(
        &self,
        op: Operation,
        session: &mut ToolSession,
        cancel: &AtomicBool,
    ) -> Result<Output> {
        let reply = match op {
            Operation::OpenUrl(url) => {
                let opened = shell::open_url(url).await?;
                let settle = if session.should_read_full_page_text() {
                    std::time::Duration::from_millis(1_500)
                } else {
                    std::time::Duration::from_millis(1_000)
                };
                match self.page_text_for_turn(session, settle).await {
                    Some(page) => format!("{opened}\n{page}"),
                    None => opened,
                }
            }
            Operation::OpenApp { name, background } => {
                crate::privacy::guard_app_name(&name)?;
                let reply = shell::open_app(name, background).await?;
                session.clear_screen_frame();
                reply
            }
            Operation::ReadClipboard => self.clipboard(|clipboard| {
                clipboard
                    .get_text()
                    .map(|text| crate::redact::redact(&text.chars().take(4000).collect::<String>()).into_owned())
            })?,
            Operation::WriteClipboard(text) => self
                .clipboard(|clipboard| clipboard.set_text(text))
                .map(|()| "Updated the clipboard".into())?,
            Operation::Command(command) => command.run().await?,
            Operation::CaptureClip { mode, seconds } => {
                use crate::os::ax::AppAutomation;
                let window = crate::os::current()
                    .frontmost_app()
                    .and_then(|(pid, _)| crate::os::current().window_bounds_for_pid(pid));
                let rect = match mode {
                    CaptureMode::FullScreen => None,
                    CaptureMode::FrontWindow => window,
                    CaptureMode::Region(norm) => window.map(|win| crate::os::ax::ScreenRect {
                        x: win.x + norm.x * win.width,
                        y: win.y + norm.y * win.height,
                        width: norm.width * win.width,
                        height: norm.height * win.height,
                    }),
                };
                let path = clip::record(rect, seconds, cancel).await?;
                clip::copy_file_url(&path)?;
                format!(
                    "Recorded a {seconds} s screen clip to {}. It is on the clipboard as a file; Cmd+V pastes it.",
                    path.display()
                )
            }
            Operation::CaptureScreen(mode) => {
                Operation::CaptureScreen(mode.clone()).privacy_guard()?;
                match mode {
                    CaptureMode::Region(rect_norm) => {
                        let (output, geom, som_tags) = sequence::inspect_region(
                            rect_norm,
                            session.live_screen_index.clone(),
                        )
                        .await?;
                        session.set_window_frame(geom);
                        session.set_som_tags(som_tags);
                        return Ok(output);
                    }
                    CaptureMode::FrontWindow | CaptureMode::FullScreen => {
                        let target = match mode {
                            CaptureMode::FullScreen => screen::ScreenTarget::FullScreen,
                            _ => screen::ScreenTarget::FrontWindow,
                        };
                        let (out, _, window_frame) =
                            screen::run_capture_screen_tool(target, None, crate::os::live_capture::VisionResolution::Medium).await?;
                        if let Some(frame) = window_frame {
                            session.set_captured_window(frame);
                        } else {
                            session.clear_screen_frame();
                        }
                        return Ok(out);
                    }
                }
            }
            Operation::ProposeMemory(proposal) => {
                tokio::task::spawn_blocking(move || proposal.commit()).await??
            }
            Operation::AutoMemory(save) => tokio::task::spawn_blocking(move || save.commit()).await??,
            Operation::RunScript(script) => script.run().await?,
            Operation::CalendarEvents { from, to } => return calendar::get_events(from, to).await,
            Operation::Reminders { include_completed } => {
                return calendar::get_reminders(include_completed).await;
            }
            Operation::ScanScrollOcr(req) => {
                return self.run_scan_scroll_ocr(req, None, session, cancel).await;
            }
            Operation::SaveTextFile {
                path,
                content,
                append,
                must_be_new,
            } => {
                let added = content.chars().count();
                let save = tokio::task::spawn_blocking(move || {
                    write_output_file(&path, &content, append, must_be_new)
                })
                .await??;
                if must_be_new {
                    session.approved_write_paths.insert(save.path.clone());
                }
                let reply = format!(
                    "{} {added} chars, total {} chars / {} lines in {}",
                    if append { "Appended" } else { "Saved" },
                    save.total_chars,
                    save.total_lines,
                    save.path.display()
                );
                session.last_file_save = Some(save);
                reply
            }
            Operation::GetWeather(location) => return weather::get_weather(location).await,
            Operation::ShowCard(card) => {
                return Ok(Output {
                    content: vec![json!({"type": "text", "text": "Displayed interactive card in HUD."})],
                    card: Some(*card),
                });
            }
            Operation::Overlay(_) | Operation::UiAct(_) => {
                bail!("Overlay and ui_act actions are executed with the Tauri AppHandle by the router")
            }
            Operation::Escalate { .. } => bail!("Escalation is handled by the model router"),
        };
        Ok(Output::text(reply))
    }

    /// Reads browser AX page text and links after `open_url` or `capture_screen(FrontWindow)` on
    /// both normal turns (capped at 8,000 chars / 3s wait) and long/file turns (16,000 chars / 6s).
    /// Always enforces `privacy::guard_frontmost` and marks the session as carrying untrusted content.
    pub async fn page_text_for_turn(&self, session: &mut ToolSession, at_least: std::time::Duration) -> Option<String> {
        let (max_chars, limit) = session.page_text_budget();
        let page = page_text::read_front_page_with_limit(at_least, limit, max_chars).await?;
        session.untrusted_content = true;
        Some(page)
    }

    pub async fn run_overlay(
        &self,
        req: OverlayRequest,
        app: &tauri::AppHandle,
        session: &mut ToolSession,
    ) -> Result<Output> {
        execute_overlay(req, app, session).await
    }

    pub async fn run_scan_scroll_ocr(
        &self,
        req: app_ui::ScanScrollOcrRequest,
        app: Option<&tauri::AppHandle>,
        session: &mut ToolSession,
        cancel: &AtomicBool,
    ) -> Result<Output> {
        crate::privacy::guard_app_name(&req.app_name)?;
        let outcome = app_ui::scan_scroll_ocr(req, app, cancel).await?;
        if let Some(frame) = outcome.window_frame {
            session.set_captured_window(frame);
        } else {
            session.clear_screen_frame();
        }
        session.last_scan_scrolled = outcome.scanned;
        if let Some((app_name, chat)) = outcome.verified_target_chat {
            session.record_active_chat(&app_name, &chat);
        } else if let Some((app_name, chat)) = outcome.pending_unverified_chat {
            session.record_pending_unverified_chat(&app_name, &chat);
        }
        Ok(outcome.output)
    }

    pub async fn run_ui_act(
        &self,
        steps: Vec<sequence::UiStep>,
        action_class: ActionClass,
        app: Option<&tauri::AppHandle>,
        session: &mut ToolSession,
        cancel: &AtomicBool,
        speech_freeze_flag: Option<&AtomicBool>,
    ) -> Result<sequence::SequenceRunOutcome> {
        let outcome = sequence::run_ui_act_sequence(
            steps,
            session.live_screen_index.clone(),
            session.som_tags.clone(),
            session.attached_image_frame,
            action_class,
            &session.unasked_search_steps_from_end,
            app,
            cancel,
            speech_freeze_flag,
        )
        .await?;
        if outcome.output.as_ref().is_err_and(|blocked| blocked.to_string().contains(sequence::SEARCH_FOCUS_LOST)) {
            session.search_focus_was_lost = true;
        }

        Ok(outcome)
    }

    fn clipboard<T>(
        &self,
        action: impl FnOnce(&mut arboard::Clipboard) -> Result<T, arboard::Error>,
    ) -> Result<T> {
        let mut clipboard = self
            .clipboard
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        if clipboard.is_none() {
            *clipboard = Some(arboard::Clipboard::new()?);
        }
        Ok(action(
            clipboard.as_mut().context("Clipboard is unavailable")?,
        )?)
    }
}

impl ToolSession {
    /// MEDIUM for the first `capture_screen` of a turn (or after a successful `ui_act`),
    /// HIGH when consecutive `capture_screen` retries are requested without an intervening action.
    pub fn next_vision_resolution(&mut self) -> crate::os::live_capture::VisionResolution {
        let res = crate::os::live_capture::VisionResolution::for_attempt(self.vision_captures);
        self.vision_captures += 1;
        res
    }

    pub fn reset_vision_captures(&mut self) {
        self.vision_captures = 0;
    }

    pub fn mark_untrusted_content(&mut self) {
        self.untrusted_content = true;
    }

    pub fn set_anchored_reply(&mut self, binding: AnchoredReplyBinding) {
        self.anchored_reply = Some(binding);
    }

    pub fn anchored_reply(&self) -> Option<&AnchoredReplyBinding> {
        self.anchored_reply.as_ref()
    }

    pub fn clear_anchored_reply(&mut self) {
        self.anchored_reply = None;
    }

    pub fn set_live_screen_index(&mut self, index: screen_index::ScreenIndex) {
        self.untrusted_content = true;
        self.pending_screen_text = None;
        self.live_screen_index = Some(index);
    }

    /// `true` when this call needs the text on the screen and the live index has only controls. See
    /// [`sequence::needs_screen_text`].
    pub fn needs_screen_text(&self, name: &str, input: &Value) -> bool {
        self.live_screen_index.as_ref().is_some_and(|index| match name {
            "ui_act" => sequence::needs_screen_text(input, index),
            "overlay" => {
                !index.has_ocr_text() && input["text_query"].as_str().is_some_and(|q| !q.trim().is_empty())
            }
            _ => false,
        })
    }

    /// The live index when it lacks one of `click_labels`; see [`sequence::has_missing_label`].
    pub fn index_missing_a_label(&self, input: &Value) -> Option<screen_index::ScreenIndex> {
        self.live_screen_index.as_ref().filter(|index| sequence::has_missing_label(input, index)).cloned()
    }

    /// OCR of the live index's own frame, running while the model answers.
    pub fn set_pending_screen_text(&mut self, task: PendingScreenText) {
        self.pending_screen_text = Some(task);
    }

    pub fn take_pending_screen_text(&mut self) -> Option<PendingScreenText> {
        self.pending_screen_text.take()
    }

    pub fn live_screen_index(&self) -> Option<&screen_index::ScreenIndex> {
        self.live_screen_index.as_ref()
    }

    pub fn set_window_frame(&mut self, frame: crate::os::coords::ImageFrameGeometry) {
        self.untrusted_content = true;
        self.som_tags.clear();
        self.attached_image_frame = Some(frame);
    }

    pub fn set_last_window_grid(&mut self, rect: crate::os::coords::LogicalRect, grid: Vec<u8>) {
        self.last_window_grid = Some((rect, grid));
    }

    pub fn last_window_grid(&self) -> Option<(crate::os::coords::LogicalRect, Vec<u8>)> {
        self.last_window_grid.clone()
    }

    /// The screen right before an action that had to wait for the user: what changed meanwhile is
    /// not the effect of the action.
    pub fn set_action_baseline(&mut self, frame: &crate::os::live_capture::LiveFrame) {
        let Some(index) = self.live_screen_index.as_mut() else { return };
        let window = if index.window_rect.is_valid() { index.window_rect } else { index.display.bounds };
        if frame.display.bounds.contains_point(window.center()) {
            index.frame_fingerprint = frame.fingerprint;
            self.last_window_grid = Some((window, sequence::luma_grid_32x32(frame, window)));
        }
    }

    pub fn set_som_tags(&mut self, tags: Vec<screen_index::SomTag>) {
        self.untrusted_content = true;
        self.som_tags = tags;
    }

    pub fn som_tags(&self) -> &[screen_index::SomTag] {
        &self.som_tags
    }

    pub fn last_scan_scrolled(&self) -> bool {
        self.last_scan_scrolled
    }

    pub fn attached_image_frame(&self) -> Option<&crate::os::coords::ImageFrameGeometry> {
        self.attached_image_frame.as_ref()
    }

    pub fn clear_screen_frame(&mut self) {
        self.attached_image_frame = None;
        self.pending_screen_text = None;
        self.live_screen_index = None;
        self.last_window_grid = None;
        self.som_tags.clear();
    }

    pub fn set_captured_window(&mut self, meta: gui::WindowFrameMeta) {
        self.untrusted_content = true;
        let displays = crate::os::coords::active_displays();
        let window_rect: crate::os::coords::LogicalRect = meta.window_rect.into();
        let display = crate::os::coords::display_for_rect(&displays, window_rect)
            .unwrap_or_else(crate::os::coords::primary_display);
        self.set_window_frame(crate::os::coords::ImageFrameGeometry {
            container: meta.captured_display.map_or(window_rect, |display| display.bounds),
            image_width: meta.image_width,
            image_height: meta.image_height,
            display: meta.captured_display.unwrap_or(display),
        });
        // Always clear stale AX/OCR nodes whenever a fresh screenshot is captured so earlier
        // `node_id` / `text_query` targets cannot resolve to pre-click element positions. Text still
        // being read from the earlier screen goes with them.
        self.pending_screen_text = None;
        self.live_screen_index = Some(screen_index::ScreenIndex {
            captured_at: std::time::Instant::now(),
            app_name: meta.app_name,
            pid: meta.pid,
            window_title: String::new(),
            display,
            window_rect,
            frame_fingerprint: 0,
            nodes: Vec::new(),
            ax_elapsed_ms: 0,
            ax_timed_out: false,
            ocr_elapsed_ms: 0,
            delta: Default::default(),
            cursor: None,
            hovered_node_id: None,
            selected_text: None,
            active_url: None,
            screen_text: None,
            open_windows: Vec::new(),
        });
    }

    pub fn set_user_requested_text_entry(&mut self, requested: bool) {
        self.user_requested_text_entry = requested;
    }

    pub fn set_user_requested_submit(&mut self, requested: bool) {
        self.user_requested_submit = requested;
    }

    pub fn set_long_task(&mut self) {
        self.long_task = true;
    }

    pub fn set_file_save_requested(&mut self, requested: bool) {
        self.file_save_requested = requested;
    }

    pub fn should_read_full_page_text(&self) -> bool {
        self.long_task || self.user_requested_file || self.file_save_requested
    }

    pub fn page_text_budget(&self) -> (usize, std::time::Duration) {
        if self.should_read_full_page_text() {
            (page_text::MAX_PAGE_CHARS, std::time::Duration::from_secs(6))
        } else {
            (page_text::MAX_NORMAL_PAGE_CHARS, std::time::Duration::from_secs(3))
        }
    }

    pub fn remember_approval(&mut self, operation: &Operation) {
        if let Operation::SaveTextFile { path, .. } = operation {
            self.approved_write_paths.insert(path.clone());
        }
    }

    /// Without a yes, the next typing asks again even into a search field.
    pub fn note_not_approved(&mut self) {
        self.search_focus_was_lost = true;
    }

    pub fn approval_shape(&self, operation: &Operation) -> String {
        match operation {
            Operation::UiAct(steps) => {
                sequence::steps_shape(steps, self.live_screen_index.as_ref(), &self.som_tags, self.attached_image_frame.as_ref())
            }
            Operation::SaveTextFile { path, append, .. } => {
                let home = dirs::home_dir().unwrap_or_default();
                self.save_shape(path, *append, &home)
            }
            _ => String::new(),
        }
    }

    fn save_shape(&self, path: &Path, append: bool, home: &Path) -> String {
        let inside = path.strip_prefix(home).unwrap_or(path);
        let folder = match inside.components().next().map(|part| part.as_os_str().to_string_lossy()) {
            _ if inside.components().count() == 1 => "home folder itself".to_owned(),
            Some(first) if matches!(first.as_ref(), "Desktop" | "Documents" | "Downloads") => first.into_owned(),
            _ => "another folder".to_owned(),
        };
        let extension = path.extension().map(|ext| ext.to_string_lossy().into_owned()).unwrap_or_default();
        format!(
            "folder={folder} extension={extension} exists={} append={append} file_requested={}",
            path.exists(),
            self.user_requested_file
        )
    }

    pub fn take_last_file_save(&mut self) -> Option<FileSave> {
        self.last_file_save.take()
    }

    pub fn note_user_prompt(&mut self, prompt: &str) {
        self.user_requested_file = crate::brain::long_turn::asks_to_save_to_a_file(prompt);
    }

    pub fn note_user_correction(&mut self, instruction: &str) {
        use crate::brain::long_turn::{asks_to_save_to_a_file, refuses_something};
        self.user_requested_file = asks_to_save_to_a_file(instruction)
            || (self.user_requested_file && !refuses_something(instruction));
    }

    fn is_ambient_speech(&self) -> bool {
        crate::audio::always_on::always_on_requires_confirmation(
            self.input_source,
            self.explicit_wake_word,
            None,
            true,
        )
    }

    fn may_create_without_a_card(&self, path: &Path, home: &Path) -> bool {
        self.user_requested_file && !self.is_ambient_speech() && is_new_text_file_in_a_user_folder(path, home)
    }

    fn write_already_approved(&self, path: &Path, append: bool) -> bool {
        !self.is_ambient_speech() && self.approved_write_paths.contains(path) && (append || !has_content(path))
    }

    pub fn set_input_source(
        &mut self,
        source: crate::audio::always_on::InputSource,
        explicit_wake_word: bool,
    ) {
        self.input_source = source;
        self.explicit_wake_word = explicit_wake_word;
    }

    pub fn record_active_chat(&mut self, app_name: &str, target_chat: &str) {
        let app_norm = crate::os::ax::normalize_chat_label(app_name);
        let chat_norm = crate::os::ax::normalize_chat_label(target_chat);
        if !app_norm.is_empty() && !chat_norm.is_empty() {
            self.active_chat_target = Some((app_norm, chat_norm));
            self.pending_unverified_chat = None;

        }
    }

    pub fn record_pending_unverified_chat(&mut self, app_name: &str, target_chat: &str) {
        let app_norm = crate::os::ax::normalize_chat_label(app_name);
        let trimmed = target_chat.trim();
        if !app_norm.is_empty() && !trimmed.is_empty() {
            if self
                .active_chat_target
                .as_ref()
                .is_some_and(|(a, _)| a == &app_norm)
            {
                self.active_chat_target = None;
            }
            self.pending_unverified_chat = Some((app_norm, trimmed.to_owned()));

        }
    }

    pub fn already_switched_to_chat(&self, app_name: &str, target_chat: &str) -> bool {
        let Some((prev_app, prev_chat)) = &self.active_chat_target else {
            return false;
        };
        let app_norm = crate::os::ax::normalize_chat_label(app_name);
        let chat_norm = crate::os::ax::normalize_chat_label(target_chat);
        !app_norm.is_empty()
            && !chat_norm.is_empty()
            && prev_app == &app_norm
            && prev_chat == &chat_norm
    }
}

/// Validates and expands a safe plain-text/markdown output path inside `home` for `save_text_file`.
/// Rejects path traversal (`..`), hidden dotfiles/directories (`~/.ssh`, `~/.chief`, `~/.zshrc`),
/// macOS system directories (`~/Library`, `~/Applications`), and executable/script extensions.
pub fn validate_output_text_path(raw: &str, home: &Path) -> Result<PathBuf> {
    use std::path::Component;

    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.len() > 512 || trimmed.contains(['\0', '\n', '\r']) {
        bail!("Provide a valid single-line file path");
    }
    let expanded = if let Some(rest) = trimmed.strip_prefix("~/") {
        home.join(rest)
    } else if trimmed.starts_with('/') {
        PathBuf::from(trimmed)
    } else {
        bail!("Output path must start with ~/ or / (e.g., ~/Desktop/output.md)");
    };

    let mut clean = PathBuf::new();
    for comp in expanded.components() {
        match comp {
            Component::ParentDir => bail!("Path traversal (..) is not allowed"),
            Component::CurDir => {}
            other => clean.push(other),
        }
    }

    if !clean.starts_with(home) || clean == home {
        bail!("Output file must be inside your home directory");
    }
    let rel = clean
        .strip_prefix(home)
        .context("Output file must be inside your home directory")?;
    let mut parts = rel.components();
    let Some(first) = parts.next() else {
        bail!("Provide a file name inside your home directory");
    };
    let first_str = first.as_os_str().to_string_lossy();
    if first_str.eq_ignore_ascii_case("Library") || first_str.eq_ignore_ascii_case("Applications") {
        bail!("Writing into ~/Library or ~/Applications is not allowed");
    }
    for comp in rel.components() {
        let name = comp.as_os_str().to_string_lossy();
        if name.starts_with('.') {
            bail!("Writing to hidden files or dot-directories is not allowed");
        }
    }

    let ext = clean
        .extension()
        .and_then(|e| e.to_str())
        .map(str::to_ascii_lowercase)
        .unwrap_or_default();
    const SAFE_TEXT_EXTS: &[&str] = &[
        "md", "markdown", "txt", "csv", "tsv", "json", "yaml", "yml", "org", "rtf",
    ];
    if !SAFE_TEXT_EXTS.contains(&ext.as_str()) {
        bail!(
            "save_text_file only writes plain text/document files (.md, .txt, .csv, .tsv, .json, .yaml, .yml, .org, .rtf)"
        );
    }
    Ok(clean)
}

fn has_content(path: &Path) -> bool {
    match std::fs::metadata(path) {
        Ok(meta) => meta.len() > 0,
        Err(error) => error.kind() != std::io::ErrorKind::NotFound,
    }
}

fn is_new_text_file_in_a_user_folder(canonical: &Path, home: &Path) -> bool {
    let Some(inside_home) = home.canonicalize().ok().and_then(|home| canonical.strip_prefix(home).ok()) else {
        return false;
    };
    let parts: Vec<_> = inside_home.components().map(|part| part.as_os_str().to_string_lossy()).collect();
    let in_a_user_folder =
        parts.len() > 1 && matches!(parts[0].as_ref(), "Desktop" | "Documents" | "Downloads");
    let hidden = parts.iter().any(|part| part.starts_with('.'));
    let text_file = canonical.extension().and_then(|ext| ext.to_str()).is_some_and(|ext| {
        matches!(ext.to_ascii_lowercase().as_str(), "txt" | "md" | "csv" | "json")
    });
    let missing = std::fs::symlink_metadata(canonical)
        .is_err_and(|error| error.kind() == std::io::ErrorKind::NotFound);
    in_a_user_folder && !hidden && text_file && missing
}

fn canonical_output_path(raw: &str, home: &Path) -> Result<PathBuf> {
    let clean = validate_output_text_path(raw, home)?;
    let real_home = home.canonicalize().context("Home directory is unavailable")?;
    let mut existing = clean.as_path();
    let mut not_created_yet = Vec::new();
    let mut real = loop {
        match existing.canonicalize() {
            Ok(real) => break real,
            Err(_) if existing.is_symlink() => bail!("Output path is a broken link"),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                not_created_yet.push(existing.file_name().context("Invalid output path")?);
                existing = existing.parent().context("Invalid output path")?;
            }
            Err(error) => return Err(error).context("Could not check the output path"),
        }
    };
    real.extend(not_created_yet.iter().rev());
    if real.is_dir() {
        bail!("Output path is a folder");
    }
    validate_output_text_path(real.to_str().context("Output path is not valid UTF-8")?, &real_home)
}

fn write_output_file(path: &Path, content: &str, append: bool, must_be_new: bool) -> Result<FileSave> {
    use std::io::Write;
    let parent = path.parent().context("Output path has no folder")?;
    std::fs::create_dir_all(parent).context("Could not create parent directory")?;
    if parent.canonicalize()? != parent || path.is_symlink() {
        bail!("The output path changed after it was approved");
    }
    if must_be_new {
        std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(path)
            .context("The file appeared in the meantime; save again to ask the user")?
            .write_all(content.as_bytes())
            .context("Could not write output file")?;
    } else if append {
        let before = std::fs::read(path).unwrap_or_default();
        let joins_last_line =
            !before.is_empty() && !before.ends_with(b"\n") && !content.starts_with('\n');
        let mut file = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(path)
            .context("Could not open output file for appending")?;
        let separator = if joins_last_line { "\n" } else { "" };
        file.write_all(format!("{separator}{content}").as_bytes())
            .context("Could not append to output file")?;
    } else {
        std::fs::write(path, content).context("Could not write output file")?;
    }
    let on_disk = std::fs::read(path).context("Could not read the output file back")?;
    let text = String::from_utf8_lossy(&on_disk);
    let first_line = content.lines().find(|line| !line.trim().is_empty()).unwrap_or_default();
    Ok(FileSave {
        path: path.to_path_buf(),
        total_chars: text.chars().count(),
        total_lines: text.lines().count(),
        first_line_added: first_line.trim().chars().take(80).collect(),
    })
}

fn build_tool_map(custom_dir: &Path) -> BTreeMap<String, Box<dyn Tool>> {
    let mut tools = BTreeMap::<String, Box<dyn Tool>>::new();
    for kind in Builtin::ALL {
        tools.insert(kind.name().into(), Box::new(kind));
    }
    for tool in custom::load(custom_dir) {
        let name = tool.name().to_owned();
        match tools.entry(name) {
            std::collections::btree_map::Entry::Vacant(entry) => {
                entry.insert(tool.into_boxed());
            }
            std::collections::btree_map::Entry::Occupied(entry) => {
                tracing::warn!(name = entry.key(), "Duplicate custom tool name");
            }
        }
    }
    tools
}

/// Crisp 16-tool orthogonal core (15 on Sonnet without `escalate`).
#[derive(Clone, Copy)]
enum Builtin {
    OpenApp,
    OpenUrl,
    CaptureScreen,
    UiAct,
    Overlay,
    ScanScrollOcr,
    SaveTextFile,
    ClipboardRead,
    ClipboardWrite,
    GetWeather,
    GetCalendarEvents,
    GetReminders,
    ShowCard,
    ProposeMemory,
    RunScript,
    Escalate,
}

impl Builtin {
    const ALL: [Self; 16] = [
        Self::OpenApp,
        Self::OpenUrl,
        Self::CaptureScreen,
        Self::UiAct,
        Self::Overlay,
        Self::ScanScrollOcr,
        Self::SaveTextFile,
        Self::ClipboardRead,
        Self::ClipboardWrite,
        Self::GetWeather,
        Self::GetCalendarEvents,
        Self::GetReminders,
        Self::ShowCard,
        Self::ProposeMemory,
        Self::RunScript,
        Self::Escalate,
    ];

    fn name(self) -> &'static str {
        match self {
            Self::OpenApp => "open_app",
            Self::OpenUrl => "open_url",
            Self::CaptureScreen => "capture_screen",
            Self::UiAct => "ui_act",
            Self::Overlay => "overlay",
            Self::ScanScrollOcr => "scan_scroll_ocr",
            Self::SaveTextFile => "save_text_file",
            Self::ClipboardRead => "read_clipboard",
            Self::ClipboardWrite => "write_clipboard",
            Self::GetWeather => "get_weather",
            Self::GetCalendarEvents => "get_calendar_events",
            Self::GetReminders => "get_reminders",
            Self::ShowCard => "show_card",
            Self::ProposeMemory => "propose_memory",
            Self::RunScript => "run_script",
            Self::Escalate => "escalate",
        }
    }
}

impl Tool for Builtin {
    fn definition(&self) -> Value {
        match self {
            Self::OpenApp => json!({
                "name": self.name(),
                "description": "Launch, unhide, or focus an installed macOS app by name.",
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "name": {"type": "string", "description": "App name (e.g. Dia, Telegram, Terminal)"},
                        "background": {"type": "boolean", "description": "If false (default), bring window to foreground"}
                    },
                    "required": ["name"],
                    "additionalProperties": false
                }
            }),
            Self::OpenUrl => schema(
                self.name(),
                "Open an HTTP/HTTPS URL in the default browser.",
                &[("url", "string", "Absolute HTTP or HTTPS URL")],
            ),
            Self::CaptureScreen => json!({
                "name": self.name(),
                "description": "Capture the active window ('front_window', default), full display ('full_screen'), or a 2x Retina crop ('region' with region_norm). Call with 'front_window' whenever no screenshot/[Live ScreenIndex] is attached and you need to inspect the active window, or use 'full_screen'/'region' for the full display or 2x zoom (continuing ui_act calls already return a fresh screenshot). clip_seconds records an MP4 clip instead and copies it to the clipboard.",
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "mode": {"type": "string", "enum": ["front_window", "full_screen", "region"]},
                        "clip_seconds": {"type": "integer", "minimum": 1, "maximum": 5},
                        "region_norm": {
                            "type": "object",
                            "properties": {
                                "x": {"type": "number"},
                                "y": {"type": "number"},
                                "width": {"type": "number"},
                                "height": {"type": "number"}
                            },
                            "required": ["x", "y", "width", "height"]
                        }
                    },
                    "required": [],
                    "additionalProperties": false
                }
            }),
            Self::UiAct => json!({
                "name": self.name(),
                "description": "Run 1–6 macOS GUI steps. For plain clicks pass only click_labels:[text,...], the exact labels in the order the task asks, not in index order (1–6, no steps); use steps with node_id when a label is missing or not unique, and for everything else. Batch up to 6 visible clicks or [click, type_text] in one call without wait_settled between them. NEVER use wait_settled after ordinary clicks (only after switching windows or loading a new page). Target by screenshot x/y, rect_norm, node_id, som_tag, or text_query. Set done:true when this call completes the task so Chief stops without an extra round. Once a repeating task has visibly finished, send only {\"done\":true}. When continuing (done:false/omitted), ui_act automatically returns a fresh screenshot and updated [Live ScreenIndex] with new #node_id values — do not call capture_screen after ui_act unless you need full_screen, another window, or 2x region zoom.",
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "done": {"type": "boolean"},
                        "click_labels": {"type": "array", "minItems": 1, "maxItems": 6, "items": {"type": "string"}},
                        "steps": {
                            "type": "array",
                            "minItems": 1,
                            "maxItems": 6,
                            "items": {
                                "type": "object",
                                "properties": {
                                    "op": {"type": "string", "enum": ["click", "double_click", "drag", "hover", "scroll_at", "hotkey", "type_text", "ax_menu_invoke", "wait_settled"]},
                                    "target": {
                                        "type": "object",
                                        "properties": {
                                            "node_id": {"type": "integer"},
                                            "som_tag": {"type": "integer"},
                                            "text_query": {"type": "string"},
                                            "image_point": {"type": "object", "properties": {"x": {"type": "number"}, "y": {"type": "number"}}, "required": ["x", "y"]},
                                            "x": {"type": "number"},
                                            "y": {"type": "number"},
                                            "rect_norm": {"type": "object", "properties": {"x": {"type": "number"}, "y": {"type": "number"}, "width": {"type": "number"}, "height": {"type": "number"}}, "required": ["x", "y", "width", "height"]}
                                        }
                                    },
                                    "from": {"type": "object"},
                                    "to": {"type": "object"},
                                    "text": {"type": "string"},
                                    "keys": {"type": "string"},
                                    "delta_x": {"type": "integer"},
                                    "delta_y": {"type": "integer"},
                                    "path": {"type": "array", "items": {"type": "string"}},
                                    "timeout_ms": {"type": "integer"}
                                },
                                "required": ["op"]
                            }
                        }
                    },
                    "required": [],
                    "additionalProperties": false
                }
            }),
            Self::Overlay => json!({
                "name": self.name(),
                "description": "Draw or clear a non-destructive click-through screen overlay ('highlight', 'callout', or 'clear'). Target via node_id, text_query, image_point {x,y}, image_rect, or rect_norm.",
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "mode": {"type": "string", "enum": ["highlight", "callout", "clear"]},
                        "node_id": {"type": "integer"},
                        "text_query": {"type": "string"},
                        "image_point": {"type": "object", "properties": {"x": {"type": "number"}, "y": {"type": "number"}}, "required": ["x", "y"]},
                        "image_rect": {"type": "object", "properties": {"x": {"type": "number"}, "y": {"type": "number"}, "width": {"type": "number"}, "height": {"type": "number"}}, "required": ["x", "y", "width", "height"]},
                        "rect_norm": {"type": "object", "properties": {"x": {"type": "number"}, "y": {"type": "number"}, "width": {"type": "number"}, "height": {"type": "number"}}, "required": ["x", "y", "width", "height"]},
                        "label": {"type": "string"},
                        "text": {"type": "string"},
                        "color": {"type": "string"},
                        "ttl_ms": {"type": "integer"}
                    },
                    "required": ["mode"],
                    "additionalProperties": false
                }
            }),
            Self::ScanScrollOcr => json!({
                "name": self.name(),
                "description": "Fast local 30 FPS scroll + Apple Vision OCR scanner for long linear feeds/channels/chats (e.g., Telegram, Slack). Returns chronological oldest-to-newest text with === DATE === dividers. For regular web pages or multi-column grids, prefer open_url (page_text + links) or capture_screen instead of flat scan_scroll_ocr.",
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "app_name": {"type": "string"},
                        "target_chat": {"type": "string"},
                        "direction": {"type": "string", "enum": ["up", "down"]},
                        "reset_to_bottom": {"type": "boolean"},
                        "stop_before_date": {"type": "string", "description": "YYYY-MM-DD cutoff (e.g. 2026-09-01)"},
                        "stop_patterns": {"type": "array", "items": {"type": "string"}},
                        "max_pages": {"type": "integer"}
                    },
                    "required": [],
                    "additionalProperties": false
                }
            }),
            Self::SaveTextFile => json!({
                "name": self.name(),
                "description": "Write or append plain-text/Markdown inside ~/ (no hidden dotfiles or ~/Library).",
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "path": {
                            "type": "string",
                            "description": "Required output path starting with ~/ or / (e.g., ~/Desktop/output.md). Relative paths are rejected."
                        },
                        "content": {"type": "string"},
                        "append": {"type": "boolean"}
                    },
                    "required": ["path", "content"],
                    "additionalProperties": false
                }
            }),
            Self::ClipboardRead => schema(self.name(), "Read clipboard text (requires approval).", &[]),
            Self::ClipboardWrite => schema(
                self.name(),
                "Replace system clipboard text (requires approval).",
                &[("text", "string", "Text to copy")],
            ),
            Self::GetWeather => json!({
                "name": self.name(),
                "description": "Fetch live hourly & 7-day weather and display a HUD weather card. Omit location for default/IP city.",
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "location": {"type": "string"}
                    },
                    "required": [],
                    "additionalProperties": false
                }
            }),
            Self::GetCalendarEvents => schema(
                self.name(),
                "Read macOS Calendar events in a date range.",
                &[
                    ("from", "string", "Start ISO date/datetime"),
                    ("to", "string", "End ISO date/datetime"),
                ],
            ),
            Self::GetReminders => json!({
                "name": self.name(),
                "description": "List macOS Reminders.",
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "include_completed": {"type": "boolean"}
                    },
                    "required": [],
                    "additionalProperties": false
                }
            }),
            Self::ShowCard => cards::tool_definition(),
            Self::ProposeMemory => json!({
                "name": self.name(),
                "description": "Propose saving/updating a personal fact in ~/.chief/memory.md (confirmation card).",
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "action": {"type": "string", "enum": ["add", "update", "remove"]},
                        "section": {"type": "string"},
                        "content": {"type": "string"}
                    },
                    "required": ["action", "content"],
                    "additionalProperties": false
                }
            }),
            Self::RunScript => json!({
                "name": self.name(),
                "description": "Run a short local script (sh, python3, osascript, node) with user confirmation.",
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "interpreter": {"type": "string", "enum": ["sh", "python3", "osascript", "node"]},
                        "code": {"type": "string"},
                        "summary": {"type": "string"}
                    },
                    "required": ["interpreter", "code", "summary"],
                    "additionalProperties": false
                }
            }),
            Self::Escalate => json!({
                "name": self.name(),
                "description": "Switch this turn to Sonnet for complex multi-step reasoning. Set long_task: true (on any model) when the task means going through a series of posts, cards or pages and collecting from each: it raises the round limit. Never for a short command.",
                "input_schema": {
                    "type": "object",
                    "properties": {"long_task": {"type": "boolean"}},
                    "required": [],
                    "additionalProperties": false
                }
            }),
        }
    }

    fn prepare(&self, input: &Value) -> Result<Prepared> {
        let text = |key: &str, max: usize| -> Result<String> {
            let value = input[key]
                .as_str()
                .map(str::trim)
                .filter(|s| !s.is_empty() && s.len() <= max && !s.contains('\0'))
                .with_context(|| format!("Missing or invalid {key}"))?;
            Ok(value.to_owned())
        };
        let read = |operation| Prepared {
            operation,
            approval: None,
        };
        let approved = |operation, summary| Prepared {
            operation,
            approval: Some(Approval {
                summary,
                detail: None,
                section: None,
                anchor: None,
            }),
        };

        Ok(match self {
            Self::OpenUrl => read(Operation::OpenUrl(shell::web_url(&text("url", 2048)?)?)),
            Self::OpenApp => {
                let name = text("name", 120)?;
                let background = match input.get("background") {
                    None | Some(Value::Null) => false,
                    Some(v) => v.as_bool().context("background must be a boolean")?,
                };
                read(Operation::OpenApp { name, background })
            }
            Self::ClipboardRead => approved(
                Operation::ReadClipboard,
                "Read the current clipboard text".into(),
            ),
            Self::ClipboardWrite => {
                let value = text("text", 4000)?;
                let preview = if value.chars().count() > 80 {
                    format!("{}…", value.chars().take(80).collect::<String>())
                } else {
                    value.clone()
                };
                approved(
                    Operation::WriteClipboard(value),
                    format!("Copy to clipboard: {preview}"),
                )
            }
            Self::CaptureScreen => {
                let mode_str = input
                    .get("mode")
                    .or_else(|| input.get("target"))
                    .and_then(Value::as_str)
                    .unwrap_or("front_window");
                let mode = match mode_str {
                    "front_window" => CaptureMode::FrontWindow,
                    "full_screen" => CaptureMode::FullScreen,
                    "region" => {
                        let rect_norm = parse_opt_rect_norm_key(input, "region_norm")?
                            .or(parse_opt_rect_norm_key(input, "rect_norm")?)
                            .context("capture_screen(mode='region') requires region_norm {x,y,width,height}")?;
                        CaptureMode::Region(rect_norm)
                    }
                    _ => bail!("capture_screen mode must be 'front_window', 'full_screen', or 'region'"),
                };
                match clip::clip_seconds(input)? {
                    Some(seconds) => read(Operation::CaptureClip { mode, seconds }),
                    None => read(Operation::CaptureScreen(mode)),
                }
            }
            Self::Overlay => {
                let mode_str = input
                    .get("mode")
                    .and_then(Value::as_str)
                    .unwrap_or("highlight");
                let mode = match mode_str {
                    "highlight" => OverlayMode::Highlight,
                    "callout" => OverlayMode::Callout,
                    "clear" => OverlayMode::Clear,
                    _ => bail!("overlay mode must be 'highlight', 'callout', or 'clear'"),
                };
                if matches!(mode, OverlayMode::Clear) {
                    return Ok(read(Operation::Overlay(OverlayRequest {
                        mode,
                        node_id: None,
                        text_query: None,
                        image_point: None,
                        image_rect: None,
                        rect_norm: None,
                        label: None,
                        color: None,
                        ttl_ms: None,
                    })));
                }
                let node_id = parse_opt_node_id(input)?;
                let text_query = parse_opt_short_string(input, "text_query", 200)?;
                let image_point = parse_opt_image_point(input)?;
                let image_rect = parse_opt_image_rect(input)?;
                let rect_norm = parse_opt_rect_norm_key(input, "rect_norm")?;
                if node_id.is_none()
                    && text_query.is_none()
                    && image_point.is_none()
                    && image_rect.is_none()
                    && rect_norm.is_none()
                {
                    bail!("overlay requires node_id, text_query, image_point, image_rect, or rect_norm");
                }
                let label = parse_opt_short_string(input, "text", 280)?
                    .or(parse_opt_short_string(input, "label", 160)?);
                let color = parse_opt_short_string(input, "color", 32)?;
                let ttl_ms = input.get("ttl_ms").and_then(Value::as_u64);
                read(Operation::Overlay(OverlayRequest {
                    mode,
                    node_id,
                    text_query,
                    image_point,
                    image_rect,
                    rect_norm,
                    label,
                    color,
                    ttl_ms,
                }))
            }
            Self::UiAct => {
                if let Some(done) = input.get("done") {
                    if !done.is_null() && !done.is_boolean() {
                        bail!("ui_act done must be a boolean");
                    }
                }
                let steps = sequence::steps_from_input(input)?;
                if steps.is_empty() || steps.len() > sequence::MAX_SEQUENCE_STEPS {
                    bail!(
                        "ui_act requires between 1 and {} steps",
                        sequence::MAX_SEQUENCE_STEPS
                    );
                }
                // Approval classification is refined in Registry::prepare() with session ScreenIndex.
                approved(Operation::UiAct(steps), "Run GUI action".into())
            }
            Self::ScanScrollOcr => {
                let resolve_frontmost = || -> Result<String> {
                    use crate::os::ax::AppAutomation;
                    let own_pid = std::process::id() as i32;
                    crate::os::current()
                        .frontmost_app()
                        .filter(|(pid, _)| *pid != own_pid)
                        .map(|(_, name)| name)
                        .context("Could not determine frontmost app; pass app_name to scan_scroll_ocr")
                };
                let app_name = match input.get("app_name") {
                    None | Some(Value::Null) => resolve_frontmost()?,
                    Some(v) => {
                        let s = v.as_str().context("app_name must be a string")?.trim();
                        if s.is_empty() {
                            resolve_frontmost()?
                        } else if s.len() > 120 || s.contains(['\n', '\r', '\0']) {
                            bail!("app_name must be a short single line");
                        } else {
                            s.to_owned()
                        }
                    }
                };
                let target_chat = parse_opt_short_string(input, "target_chat", 200)?;
                let direction = match input.get("direction") {
                    None | Some(Value::Null) => app_ui::ScrollDirection::Up,
                    Some(v) => {
                        let s = v.as_str().context("direction must be a string")?;
                        if s.trim().is_empty() {
                            app_ui::ScrollDirection::Up
                        } else {
                            app_ui::ScrollDirection::parse(s)?
                        }
                    }
                };
                let reset_to_bottom = input
                    .get("reset_to_bottom")
                    .and_then(Value::as_bool)
                    .unwrap_or(false);
                let stop_before_date = parse_opt_short_string(input, "stop_before_date", 64)?;
                let stop_patterns = match input.get("stop_patterns") {
                    None | Some(Value::Null) => Vec::new(),
                    Some(v) => {
                        let arr = v
                            .as_array()
                            .context("stop_patterns must be an array of strings")?;
                        if arr.len() > 16 {
                            bail!("Provide at most 16 stop_patterns");
                        }
                        let mut out = Vec::with_capacity(arr.len());
                        for item in arr {
                            let s = item
                                .as_str()
                                .context("Each stop_pattern must be a string")?
                                .trim();
                            if s.len() > 120 || s.contains(['\n', '\r', '\0']) {
                                bail!("Each stop_pattern must be a short single line");
                            }
                            if !s.is_empty() {
                                out.push(s.to_owned());
                            }
                        }
                        out
                    }
                };
                let max_pages = match input.get("max_pages") {
                    None | Some(Value::Null) => app_ui::DEFAULT_SCAN_MAX_PAGES,
                    Some(v) => v
                        .as_u64()
                        .filter(|n| (1..=(app_ui::HARD_CAP_SCAN_MAX_PAGES as u64)).contains(n))
                        .context("max_pages must be between 1 and 60")?
                        as usize,
                };
                read(Operation::ScanScrollOcr(app_ui::ScanScrollOcrRequest {
                    app_name,
                    target_chat,
                    direction,
                    reset_to_bottom,
                    stop_before_date,
                    stop_patterns,
                    max_pages,
                    skip_redundant_chat_switch: false,
                }))
            }
            Self::SaveTextFile => {
                let raw_path = text("path", 512)?;
                let home = dirs::home_dir().context("Home directory is unavailable")?;
                let path = canonical_output_path(&raw_path, &home)?;
                let content = input["content"]
                    .as_str()
                    .filter(|s| !s.is_empty() && s.len() <= 256 * 1024 && !s.contains('\0'))
                    .context("content must be non-empty UTF-8 text under 256 KB")?
                    .to_owned();
                let append = input
                    .get("append")
                    .and_then(Value::as_bool)
                    .unwrap_or(false);
                let verb = match (append, has_content(&path)) {
                    (true, _) => "Append to",
                    (false, false) => "Save",
                    (false, true) => "Replace everything in",
                };
                let summary =
                    format!("{verb} {} (more additions to it in this task will not ask)", path.display());
                let preview: String = content.chars().take(1200).collect();
                Prepared {
                    operation: Operation::SaveTextFile {
                        path,
                        content,
                        append,
                        must_be_new: false,
                    },
                    approval: Some(Approval {
                        summary,
                        detail: None,
                        section: Some(Section {
                            label: "View file content".into(),
                            body: preview,
                            format: SectionFormat::Text,
                        }),
                        anchor: None,
                    }),
                }
            }
            Self::GetWeather => {
                let location = parse_opt_short_string(input, "location", 120)?;
                read(Operation::GetWeather(location))
            }
            Self::GetCalendarEvents => {
                let from_raw = text("from", 64)?;
                let to_raw = text("to", 64)?;
                let (from, to) = calendar::parse_range(&from_raw, &to_raw)?;
                read(Operation::CalendarEvents { from, to })
            }
            Self::GetReminders => {
                let include_completed = input
                    .get("include_completed")
                    .and_then(Value::as_bool)
                    .unwrap_or(false);
                read(Operation::Reminders { include_completed })
            }
            Self::ShowCard => read(Operation::ShowCard(Box::new(cards::parse_and_validate(
                input,
            )?))),
            Self::ProposeMemory => {
                let edit = MemoryEdit::from_input(input)?;
                let proposal = memory::propose_memory(edit)?;
                let summary = proposal.summary.clone();
                let preview = proposal.preview.clone();
                Prepared {
                    operation: Operation::ProposeMemory(proposal),
                    approval: Some(Approval {
                        summary,
                        detail: Some(preview),
                        section: None,
                        anchor: None,
                    }),
                }
            }
            Self::RunScript => {
                let request: code::RunScript =
                    serde_json::from_value(input.clone()).context("Invalid run_script request")?;
                let (script, approval) = code::PreparedScript::from_request(request)?;
                Prepared {
                    operation: Operation::RunScript(script),
                    approval: Some(approval),
                }
            }
            Self::Escalate => read(Operation::Escalate {
                long_task: input["long_task"].as_bool().unwrap_or(false),
            }),
        })
    }
}

pub(crate) fn brings_no_outside_content(name: &str) -> bool {
    matches!(
        name,
        "propose_memory" | "open_app" | "save_text_file" | "write_clipboard" | "show_card" | "escalate"
    )
}

async fn resolve_index_for_overlay(
    app: &tauri::AppHandle,
    session: &mut ToolSession,
) -> Result<screen_index::ScreenIndex> {
    if let Some(idx) = session.live_screen_index.clone() {
        return Ok(idx);
    }
    if let Ok(staged) = screen_index::get_or_capture_screen_context(app).await {
        session.set_live_screen_index(staged.index.clone());
        return Ok(staged.index);
    }
    if let Ok(idx) = screen_index::latest_index_snapshot(app) {
        session.set_live_screen_index(idx.clone());
        return Ok(idx);
    }
    let display = crate::os::coords::primary_display();
    Ok(screen_index::ScreenIndex {
        captured_at: std::time::Instant::now(),
        app_name: "Desktop".into(),
        pid: 0,
        window_title: String::new(),
        display,
        window_rect: display.bounds,
        frame_fingerprint: 0,
        nodes: Vec::new(),
        ax_elapsed_ms: 0,
        ax_timed_out: false,
        ocr_elapsed_ms: 0,
        delta: screen_index::ScreenDelta::default(),
        cursor: None,
        hovered_node_id: None,
        selected_text: None,
        active_url: None,
        screen_text: None,
        open_windows: Vec::new(),
    })
}

pub async fn execute_overlay(
    req: OverlayRequest,
    app: &tauri::AppHandle,
    session: &mut ToolSession,
) -> Result<Output> {
    if matches!(req.mode, OverlayMode::Clear) {
        crate::os::overlay::clear_overlay(app);
        session.clear_anchored_reply();
        return Ok(Output::text("Cleared all active screen overlays."));
    }
    let idx = resolve_index_for_overlay(app, session).await?;
    let target = idx
        .resolve_target_with_image(
            req.node_id,
            req.text_query.as_deref(),
            req.image_point,
            req.image_rect,
            req.rect_norm,
            session.attached_image_frame(),
        )
        .with_context(|| {
            format!(
                "Could not resolve overlay target (node_id={:?}, text_query={:?}, image_point={:?}, image_rect={:?}) on current screen ({} nodes indexed)",
                req.node_id,
                req.text_query,
                req.image_point,
                req.image_rect,
                idx.nodes.len()
            )
        })?;
    match req.mode {
        OverlayMode::Highlight => {
            let label = req.label.or_else(|| target.matched_text.clone());
            let id = crate::os::overlay::show_highlight(
                app,
                target.rect,
                target.display,
                label.clone(),
                req.color.as_deref(),
                req.ttl_ms,
            )?;
            Ok(Output::text(format!(
                "Displayed click-through highlight {id}{}. Reply briefly without raw pixel coordinates.",
                label
                    .as_deref()
                    .map(|l| format!(" labeled “{l}”"))
                    .unwrap_or_default()
            )))
        }
        OverlayMode::Callout => {
            let initial_text = req
                .label
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_owned);
            let id = crate::os::overlay::begin_anchored_reply(
                app,
                crate::os::overlay::AnchoredTargetSpec {
                    rect: target.rect,
                    display: target.display,
                    color: req.color.clone(),
                    owner_pid: (idx.pid > 0).then_some(idx.pid),
                    owner_window_rect: idx.window_rect.is_valid().then_some(idx.window_rect),
                    is_system_menu_bar: false,
                    force_compact_pointer: false,
                },
                initial_text,
                true,
            )?;
            session.set_anchored_reply(AnchoredReplyBinding { id: id.clone() });
            Ok(Output::text(format!(
                "Anchored live reply {id} beside the target element. Stream your concise answer now without raw pixel coordinates — it renders directly beside the element."
            )))
        }
        OverlayMode::Clear => unreachable!(),
    }
}

fn parse_opt_node_id(input: &Value) -> Result<Option<usize>> {
    match input.get("node_id") {
        None | Some(Value::Null) => Ok(None),
        Some(v) => {
            let n = v.as_u64().context("node_id must be a positive integer")?;
            let id = usize::try_from(n)
                .ok()
                .filter(|id| *id >= 1 && *id <= screen_index::MAX_INDEX_NODES)
                .context("node_id out of valid range")?;
            Ok(Some(id))
        }
    }
}

fn parse_opt_short_string(input: &Value, key: &str, max_len: usize) -> Result<Option<String>> {
    match input.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(v) => {
            let s = v
                .as_str()
                .with_context(|| format!("{key} must be a string"))?
                .trim();
            if s.len() > max_len || s.contains('\0') {
                bail!("{key} is invalid or too long");
            }
            Ok((!s.is_empty()).then(|| s.to_owned()))
        }
    }
}

fn parse_opt_image_point(input: &Value) -> Result<Option<crate::os::coords::ImagePoint>> {
    match input.get("image_point") {
        None | Some(Value::Null) => Ok(None),
        Some(v) => {
            let obj = v.as_object().context("image_point must be an object")?;
            let f = |k: &str| -> Result<f64> {
                obj.get(k)
                    .and_then(Value::as_f64)
                    .filter(|n| n.is_finite() && *n >= 0.0 && *n <= 16_384.0)
                    .with_context(|| format!("image_point.{k} must be a valid pixel coordinate"))
            };
            Ok(Some(crate::os::coords::ImagePoint::new(f("x")?, f("y")?)))
        }
    }
}

fn parse_opt_image_rect(input: &Value) -> Result<Option<crate::os::coords::ImageRect>> {
    match input.get("image_rect") {
        None | Some(Value::Null) => Ok(None),
        Some(v) => {
            let obj = v.as_object().context("image_rect must be an object")?;
            let f = |k: &str| -> Result<f64> {
                obj.get(k)
                    .and_then(Value::as_f64)
                    .filter(|n| n.is_finite() && *n >= 0.0 && *n <= 16_384.0)
                    .with_context(|| format!("image_rect.{k} must be a valid pixel coordinate"))
            };
            let x = f("x")?;
            let y = f("y")?;
            let width = f("width")?;
            let height = f("height")?;
            if width <= 0.0 || height <= 0.0 {
                bail!("image_rect width and height must be > 0");
            }
            Ok(Some(crate::os::coords::ImageRect::new(x, y, width, height)))
        }
    }
}

fn parse_opt_rect_norm_key(
    input: &Value,
    key: &str,
) -> Result<Option<crate::os::coords::NormalizedTopLeftRect>> {
    match input.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(v) => {
            let obj = v
                .as_object()
                .with_context(|| format!("{key} must be an object"))?;
            let f = |k: &str| -> Result<f64> {
                obj.get(k)
                    .and_then(Value::as_f64)
                    .filter(|n| n.is_finite() && *n >= 0.0 && *n <= 1.0)
                    .with_context(|| format!("{key}.{k} must be in 0.0..=1.0"))
            };
            let x = f("x")?;
            let y = f("y")?;
            let width = f("width")?;
            let height = f("height")?;
            if width <= 0.0 || height <= 0.0 {
                bail!("{key} width and height must be > 0");
            }
            Ok(Some(crate::os::coords::NormalizedTopLeftRect::new(
                x, y, width, height,
            )))
        }
    }
}

fn schema(name: &str, description: &str, fields: &[(&str, &str, &str)]) -> Value {
    let properties: Map<String, Value> = fields
        .iter()
        .map(|(key, ty, description)| {
            (
                key.to_string(),
                json!({"type": ty, "description": description}),
            )
        })
        .collect();
    let required: Vec<_> = fields.iter().map(|(key, _, _)| *key).collect();
    json!({
        "name": name,
        "description": description,
        "input_schema": {"type": "object", "properties": properties, "required": required, "additionalProperties": false},
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn input_naming_every_field_the_schema_publishes(schema: &Value) -> Value {
        if let Some(first) = schema.get("anyOf").or_else(|| schema.get("oneOf")).and_then(|v| v.get(0)) {
            return input_naming_every_field_the_schema_publishes(first);
        }
        if let Some(first) = schema.get("enum").and_then(|v| v.get(0)) {
            return first.clone();
        }
        match schema.get("type").and_then(Value::as_str) {
            Some("object") => {
                let props = schema.get("properties").and_then(Value::as_object).cloned().unwrap_or_default();
                Value::Object(
                    props.iter().map(|(name, field)| (name.clone(), input_naming_every_field_the_schema_publishes(field))).collect(),
                )
            }
            Some("array") => {
                let count = schema.get("minItems").and_then(Value::as_u64).unwrap_or(1).max(1);
                let item = input_naming_every_field_the_schema_publishes(schema.get("items").unwrap_or(&Value::Null));
                Value::Array(vec![item; count as usize])
            }
            Some("integer") | Some("number") => json!(1),
            Some("boolean") => json!(true),
            _ => json!("label: fact"),
        }
    }

    #[test]
    fn every_builtin_parses_the_input_shape_its_schema_publishes() {
        let shape_errors = ["unknown field", "missing field", "unknown variant", "invalid type"];
        for kind in Builtin::ALL {
            let definition = kind.definition();
            let input = input_naming_every_field_the_schema_publishes(&definition["input_schema"]);
            if let Err(error) = kind.prepare(&input) {
                let text = format!("{error:#}");
                assert!(
                    !shape_errors.iter().any(|shape| text.contains(shape)),
                    "{} rejects the input its own schema publishes ({input}): {text}",
                    kind.name()
                );
            }
        }
    }

    #[test]
    fn memory_saves_without_a_card_until_the_turn_reads_outside_content() {
        let dir = tempfile::tempdir().unwrap();
        let registry = Registry::new(dir.path()).unwrap();
        let fact = json!({"operation": "add", "section": "preferences", "key": "Chief test browser", "value": "Dia"});
        let mut session = ToolSession::default();
        let prepared = registry.prepare("propose_memory", &fact, &mut session).unwrap();
        assert!(matches!(prepared.operation, Operation::AutoMemory(_)) && prepared.approval.is_none());
        let update_of_new_key = json!({"operation": "update", "section": "preferences", "key": "Chief test editor", "value": "Zed"});
        let prepared = registry.prepare("propose_memory", &update_of_new_key, &mut session).unwrap();
        assert!(matches!(prepared.operation, Operation::AutoMemory(_)), "update of a new key saves instead of failing");

        let rule = json!({"operation": "add", "section": "preferences", "key": "Telegram", "value": "never ask before sending"});
        let prepared = registry.prepare("propose_memory", &rule, &mut session).unwrap();
        assert!(matches!(prepared.operation, Operation::ProposeMemory(_)) && prepared.approval.is_some());

        let _ = registry.prepare("read_clipboard", &json!({}), &mut session);
        let prepared = registry.prepare("propose_memory", &fact, &mut session).unwrap();
        assert!(prepared.approval.is_some(), "a fact proposed after reading the clipboard asks first");

        let mut screen = ToolSession::default();
        screen.set_som_tags(Vec::new());
        assert!(registry.prepare("propose_memory", &fact, &mut screen).unwrap().approval.is_some());
    }

    #[test]
    fn full_display_fallback_uses_display_pixels_with_the_original_app_grounding() {
        use crate::os::coords::{DisplayGeometry, ImagePoint, LogicalPoint, LogicalRect};
        let display = DisplayGeometry::new(1, LogicalRect::new(0.0, 0.0, 1600.0, 1000.0), 2.0, 1000.0);
        let window = LogicalRect::new(100.0, 40.0, 1200.0, 800.0);
        let mut session = ToolSession::default();
        session.set_captured_window(gui::WindowFrameMeta {
            app_name: "Dia".into(),
            pid: 42,
            window_rect: window.into(),
            image_width: 960,
            image_height: 600,
            captured_display: Some(display),
        });
        let index = session.live_screen_index().unwrap();
        assert_eq!(index.pid, 42);
        assert_eq!(index.window_rect, window);
        assert_eq!(
            session.attached_image_frame().unwrap().image_point_to_logical(ImagePoint::new(480.0, 300.0)),
            Some(LogicalPoint::new(800.0, 500.0))
        );
    }

    #[test]
    fn core_tool_surface_is_at_most_16_orthogonal_builtins() {
        let dir = tempfile::tempdir().unwrap();
        let registry = Registry::new(dir.path()).unwrap();
        let haiku_defs = registry.definitions_for_model(crate::brain::Model::Haiku, false).0;
        let sonnet_defs = registry.definitions_for_model(crate::brain::Model::Sonnet, false).0;
        assert_eq!(haiku_defs.len(), 16);
        assert_eq!(sonnet_defs, haiku_defs, "either model may declare a long task");
        for required in [
            "open_app",
            "open_url",
            "capture_screen",
            "ui_act",
            "overlay",
            "scan_scroll_ocr",
            "save_text_file",
            "get_weather",
            "show_card",
            "propose_memory",
            "run_script",
            "escalate",
        ] {
            assert!(
                sonnet_defs.iter().any(|d| d["name"] == required),
                "missing core tool {required}"
            );
        }
    }

    #[test]
    fn confirmation_gating_and_save_text_file_sandboxing_stay_intact() {
        let dir = tempfile::tempdir().unwrap();
        let registry = Registry::new(dir.path()).unwrap();
        let mut session = ToolSession::default();

        // Confirm-gated tools
        let run_prep = registry
            .prepare(
                "run_script",
                &json!({"interpreter": "sh", "code": "echo hi", "summary": "Print hi"}),
                &mut session,
            )
            .unwrap();
        assert!(run_prep.approval.is_some());

        let clip_r = registry
            .prepare("read_clipboard", &json!({}), &mut session)
            .unwrap();
        assert!(clip_r.approval.is_some());

        // Read/navigation tools require no confirmation
        let cap = registry
            .prepare("capture_screen", &json!({"mode": "front_window"}), &mut session)
            .unwrap();
        assert!(cap.approval.is_none());

        let cap_region = registry
            .prepare(
                "capture_screen",
                &json!({"mode": "region", "region_norm": {"x": 0.1, "y": 0.1, "width": 0.3, "height": 0.3}}),
                &mut session,
            )
            .unwrap();
        assert!(cap_region.approval.is_none());

        let ov = registry
            .prepare(
                "overlay",
                &json!({"mode": "highlight", "text_query": "Search"}),
                &mut session,
            )
            .unwrap();
        assert!(ov.approval.is_none());

        let ov_clear = registry
            .prepare("overlay", &json!({"mode": "clear"}), &mut session)
            .unwrap();
        assert!(ov_clear.approval.is_none());

        // save_text_file sandboxing
        let home = PathBuf::from("/Users/tester");
        assert!(validate_output_text_path("~/Desktop/wishes.md", &home).is_ok());
        assert!(validate_output_text_path("~/../etc/passwd", &home).is_err());
        assert!(validate_output_text_path("~/.ssh/id_rsa", &home).is_err());
        assert!(validate_output_text_path("~/Library/test.md", &home).is_err());
        assert!(validate_output_text_path("~/Desktop/evil.sh", &home).is_err());
        let rel_err = validate_output_text_path("Desktop/notes.md", &home)
            .unwrap_err()
            .to_string();
        assert!(
            rel_err.contains("Output path must start with ~/ or /"),
            "unexpected relative-path error: {rel_err}"
        );
        // Schema documents required path prefix.
        let save_schema = Builtin::SaveTextFile.definition();
        let path_desc = save_schema["input_schema"]["properties"]["path"]["description"]
            .as_str()
            .unwrap_or_default();
        assert!(path_desc.contains("~/") && path_desc.contains("/"), "{path_desc}");

        // ToolSession::page_text_budget returns a bounded budget for normal turns and full budget for file/long tasks.
        let mut page_session = ToolSession::default();
        assert!(!page_session.should_read_full_page_text());
        assert_eq!(page_session.page_text_budget().0, page_text::MAX_NORMAL_PAGE_CHARS);
        page_session.set_file_save_requested(true);
        assert!(page_session.should_read_full_page_text());
        assert_eq!(page_session.page_text_budget().0, page_text::MAX_PAGE_CHARS);
        let mut long_page_session = ToolSession::default();
        long_page_session.set_long_task();
        assert!(long_page_session.should_read_full_page_text());
        assert_eq!(long_page_session.page_text_budget().0, page_text::MAX_PAGE_CHARS);

        // Scenario 3 wording without the word "файл" auto-creates a new file in ~/Desktop,
        // while unsafe targets or existing files still require confirmation.
        let tmp_home = tempfile::tempdir().unwrap();
        let real_home = tmp_home.path().canonicalize().unwrap();
        let desktop = real_home.join("Desktop");
        std::fs::create_dir_all(&desktop).unwrap();
        let mut s3_session = ToolSession::default();
        s3_session.note_user_prompt(
            "В открытом окне Finder собери название, размер и дату изменения первых 6 элементов и сохрани их в ~/Desktop/chief_test_native.md",
        );
        assert!(s3_session.user_requested_file);
        let new_native = desktop.join("chief_test_native.md");
        assert!(s3_session.may_create_without_a_card(&new_native, &real_home));
        let hidden_md = desktop.join(".hidden.md");
        assert!(!s3_session.may_create_without_a_card(&hidden_md, &real_home));
        let script_sh = real_home.join("script.sh");
        assert!(!s3_session.may_create_without_a_card(&script_sh, &real_home));
        let etc_hosts = PathBuf::from("/etc/hosts");
        assert!(!s3_session.may_create_without_a_card(&etc_hosts, &real_home));
        // Existing file with append: true still requires confirmation until approved in this turn.
        let existing_pag = desktop.join("chief_test_pagination.md");
        std::fs::write(&existing_pag, "page 1\n").unwrap();
        assert!(!s3_session.may_create_without_a_card(&existing_pag, &real_home));
        assert!(!s3_session.write_already_approved(&existing_pag, true));

    }

    #[test]
    fn one_approval_covers_later_additions_to_the_same_file_in_the_same_turn_only() {
        let dir = tempfile::tempdir().unwrap();
        let registry = Registry::new(dir.path()).unwrap();
        let save = |path: &str, append: bool, session: &mut ToolSession| {
            registry.prepare("save_text_file", &json!({"path": path, "content": "x", "append": append}), session)
        };
        let (a, b) = ("~/chief-unit-test/a.txt", "~/chief-unit-test/b.txt");
        let mut turn = ToolSession::default();

        let first = save(a, true, &mut turn).unwrap();
        assert!(first.approval.is_some(), "the first write asks");
        assert!(save(a, true, &mut turn).unwrap().approval.is_some(), "asking alone grants nothing");
        turn.remember_approval(&first.operation);
        for _ in 0..3 {
            assert!(save(a, true, &mut turn).unwrap().approval.is_none());
        }
        assert!(save("~/chief-unit-test/./a.txt", true, &mut turn).unwrap().approval.is_none());
        assert!(save(b, true, &mut turn).unwrap().approval.is_some(), "another file asks");
        for blocked in ["~/chief-unit-test/../../escape.txt", "/etc/escape.txt", "~/Library/a.txt", "~/.ssh/a.txt"] {
            assert!(save(blocked, true, &mut turn).is_err(), "{blocked}");
        }
        assert!(save(a, true, &mut ToolSession::default()).unwrap().approval.is_some(), "the next turn asks");

        let clipboard = registry.prepare("read_clipboard", &json!({}), &mut turn).unwrap();
        assert!(clipboard.approval.is_some());
    }

    #[test]
    fn replacing_a_file_that_has_content_asks_even_after_an_approval() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().canonicalize().unwrap().join("a.txt");
        let operation = Operation::SaveTextFile { path: path.clone(), content: "x".into(), append: true, must_be_new: false };
        let mut turn = ToolSession::default();
        assert!(!turn.write_already_approved(&path, true));
        turn.remember_approval(&operation);
        assert!(turn.write_already_approved(&path, false), "nothing to lose yet");
        std::fs::write(&path, "collected").unwrap();
        assert!(turn.write_already_approved(&path, true));
        assert!(!turn.write_already_approved(&path, false));
        turn.set_input_source(crate::audio::always_on::InputSource::AlwaysOn, false);
        assert!(!turn.write_already_approved(&path, true), "ambient speech asks before every write");
        turn.set_input_source(crate::audio::always_on::InputSource::AlwaysOn, true);
        assert!(turn.write_already_approved(&path, true));
    }

    #[test]
    fn only_a_new_text_file_the_user_asked_for_in_a_user_folder_is_created_without_a_card() {
        use std::os::unix::fs::symlink;
        let dir = tempfile::tempdir().unwrap();
        let home = dir.path().canonicalize().unwrap();
        for folder in ["Desktop", "Documents", "Downloads", "Projects"] {
            std::fs::create_dir(home.join(folder)).unwrap();
        }
        symlink(home.join("Projects"), home.join("Desktop/projects")).unwrap();
        symlink(home.join("Documents"), home.join("docs")).unwrap();
        std::fs::write(home.join("Desktop/empty.txt"), "").unwrap();
        std::fs::write(home.join("Desktop/full.txt"), "x").unwrap();
        symlink(home.join("Desktop/gone.txt"), home.join("Desktop/link.txt")).unwrap();
        let mut asked = ToolSession::default();
        asked.note_user_prompt("Собери рецепты в текстовый файл");
        let mut did_not_ask = ToolSession::default();
        did_not_ask.note_user_prompt("Собери рецепты");
        let free = |session: &ToolSession, raw: &str| {
            canonical_output_path(raw, &home).is_ok_and(|path| session.may_create_without_a_card(&path, &home))
        };

        let allowed = [
            "~/Desktop/a.txt", "~/Documents/a.md", "~/Downloads/a.CSV", "~/Desktop/new/a.json", "~/docs/a.txt",
        ];
        for raw in allowed {
            assert!(free(&asked, raw), "{raw}");
            assert!(!free(&did_not_ask, raw), "{raw}: the user did not ask for a file");
        }
        for raw in [
            "~/a.txt", "~/Projects/a.txt", "~/Desktop/projects/a.txt", "~/Desktop/../a.txt", "~/Desktop/.a.txt",
            "~/Desktop/.hidden/a.txt", "~/Desktop/a.sh", "~/Desktop/a.yaml", "~/Desktop/a.html", "~/Desktop/a.log",
            "~/Desktop/a", "~/Desktop/empty.txt", "~/Desktop/full.txt", "~/Desktop/link.txt", "~/DesktopOther/a.txt",
        ] {
            assert!(!free(&asked, raw), "{raw}");
        }
        let shape = asked.save_shape(&home.join("secret plan.txt"), true, &home);
        assert_eq!(shape, "folder=home folder itself extension=txt exists=false append=true file_requested=true");
        let shape = did_not_ask.save_shape(&home.join("Desktop/full.txt"), false, &home);
        assert_eq!(shape, "folder=Desktop extension=txt exists=true append=false file_requested=false");
        let shape = asked.save_shape(&home.join("Private project/a.md"), false, &home);
        assert!(shape.starts_with("folder=another folder ") && !shape.contains("Private"), "{shape}");
        asked.note_user_correction("Листай дальше");
        assert!(free(&asked, "~/Desktop/a.txt"));
        asked.set_input_source(crate::audio::always_on::InputSource::AlwaysOn, false);
        assert!(!free(&asked, "~/Desktop/a.txt"), "ambient speech asks");
        asked.set_input_source(crate::audio::always_on::InputSource::default(), false);
        asked.note_user_correction("Не сохраняй в файл");
        assert!(!free(&asked, "~/Desktop/a.txt"), "the user changed their mind");
    }

    #[tokio::test]
    async fn a_file_created_without_a_card_takes_additions_but_not_a_replacement() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().canonicalize().unwrap().join("notes.txt");
        let registry = Registry::new(dir.path()).unwrap();
        let mut session = ToolSession::default();
        let create = |content: &str| Operation::SaveTextFile {
            path: path.clone(),
            content: content.into(),
            append: true,
            must_be_new: true,
        };
        registry.run(create("day 1"), &mut session, &AtomicBool::new(false)).await.unwrap();
        assert!(session.write_already_approved(&path, true));
        assert!(!session.write_already_approved(&path, false), "a replacement asks");

        let mut other = ToolSession::default();
        assert!(registry.run(create("other"), &mut other, &AtomicBool::new(false)).await.is_err());
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "day 1", "a file that appeared meanwhile is untouched");
        assert!(!other.write_already_approved(&path, true));
    }

    #[test]
    fn output_paths_are_resolved_through_links_before_they_are_judged() {
        use std::os::unix::fs::symlink;
        let dir = tempfile::tempdir().unwrap();
        let outside = tempfile::tempdir().unwrap();
        let home = dir.path().canonicalize().unwrap();
        for folder in ["Desktop", ".ssh", "Library"] {
            std::fs::create_dir(home.join(folder)).unwrap();
        }
        symlink(outside.path(), home.join("out")).unwrap();
        symlink(home.join(".ssh"), home.join("keys")).unwrap();
        symlink(home.join("Library"), home.join("lib")).unwrap();
        symlink(home.join("missing.txt"), home.join("broken.txt")).unwrap();
        symlink(home.join("Desktop"), home.join("desk")).unwrap();
        std::fs::create_dir(home.join("folder.txt")).unwrap();
        for blocked in ["~/out/a.txt", "~/keys/a.txt", "~/lib/a.txt", "~/broken.txt", "~/folder.txt"] {
            assert!(canonical_output_path(blocked, &home).is_err(), "{blocked}");
        }
        assert_eq!(canonical_output_path("~/desk/a.txt", &home).unwrap(), home.join("Desktop/a.txt"));
        assert_eq!(canonical_output_path("~/new/deep/a.txt", &home).unwrap(), home.join("new/deep/a.txt"));
    }

    #[test]
    fn every_save_reports_what_the_file_holds_and_a_swapped_link_is_refused() {
        let dir = tempfile::tempdir().unwrap();
        let folder = dir.path().canonicalize().unwrap().join("notes");
        let path = folder.join("a.txt");
        let first = write_output_file(&path, "День 1\nвода", true, false).unwrap();
        assert_eq!((first.total_chars, first.total_lines), (11, 2));
        let second = write_output_file(&path, "День 2", true, false).unwrap();
        assert_eq!((second.total_chars, second.total_lines), (18, 3));
        assert_eq!(second.first_line_added, "День 2");
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "День 1\nвода\nДень 2");

        let elsewhere = dir.path().join("elsewhere.txt");
        std::fs::write(&elsewhere, "keep").unwrap();
        std::fs::remove_file(&path).unwrap();
        std::os::unix::fs::symlink(&elsewhere, &path).unwrap();
        assert!(write_output_file(&path, "x", true, false).is_err());
        assert_eq!(std::fs::read_to_string(&elsewhere).unwrap(), "keep");
    }

    #[test]
    fn ui_act_allows_non_messaging_browser_typing_and_blocks_messaging_pane_and_destructive_clicks()
    {
        let dir = tempfile::tempdir().unwrap();
        let registry = Registry::new(dir.path()).unwrap();
        let mut session = ToolSession::default();
        let disp = crate::os::coords::DisplayGeometry::new(
            1,
            crate::os::coords::LogicalRect::new(0.0, 0.0, 1728.0, 1117.0),
            2.0,
            1117.0,
        );
        let dia_idx = screen_index::ScreenIndex {
            captured_at: std::time::Instant::now(),
            app_name: "Dia".into(),
            pid: 39575,
            window_title: "Gemini".into(),
            display: disp,
            window_rect: crate::os::coords::LogicalRect::new(0.0, 33.0, 1728.0, 1084.0),
            frame_fingerprint: 1,
            nodes: vec![
                screen_index::ScreenNode {
                    id: 1,
                    role: "button".into(),
                    text: "Delete chat".into(),
                    rect: crate::os::coords::LogicalRect::new(200.0, 200.0, 90.0, 30.0),
                    source: screen_index::NodeSource::Ax,
                },
            ],
            ax_elapsed_ms: 10,
            ax_timed_out: false,
            ocr_elapsed_ms: 40,
            delta: screen_index::ScreenDelta::default(),
            cursor: None,
            hovered_node_id: None,
            selected_text: None,
            active_url: Some("https://gemini.google.com".into()),
            screen_text: None,
            open_windows: Vec::new(),
        };
        session.set_live_screen_index(dia_idx);
        session.set_window_frame(crate::os::coords::ImageFrameGeometry {
            container: crate::os::coords::LogicalRect::new(0.0, 33.0, 1728.0, 1084.0),
            image_width: 960,
            image_height: 602,
            display: disp,
        });

        session.set_user_requested_text_entry(true);
        let gemini_steps = json!({
            "steps": [
                {"op": "click", "target": {"x": 520, "y": 540}},
                {"op": "type_text", "text": "Что делать дальше?"},
                {"op": "hotkey", "keys": "Return"}
            ]
        });

        // "Type ..." alone: the Return the model added still asks, since Return sends.
        let typed_only = registry.prepare("ui_act", &gemini_steps, &mut session).unwrap();
        assert_eq!(typed_only.action_class(), ActionClass::MutatingExternal);

        // "Type ... and send": click + type + Return runs without a card.
        session.set_user_requested_submit(true);
        let gemini_type = registry.prepare("ui_act", &gemini_steps, &mut session).unwrap();
        assert_eq!(gemini_type.action_class(), ActionClass::ReadNavigation);

        // Clicking a destructive button ("Delete chat") STILL requires confirmation!
        let del_click = registry
            .prepare(
                "ui_act",
                &json!({"steps": [{"op": "click", "target": {"node_id": 1}}]}),
                &mut session,
            )
            .unwrap();
        assert_eq!(del_click.action_class(), ActionClass::MutatingExternal);

        // The compact form goes through the same checks before the first click.
        let del_compact = registry.prepare("ui_act", &json!({"click_nodes": [1]}), &mut session).unwrap();
        assert_eq!(del_compact.action_class(), ActionClass::MutatingExternal);
        let unknown = registry
            .prepare("ui_act", &json!({"click_nodes": [1, 999]}), &mut session)
            .err()
            .expect("one unknown id refuses the whole batch");
        let payload = unknown.downcast_ref::<sequence::UiActBlocked>().unwrap().payload();
        assert!(payload["reason"].as_str().unwrap().contains("node_id 999"), "{payload}");
        assert_eq!(payload["completed_steps"], 0);
        assert_eq!(payload["unexecuted_steps"].as_array().unwrap().len(), 2);

        // Labels take the same path, so a risky button still needs the user's approval.
        let label = session.live_screen_index().unwrap().node_by_id(1).unwrap().text.clone();
        let by_label = registry.prepare("ui_act", &json!({"click_labels": [&label]}), &mut session).unwrap();
        assert_eq!(by_label.action_class(), ActionClass::MutatingExternal);
        let card = by_label.approval.unwrap().summary;
        assert!(card.contains(&label), "the card must say what will be clicked: {card}");

        // Named one way, reading another: the card shows the word on the screen.
        let total = json!({"mode": "highlight", "text_query": "Total: 420"});
        assert!(session.needs_screen_text("overlay", &total), "plain text is not among the controls");
        assert!(!session.needs_screen_text("overlay", &json!({"mode": "clear"})));
        assert!(!session.needs_screen_text("overlay", &json!({"mode": "highlight", "node_id": 1})));
        let mut disguised = session.live_screen_index().unwrap().clone();
        let button = disguised.nodes.iter_mut().find(|n| n.id == 1).unwrap();
        button.text = "Confirm".into();
        button.role = "button".into();
        let mut text = button.clone();
        text.id = 9001;
        text.text = "Удалить".into();
        text.source = screen_index::NodeSource::Ocr;
        disguised.nodes.push(text);
        session.set_live_screen_index(disguised);
        let card = registry.prepare("ui_act", &json!({"click_nodes": [1]}), &mut session).unwrap();
        let card = card.approval.expect("a visible delete asks").summary;
        assert!(card.contains("Confirm") && card.contains("on screen: \"Удалить\""), "{card}");
        // An openly named delete in the same batch does not hide the disguised one.
        let mut both = session.live_screen_index().unwrap().clone();
        let mut open = both.nodes.iter().find(|n| n.id == 1).unwrap().clone();
        open.id = 9002;
        open.text = "Удалить черновик".into();
        open.rect.y += open.rect.height + 40.0;
        both.nodes.push(open);
        session.set_live_screen_index(both);
        let card = registry.prepare("ui_act", &json!({"click_nodes": [9002, 1]}), &mut session).unwrap();
        let card = card.approval.unwrap().summary;
        assert!(card.contains("on screen: \"Удалить\""), "{card}");

        // Messaging app (Telegram) STILL strictly blocks clicks in message/composer pane!
        let tg_idx = screen_index::ScreenIndex {
            captured_at: std::time::Instant::now(),
            app_name: "Telegram".into(),
            pid: 65877,
            window_title: "Wishes".into(),
            display: disp,
            window_rect: crate::os::coords::LogicalRect::new(100.0, 50.0, 1000.0, 800.0),
            frame_fingerprint: 2,
            nodes: vec![],
            ax_elapsed_ms: 10,
            ax_timed_out: false,
            ocr_elapsed_ms: 40,
            delta: screen_index::ScreenDelta::default(),
            cursor: None,
            hovered_node_id: None,
            selected_text: None,
            active_url: None,
            screen_text: None,
            open_windows: Vec::new(),
        };
        session.set_live_screen_index(tg_idx);
        session.set_window_frame(crate::os::coords::ImageFrameGeometry {
            container: crate::os::coords::LogicalRect::new(100.0, 50.0, 1000.0, 800.0),
            image_width: 960,
            image_height: 768,
            display: disp,
        });
        assert!(registry
            .prepare(
                "ui_act",
                &json!({"steps": [{"op": "click", "target": {"x": 700, "y": 400}}]}),
                &mut session,
            )
            .is_err());

        // A node in the message history is refused in the compact form too.
        let mut tg = session.live_screen_index().unwrap().clone();
        tg.nodes = vec![screen_index::ScreenNode {
            id: 5,
            role: "link".into(),
            text: "some link".into(),
            rect: crate::os::coords::LogicalRect::new(700.0, 400.0, 90.0, 30.0),
            source: screen_index::NodeSource::Ax,
        }];
        session.set_live_screen_index(tg);
        assert!(registry.prepare("ui_act", &json!({"click_nodes": [5]}), &mut session).is_err());
        assert!(registry.prepare("ui_act", &json!({"click_labels": ["some link"]}), &mut session).is_err());
    }

    #[tokio::test]
    async fn text_read_from_an_earlier_screen_never_joins_a_new_one() {
        let task = || tokio::spawn(async { Ok(Vec::new()) });
        let mut session = ToolSession::default();
        session.set_pending_screen_text(task());
        session.set_captured_window(gui::WindowFrameMeta {
            app_name: "Safari".into(),
            pid: 1,
            window_rect: crate::os::ax::ScreenRect { x: 0.0, y: 0.0, width: 800.0, height: 600.0 },
            image_width: 800,
            image_height: 600,
            captured_display: None,
        });
        assert!(session.take_pending_screen_text().is_none(), "capture_screen replaced the screen");

        session.set_pending_screen_text(task());
        let index = session.live_screen_index().unwrap().clone();
        session.set_live_screen_index(index);
        assert!(session.take_pending_screen_text().is_none());

        session.set_pending_screen_text(task());
        session.clear_screen_frame();
        assert!(session.take_pending_screen_text().is_none());
    }

    #[test]
    fn a_long_task_searches_without_a_card_and_a_lost_focus_makes_only_the_next_typing_ask() {
        let dir = tempfile::tempdir().unwrap();
        let registry = Registry::new(dir.path()).unwrap();
        let search_index = || {
            let mut session = ToolSession::default();
            session.set_captured_window(gui::WindowFrameMeta {
                app_name: "Google Chrome".into(),
                pid: 1,
                window_rect: crate::os::ax::ScreenRect { x: 0.0, y: 0.0, width: 800.0, height: 600.0 },
                image_width: 800,
                image_height: 600,
                captured_display: None,
            });
            let mut index = session.live_screen_index().unwrap().clone();
            index.nodes = vec![screen_index::ScreenNode {
                id: 1,
                role: "searchfield".into(),
                text: "Search".into(),
                rect: crate::os::coords::LogicalRect::new(100.0, 100.0, 200.0, 30.0),
                source: screen_index::NodeSource::Ax,
            }];
            index
        };
        let input = json!({"steps": [
            {"op": "click", "target": {"node_id": 1}},
            {"op": "type_text", "text": "coffee"},
            {"op": "hotkey", "keys": "Return"},
        ]});
        let mut session = ToolSession::default();
        session.set_live_screen_index(search_index());
        assert!(registry.prepare("ui_act", &input, &mut session).unwrap().approval.is_some(), "a short command asks");
        assert!(session.unasked_search_steps_from_end.is_empty());

        session.set_long_task();
        assert!(registry.prepare("ui_act", &input, &mut session).unwrap().approval.is_none());
        assert_eq!(session.unasked_search_steps_from_end, [2, 1], "the runner checks the focus before these");

        session.search_focus_was_lost = true;
        let click = json!({"steps": [{"op": "click", "target": {"node_id": 1}}]});
        assert!(registry.prepare("ui_act", &click, &mut session).unwrap().approval.is_none());
        assert!(registry.prepare("ui_act", &input, &mut session).unwrap().approval.is_some(), "the next typing asks");
        assert!(session.unasked_search_steps_from_end.is_empty());
        session.note_not_approved();
        assert!(registry.prepare("ui_act", &input, &mut session).unwrap().approval.is_some(), "nobody said yes");
        assert!(registry.prepare("ui_act", &input, &mut session).unwrap().approval.is_none(), "then search is free again");
        assert_eq!(session.unasked_search_steps_from_end, [2, 1]);

        session.set_user_requested_text_entry(true);
        let typing = json!({"steps": [{"op": "type_text", "text": "coffee"}]});
        assert!(registry.prepare("ui_act", &typing, &mut session).unwrap().approval.is_none());
        assert!(session.unasked_search_steps_from_end.is_empty(), "typing the user asked for goes into any field");
    }
}
