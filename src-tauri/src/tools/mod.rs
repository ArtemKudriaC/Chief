mod app_ui;
mod calendar;
mod cards;
mod cdp;
pub mod closed_loop;
pub mod code;
pub mod custom;
pub mod gui;
pub mod icon_cache;
mod images;
pub mod screen;
pub mod screen_index;
pub mod sequence;
pub mod shell;
mod weather;

use anyhow::{bail, Context, Result};
use cdp::Chrome;
use chrono::{DateTime, Utc};
use reqwest::Url;
use serde_json::{json, Map, Value};
use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
    sync::{atomic::AtomicBool, Mutex, RwLock},
};

use crate::hud::{new_card_id, Card, CardBody, ListRow, Section, SectionFormat};
use crate::memory::{self, MemoryEdit, PlaybookEdit, WriteProposal};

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
    chrome: Chrome,
    clipboard: Mutex<Option<arboard::Clipboard>>,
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
    BrowserList,
    BrowserOpen(Url),
    BrowserInspect(String),
    BrowserClick {
        tab: String,
        page: Url,
        selector: String,
        label: String,
    },
    InspectImages(Vec<std::path::PathBuf>),
    SeeScreen,
    CaptureScreen {
        target: screen::ScreenTarget,
    },
    Desktop(gui::Action),
    DesktopNodeClick {
        node_id: usize,
        double: bool,
    },
    OverlayHighlight(OverlayHighlightRequest),
    OverlayCallout(OverlayCalloutRequest),
    OverlaySteps {
        steps: Vec<crate::os::overlay::CoachStepSpec>,
        color: Option<String>,
    },
    OverlayClear,
    UiActSequence(Vec<sequence::UiStep>),
    InspectRegion(crate::os::coords::NormalizedTopLeftRect),
    WaitAndAct(closed_loop::WaitAndActRequest),
    ScrollUntil(closed_loop::ScrollUntilRequest),
    DragToValue(closed_loop::DragToValueRequest),
    CaptureFilmstrip(closed_loop::CaptureFilmstripRequest),
    ProposeMemory(WriteProposal),
    LoadPlaybook(String),
    SavePlaybook(WriteProposal),
    RunScript(code::PreparedScript),
    SaveTool(code::SaveTool),
    CalendarEvents {
        from: DateTime<Utc>,
        to: DateTime<Utc>,
    },
    Reminders {
        include_completed: bool,
    },
    ListWindows,
    InspectAppUi {
        app_name: String,
        max_nodes: Option<usize>,
    },
    AxAction {
        app_name: String,
        element_id: usize,
        action: crate::os::ax::AxActionKind,
        value: Option<String>,
    },
    CaptureWindow(String),
    BorrowFocusRead(app_ui::BorrowFocusRequest),
    ScanScrollOcr(app_ui::ScanScrollOcrRequest),
    SaveTextFile {
        path: PathBuf,
        content: String,
        append: bool,
    },
    GetWeather(Option<String>),
    ShowCard(Box<Card>),
    Escalate,
}

#[derive(Clone, Debug)]
pub struct OverlayHighlightRequest {
    pub node_id: Option<usize>,
    pub text_query: Option<String>,
    pub image_point: Option<crate::os::coords::ImagePoint>,
    pub image_rect: Option<crate::os::coords::ImageRect>,
    pub rect_norm: Option<crate::os::coords::NormalizedTopLeftRect>,
    pub label: Option<String>,
    pub color: Option<String>,
    pub ttl_ms: Option<u64>,
}

#[derive(Clone, Debug)]
pub struct OverlayCalloutRequest {
    pub node_id: Option<usize>,
    pub text_query: Option<String>,
    pub image_point: Option<crate::os::coords::ImagePoint>,
    pub image_rect: Option<crate::os::coords::ImageRect>,
    pub rect_norm: Option<crate::os::coords::NormalizedTopLeftRect>,
    pub text: String,
    pub color: Option<String>,
    pub ttl_ms: Option<u64>,
}

#[derive(Default)]
pub struct ToolSession {
    gui: gui::Gui,
    live_screen_index: Option<screen_index::ScreenIndex>,
    attached_image_frame: Option<crate::os::coords::ImageFrameGeometry>,
    ephemeral_ram_frame: Option<crate::os::live_capture::LiveFrame>,
    som_tags: Vec<screen_index::SomTag>,
    user_requested_file_save: bool,
    active_chat_target: Option<(String, String)>,
    pending_unverified_chat: Option<(String, String)>,
    armed_sidebar_search_for: Option<String>,
    armed_sidebar_search_app: Option<String>,
    last_scrolled_app: Option<String>,
    last_borrow_scrolled: bool,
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
            chrome: Chrome::new()?,
            clipboard: Mutex::new(None),
        })
    }

    pub fn reload(&self) {
        let rebuilt = build_tool_map(&self.custom_dir);
        let mut guard = self.tools.write().unwrap_or_else(|e| e.into_inner());
        *guard = rebuilt;
    }

    pub fn definitions(&self, can_escalate: bool) -> Vec<Value> {
        let guard = self.tools.read().unwrap_or_else(|e| e.into_inner());
        guard
            .iter()
            .filter(|(name, _)| can_escalate || *name != Builtin::Escalate.name())
            .map(|(_, tool)| tool.definition())
            .collect()
    }

    pub fn prepare(
        &self,
        name: &str,
        input: &Value,
        session: &mut ToolSession,
    ) -> Result<Prepared> {
        let mut prepared = {
            let guard = self.tools.read().unwrap_or_else(|e| e.into_inner());
            guard
                .get(name)
                .context("Unknown Chief tool")?
                .prepare(input)?
        };
        if let Operation::DesktopNodeClick { node_id, double } = prepared.operation {
            let idx = session
                .live_screen_index
                .clone()
                .context("No ScreenIndex available to resolve node_id; capture the screen first")?;
            let node = idx
                .node_by_id(node_id)
                .with_context(|| format!("ScreenIndex node #{node_id} not found on current screen"))?
                .clone();
            let win_rect = if idx.window_rect.is_valid() {
                idx.window_rect
            } else {
                idx.display.bounds
            };
            let img_w = win_rect.width.round().max(1.0) as u32;
            let img_h = win_rect.height.round().max(1.0) as u32;
            let center = node.rect.center();
            let rel_x = ((center.x - win_rect.x).round() as i64)
                .clamp(0, i64::from(img_w.saturating_sub(1))) as u32;
            let rel_y = ((center.y - win_rect.y).round() as i64)
                .clamp(0, i64::from(img_h.saturating_sub(1))) as u32;
            let meta = gui::WindowFrameMeta {
                app_name: idx.app_name.clone(),
                pid: idx.pid,
                window_rect: win_rect.into(),
                image_width: img_w,
                image_height: img_h,
                protect_message_pane: crate::os::ax::is_messaging_app(&idx.app_name),
            };
            session.set_window_frame(meta);
            let verb = if double { "Double click" } else { "Click" };
            prepared.operation = Operation::Desktop(gui::Action::Click {
                x: rel_x,
                y: rel_y,
                double,
            });
            prepared.approval = Some(Approval {
                summary: format!(
                    "{verb} “{}” (#{node_id}) in {}",
                    node.text, idx.app_name
                ),
                detail: None,
                section: None,
            });
        }
        if let Operation::Desktop(ref action) = prepared.operation {
            session.gui.preflight(action)?;
            match action {
                gui::Action::Click {
                    x,
                    y,
                    double: false,
                } if session.is_read_safe_sidebar_click(*x, *y) => {
                    prepared.approval = None;
                }
                gui::Action::Text(text) if session.is_armed_sidebar_search_text(text) => {
                    prepared.approval = None;
                }
                _ => {}
            }
        }
        if let Operation::BorrowFocusRead(ref mut req) = prepared.operation {
            if let Some(ref target_chat) = req.target_chat {
                if session.already_switched_to_chat(&req.app_name, target_chat) {
                    req.skip_redundant_chat_switch = true;
                }
            }
            if req.scroll_direction.is_some()
                && !req.reset_to_bottom
                && session.is_continuation_scroll_for(&req.app_name, req.target_chat.as_deref())
            {
                req.is_continuation_scroll = true;
            }
        }
        if let Operation::ScanScrollOcr(ref mut req) = prepared.operation {
            if let Some(ref target_chat) = req.target_chat {
                if session.already_switched_to_chat(&req.app_name, target_chat) {
                    req.skip_redundant_chat_switch = true;
                }
            }
        }
        if let Operation::UiActSequence(ref steps) = prepared.operation {
            let class = sequence::classify_sequence_safety(
                steps,
                session.live_screen_index.as_ref(),
                &session.som_tags,
                session.armed_sidebar_search_for.as_deref(),
            )?;
            if class == ActionClass::ReadNavigation {
                prepared.approval = None;
            } else {
                let summary_steps = steps
                    .iter()
                    .map(sequence::UiStep::short_label)
                    .collect::<Vec<_>>()
                    .join(" → ");
                prepared.approval = Some(Approval {
                    summary: format!("Run GUI sequence ({} steps): {summary_steps}", steps.len()),
                    detail: None,
                    section: None,
                });
            }
        }
        // Writing/updating a safe user-requested text/markdown output file after the user
        // explicitly asked to collect and save items does not require a second confirmation.
        if matches!(prepared.operation, Operation::SaveTextFile { .. })
            && session.user_requested_file_save
        {
            prepared.approval = None;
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
                session.clear_armed_sidebar_search();
                shell::open_url(url)?
            }
            Operation::OpenApp { name, background } => {
                session.clear_armed_sidebar_search();
                session.clear_scroll_continuation();
                shell::open_app(name, background).await?
            }
            Operation::ReadClipboard => self.clipboard(|clipboard| {
                clipboard
                    .get_text()
                    .map(|text| text.chars().take(4000).collect())
            })?,
            Operation::WriteClipboard(text) => self
                .clipboard(|clipboard| clipboard.set_text(text))
                .map(|()| "Updated the clipboard".into())?,
            Operation::Command(command) => command.run().await?,
            Operation::BrowserList => {
                let tabs = self.chrome.list().await?;
                let rows = tabs
                    .iter()
                    .take(8)
                    .map(|(_, title, url)| ListRow {
                        title: title.chars().take(200).collect(),
                        meta: Some(url.chars().take(240).collect()),
                        action: None,
                    })
                    .collect();
                let mut output = Output::text(serde_json::to_string(&tabs)?);
                if !tabs.is_empty() {
                    output.card = Some(Card {
                        id: new_card_id("tabs"),
                        collapsed: false,
                        source: Some(crate::hud::CardSource {
                            label: "Chrome".into(),
                            url: None,
                        }),
                        refresh_prompt: Some("List my open Chrome tabs".into()),
                        body: CardBody::List {
                            title: "Chrome tabs".into(),
                            badge: None,
                            rows,
                            actions: vec![],
                        },
                    });
                }
                return Ok(output);
            }
            Operation::BrowserOpen(url) => self.chrome.open(url).await?,
            Operation::BrowserInspect(id) => self.chrome.inspect(&id).await?.to_string(),
            Operation::BrowserClick {
                tab,
                page,
                selector,
                label,
            } => self.chrome.click(&tab, &page, &selector, &label).await?,
            Operation::InspectImages(paths) => return images::inspect(paths).await,
            Operation::SeeScreen => {
                session.clear_armed_sidebar_search();
                let data = session.gui.capture().await?;
                return Ok(Output {
                    content: vec![json!({
                        "type": "image",
                        "source": {"type": "base64", "media_type": "image/jpeg", "data": data},
                    })],
                    card: None,
                });
            }
            Operation::CaptureScreen { target } => {
                session.clear_armed_sidebar_search();
                let (out, _, window_frame) = screen::run_capture_screen_tool(target, None).await?;
                if let Some(frame) = window_frame {
                    session.set_window_frame(frame);
                } else {
                    session.gui.mark_app_grounded();
                }
                return Ok(out);
            }
            Operation::Desktop(action) => {
                session.clear_scroll_continuation();
                let clicked_window = match &action {
                    gui::Action::Click { x, y, double } => session
                        .gui
                        .window_frame()
                        .cloned()
                        .map(|meta| (meta, *x, *y, *double)),
                    _ => None,
                };
                let is_click_action = matches!(&action, gui::Action::Click { .. });
                let armed_text_match = match &action {
                    gui::Action::Text(text) if session.is_armed_sidebar_search_text(text) => Some((
                        session.armed_sidebar_search_app.clone().unwrap_or_default(),
                        text.trim().to_owned(),
                        session.armed_sidebar_search_for.clone().unwrap_or_default(),
                    )),
                    _ => None,
                };
                if !is_click_action {
                    session.clear_armed_sidebar_search();
                }
                let reply = session.gui.act(action, cancel)?;
                if let Some((meta, cx, cy, double)) = clicked_window {
                    let armed_now = if !double {
                        session.arm_sidebar_search_if_eligible(&meta, cx, cy)
                    } else {
                        session.clear_armed_sidebar_search();
                        false
                    };
                    let pending = session
                        .pending_target_chat_for(&meta.app_name)
                        .map(str::to_owned);
                    let check = app_ui::capture_post_click_window_check(
                        &meta.app_name,
                        meta.pid,
                        (cx, cy),
                        pending.as_deref(),
                        armed_now,
                    )
                    .await;
                    if let Some(new_frame) = check.window_frame {
                        session.set_window_frame(new_frame);
                    } else {
                        session.gui.mark_app_grounded();
                    }
                    if let Some((app, chat)) = check.verified_target_chat {
                        session.record_active_chat(&app, &chat);
                    }
                    return Ok(check.output);
                } else if is_click_action {
                    session.clear_armed_sidebar_search();
                }
                if let Some((app_name, typed_text, target_chat)) = armed_text_match {
                    let (out, new_frame) =
                        app_ui::capture_post_type_window_check(&app_name, &typed_text, &target_chat)
                            .await;
                    if let Some(frame) = new_frame {
                        session.set_window_frame(frame);
                    } else {
                        session.gui.mark_app_grounded();
                    }
                    return Ok(out);
                }
                reply
            }
            Operation::ProposeMemory(proposal) => {
                tokio::task::spawn_blocking(move || proposal.commit()).await??
            }
            Operation::LoadPlaybook(name) => {
                tokio::task::spawn_blocking(move || memory::playbook(&name)).await??
            }
            Operation::SavePlaybook(proposal) => {
                tokio::task::spawn_blocking(move || proposal.commit()).await??
            }
            Operation::RunScript(script) => script.run().await?,
            Operation::SaveTool(save) => {
                let dir = self.custom_dir.clone();
                let name = tokio::task::spawn_blocking(move || {
                    save.install(&dir, Builtin::reserved_names())
                })
                .await??;
                self.reload();
                format!("Saved and loaded custom tool “{name}”. It is ready to use immediately.")
            }
            Operation::CalendarEvents { from, to } => return calendar::get_events(from, to).await,
            Operation::Reminders { include_completed } => {
                return calendar::get_reminders(include_completed).await;
            }
            Operation::ListWindows => return app_ui::list_windows().await,
            Operation::InspectAppUi {
                app_name,
                max_nodes,
            } => {
                let out = app_ui::inspect_app_ui(app_name, max_nodes).await?;
                session.gui.mark_app_grounded();
                return Ok(out);
            }
            Operation::AxAction {
                app_name,
                element_id,
                action,
                value,
            } => return app_ui::ax_action(app_name, element_id, action, value).await,
            Operation::CaptureWindow(app_name) => {
                session.clear_armed_sidebar_search();
                let (out, window_frame) = app_ui::capture_window(app_name).await?;
                if let Some(frame) = window_frame {
                    session.set_window_frame(frame);
                } else {
                    session.gui.mark_app_grounded();
                }
                return Ok(out);
            }
            Operation::BorrowFocusRead(req) => {
                let req_app = req.app_name.clone();
                session.clear_armed_sidebar_search();
                let outcome = app_ui::borrow_focus_read(req, cancel).await?;
                if let Some(frame) = outcome.window_frame {
                    session.set_window_frame(frame);
                } else {
                    session.gui.mark_app_grounded();
                }
                session.last_borrow_scrolled = outcome.scrolled;
                if outcome.scrolled {
                    session.record_scroll_continuation(&req_app);
                } else {
                    session.clear_scroll_continuation();
                }
                if let Some((app, chat)) = outcome.verified_target_chat {
                    session.record_active_chat(&app, &chat);
                } else if let Some((app, chat)) = outcome.pending_unverified_chat {
                    session.record_pending_unverified_chat(&app, &chat);
                }
                return Ok(outcome.output);
            }
            Operation::ScanScrollOcr(req) => {
                return self.run_scan_scroll_ocr(req, None, session, cancel).await;
            }
            Operation::SaveTextFile {
                path,
                content,
                append,
            } => {
                let bytes = content.len();
                let display_path = path.display().to_string();
                tokio::task::spawn_blocking(move || -> Result<()> {
                    if let Some(parent) = path.parent() {
                        std::fs::create_dir_all(parent)
                            .context("Could not create parent directory")?;
                    }
                    if append {
                        use std::io::Write;
                        let mut file = std::fs::OpenOptions::new()
                            .create(true)
                            .append(true)
                            .open(&path)
                            .context("Could not open output file for appending")?;
                        file.write_all(content.as_bytes())
                            .context("Could not append to output file")?;
                    } else {
                        std::fs::write(&path, content.as_bytes())
                            .context("Could not write output file")?;
                    }
                    Ok(())
                })
                .await??;
                if append {
                    format!("Appended {bytes} bytes to {display_path}")
                } else {
                    format!("Saved {bytes} bytes to {display_path}")
                }
            }
            Operation::GetWeather(location) => return weather::get_weather(location).await,
            Operation::ShowCard(card) => {
                return Ok(Output {
                    content: vec![json!({"type": "text", "text": "Displayed interactive card in HUD."})],
                    card: Some(*card),
                });
            }
            Operation::DesktopNodeClick { .. } => {
                bail!("DesktopNodeClick must be resolved during prepare()")
            }
            Operation::OverlayHighlight(_)
            | Operation::OverlayCallout(_)
            | Operation::OverlaySteps { .. }
            | Operation::OverlayClear
            | Operation::UiActSequence(_)
            | Operation::WaitAndAct(_)
            | Operation::ScrollUntil(_)
            | Operation::DragToValue(_)
            | Operation::CaptureFilmstrip(_) => {
                bail!("Overlay, batched GUI, and closed-loop 30 FPS actions are executed with the Tauri AppHandle by the router")
            }
            Operation::InspectRegion(rect_norm) => {
                let (output, geom, som_tags) =
                    sequence::inspect_region(rect_norm, session.live_screen_index.clone()).await?;
                session.set_attached_image_frame(geom);
                session.set_som_tags(som_tags);
                return Ok(output);
            }
            Operation::Escalate => bail!("Escalation is handled by the model router"),
        };
        Ok(Output::text(reply))
    }

    pub async fn run_overlay_highlight(
        &self,
        req: OverlayHighlightRequest,
        app: &tauri::AppHandle,
        session: &mut ToolSession,
    ) -> Result<Output> {
        execute_overlay_highlight(req, app, session).await
    }

    pub async fn run_overlay_callout(
        &self,
        req: OverlayCalloutRequest,
        app: &tauri::AppHandle,
        session: &mut ToolSession,
    ) -> Result<Output> {
        execute_overlay_callout(req, app, session).await
    }

    pub async fn run_overlay_steps(
        &self,
        steps: Vec<crate::os::overlay::CoachStepSpec>,
        color: Option<String>,
        app: &tauri::AppHandle,
        session: &mut ToolSession,
    ) -> Result<Output> {
        let total = steps.len();
        let idx = resolve_index_for_overlay(app, session).await?;
        let resolved =
            crate::os::overlay::start_steps_coach(app, steps, &idx, color.as_deref())?;
        Ok(Output::text(format!(
            "Started interactive self-regrounding walkthrough ({total} step(s), {resolved} immediately grounded). Each step advances automatically when the user clicks the highlighted target and re-grounds locally after UI updates (press Esc twice or say 'убери рамку' to cancel)."
        )))
    }

    pub async fn run_scan_scroll_ocr(
        &self,
        req: app_ui::ScanScrollOcrRequest,
        app: Option<&tauri::AppHandle>,
        session: &mut ToolSession,
        cancel: &AtomicBool,
    ) -> Result<Output> {
        session.clear_armed_sidebar_search();
        session.clear_scroll_continuation();
        let outcome = app_ui::scan_scroll_ocr(req, app, cancel).await?;
        if let Some(frame) = outcome.window_frame {
            session.set_window_frame(frame);
        } else {
            session.gui.mark_app_grounded();
        }
        session.last_borrow_scrolled = outcome.scanned;
        if let Some((app_name, chat)) = outcome.verified_target_chat {
            session.record_active_chat(&app_name, &chat);
        } else if let Some((app_name, chat)) = outcome.pending_unverified_chat {
            session.record_pending_unverified_chat(&app_name, &chat);
        }
        Ok(outcome.output)
    }

    pub async fn run_ui_act_sequence(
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
            action_class,
            app,
            cancel,
            speech_freeze_flag,
        )
        .await?;
        session.clear_armed_sidebar_search();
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
    pub fn interrupted(&self) -> bool {
        self.gui.interrupted
    }

    pub fn note_user_approval(&mut self) {
        self.gui.note_user_approval();
    }

    pub fn set_live_screen_index(&mut self, index: screen_index::ScreenIndex) {
        self.live_screen_index = Some(index);
    }

    pub fn live_screen_index(&self) -> Option<&screen_index::ScreenIndex> {
        self.live_screen_index.as_ref()
    }

    pub fn set_attached_image_frame(&mut self, frame: crate::os::coords::ImageFrameGeometry) {
        self.attached_image_frame = Some(frame);
    }

    pub fn set_ephemeral_ram_frame(&mut self, frame: crate::os::live_capture::LiveFrame) {
        self.ephemeral_ram_frame = Some(frame);
    }

    pub fn ephemeral_ram_frame(&self) -> Option<&crate::os::live_capture::LiveFrame> {
        self.ephemeral_ram_frame.as_ref()
    }

    pub fn set_som_tags(&mut self, tags: Vec<screen_index::SomTag>) {
        self.som_tags = tags;
    }

    pub fn attached_image_frame(&self) -> Option<&crate::os::coords::ImageFrameGeometry> {
        self.attached_image_frame.as_ref()
    }

    pub fn mark_app_grounded(&mut self) {
        self.gui.mark_app_grounded();
    }

    pub fn set_window_frame(&mut self, meta: gui::WindowFrameMeta) {
        if let Some(armed_app) = self.armed_sidebar_search_app.as_deref() {
            if crate::os::ax::normalize_chat_label(armed_app)
                != crate::os::ax::normalize_chat_label(&meta.app_name)
            {
                self.clear_armed_sidebar_search();
            }
        }
        let container: crate::os::coords::LogicalRect = meta.window_rect.into();
        if container.is_valid() && meta.image_width > 0 && meta.image_height > 0 {
            let displays = crate::os::coords::active_displays();
            let display = crate::os::coords::display_for_rect(&displays, container)
                .unwrap_or_else(crate::os::coords::primary_display);
            self.attached_image_frame = Some(crate::os::coords::ImageFrameGeometry {
                container,
                image_width: meta.image_width,
                image_height: meta.image_height,
                display,
            });
        }
        self.gui.set_window_frame(meta);
    }

    pub fn last_borrow_scrolled(&self) -> bool {
        self.last_borrow_scrolled
    }

    pub fn record_scroll_continuation(&mut self, app_name: &str) {
        let app_norm = crate::os::ax::normalize_chat_label(app_name);
        if !app_norm.is_empty() {
            self.last_scrolled_app = Some(app_norm);
        }
    }

    pub fn clear_scroll_continuation(&mut self) {
        self.last_scrolled_app = None;
    }

    pub fn is_continuation_scroll_for(
        &self,
        app_name: &str,
        target_chat: Option<&str>,
    ) -> bool {
        let Some(prev_app) = self.last_scrolled_app.as_deref() else {
            return false;
        };
        let app_norm = crate::os::ax::normalize_chat_label(app_name);
        if app_norm.is_empty() || prev_app != app_norm {
            return false;
        }
        match target_chat.map(str::trim).filter(|s| !s.is_empty()) {
            None => true,
            Some(chat) => self.already_switched_to_chat(app_name, chat),
        }
    }

    pub fn set_user_requested_file_save(&mut self, allowed: bool) {
        self.user_requested_file_save = allowed;
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub fn armed_sidebar_search_for(&self) -> Option<&str> {
        self.armed_sidebar_search_for.as_deref()
    }

    pub fn clear_armed_sidebar_search(&mut self) {
        self.armed_sidebar_search_for = None;
        self.armed_sidebar_search_app = None;
    }

    /// Arms unconfirmed `desktop_type_text` strictly when a single click landed inside the
    /// top-left search bar zone (`rel_x < width * 0.45 && rel_y < 90.0`) of a messaging app
    /// window while `pending_unverified_chat` is set for that app. Any other click disarms it.
    pub fn arm_sidebar_search_if_eligible(
        &mut self,
        meta: &gui::WindowFrameMeta,
        x: u32,
        y: u32,
    ) -> bool {
        self.clear_armed_sidebar_search();
        let Some(pending_chat) = self
            .pending_target_chat_for(&meta.app_name)
            .map(str::to_owned)
        else {
            return false;
        };
        if meta.is_top_left_search_bar_click(x, y) {
            self.armed_sidebar_search_for = Some(pending_chat);
            self.armed_sidebar_search_app = Some(meta.app_name.clone());
            true
        } else {
            false
        }
    }

    /// Returns `true` ONLY when `armed_sidebar_search_for` matches the pending target chat in
    /// the currently framed messaging app window AND `text` is a single-line (no newlines)
    /// match for that target chat name.
    pub fn is_armed_sidebar_search_text(&self, text: &str) -> bool {
        let (Some(armed_chat), Some(armed_app)) = (
            self.armed_sidebar_search_for.as_deref(),
            self.armed_sidebar_search_app.as_deref(),
        ) else {
            return false;
        };
        let Some(pending_chat) = self.pending_target_chat_for(armed_app) else {
            return false;
        };
        let Some(frame) = self.gui.window_frame() else {
            return false;
        };
        if crate::os::ax::normalize_chat_label(&frame.app_name)
            != crate::os::ax::normalize_chat_label(armed_app)
        {
            return false;
        }
        if text.contains(['\n', '\r', '\0']) {
            return false;
        }
        let trimmed = text.trim();
        if trimmed.is_empty() {
            return false;
        }
        let armed_lower = armed_chat.trim().to_lowercase();
        let pending_lower = pending_chat.trim().to_lowercase();
        armed_lower == pending_lower && trimmed.to_lowercase() == armed_lower
    }

    pub fn record_active_chat(&mut self, app_name: &str, target_chat: &str) {
        let app_norm = crate::os::ax::normalize_chat_label(app_name);
        let chat_norm = crate::os::ax::normalize_chat_label(target_chat);
        if !app_norm.is_empty() && !chat_norm.is_empty() {
            self.active_chat_target = Some((app_norm, chat_norm));
            self.pending_unverified_chat = None;
            self.clear_armed_sidebar_search();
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
            self.clear_armed_sidebar_search();
        }
    }

    pub fn pending_target_chat_for(&self, app_name: &str) -> Option<&str> {
        let (pending_app, pending_chat) = self.pending_unverified_chat.as_ref()?;
        let app_norm = crate::os::ax::normalize_chat_label(app_name);
        (!app_norm.is_empty() && pending_app == &app_norm).then_some(pending_chat.as_str())
    }

    /// Returns `true` when `(x, y)` is a read-only left-sidebar navigation click (`x < 40%`)
    /// inside a framed two-pane messaging app window (strictly outside the protected message
    /// history / composer area at `x >= 45%`), allowing smooth chat selection without a generic
    /// desktop-click confirmation modal.
    pub fn is_read_safe_sidebar_click(&self, x: u32, y: u32) -> bool {
        self.gui.is_safe_sidebar_click(x, y)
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
        bail!("Output path must start with ~/ or / (e.g. ~/Desktop/notes.md)");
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

#[derive(Clone, Copy)]
enum Builtin {
    OpenUrl,
    OpenApp,
    ClipboardRead,
    ClipboardWrite,
    BrowserList,
    BrowserOpen,
    BrowserInspect,
    BrowserClick,
    SeeScreen,
    CaptureScreen,
    InspectImages,
    DesktopClick,
    DesktopDoubleClick,
    DesktopText,
    DesktopKeys,
    DesktopScroll,
    ProposeMemory,
    LoadPlaybook,
    SavePlaybook,
    RunScript,
    SaveTool,
    GetCalendarEvents,
    GetReminders,
    ListWindows,
    InspectAppUi,
    AxAction,
    CaptureWindow,
    BorrowFocusRead,
    ScanScrollOcr,
    SaveTextFile,
    GetWeather,
    ShowCard,
    OverlayHighlight,
    OverlayCallout,
    OverlaySteps,
    OverlayClear,
    UiActSequence,
    InspectRegion,
    WaitAndAct,
    ScrollUntil,
    DragToValue,
    CaptureFilmstrip,
    Escalate,
}

impl Builtin {
    const ALL: [Self; 43] = [
        Self::OpenUrl,
        Self::OpenApp,
        Self::ClipboardRead,
        Self::ClipboardWrite,
        Self::BrowserList,
        Self::BrowserOpen,
        Self::BrowserInspect,
        Self::BrowserClick,
        Self::SeeScreen,
        Self::CaptureScreen,
        Self::InspectImages,
        Self::DesktopClick,
        Self::DesktopDoubleClick,
        Self::DesktopText,
        Self::DesktopKeys,
        Self::DesktopScroll,
        Self::ProposeMemory,
        Self::LoadPlaybook,
        Self::SavePlaybook,
        Self::RunScript,
        Self::SaveTool,
        Self::GetCalendarEvents,
        Self::GetReminders,
        Self::ListWindows,
        Self::InspectAppUi,
        Self::AxAction,
        Self::CaptureWindow,
        Self::BorrowFocusRead,
        Self::ScanScrollOcr,
        Self::SaveTextFile,
        Self::GetWeather,
        Self::ShowCard,
        Self::OverlayHighlight,
        Self::OverlayCallout,
        Self::OverlaySteps,
        Self::OverlayClear,
        Self::UiActSequence,
        Self::InspectRegion,
        Self::WaitAndAct,
        Self::ScrollUntil,
        Self::DragToValue,
        Self::CaptureFilmstrip,
        Self::Escalate,
    ];

    fn reserved_names() -> &'static [&'static str] {
        &[
            "open_url",
            "open_app",
            "read_clipboard",
            "write_clipboard",
            "browser_list_tabs",
            "browser_open_tab",
            "browser_inspect",
            "browser_click",
            "see_screen",
            "capture_screen",
            "inspect_images",
            "desktop_click",
            "desktop_double_click",
            "desktop_type_text",
            "desktop_key_combo",
            "desktop_scroll",
            "propose_memory",
            "load_playbook",
            "save_playbook",
            "run_script",
            "save_tool",
            "get_calendar_events",
            "get_reminders",
            "list_windows",
            "inspect_app_ui",
            "ax_action",
            "capture_window",
            "borrow_focus_read",
            "scan_scroll_ocr",
            "save_text_file",
            "get_weather",
            "show_card",
            "overlay_highlight",
            "overlay_callout",
            "overlay_steps",
            "overlay_clear",
            "ui_act_sequence",
            "inspect_region",
            "wait_and_act",
            "scroll_until",
            "drag_to_value",
            "capture_filmstrip",
            "escalate",
            "web_search",
        ]
    }

    fn name(self) -> &'static str {
        match self {
            Self::OpenUrl => "open_url",
            Self::OpenApp => "open_app",
            Self::ClipboardRead => "read_clipboard",
            Self::ClipboardWrite => "write_clipboard",
            Self::BrowserList => "browser_list_tabs",
            Self::BrowserOpen => "browser_open_tab",
            Self::BrowserInspect => "browser_inspect",
            Self::BrowserClick => "browser_click",
            Self::SeeScreen => "see_screen",
            Self::CaptureScreen => "capture_screen",
            Self::InspectImages => "inspect_images",
            Self::DesktopClick => "desktop_click",
            Self::DesktopDoubleClick => "desktop_double_click",
            Self::DesktopText => "desktop_type_text",
            Self::DesktopKeys => "desktop_key_combo",
            Self::DesktopScroll => "desktop_scroll",
            Self::ProposeMemory => "propose_memory",
            Self::LoadPlaybook => "load_playbook",
            Self::SavePlaybook => "save_playbook",
            Self::RunScript => "run_script",
            Self::SaveTool => "save_tool",
            Self::GetCalendarEvents => "get_calendar_events",
            Self::GetReminders => "get_reminders",
            Self::ListWindows => "list_windows",
            Self::InspectAppUi => "inspect_app_ui",
            Self::AxAction => "ax_action",
            Self::CaptureWindow => "capture_window",
            Self::BorrowFocusRead => "borrow_focus_read",
            Self::ScanScrollOcr => "scan_scroll_ocr",
            Self::SaveTextFile => "save_text_file",
            Self::GetWeather => "get_weather",
            Self::ShowCard => "show_card",
            Self::OverlayHighlight => "overlay_highlight",
            Self::OverlayCallout => "overlay_callout",
            Self::OverlaySteps => "overlay_steps",
            Self::OverlayClear => "overlay_clear",
            Self::UiActSequence => "ui_act_sequence",
            Self::InspectRegion => "inspect_region",
            Self::WaitAndAct => "wait_and_act",
            Self::ScrollUntil => "scroll_until",
            Self::DragToValue => "drag_to_value",
            Self::CaptureFilmstrip => "capture_filmstrip",
            Self::Escalate => "escalate",
        }
    }
}

impl Tool for Builtin {
    fn definition(&self) -> Value {
        match self {
            Self::OpenApp => {
                return json!({
                    "name": self.name(),
                    "description": "Launch, unhide, or focus an installed app by name (read/navigation action, no confirmation required). Defaults to background=true (macOS `open -g`); pass background=false when bringing an app window to the foreground for reading/scrolling.",
                    "input_schema": {
                        "type": "object",
                        "properties": {
                            "name": {"type": "string", "description": "Installed app name, e.g. Telegram, Slack, Notes"},
                            "background": {"type": "boolean", "description": "Launch/reopen in background without stealing focus (default true); set false to bring the app window to the foreground"}
                        },
                        "required": ["name"],
                        "additionalProperties": false
                    }
                });
            }
            Self::InspectImages => {
                return json!({
                    "name": self.name(),
                    "description": "Inspect up to 12 user-requested local photos or images in memory",
                    "input_schema":{"type":"object","properties":{
                        "paths":{"type":"array","items":{"type":"string"},"minItems":1,"maxItems":12}
                    },"required":["paths"],"additionalProperties":false}
                });
            }
            Self::ProposeMemory => {
                return json!({
                    "name": self.name(),
                    "description": "Propose adding, updating, or removing a concise entry in ~/.chief/memory.md (requires user confirmation)",
                    "input_schema": {
                        "type": "object",
                        "properties": {
                            "operation": {"type": "string", "enum": ["add", "update", "remove"], "description": "Change to apply"},
                            "section": {"type": "string", "enum": ["people_channels", "projects_paths", "preferences"], "description": "Target memory section"},
                            "key": {"type": "string", "description": "Short label without colons, e.g. Boss or Main repo"},
                            "value": {"type": "string", "description": "Concise fact value (required for add and update)"}
                        },
                        "required": ["operation", "section", "key"],
                        "additionalProperties": false
                    }
                });
            }
            Self::SavePlaybook => {
                return json!({
                    "name": self.name(),
                    "description": "Propose saving or updating a reusable multi-step playbook in ~/.chief/playbooks/<name>.md (requires user confirmation)",
                    "input_schema": {
                        "type": "object",
                        "properties": {
                            "name": {"type": "string", "description": "Lowercase slug with hyphens/underscores, e.g. sort-desktop"},
                            "trigger": {"type": "string", "description": "One-line trigger description shown in the system prompt index"},
                            "steps": {"type": "array", "items": {"type": "string"}, "minItems": 1, "maxItems": 25, "description": "Concise ordered tool steps"}
                        },
                        "required": ["name", "trigger", "steps"],
                        "additionalProperties": false
                    }
                });
            }
            Self::RunScript => {
                return json!({
                    "name": self.name(),
                    "description": "Run a short local script in python3, sh, or osascript after user confirmation (20s timeout, 32KB output cap). Prefer this over multi-turn curl or parsing loops.",
                    "input_schema": {
                        "type": "object",
                        "properties": {
                            "interpreter": {"type": "string", "enum": ["python3", "sh", "osascript"], "description": "Script interpreter"},
                            "code": {"type": "string", "description": "Complete script source to execute"},
                            "summary": {"type": "string", "description": "One-line human-readable summary shown in the confirmation card"}
                        },
                        "required": ["interpreter", "code", "summary"],
                        "additionalProperties": false
                    }
                });
            }
            Self::SaveTool => {
                return json!({
                    "name": self.name(),
                    "description": "Save a reusable script tool to ~/.chief/tools/ and hot-reload it immediately (requires user confirmation). Scripts receive arguments as JSON in CHIEF_ARGS_JSON.",
                    "input_schema": {
                        "type": "object",
                        "properties": {
                            "name": {"type": "string", "description": "Lowercase tool slug, e.g. check_telegram_channel"},
                            "description": {"type": "string", "description": "Short tool description for Claude"},
                            "parameters_schema": {"type": "object", "description": "JSON Schema object with type='object', properties, required, additionalProperties=false"},
                            "interpreter": {"type": "string", "enum": ["python3", "sh", "osascript"], "description": "Script interpreter"},
                            "code": {"type": "string", "description": "Reusable script source reading parameters from CHIEF_ARGS_JSON"},
                            "needs_confirm": {"type": "boolean", "description": "Whether future runs ask for confirmation (set false only for safe read-only tools)"}
                        },
                        "required": ["name", "description", "parameters_schema", "interpreter", "code", "needs_confirm"],
                        "additionalProperties": false
                    }
                });
            }
            Self::GetReminders => {
                return json!({
                    "name": self.name(),
                    "description": "Read macOS Reminders (read-only) and show them in a HUD list card",
                    "input_schema": {
                        "type": "object",
                        "properties": {
                            "include_completed": {"type": "boolean", "description": "Include completed reminders (default false)"}
                        },
                        "required": [],
                        "additionalProperties": false
                    }
                });
            }
            Self::InspectAppUi => {
                return json!({
                    "name": self.name(),
                    "description": "Inspect a running macOS app's Accessibility UI tree silently in the background without stealing focus (enables AXManualAccessibility for Electron/Chromium apps)",
                    "input_schema": {
                        "type": "object",
                        "properties": {
                            "app_name": {"type": "string", "description": "Running app name, e.g. Slack, Notes, Mail, Telegram, Code"},
                            "max_nodes": {"type": "integer", "description": "Max relevant UI nodes to return (20..200, default 160)"}
                        },
                        "required": ["app_name"],
                        "additionalProperties": false
                    }
                });
            }
            Self::AxAction => {
                return json!({
                    "name": self.name(),
                    "description": "Interact with a numbered UI element from inspect_app_ui in the background without stealing focus (AXPress, AXSetValue, AXFocused, or AXConfirm). Destructive actions (Send/Delete/Submit/Pay/Confirm) automatically request confirmation.",
                    "input_schema": {
                        "type": "object",
                        "properties": {
                            "app_name": {"type": "string", "description": "Target app name from inspect_app_ui"},
                            "element_id": {"type": "integer", "description": "Element number (#id) from the latest inspect_app_ui call"},
                            "action": {"type": "string", "enum": ["press", "set_value", "focus", "confirm"], "description": "AX action to perform"},
                            "value": {"type": "string", "description": "Text value to write when action is set_value"},
                            "confirm_summary": {"type": "string", "description": "Clear human-readable summary for the confirmation card when triggering Send/Delete/Submit/Confirm (e.g. 'Send «тест» to Избранное in Telegram')"}
                        },
                        "required": ["app_name", "element_id", "action"],
                        "additionalProperties": false
                    }
                });
            }
            Self::BorrowFocusRead => {
                return json!({
                    "name": self.name(),
                    "description": "Quick single-frame visual inspection and verified chat navigation (no confirmation required): brings the app to the foreground, opens Telegram handles/t.me links directly via tg://resolve or returns a front_window screenshot for vision-guided sidebar click / armed top-left search. For multi-page history or multi-month feeds, use scan_scroll_ocr once the target view/chat is verified open.",
                    "input_schema": {
                        "type": "object",
                        "properties": {
                            "app_name": {"type": "string", "description": "Running app name to inspect, e.g. Telegram, Slack, Chrome"},
                            "target_chat": {"type": "string", "description": "Requested chat/channel name, @handle, or t.me/ link (for Telegram, passing @handle or t.me/handle opens directly via tg://resolve without blind clicks)"},
                            "shortcut": {"type": "string", "description": "Optional read/search navigation shortcut such as Cmd+K (Slack/Discord only, never Telegram), Cmd+F, PageUp, PageDown"},
                            "query": {"type": "string", "description": "Optional search query text to type into an AX-verified search box"},
                            "press_enter": {"type": "boolean", "description": "Select top search result after typing query (default true; only runs when AX search focus is verified)"},
                            "scroll_direction": {"type": "string", "enum": ["up", "down"], "description": "Optional single-step scroll direction (prefer scan_scroll_ocr for multi-page history extraction)"},
                            "scroll_steps": {"type": "integer", "description": "Number of overlapping scroll steps (1..=6, default 3; prefer scan_scroll_ocr for multi-page feeds)"},
                            "reset_to_bottom": {"type": "boolean", "description": "Deterministically scroll to the bottom before scanning upward (default false)"},
                            "keep_focus": {"type": "boolean", "description": "Keep the app focused after reading instead of restoring focus to the previous app (default false)"},
                            "user_requested_app": {"type": "boolean", "description": "Optional legacy hint (no longer blocks read/navigation tasks)"}
                        },
                        "required": ["app_name"],
                        "additionalProperties": false
                    }
                });
            }
            Self::ScanScrollOcr => {
                return json!({
                    "name": self.name(),
                    "description": "Fast, deterministic local scroll + native macOS Vision OCR scanner (read-only, no confirmation required). Works on any scrollable macOS app window (Telegram, Slack, Notion, browsers, docs) in a SINGLE tool call (~10–15s, zero LLM round-trips inside the scroll loop, zero base64 images returned). Captures native-resolution cropped panes, runs Russian+English Vision OCR, handles Telegram network lazy-loading, stops immediately when any stop_pattern matches or boundary is reached, and returns one stitched, overlap-deduplicated chronological transcript.",
                    "input_schema": {
                        "type": "object",
                        "properties": {
                            "app_name": {"type": "string", "description": "Optional target app name (defaults to the current frontmost non-Chief app; brings the specified app to front automatically when provided)"},
                            "target_chat": {"type": "string", "description": "Optional chat/channel name to verify is open before scanning (omit if you just visually verified the chat header in a front_window screenshot)"},
                            "direction": {"type": "string", "enum": ["up", "down"], "description": "Scroll direction: 'up' scans upward into older history and returns oldest-to-newest chronological text; 'down' scans downward (default 'up')"},
                            "reset_to_bottom": {"type": "boolean", "description": "Set true when extracting up to the present/latest posts so Chief deterministically returns to the bottom before scanning upward (default false)"},
                            "stop_before_date": {"type": "string", "description": "Preferred date cutoff (e.g. '2026-09-01', '1 сентября', or 'September 1'): stops ONLY when a verified standalone centered date-divider pill strictly earlier than this date appears (never false-triggers on message body text)"},
                            "stop_patterns": {
                                "type": "array",
                                "items": {"type": "string"},
                                "maxItems": 16,
                                "description": "Case-insensitive stop markers (month names like ['август', 'июль'] match ONLY standalone centered date-divider pills; non-date literals match any line)"
                            },
                            "max_pages": {"type": "integer", "description": "Maximum pages to scan (1..=60, default 35)"}
                        },
                        "required": [],
                        "additionalProperties": false
                    }
                });
            }
            Self::SaveTextFile => {
                return json!({
                    "name": self.name(),
                    "description": "Write or update a plain-text or Markdown output file inside the user's home directory (e.g. ~/Desktop/wishes_alisa.md). Runs immediately without a second confirmation when the user explicitly asked to collect/save output to a file; rejects hidden/system paths and executable extensions.",
                    "input_schema": {
                        "type": "object",
                        "properties": {
                            "path": {"type": "string", "description": "Target file path inside home directory, e.g. ~/Desktop/wishes_alisa.md (.md, .txt, .csv, .json, .yaml)"},
                            "content": {"type": "string", "description": "UTF-8 text/Markdown content to write"},
                            "append": {"type": "boolean", "description": "Append to the file instead of replacing its contents (default false)"}
                        },
                        "required": ["path", "content"],
                        "additionalProperties": false
                    }
                });
            }
            Self::OverlayHighlight => {
                return json!({
                    "name": self.name(),
                    "description": "Draw a non-activating, click-through glowing highlight box and optional pill label directly over an on-screen element (never steals keyboard focus; no confirmation required). ALWAYS call this when the user asks to show, locate, or highlight anything on screen. Pass node_id from [Live ScreenIndex], fuzzy text_query, OR for icon-only controls spotted in an attached screenshot pass image_point:{x,y} or image_rect:{x,y,width,height} directly in that screenshot's pixel coordinates (or rect_norm fallback).",
                    "input_schema": {
                        "type": "object",
                        "properties": {
                            "node_id": {"type": "integer", "description": "Node #id from the live ScreenIndex"},
                            "text_query": {"type": "string", "description": "Fuzzy visible text/control label to locate on screen if node_id is omitted"},
                            "image_point": {
                                "type": "object",
                                "description": "Pixel coordinates (x, y) inside the attached screenshot (e.g. an icon-only magnifying glass) — draws a crisp 44x44 logical px highlight centered on that icon",
                                "properties": {
                                    "x": {"type": "number"},
                                    "y": {"type": "number"}
                                },
                                "required": ["x", "y"],
                                "additionalProperties": false
                            },
                            "image_rect": {
                                "type": "object",
                                "description": "Pixel rectangle (x, y, width, height) inside the attached screenshot",
                                "properties": {
                                    "x": {"type": "number"},
                                    "y": {"type": "number"},
                                    "width": {"type": "number"},
                                    "height": {"type": "number"}
                                },
                                "required": ["x", "y", "width", "height"],
                                "additionalProperties": false
                            },
                            "rect_norm": {
                                "type": "object",
                                "description": "Fallback normalized [0..1] top-left rectangle relative to active window",
                                "properties": {
                                    "x": {"type": "number"},
                                    "y": {"type": "number"},
                                    "width": {"type": "number"},
                                    "height": {"type": "number"}
                                },
                                "required": ["x", "y", "width", "height"],
                                "additionalProperties": false
                            },
                            "label": {"type": "string", "description": "Optional short pill label shown next to the highlight"},
                            "color": {"type": "string", "description": "Accent color: cyan (default), amber, red, green, violet, blue, or #RRGGBB"},
                            "ttl_ms": {"type": "integer", "description": "Auto-fade duration in milliseconds (1200..30000, default 6000)"}
                        },
                        "required": [],
                        "additionalProperties": false
                    }
                });
            }
            Self::OverlayCallout => {
                return json!({
                    "name": self.name(),
                    "description": "Draw a non-activating, click-through directional callout badge pointing to an on-screen element without covering it (never steals keyboard focus; no confirmation required). Accepts node_id, text_query, image_point:{x,y}, image_rect:{x,y,width,height}, or rect_norm.",
                    "input_schema": {
                        "type": "object",
                        "properties": {
                            "node_id": {"type": "integer", "description": "Node #id from the live ScreenIndex"},
                            "text_query": {"type": "string", "description": "Fuzzy visible text/control label to locate on screen if node_id is omitted"},
                            "image_point": {
                                "type": "object",
                                "description": "Pixel coordinates (x, y) inside the attached screenshot",
                                "properties": {
                                    "x": {"type": "number"},
                                    "y": {"type": "number"}
                                },
                                "required": ["x", "y"],
                                "additionalProperties": false
                            },
                            "image_rect": {
                                "type": "object",
                                "description": "Pixel rectangle (x, y, width, height) inside the attached screenshot",
                                "properties": {
                                    "x": {"type": "number"},
                                    "y": {"type": "number"},
                                    "width": {"type": "number"},
                                    "height": {"type": "number"}
                                },
                                "required": ["x", "y", "width", "height"],
                                "additionalProperties": false
                            },
                            "rect_norm": {
                                "type": "object",
                                "description": "Fallback normalized [0..1] top-left rectangle relative to active window",
                                "properties": {
                                    "x": {"type": "number"},
                                    "y": {"type": "number"},
                                    "width": {"type": "number"},
                                    "height": {"type": "number"}
                                },
                                "required": ["x", "y", "width", "height"],
                                "additionalProperties": false
                            },
                            "text": {"type": "string", "description": "Concise callout text to show in the floating pointer badge"},
                            "color": {"type": "string", "description": "Accent color: cyan (default), amber, red, green, violet, blue, or #RRGGBB"},
                            "ttl_ms": {"type": "integer", "description": "Auto-fade duration in milliseconds (1200..30000, default 6000)"}
                        },
                        "required": ["text"],
                        "additionalProperties": false
                    }
                });
            }
            Self::OverlayClear => {
                return json!({
                    "name": self.name(),
                    "description": "Immediately clear all active click-through screen highlights and callouts (no confirmation required).",
                    "input_schema": {
                        "type": "object",
                        "properties": {},
                        "required": [],
                        "additionalProperties": false
                    }
                });
            }
            Self::OverlaySteps => {
                return json!({
                    "name": self.name(),
                    "description": "Display a self-regrounding interactive multi-step walkthrough with numbered pins and a dimmed spotlight on screen (read-only overlay, no confirmation required). Advances automatically as the user clicks each target and locally re-grounds the next step after UI transitions.",
                    "input_schema": {
                        "type": "object",
                        "properties": {
                            "steps": {
                                "type": "array",
                                "minItems": 1,
                                "maxItems": 8,
                                "items": {
                                    "type": "object",
                                    "properties": {
                                        "instruction": {"type": "string", "description": "Short action instruction shown for this step"},
                                        "node_id": {"type": "integer", "description": "Optional node #id from live ScreenIndex"},
                                        "text_query": {"type": "string", "description": "Semantic UI label used to locate and re-ground this step after UI transitions"},
                                        "ax_role": {"type": "string", "description": "Optional role hint (button, input, menu, tab, link)"},
                                        "rect_norm": {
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
                                    "required": ["instruction"]
                                }
                            },
                            "color": {"type": "string", "description": "Accent color: cyan (default), amber, green, violet, blue, or #RRGGBB"}
                        },
                        "required": ["steps"],
                        "additionalProperties": false
                    }
                });
            }
            Self::UiActSequence => {
                return json!({
                    "name": self.name(),
                    "description": "Execute 1–6 atomic GUI steps in a single turn (click, double_click, drag, hover, scroll_at, hotkey via physical ANSI keycodes, type_text via RU/EN-safe pasteboard Cmd+V, ax_menu_invoke via native AXMenuBar in 20–40ms, wait_settled with <0.8% noise threshold). Includes Pre-Click Drift Guard, Local Effect Guard, action previews, and messaging-app safety.",
                    "input_schema": {
                        "type": "object",
                        "properties": {
                            "steps": {
                                "type": "array",
                                "minItems": 1,
                                "maxItems": 6,
                                "description": "Ordered list of atomic GUI steps",
                                "items": {
                                    "type": "object",
                                    "properties": {
                                        "op": {"type": "string", "enum": ["click", "double_click", "drag", "hover", "scroll_at", "hotkey", "type_text", "ax_menu_invoke", "wait_settled"]},
                                        "target": {"type": "object", "properties": {"node_id": {"type": "integer"}, "som_tag": {"type": "integer"}, "text_query": {"type": "string"}, "x": {"type": "number"}, "y": {"type": "number"}}},
                                        "from": {"type": "object", "properties": {"node_id": {"type": "integer"}, "som_tag": {"type": "integer"}, "text_query": {"type": "string"}, "x": {"type": "number"}, "y": {"type": "number"}}},
                                        "to": {"type": "object", "properties": {"node_id": {"type": "integer"}, "som_tag": {"type": "integer"}, "text_query": {"type": "string"}, "x": {"type": "number"}, "y": {"type": "number"}}},
                                        "duration_ms": {"type": "integer"},
                                        "delta_x": {"type": "integer"},
                                        "delta_y": {"type": "integer"},
                                        "keys": {"type": "string"},
                                        "text": {"type": "string"},
                                        "path": {"type": "array", "items": {"type": "string"}},
                                        "timeout_ms": {"type": "integer"}
                                    },
                                    "required": ["op"]
                                }
                            }
                        },
                        "required": ["steps"],
                        "additionalProperties": false
                    }
                });
            }
            Self::InspectRegion => {
                return json!({
                    "name": self.name(),
                    "description": "Return a sharp native 2x Retina crop of a normalized region inside the active window (with enlarged OCR-subtracted Set-of-Mark tags [1]..[24]) for near-100% accuracy on dense toolbars or tiny 16x16 icons (read-only, no confirmation required).",
                    "input_schema": {
                        "type": "object",
                        "properties": {
                            "rect_norm": {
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
                        "required": ["rect_norm"],
                        "additionalProperties": false
                    }
                });
            }
            Self::WaitAndAct => {
                return json!({
                    "name": self.name(),
                    "description": "Closed-loop local 30 FPS watcher (zero LLM polling): waits for pixel_change, text_appears, text_disappears, or control_enabled (default timeout 15000ms, max 60000ms) and immediately executes then_action (notify, overlay_highlight, activate_app, or click) in ~20–40ms on trigger.",
                    "input_schema": {
                        "type": "object",
                        "properties": {
                            "condition": {
                                "type": "object",
                                "description": "One of {\"type\":\"pixel_change\"}, {\"type\":\"text_appears\",\"text\":\"...\"}, {\"type\":\"text_disappears\",\"text\":\"...\"}, or {\"type\":\"control_enabled\",\"text_query\":\"...\"}"
                            },
                            "region_norm": {
                                "type": "array",
                                "items": {"type": "number"},
                                "minItems": 4,
                                "maxItems": 4,
                                "description": "Optional [x, y, width, height] normalized [0..1] region inside active window"
                            },
                            "timeout_ms": {"type": "integer", "description": "Timeout in ms (default 15000, max 60000)"},
                            "then_action": {
                                "type": "object",
                                "description": "Optional action on trigger: {\"type\":\"notify\"} (default), {\"type\":\"overlay_highlight\",\"label\":\"...\"}, {\"type\":\"activate_app\",\"app_name\":\"...\"}, or {\"type\":\"click\"}"
                            }
                        },
                        "required": ["condition"],
                        "additionalProperties": false
                    }
                });
            }
            Self::ScrollUntil => {
                return json!({
                    "name": self.name(),
                    "description": "High-speed local pipelined pixel-scroll + parallel 3-worker ANE OCR search: scrolls up/down until target_text appears (early-stopping on match), returns its screen bounding box, and optionally highlights it.",
                    "input_schema": {
                        "type": "object",
                        "properties": {
                            "app_name": {"type": "string", "description": "Optional app name to focus first"},
                            "target_text": {"type": "string", "description": "Case-insensitive text substring to find while scrolling"},
                            "direction": {"type": "string", "enum": ["up", "down"], "description": "Scroll direction (default 'down')"},
                            "max_pages": {"type": "integer", "description": "Maximum scroll pages (default 25, max 50)"},
                            "then_action": {
                                "type": "object",
                                "description": "Optional action on match: {\"type\":\"overlay_highlight\",\"label\":\"...\"} (default) or {\"type\":\"notify\"}"
                            }
                        },
                        "required": ["target_text"],
                        "additionalProperties": false
                    }
                });
            }
            Self::DragToValue => {
                return json!({
                    "name": self.name(),
                    "description": "Closed-loop local slider/scrubber drag: shows a 200ms trajectory preview and drags in calibrated steps reading live AXValue / adjacent OCR numeric readout until within tolerance of target_value.",
                    "input_schema": {
                        "type": "object",
                        "properties": {
                            "node_id": {"type": "integer", "description": "Slider/scrubber node #id from live ScreenIndex"},
                            "text_query": {"type": "string", "description": "Fallback text query to locate the slider/scrubber"},
                            "target_value": {"type": "number", "description": "Desired numeric target (e.g. 75 for 75%, 0.5 for 0.5)"},
                            "axis": {"type": "string", "enum": ["horizontal", "vertical"], "description": "Drag axis (default 'horizontal')"},
                            "max_steps": {"type": "integer", "description": "Max closed-loop steps (default 8, max 16)"}
                        },
                        "required": ["target_value"],
                        "additionalProperties": false
                    }
                });
            }
            Self::CaptureFilmstrip => {
                return json!({
                    "name": self.name(),
                    "description": "Capture a short temporal filmstrip (default 2000ms, max 4000ms, read-only) of animations, loading spinners, or video playback, selecting up to 4 highest-delta keyframes composited into a 2x2 JPEG contact sheet with burned-in timestamps.",
                    "input_schema": {
                        "type": "object",
                        "properties": {
                            "duration_ms": {"type": "integer", "description": "Capture window in ms (default 2000, range 400..=4000)"},
                            "max_frames": {"type": "integer", "description": "Number of keyframes (2..=4, default 4)"}
                        },
                        "required": [],
                        "additionalProperties": false
                    }
                });
            }
            Self::DesktopClick => {
                return json!({
                    "name": self.name(),
                    "description": "Click a target either by node_id from the live ScreenIndex OR by explicit (x, y) coordinates from the latest screenshot. In messaging apps, strictly restricted to left-sidebar chat rows / search bar and rejects clicks inside the message history or composer pane.",
                    "input_schema": {
                        "type": "object",
                        "properties": {
                            "node_id": {"type": "integer", "description": "Optional node #id from the live ScreenIndex"},
                            "x": {"type": "integer", "description": "Explicit screenshot X coordinate (required if node_id is omitted)"},
                            "y": {"type": "integer", "description": "Explicit screenshot Y coordinate (required if node_id is omitted)"}
                        },
                        "required": [],
                        "additionalProperties": false
                    }
                });
            }
            Self::GetWeather => {
                return json!({
                    "name": self.name(),
                    "description": "Fetch live current, 24-hour hourly, and 7-day daily weather via Open-Meteo and display an interactive weather card in the HUD. Omit location (or pass empty) to automatically use the user's configured, remembered, or current IP city.",
                    "input_schema": {
                        "type": "object",
                        "properties": {
                            "location": {
                                "type": "string",
                                "description": "Optional city or place name (e.g. Wrocław, Warsaw, San Francisco). Omit when the user did not name a city."
                            }
                        },
                        "required": [],
                        "additionalProperties": false
                    }
                });
            }
            Self::CaptureScreen => {
                return json!({
                    "name": self.name(),
                    "description": "Capture the user's active application window (default 'front_window') or the full main display ('full_screen'), excluding Chief's own HUD, and return the screenshot alongside active app/window/URL context. Use this whenever the user asks an implicitly visual question about what they are currently looking at (e.g. 'is this price fair?', 'where should I click?', 'what does this error mean?') and no screenshot is already attached.",
                    "input_schema": {
                        "type": "object",
                        "properties": {
                            "target": {
                                "type": "string",
                                "enum": ["front_window", "full_screen"],
                                "description": "Capture only the frontmost non-Chief window (default 'front_window') or the full primary screen ('full_screen')"
                            },
                            "reason": {
                                "type": "string",
                                "description": "Optional brief reason for capturing the screen"
                            }
                        },
                        "required": [],
                        "additionalProperties": false
                    }
                });
            }
            Self::DesktopScroll => {
                return json!({
                    "name": self.name(),
                    "description": "Scroll the active window vertically in smooth chunked increments (read/navigation action, no confirmation required). Automatically targets the frontmost window's main content/message pane center when x and y are omitted.",
                    "input_schema": {
                        "type": "object",
                        "properties": {
                            "lines": {"type": "integer", "description": "Positive down, negative up (-150..=150; use larger steps like -60..-100 for reading chat history)"},
                            "x": {"type": "integer", "description": "Optional target X coordinate (defaults to frontmost window content pane center)"},
                            "y": {"type": "integer", "description": "Optional target Y coordinate (defaults to frontmost window content pane center)"}
                        },
                        "required": ["lines"],
                        "additionalProperties": false
                    }
                });
            }
            Self::ShowCard => return cards::tool_definition(),
            _ => {}
        }
        const URL: [(&str, &str, &str); 1] = [("url", "string", "Absolute HTTP or HTTPS URL")];
        const TAB: (&str, &str, &str) = ("tab_id", "string", "Tab ID from browser_list_tabs");
        const XY: [(&str, &str, &str); 2] = [
            (
                "x",
                "integer",
                "X pixel coordinate in the latest screenshot (1280x800 from see_screen, or the reported WxH size from front_window / capture_window / borrow_focus_read)",
            ),
            (
                "y",
                "integer",
                "Y pixel coordinate in the latest screenshot, from the top",
            ),
        ];
        let (description, fields): (&str, &[(&str, &str, &str)]) = match self {
            Self::OpenUrl => ("Open a URL in the default browser", &URL),
            Self::OpenApp => unreachable!(),
            Self::ClipboardRead => ("Read clipboard text with the user's approval", &[]),
            Self::ClipboardWrite => (
                "Replace the contents of the system clipboard",
                &[("text", "string", "Text to copy")],
            ),
            Self::BrowserList => ("List Chrome tabs on the local debugging connection", &[]),
            Self::BrowserOpen => ("Open a URL in a new Chrome tab", &URL),
            Self::BrowserInspect => (
                "Read a Chrome tab's visible text and listed controls",
                &[TAB],
            ),
            Self::BrowserClick => (
                "Click a named, visible browser control returned by browser_inspect",
                &[
                    TAB,
                    ("page_url", "string", "Exact URL from browser_inspect"),
                    (
                        "selector",
                        "string",
                        "Exact selector returned for the control",
                    ),
                    (
                        "label",
                        "string",
                        "Exact nonempty control label from browser_inspect",
                    ),
                ],
            ),
            Self::InspectImages => unreachable!(),
            Self::SeeScreen => (
                "Capture the primary display for the user's screen request",
                &[],
            ),
            Self::DesktopClick => unreachable!(),
            Self::DesktopDoubleClick => (
                "Double-click a location in the latest screen image after confirmation",
                &XY,
            ),
            Self::DesktopText => (
                "Type text into the current desktop control (requires confirmation except when typing the matching single-line target_chat immediately after clicking a messaging app's top-left sidebar Search bar; never presses Return automatically)",
                &[("text", "string", "Text to type")],
            ),
            Self::DesktopKeys => (
                "Press a desktop keyboard shortcut (read/navigation keys like PageUp, PageDown, Up, Down, Escape, Cmd+K, Cmd+F run immediately; mutating keys like Return or Cmd+W require confirmation)",
                &[("keys", "string", "For example PageUp, PageDown, Cmd+K, Cmd+F, or Escape")],
            ),
            Self::DesktopScroll => unreachable!(),
            Self::LoadPlaybook => (
                "Load the full markdown steps of a saved playbook from ~/.chief/playbooks/",
                &[("name", "string", "Exact playbook name from the saved playbooks index")],
            ),
            Self::GetCalendarEvents => (
                "Read macOS Calendar events in a date range (read-only), including locations and notes",
                &[
                    (
                        "from",
                        "string",
                        "Start bound: ISO-8601 date (YYYY-MM-DD), RFC3339 timestamp, or today/tomorrow",
                    ),
                    (
                        "to",
                        "string",
                        "End bound: ISO-8601 date (YYYY-MM-DD), RFC3339 timestamp, or today/tomorrow",
                    ),
                ],
            ),
            Self::ListWindows => (
                "List running visible macOS application windows (app_name, pid, window_id, title, is_frontmost) without changing focus",
                &[],
            ),
            Self::CaptureWindow => (
                "Capture only a target app's window silently in the background (even if behind other windows) and return it as an image",
                &[("app_name", "string", "Running app name from list_windows")],
            ),
            Self::ProposeMemory
            | Self::SavePlaybook
            | Self::RunScript
            | Self::SaveTool
            | Self::GetReminders
            | Self::InspectAppUi
            | Self::AxAction
            | Self::BorrowFocusRead
            | Self::ScanScrollOcr
            | Self::SaveTextFile
            | Self::GetWeather
            | Self::CaptureScreen
            | Self::OverlayHighlight
            | Self::OverlayCallout
            | Self::OverlaySteps
            | Self::OverlayClear
            | Self::UiActSequence
            | Self::InspectRegion
            | Self::WaitAndAct
            | Self::ScrollUntil
            | Self::DragToValue
            | Self::CaptureFilmstrip
            | Self::ShowCard => unreachable!(),
            Self::Escalate => (
                "Switch this turn to Sonnet for complex multi-step reasoning",
                &[],
            ),
        };
        schema(self.name(), description, fields)
    }

    fn prepare(&self, input: &Value) -> Result<Prepared> {
        let text = |key: &str, max: usize| -> Result<String> {
            let value = input[key]
                .as_str()
                .filter(|value| !value.trim().is_empty() && value.len() <= max)
                .with_context(|| format!("Missing or invalid {key}"))?;
            Ok(value.to_owned())
        };
        let approved = |operation, summary| Prepared {
            operation,
            approval: Some(Approval {
                summary,
                detail: None,
                section: None,
            }),
        };
        let read = |operation| Prepared {
            operation,
            approval: None,
        };

        Ok(match self {
            Self::OpenUrl | Self::BrowserOpen => {
                let url = shell::web_url(&text("url", 2048)?)?;
                let summary = format!("Open {url}");
                let op = if matches!(self, Self::BrowserOpen) {
                    Operation::BrowserOpen(url)
                } else {
                    Operation::OpenUrl(url)
                };
                approved(op, summary)
            }
            Self::OpenApp => {
                let name = text("name", 120)?;
                if name.starts_with('-')
                    || name.trim() != name
                    || name.contains(['/', '\\', '\n', '\r', '\0'])
                {
                    bail!("Provide an installed app name");
                }
                let background = match input.get("background") {
                    None | Some(Value::Null) => true,
                    Some(v) => v.as_bool().context("background must be a boolean")?,
                };
                // Launching, unhiding, or focusing an app window is a read/navigation action.
                read(Operation::OpenApp { name, background })
            }
            Self::ClipboardRead => approved(
                Operation::ReadClipboard,
                "Share clipboard text with Claude".into(),
            ),
            Self::ClipboardWrite | Self::DesktopText => {
                let value = text("text", 2048)?;
                if value.contains('\0') {
                    bail!("Text cannot contain a NUL character");
                }
                if matches!(self, Self::ClipboardWrite) {
                    let summary = format!("Replace clipboard text with “{value}”");
                    approved(Operation::WriteClipboard(value), summary)
                } else {
                    let summary = format!("Type “{value}” into the active desktop control");
                    approved(Operation::Desktop(gui::Action::Text(value)), summary)
                }
            }
            Self::BrowserList => read(Operation::BrowserList),
            Self::BrowserInspect => read(Operation::BrowserInspect(text("tab_id", 128)?)),
            Self::BrowserClick => {
                let tab = text("tab_id", 128)?;
                let page = shell::web_url(&text("page_url", 2048)?)?;
                let selector = text("selector", 1024)?;
                let label = text("label", 800)?;
                let summary = format!("Click “{label}” on {page}");
                approved(
                    Operation::BrowserClick {
                        tab,
                        page,
                        selector,
                        label,
                    },
                    summary,
                )
            }
            Self::SeeScreen => read(Operation::SeeScreen),
            Self::CaptureScreen => {
                let target_raw = match input.get("target") {
                    None | Some(Value::Null) => None,
                    Some(v) => Some(v.as_str().context("target must be a string")?),
                };
                if let Some(reason) = input.get("reason").and_then(Value::as_str) {
                    if reason.len() > 240 || reason.contains('\0') {
                        bail!("reason must be a short string");
                    }
                }
                let target = screen::ScreenTarget::parse(target_raw)?;
                read(Operation::CaptureScreen { target })
            }
            Self::InspectImages => read(Operation::InspectImages(images::paths(&input["paths"])?)),
            Self::DesktopClick | Self::DesktopDoubleClick => {
                let double = matches!(self, Self::DesktopDoubleClick);
                if let Some(node_id) = input.get("node_id").and_then(Value::as_u64) {
                    let id = usize::try_from(node_id)
                        .ok()
                        .filter(|n| *n >= 1 && *n <= screen_index::MAX_INDEX_NODES)
                        .context("Invalid node_id")?;
                    let verb = if double { "Double click" } else { "Click" };
                    return Ok(approved(
                        Operation::DesktopNodeClick { node_id: id, double },
                        format!("{verb} node #{id} on the desktop"),
                    ));
                }
                let max_edge = u64::from(screen::MAX_SCREEN_VISION_EDGE);
                let x = input["x"]
                    .as_u64()
                    .filter(|x| *x < max_edge)
                    .context("Invalid screen X")? as u32;
                let y = input["y"]
                    .as_u64()
                    .filter(|y| *y < max_edge)
                    .context("Invalid screen Y")? as u32;
                let double = matches!(self, Self::DesktopDoubleClick);
                let verb = if double { "Double click" } else { "Click" };
                approved(
                    Operation::Desktop(gui::Action::Click { x, y, double }),
                    format!("{verb} at {x}, {y} on the desktop"),
                )
            }
            Self::OverlayHighlight => {
                let node_id = parse_opt_node_id(input)?;
                let text_query = parse_opt_short_string(input, "text_query", 200)?;
                let image_point = parse_opt_image_point(input)?;
                let image_rect = parse_opt_image_rect(input)?;
                let rect_norm = parse_opt_rect_norm(input)?;
                if node_id.is_none()
                    && text_query.is_none()
                    && image_point.is_none()
                    && image_rect.is_none()
                    && rect_norm.is_none()
                {
                    bail!("overlay_highlight requires at least one of node_id, text_query, image_point, image_rect, or rect_norm");
                }
                let label = parse_opt_short_string(input, "label", 120)?;
                let color = parse_opt_short_string(input, "color", 24)?;
                let ttl_ms = input.get("ttl_ms").and_then(Value::as_u64);
                read(Operation::OverlayHighlight(OverlayHighlightRequest {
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
            Self::OverlayCallout => {
                let node_id = parse_opt_node_id(input)?;
                let text_query = parse_opt_short_string(input, "text_query", 200)?;
                let image_point = parse_opt_image_point(input)?;
                let image_rect = parse_opt_image_rect(input)?;
                let rect_norm = parse_opt_rect_norm(input)?;
                if node_id.is_none()
                    && text_query.is_none()
                    && image_point.is_none()
                    && image_rect.is_none()
                    && rect_norm.is_none()
                {
                    bail!("overlay_callout requires at least one of node_id, text_query, image_point, image_rect, or rect_norm");
                }
                let callout_text = text("text", 240)?;
                let color = parse_opt_short_string(input, "color", 24)?;
                let ttl_ms = input.get("ttl_ms").and_then(Value::as_u64);
                read(Operation::OverlayCallout(OverlayCalloutRequest {
                    node_id,
                    text_query,
                    image_point,
                    image_rect,
                    rect_norm,
                    text: callout_text,
                    color,
                    ttl_ms,
                }))
            }
            Self::OverlayClear => read(Operation::OverlayClear),
            Self::OverlaySteps => {
                let raw_steps = input
                    .get("steps")
                    .context("overlay_steps requires a steps array")?;
                let steps: Vec<crate::os::overlay::CoachStepSpec> =
                    serde_json::from_value(raw_steps.clone())
                        .context("Invalid overlay_steps payload")?;
                if steps.is_empty() || steps.len() > 8 {
                    bail!("overlay_steps requires between 1 and 8 steps");
                }
                let color = parse_opt_short_string(input, "color", 32)?;
                read(Operation::OverlaySteps { steps, color })
            }
            Self::WaitAndAct => {
                let condition: closed_loop::WaitCondition = serde_json::from_value(
                    input
                        .get("condition")
                        .cloned()
                        .context("wait_and_act requires condition")?,
                )
                .context("Invalid wait_and_act condition")?;
                let region_norm = match input.get("region_norm") {
                    None | Some(Value::Null) => None,
                    Some(v) => Some(
                        serde_json::from_value::<[f64; 4]>(v.clone())
                            .context("region_norm must be [x, y, width, height]")?,
                    ),
                };
                let timeout_ms = input
                    .get("timeout_ms")
                    .and_then(Value::as_u64)
                    .unwrap_or(closed_loop::DEFAULT_WAIT_TIMEOUT_MS)
                    .clamp(500, closed_loop::MAX_WAIT_TIMEOUT_MS);
                let then_action: closed_loop::ThenAction = match input.get("then_action") {
                    None | Some(Value::Null) => closed_loop::ThenAction::Notify,
                    Some(v) => serde_json::from_value(v.clone())
                        .context("Invalid wait_and_act then_action")?,
                };
                let requires_confirm = matches!(then_action, closed_loop::ThenAction::Click);
                let op = Operation::WaitAndAct(closed_loop::WaitAndActRequest {
                    condition,
                    region_norm,
                    timeout_ms,
                    then_action,
                });
                if requires_confirm {
                    approved(
                        op,
                        "Wait for UI condition and click the matched target".to_owned(),
                    )
                } else {
                    read(op)
                }
            }
            Self::ScrollUntil => {
                let app_name = parse_opt_short_string(input, "app_name", 120)?;
                let target_text = text("target_text", 120)?;
                let direction = match input.get("direction").and_then(Value::as_str) {
                    Some("up") => app_ui::ScrollDirection::Up,
                    _ => app_ui::ScrollDirection::Down,
                };
                let max_pages = input
                    .get("max_pages")
                    .and_then(Value::as_u64)
                    .map(|n| n as usize)
                    .unwrap_or(closed_loop::DEFAULT_SCROLL_UNTIL_MAX_PAGES)
                    .clamp(1, closed_loop::MAX_SCROLL_UNTIL_PAGES);
                let then_action: closed_loop::ThenAction = match input.get("then_action") {
                    None | Some(Value::Null) => closed_loop::ThenAction::OverlayHighlight {
                        label: Some(target_text.clone()),
                    },
                    Some(v) => serde_json::from_value(v.clone())
                        .context("Invalid scroll_until then_action")?,
                };
                let requires_confirm = matches!(then_action, closed_loop::ThenAction::Click);
                let op = Operation::ScrollUntil(closed_loop::ScrollUntilRequest {
                    app_name,
                    target_text,
                    direction,
                    max_pages,
                    then_action,
                });
                if requires_confirm {
                    approved(
                        op,
                        "Scroll until target text appears and click it".to_owned(),
                    )
                } else {
                    read(op)
                }
            }
            Self::DragToValue => {
                let node_id = parse_opt_node_id(input)?;
                let text_query = parse_opt_short_string(input, "text_query", 120)?;
                if node_id.is_none() && text_query.is_none() {
                    bail!("drag_to_value requires node_id or text_query");
                }
                let target_value = input
                    .get("target_value")
                    .and_then(Value::as_f64)
                    .filter(|v| v.is_finite())
                    .context("drag_to_value requires finite numeric target_value")?;
                let axis = match input.get("axis").and_then(Value::as_str) {
                    Some("vertical") => closed_loop::DragAxis::Vertical,
                    _ => closed_loop::DragAxis::Horizontal,
                };
                let max_steps = input
                    .get("max_steps")
                    .and_then(Value::as_u64)
                    .map(|n| n as usize)
                    .unwrap_or(closed_loop::DEFAULT_DRAG_MAX_STEPS)
                    .clamp(1, closed_loop::MAX_DRAG_STEPS);
                approved(
                    Operation::DragToValue(closed_loop::DragToValueRequest {
                        node_id,
                        text_query,
                        target_value,
                        axis,
                        max_steps,
                    }),
                    format!("Drag slider/scrubber to value {target_value}"),
                )
            }
            Self::CaptureFilmstrip => {
                let duration_ms = input
                    .get("duration_ms")
                    .and_then(Value::as_u64)
                    .unwrap_or(closed_loop::DEFAULT_FILMSTRIP_DURATION_MS)
                    .clamp(400, closed_loop::MAX_FILMSTRIP_DURATION_MS);
                let max_frames = input
                    .get("max_frames")
                    .and_then(Value::as_u64)
                    .map(|n| n as usize)
                    .unwrap_or(closed_loop::DEFAULT_FILMSTRIP_FRAMES)
                    .clamp(2, 4);
                read(Operation::CaptureFilmstrip(
                    closed_loop::CaptureFilmstripRequest {
                        duration_ms,
                        max_frames,
                    },
                ))
            }
            Self::DesktopKeys => {
                let raw = text("keys", 40)?;
                let action = gui::key_combo(&raw)?;
                if gui::is_read_navigation_key_combo(&raw) {
                    read(Operation::Desktop(action))
                } else {
                    approved(
                        Operation::Desktop(action),
                        format!("Press {raw} in the active app"),
                    )
                }
            }
            Self::DesktopScroll => {
                let lines = input["lines"]
                    .as_i64()
                    .filter(|n| (-150..=150).contains(n) && *n != 0)
                    .context("Scroll must be between 1 and 150 lines in either direction")?
                    as i32;
                let parse_coord = |key: &str| -> Result<Option<i32>> {
                    match input.get(key) {
                        None | Some(Value::Null) => Ok(None),
                        Some(v) => {
                            let n = v
                                .as_i64()
                                .filter(|n| (0..=16_384).contains(n))
                                .with_context(|| format!("Invalid scroll coordinate {key}"))?;
                            Ok(Some(n as i32))
                        }
                    }
                };
                let x = parse_coord("x")?;
                let y = parse_coord("y")?;
                if x.is_some() != y.is_some() {
                    bail!("Provide both x and y when specifying scroll target coordinates");
                }
                read(Operation::Desktop(gui::Action::Scroll { lines, x, y }))
            }
            Self::ProposeMemory => {
                let edit: MemoryEdit =
                    serde_json::from_value(input.clone()).context("Invalid memory update request")?;
                let proposal = memory::propose_memory(edit)?;
                let summary = proposal.summary.clone();
                let preview = proposal.preview.clone();
                Prepared {
                    operation: Operation::ProposeMemory(proposal),
                    approval: Some(Approval {
                        summary,
                        detail: Some(preview),
                        section: None,
                    }),
                }
            }
            Self::LoadPlaybook => {
                let name = text("name", 64)?;
                memory::slug(&name)?;
                read(Operation::LoadPlaybook(name))
            }
            Self::SavePlaybook => {
                let edit: PlaybookEdit =
                    serde_json::from_value(input.clone()).context("Invalid playbook request")?;
                let proposal = memory::propose_playbook(edit)?;
                let summary = proposal.summary.clone();
                let preview = proposal.preview.clone();
                Prepared {
                    operation: Operation::SavePlaybook(proposal),
                    approval: Some(Approval {
                        summary,
                        detail: None,
                        section: Some(Section {
                            label: "View playbook".into(),
                            body: preview,
                            format: SectionFormat::Text,
                        }),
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
            Self::SaveTool => {
                let save: code::SaveTool =
                    serde_json::from_value(input.clone()).context("Invalid save_tool request")?;
                save.validate(Builtin::reserved_names())?;
                let approval = save.approval();
                Prepared {
                    operation: Operation::SaveTool(save),
                    approval: Some(approval),
                }
            }
            Self::GetCalendarEvents => {
                let from_raw = text("from", 64)?;
                let to_raw = text("to", 64)?;
                let (from, to) = calendar::parse_range(&from_raw, &to_raw)?;
                read(Operation::CalendarEvents { from, to })
            }
            Self::GetReminders => {
                let include_completed = match input.get("include_completed") {
                    None | Some(Value::Null) => false,
                    Some(v) => v
                        .as_bool()
                        .context("include_completed must be a boolean")?,
                };
                read(Operation::Reminders { include_completed })
            }
            Self::ListWindows => read(Operation::ListWindows),
            Self::InspectAppUi => {
                let app_name = text("app_name", 120)?;
                let max_nodes = match input.get("max_nodes") {
                    None | Some(Value::Null) => None,
                    Some(v) => Some(
                        v.as_u64()
                            .filter(|n| (1..=500).contains(n))
                            .context("max_nodes must be a positive integer")?
                            as usize,
                    ),
                };
                read(Operation::InspectAppUi {
                    app_name,
                    max_nodes,
                })
            }
            Self::AxAction => {
                use crate::os::ax::{is_destructive_ax_element, AppAutomation, AxActionKind};
                let app_name = text("app_name", 120)?;
                let element_id = input["element_id"]
                    .as_u64()
                    .filter(|n| *n >= 1 && *n <= 500)
                    .context("Missing or invalid element_id")?
                    as usize;
                let action: AxActionKind =
                    serde_json::from_value(input["action"].clone()).context("Invalid AX action")?;
                let value = match input.get("value") {
                    None | Some(Value::Null) => None,
                    Some(v) => {
                        let s = v.as_str().context("AX value must be text")?;
                        if s.len() > 2048 || s.contains('\0') {
                            bail!("AX value exceeds 2048 bytes or contains NUL");
                        }
                        Some(s.to_owned())
                    }
                };
                if matches!(action, AxActionKind::SetValue) && value.is_none() {
                    bail!("Provide a text value when action is set_value");
                }
                let confirm_summary = match input.get("confirm_summary") {
                    None | Some(Value::Null) => None,
                    Some(v) => {
                        let s = v.as_str().context("confirm_summary must be text")?.trim();
                        if s.len() > 240 || s.contains(['\n', '\r', '\0']) {
                            bail!("confirm_summary must be a short single line");
                        }
                        (!s.is_empty()).then(|| s.to_owned())
                    }
                };
                let approval = crate::os::current()
                    .cached_node(&app_name, element_id)
                    .filter(|node| is_destructive_ax_element(node, action))
                    .map(|node| Approval {
                        summary: confirm_summary.unwrap_or_else(|| {
                            format!(
                                "Trigger “{}” in {}",
                                if node.label.is_empty() {
                                    format!("#{}", node.id)
                                } else {
                                    node.label
                                },
                                app_name
                            )
                        }),
                        detail: value.clone(),
                        section: None,
                    });
                Prepared {
                    operation: Operation::AxAction {
                        app_name,
                        element_id,
                        action,
                        value,
                    },
                    approval,
                }
            }
            Self::CaptureWindow => read(Operation::CaptureWindow(text("app_name", 120)?)),
            Self::BorrowFocusRead => {
                let app_name = text("app_name", 120)?;
                let target_chat = match input.get("target_chat") {
                    None | Some(Value::Null) => None,
                    Some(v) => {
                        let s = v.as_str().context("target_chat must be a string")?.trim();
                        if s.len() > 200 || s.contains(['\n', '\r', '\0']) {
                            bail!("target_chat must be a short single line");
                        }
                        (!s.is_empty()).then(|| s.to_owned())
                    }
                };
                let shortcut = match input.get("shortcut") {
                    None | Some(Value::Null) => None,
                    Some(v) => {
                        let s = v.as_str().context("shortcut must be a string")?;
                        if s.trim().is_empty() {
                            None
                        } else {
                            Some(app_ui::validate_read_shortcut(s)?)
                        }
                    }
                };
                let query = match input.get("query") {
                    None | Some(Value::Null) => None,
                    Some(v) => {
                        let s = v.as_str().context("query must be a string")?;
                        if s.len() > 240 || s.contains(['\n', '\r', '\0']) {
                            bail!("Search query must be a short single line");
                        }
                        (!s.trim().is_empty()).then(|| s.to_owned())
                    }
                };
                let press_enter = input
                    .get("press_enter")
                    .and_then(Value::as_bool)
                    .unwrap_or(true);
                let scroll_direction = match input.get("scroll_direction") {
                    None | Some(Value::Null) => None,
                    Some(v) => {
                        let s = v.as_str().context("scroll_direction must be a string")?;
                        if s.trim().is_empty() {
                            None
                        } else {
                            Some(app_ui::ScrollDirection::parse(s)?)
                        }
                    }
                };
                let scroll_steps = match input.get("scroll_steps") {
                    None | Some(Value::Null) => {
                        if scroll_direction.is_some() {
                            app_ui::DEFAULT_SCROLL_STEPS
                        } else {
                            0
                        }
                    }
                    Some(v) => v
                        .as_u64()
                        .filter(|n| (1..=(app_ui::MAX_SCROLL_STEPS as u64)).contains(n))
                        .context("scroll_steps must be between 1 and 6")?
                        as usize,
                };
                let keep_focus = match input.get("keep_focus") {
                    None | Some(Value::Null) => false,
                    Some(v) => v.as_bool().context("keep_focus must be a boolean")?,
                };
                let reset_to_bottom = match input.get("reset_to_bottom") {
                    None | Some(Value::Null) => false,
                    Some(v) => v.as_bool().context("reset_to_bottom must be a boolean")?,
                };
                if let Some(v) = input.get("user_requested_app").filter(|v| !v.is_null()) {
                    let _ = v
                        .as_bool()
                        .context("user_requested_app must be a boolean")?;
                }
                read(Operation::BorrowFocusRead(app_ui::BorrowFocusRequest {
                    app_name,
                    target_chat,
                    shortcut,
                    query,
                    press_enter,
                    scroll_direction,
                    scroll_steps,
                    keep_focus,
                    reset_to_bottom,
                    skip_redundant_chat_switch: false,
                    is_continuation_scroll: false,
                }))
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
                let target_chat = match input.get("target_chat") {
                    None | Some(Value::Null) => None,
                    Some(v) => {
                        let s = v.as_str().context("target_chat must be a string")?.trim();
                        if s.len() > 200 || s.contains(['\n', '\r', '\0']) {
                            bail!("target_chat must be a short single line");
                        }
                        (!s.is_empty()).then(|| s.to_owned())
                    }
                };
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
                let reset_to_bottom = match input.get("reset_to_bottom") {
                    None | Some(Value::Null) => false,
                    Some(v) => v
                        .as_bool()
                        .context("reset_to_bottom must be a boolean")?,
                };
                let stop_before_date = match input.get("stop_before_date") {
                    None | Some(Value::Null) => None,
                    Some(v) => {
                        let s = v
                            .as_str()
                            .context("stop_before_date must be a string")?
                            .trim();
                        if s.len() > 64 || s.contains(['\n', '\r', '\0']) {
                            bail!("stop_before_date must be a short single-line date string");
                        }
                        (!s.is_empty()).then(|| s.to_owned())
                    }
                };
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
                let path = validate_output_text_path(&raw_path, &home)?;
                let content = input["content"]
                    .as_str()
                    .filter(|s| !s.is_empty() && s.len() <= 256 * 1024 && !s.contains('\0'))
                    .context("content must be non-empty UTF-8 text under 256 KB")?
                    .to_owned();
                let append = match input.get("append") {
                    None | Some(Value::Null) => false,
                    Some(v) => v.as_bool().context("append must be a boolean")?,
                };
                let verb = if append { "Append to" } else { "Save" };
                let summary = format!("{verb} {}", path.display());
                let preview: String = content.chars().take(1200).collect();
                Prepared {
                    operation: Operation::SaveTextFile {
                        path,
                        content,
                        append,
                    },
                    approval: Some(Approval {
                        summary,
                        detail: None,
                        section: Some(Section {
                            label: "View file content".into(),
                            body: preview,
                            format: SectionFormat::Text,
                        }),
                    }),
                }
            }
            Self::GetWeather => {
                let location = match input.get("location") {
                    None | Some(Value::Null) => None,
                    Some(v) => {
                        let s = v.as_str().context("location must be a string")?.trim();
                        if s.len() > 120 || s.contains(['\n', '\r', '\0']) {
                            bail!("Invalid weather location");
                        }
                        (!s.is_empty()).then(|| s.to_owned())
                    }
                };
                read(Operation::GetWeather(location))
            }
            Self::ShowCard => read(Operation::ShowCard(Box::new(cards::parse_and_validate(
                input,
            )?))),
            Self::UiActSequence => {
                let raw_steps = input
                    .get("steps")
                    .context("ui_act_sequence requires a steps array")?;
                let steps: Vec<sequence::UiStep> = serde_json::from_value(raw_steps.clone())
                    .context("Invalid ui_act_sequence steps payload")?;
                if steps.is_empty() || steps.len() > sequence::MAX_SEQUENCE_STEPS {
                    bail!(
                        "ui_act_sequence requires between 1 and {} steps",
                        sequence::MAX_SEQUENCE_STEPS
                    );
                }
                // Approval classification is refined in Registry::prepare() with session ScreenIndex.
                approved(
                    Operation::UiActSequence(steps),
                    "Execute batched GUI sequence".into(),
                )
            }
            Self::InspectRegion => {
                let rect_norm = parse_opt_rect_norm(input)?
                    .context("inspect_region requires a valid rect_norm {x, y, width, height}")?;
                read(Operation::InspectRegion(rect_norm))
            }
            Self::Escalate => read(Operation::Escalate),
        })
    }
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
    // Fallback empty display-level index so `image_point`/`rect_norm` annotations still work.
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
        open_windows: Vec::new(),
    })
}

pub async fn execute_overlay_highlight(
    req: OverlayHighlightRequest,
    app: &tauri::AppHandle,
    session: &mut ToolSession,
) -> Result<Output> {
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
                "Could not resolve highlight target (node_id={:?}, text_query={:?}, image_point={:?}, image_rect={:?}) on current screen ({} nodes indexed)",
                req.node_id,
                req.text_query,
                req.image_point,
                req.image_rect,
                idx.nodes.len()
            )
        })?;
    let label = req.label.or_else(|| target.matched_text.clone());
    let id = crate::os::overlay::show_highlight(
        app,
        target.rect,
        target.display,
        label.clone(),
        req.color.as_deref(),
        req.ttl_ms,
    )?;
    // Auto-learn icon-only visual targets resolved via Cloud Vision (`image_point` / `image_rect`)
    // into `~/.chief/icon_cache.json` using Apple Neural Engine `VNFeaturePrint` (non-blocking).
    if req.image_point.is_some() || req.image_rect.is_some() {
        if let Some(frame) = session.ephemeral_ram_frame().cloned() {
            let pid = idx.pid;
            let win_rect = idx.window_rect;
            let url_host = icon_cache::extract_url_host(idx.active_url.as_deref());
            let resolved_rect = target.rect;
            let mut aliases = Vec::new();
            if let Some(ref l) = label {
                aliases.push(l.clone());
            }
            if let Some(ref q) = req.text_query {
                aliases.push(q.clone());
            }
            if !aliases.is_empty() && pid > 0 {
                tauri::async_runtime::spawn_blocking(move || {
                    if let Some(bid) = crate::os::ax::bundle_id_for_pid(pid) {
                        let _ = icon_cache::learn_icon_from_frame(
                            &frame,
                            win_rect,
                            &bid,
                            &url_host,
                            aliases,
                            resolved_rect,
                        );
                    }
                });
            }
        }
    }
    Ok(Output::text(format!(
        "Displayed click-through highlight {id} on screen{}. Give a brief 1–2 sentence answer without reading pixel coordinates aloud.",
        label
            .as_deref()
            .map(|l| format!(" labeled “{l}”"))
            .unwrap_or_default()
    )))
}

pub async fn execute_overlay_callout(
    req: OverlayCalloutRequest,
    app: &tauri::AppHandle,
    session: &mut ToolSession,
) -> Result<Output> {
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
                "Could not resolve callout target (node_id={:?}, text_query={:?}, image_point={:?}, image_rect={:?}) on current screen ({} nodes indexed)",
                req.node_id,
                req.text_query,
                req.image_point,
                req.image_rect,
                idx.nodes.len()
            )
        })?;
    let id = crate::os::overlay::show_callout(
        app,
        target.rect,
        target.display,
        req.text.clone(),
        req.color.as_deref(),
        req.ttl_ms,
    )?;
    if req.image_point.is_some() || req.image_rect.is_some() {
        if let Some(frame) = session.ephemeral_ram_frame().cloned() {
            let pid = idx.pid;
            let win_rect = idx.window_rect;
            let url_host = icon_cache::extract_url_host(idx.active_url.as_deref());
            let resolved_rect = target.rect;
            let mut aliases = Vec::new();
            if let Some(ref q) = req.text_query {
                aliases.push(q.clone());
            }
            if aliases.is_empty() && req.text.chars().count() <= 40 {
                aliases.push(req.text.clone());
            }
            if !aliases.is_empty() && pid > 0 {
                tauri::async_runtime::spawn_blocking(move || {
                    if let Some(bid) = crate::os::ax::bundle_id_for_pid(pid) {
                        let _ = icon_cache::learn_icon_from_frame(
                            &frame,
                            win_rect,
                            &bid,
                            &url_host,
                            aliases,
                            resolved_rect,
                        );
                    }
                });
            }
        }
    }
    Ok(Output::text(format!(
        "Displayed click-through callout {id} on screen: “{}”. Give a brief 1–2 sentence answer without reading pixel coordinates aloud.",
        req.text
    )))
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

fn parse_opt_rect_norm(input: &Value) -> Result<Option<crate::os::coords::NormalizedTopLeftRect>> {
    match input.get("rect_norm") {
        None | Some(Value::Null) => Ok(None),
        Some(v) => {
            let obj = v.as_object().context("rect_norm must be an object")?;
            let f = |k: &str| -> Result<f64> {
                let n = obj
                    .get(k)
                    .and_then(Value::as_f64)
                    .filter(|n| n.is_finite() && *n >= 0.0 && *n <= 1.0)
                    .with_context(|| format!("rect_norm.{k} must be in 0.0..=1.0"))?;
                Ok(n)
            };
            let x = f("x")?;
            let y = f("y")?;
            let width = f("width")?;
            let height = f("height")?;
            if width <= 0.0 || height <= 0.0 {
                bail!("rect_norm width and height must be > 0");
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

    #[test]
    fn confirmation_gating_matches_phase5_spec() {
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
        let approval = run_prep.approval.expect("run_script must require confirm");
        assert!(approval.summary.contains("Print hi"));
        assert!(approval.section.is_some());

        let save_prep = registry
            .prepare(
                "save_tool",
                &json!({
                    "name": "ping_check",
                    "description": "Echo a greeting",
                    "parameters_schema": {
                        "type": "object",
                        "properties": {"who": {"type": "string", "description": "Name"}},
                        "required": ["who"],
                        "additionalProperties": false
                    },
                    "interpreter": "sh",
                    "code": "echo ok",
                    "needs_confirm": false
                }),
                &mut session,
            )
            .unwrap();
        assert!(save_prep.approval.is_some());

        let pb_save = registry
            .prepare(
                "save_playbook",
                &json!({
                    "name": "morning-brief",
                    "trigger": "when asked for morning prep",
                    "steps": ["Check calendar events", "Check reminders"]
                }),
                &mut session,
            )
            .unwrap();
        assert!(pb_save.approval.is_some());

        // Read-only tools must not require confirmation
        let pb_load = registry
            .prepare("load_playbook", &json!({"name": "morning-brief"}), &mut session)
            .unwrap();
        assert!(pb_load.approval.is_none());

        let cal = registry
            .prepare(
                "get_calendar_events",
                &json!({"from": "2026-12-14", "to": "2026-12-15"}),
                &mut session,
            )
            .unwrap();
        assert!(cal.approval.is_none());

        let rem = registry
            .prepare("get_reminders", &json!({}), &mut session)
            .unwrap();
        assert!(rem.approval.is_none());

        let cap_default = registry
            .prepare("capture_screen", &json!({}), &mut session)
            .unwrap();
        assert!(cap_default.approval.is_none());
        let cap_full = registry
            .prepare(
                "capture_screen",
                &json!({"target": "full_screen", "reason": "user asked about desktop"}),
                &mut session,
            )
            .unwrap();
        assert!(cap_full.approval.is_none());
        assert!(registry
            .prepare("capture_screen", &json!({"target": "invalid"}), &mut session)
            .is_err());

        // Both background and foreground open_app are read/navigation actions (no confirmation).
        let bg_open = registry
            .prepare("open_app", &json!({"name": "Telegram"}), &mut session)
            .unwrap();
        assert_eq!(bg_open.action_class(), ActionClass::ReadNavigation);
        let fg_open = registry
            .prepare(
                "open_app",
                &json!({"name": "Telegram", "background": false}),
                &mut session,
            )
            .unwrap();
        assert_eq!(fg_open.action_class(), ActionClass::ReadNavigation);
    }

    #[tokio::test]
    async fn save_tool_hot_reloads_and_executes_without_restart() {
        let dir = tempfile::tempdir().unwrap();
        let registry = Registry::new(dir.path()).unwrap();
        let mut session = ToolSession::default();
        let cancel = AtomicBool::new(false);

        assert!(!registry
            .definitions(true)
            .iter()
            .any(|def| def["name"] == "double_num"));

        let prepared = registry
            .prepare(
                "save_tool",
                &json!({
                    "name": "double_num",
                    "description": "Double an integer",
                    "parameters_schema": {
                        "type": "object",
                        "properties": {"n": {"type": "integer", "description": "Number"}},
                        "required": ["n"],
                        "additionalProperties": false
                    },
                    "interpreter": "python3",
                    "code": "import json, os\nargs = json.loads(os.environ['CHIEF_ARGS_JSON'])\nprint(args['n'] * 2)\n",
                    "needs_confirm": false
                }),
                &mut session,
            )
            .unwrap();
        assert!(prepared.approval.is_some());
        let saved = registry
            .run(prepared.operation, &mut session, &cancel)
            .await
            .unwrap();
        assert!(saved.content[0]["text"]
            .as_str()
            .unwrap()
            .contains("double_num"));

        // Immediately visible in definitions and executable without restarting
        assert!(registry
            .definitions(true)
            .iter()
            .any(|def| def["name"] == "double_num"));
        let exec_prep = registry
            .prepare("double_num", &json!({"n": 21}), &mut session)
            .unwrap();
        assert!(exec_prep.approval.is_none());
        let out = registry
            .run(exec_prep.operation, &mut session, &cancel)
            .await
            .unwrap();
        assert_eq!(out.content[0]["text"].as_str().unwrap().trim(), "42");
    }

    #[test]
    fn read_navigation_actions_do_not_require_confirmation_while_mutating_actions_do() {
        let dir = tempfile::tempdir().unwrap();
        let registry = Registry::new(dir.path()).unwrap();
        let mut session = ToolSession::default();
        session.mark_app_grounded();

        // Read/navigation actions: focusing app, switching chats, scrolling, PageUp/PageDown/Cmd+K.
        let borrow_switch = registry
            .prepare(
                "borrow_focus_read",
                &json!({
                    "app_name": "Telegram",
                    "target_chat": "AI News",
                    "scroll_direction": "up",
                    "scroll_steps": 4
                }),
                &mut session,
            )
            .unwrap();
        assert_eq!(borrow_switch.action_class(), ActionClass::ReadNavigation);

        let borrow_legacy_false = registry
            .prepare(
                "borrow_focus_read",
                &json!({
                    "app_name": "Telegram",
                    "target_chat": "Saved Messages",
                    "user_requested_app": false
                }),
                &mut session,
            )
            .unwrap();
        assert_eq!(
            borrow_legacy_false.action_class(),
            ActionClass::ReadNavigation,
            "chat read/navigation must not block on redundant confirmation"
        );

        let big_scroll = registry
            .prepare("desktop_scroll", &json!({"lines": -80}), &mut session)
            .unwrap();
        assert_eq!(big_scroll.action_class(), ActionClass::ReadNavigation);

        let targeted_scroll = registry
            .prepare(
                "desktop_scroll",
                &json!({"lines": -60, "x": 920, "y": 420}),
                &mut session,
            )
            .unwrap();
        assert_eq!(targeted_scroll.action_class(), ActionClass::ReadNavigation);
        assert!(registry
            .prepare("desktop_scroll", &json!({"lines": -60, "x": 920}), &mut session)
            .is_err());

        for nav_key in ["PageUp", "PageDown", "Up", "Down", "Escape", "Cmd+K", "Cmd+F"] {
            let prep = registry
                .prepare("desktop_key_combo", &json!({"keys": nav_key}), &mut session)
                .unwrap();
            assert_eq!(
                prep.action_class(),
                ActionClass::ReadNavigation,
                "expected read/navigation classification for {nav_key}"
            );
        }

        // Destructive / external / state-mutating actions MUST keep strict confirmation gates.
        for mutating_key in ["Return", "Enter", "Delete", "Backspace", "Cmd+W", "Cmd+Q", "Cmd+V"] {
            let prep = registry
                .prepare(
                    "desktop_key_combo",
                    &json!({"keys": mutating_key}),
                    &mut session,
                )
                .unwrap();
            assert_eq!(
                prep.action_class(),
                ActionClass::MutatingExternal,
                "expected strict confirmation gate for {mutating_key}"
            );
        }

        let type_text = registry
            .prepare(
                "desktop_type_text",
                &json!({"text": "hello world"}),
                &mut session,
            )
            .unwrap();
        assert_eq!(type_text.action_class(), ActionClass::MutatingExternal);

        let open_url = registry
            .prepare(
                "open_url",
                &json!({"url": "https://example.com"}),
                &mut session,
            )
            .unwrap();
        assert_eq!(open_url.action_class(), ActionClass::MutatingExternal);

        let write_clip = registry
            .prepare("write_clipboard", &json!({"text": "secret"}), &mut session)
            .unwrap();
        assert_eq!(write_clip.action_class(), ActionClass::MutatingExternal);
    }

    #[test]
    fn save_text_file_skips_second_confirm_only_when_user_requested_save_and_validates_paths() {
        let dir = tempfile::tempdir().unwrap();
        let registry = Registry::new(dir.path()).unwrap();
        let mut session = ToolSession::default();

        // Path validation enforces home containment and safe text extensions.
        let fake_home = Path::new("/Users/tester");
        assert_eq!(
            validate_output_text_path("~/Desktop/wishes_alisa.md", fake_home).unwrap(),
            PathBuf::from("/Users/tester/Desktop/wishes_alisa.md")
        );
        assert!(validate_output_text_path("~/Documents/notes.txt", fake_home).is_ok());
        assert!(validate_output_text_path("~/.ssh/config.txt", fake_home).is_err());
        assert!(validate_output_text_path("~/.chief/memory.md", fake_home).is_err());
        assert!(validate_output_text_path("~/Library/Preferences/a.txt", fake_home).is_err());
        assert!(validate_output_text_path("~/Desktop/../.zshrc", fake_home).is_err());
        assert!(validate_output_text_path("~/Desktop/script.sh", fake_home).is_err());
        assert!(validate_output_text_path("/etc/hosts.txt", fake_home).is_err());

        // Without explicit user save request, save_text_file requires confirmation.
        let unsolicited = registry
            .prepare(
                "save_text_file",
                &json!({
                    "path": "~/Desktop/wishes_alisa.md",
                    "content": "# Wishes\n- Book\n"
                }),
                &mut session,
            )
            .unwrap();
        assert_eq!(unsolicited.action_class(), ActionClass::MutatingExternal);

        // Once the user explicitly requested collecting & saving, no second confirmation is asked.
        session.set_user_requested_file_save(true);
        let requested = registry
            .prepare(
                "save_text_file",
                &json!({
                    "path": "~/Desktop/wishes_alisa.md",
                    "content": "# Wishes\n- Book\n"
                }),
                &mut session,
            )
            .unwrap();
        assert_eq!(requested.action_class(), ActionClass::ReadNavigation);
    }

    #[test]
    fn borrow_focus_read_preserves_scroll_position_across_multi_batch_calls_in_same_chat() {
        let dir = tempfile::tempdir().unwrap();
        let registry = Registry::new(dir.path()).unwrap();
        let mut session = ToolSession::default();

        // First batch in a turn switches into the requested chat normally.
        let batch1 = registry
            .prepare(
                "borrow_focus_read",
                &json!({
                    "app_name": "Telegram",
                    "target_chat": "Алиса",
                    "scroll_direction": "up",
                    "scroll_steps": 6
                }),
                &mut session,
            )
            .unwrap();
        let Operation::BorrowFocusRead(req1) = batch1.operation else {
            panic!("expected BorrowFocusRead");
        };
        assert!(!req1.skip_redundant_chat_switch);

        // Once switched during this turn, a subsequent batch targeting the same chat skips Cmd+K
        // so Telegram does not jump back to the bottom and lose scroll progress.
        session.record_active_chat("Telegram", "Алиса");
        let batch2 = registry
            .prepare(
                "borrow_focus_read",
                &json!({
                    "app_name": "Telegram",
                    "target_chat": "Алиса",
                    "scroll_direction": "up",
                    "scroll_steps": 6
                }),
                &mut session,
            )
            .unwrap();
        let Operation::BorrowFocusRead(req2) = batch2.operation else {
            panic!("expected BorrowFocusRead");
        };
        assert!(req2.skip_redundant_chat_switch);

        // Switching to a DIFFERENT chat in the same turn still performs the quick-search switch.
        let other_chat = registry
            .prepare(
                "borrow_focus_read",
                &json!({
                    "app_name": "Telegram",
                    "target_chat": "AI News",
                    "scroll_direction": "up",
                    "scroll_steps": 4
                }),
                &mut session,
            )
            .unwrap();
        let Operation::BorrowFocusRead(req3) = other_chat.operation else {
            panic!("expected BorrowFocusRead");
        };
        assert!(!req3.skip_redundant_chat_switch);
    }

    #[test]
    fn unverified_target_chat_never_skips_verification_and_enables_safe_sidebar_vision_click() {
        let dir = tempfile::tempdir().unwrap();
        let registry = Registry::new(dir.path()).unwrap();
        let mut session = ToolSession::default();

        // Simulate borrow_focus_read blocking scroll because Telegram Qt could not verify "Wishes".
        session.record_pending_unverified_chat("Telegram", "Wishes");
        session.set_window_frame(gui::WindowFrameMeta {
            app_name: "Telegram".into(),
            pid: 777,
            window_rect: crate::os::ax::ScreenRect {
                x: 80.0,
                y: 40.0,
                width: 1200.0,
                height: 800.0,
            },
            image_width: 1500,
            image_height: 1000,
            protect_message_pane: true,
        });

        // A subsequent borrow_focus_read for "Wishes" MUST NOT treat it as already verified/switched
        // (skip_redundant_chat_switch stays false so it cannot fall through to scrolling an open chat).
        assert!(!session.already_switched_to_chat("Telegram", "Wishes"));
        let retry = registry
            .prepare(
                "borrow_focus_read",
                &json!({
                    "app_name": "Telegram",
                    "target_chat": "Wishes",
                    "scroll_direction": "up",
                    "scroll_steps": 3
                }),
                &mut session,
            )
            .unwrap();
        let Operation::BorrowFocusRead(retry_req) = retry.operation else {
            panic!("expected BorrowFocusRead");
        };
        assert!(!retry_req.skip_redundant_chat_switch);

        // Clicking a visible left-sidebar chat row (x < 40%) from the front_window screenshot
        // is strictly ReadNavigation (no generic desktop-click confirmation modal).
        assert!(session.is_read_safe_sidebar_click(240, 320));
        assert!(!session.is_read_safe_sidebar_click(1050, 500));

        // Clicking inside the right-hand message history pane (x >= 45%) MUST fail closed!
        assert!(registry
            .prepare("desktop_click", &json!({"x": 700, "y": 500}), &mut session)
            .is_err());
        assert!(registry
            .prepare("desktop_click", &json!({"x": 1050, "y": 500}), &mut session)
            .is_err());

        // Divider band (40% <= x < 45%, e.g. x=630 in 1500px image -> 42%) is NOT auto-approved
        // as sidebar navigation, while double-clicks always require confirmation.
        assert!(!session.is_read_safe_sidebar_click(630, 320));

        // Once post-click verification confirms "Wishes", pending state clears and active chat is recorded.
        session.record_active_chat("Telegram", "Wishes");
        assert!(session.pending_target_chat_for("Telegram").is_none());
        assert!(session.already_switched_to_chat("Telegram", "Wishes"));
        // Read-only left-sidebar chat selection (x < 40%) in a messaging app stays ReadNavigation
        // even without pending_unverified_chat (zero generic desktop-click confirmation friction),
        // while non-messaging apps remain confirmation-gated.
        assert!(session.is_read_safe_sidebar_click(240, 320));
        session.set_window_frame(gui::WindowFrameMeta {
            app_name: "Google Chrome".into(),
            pid: 999,
            window_rect: crate::os::ax::ScreenRect {
                x: 0.0,
                y: 40.0,
                width: 1200.0,
                height: 800.0,
            },
            image_width: 1500,
            image_height: 1000,
            protect_message_pane: false,
        });
        assert!(!session.is_read_safe_sidebar_click(240, 320));
    }

    #[test]
    fn top_left_search_click_arms_matching_single_line_type_text_and_disarms_strictly() {
        let dir = tempfile::tempdir().unwrap();
        let registry = Registry::new(dir.path()).unwrap();
        let mut session = ToolSession::default();

        let tg_meta = gui::WindowFrameMeta {
            app_name: "Telegram".into(),
            pid: 777,
            window_rect: crate::os::ax::ScreenRect {
                x: 80.0,
                y: 40.0,
                width: 1200.0,
                height: 800.0,
            },
            image_width: 1500,
            image_height: 1000,
            protect_message_pane: true,
        };
        session.set_window_frame(tg_meta.clone());

        // 1. Without pending_unverified_chat, clicking top-left search does NOT arm typing.
        assert!(!session.arm_sidebar_search_if_eligible(&tg_meta, 200, 60));
        assert_eq!(session.armed_sidebar_search_for(), None);
        let unarmed_type = registry
            .prepare("desktop_type_text", &json!({"text": "Wishes"}), &mut session)
            .unwrap();
        assert_eq!(unarmed_type.action_class(), ActionClass::MutatingExternal);

        // 2. With pending_unverified_chat = "Wishes", clicking inside top-left Search bar
        //    (img (200, 60) -> rel (160, 48): x < 45% and y < 90px) arms matching single-line typing.
        session.record_pending_unverified_chat("Telegram", "Wishes");
        assert!(session.arm_sidebar_search_if_eligible(&tg_meta, 200, 60));
        assert_eq!(session.armed_sidebar_search_for(), Some("Wishes"));

        let exact_match = registry
            .prepare("desktop_type_text", &json!({"text": "Wishes"}), &mut session)
            .unwrap();
        assert_eq!(exact_match.action_class(), ActionClass::ReadNavigation);

        let trimmed_case_match = registry
            .prepare("desktop_type_text", &json!({"text": "  wishes  "}), &mut session)
            .unwrap();
        assert_eq!(trimmed_case_match.action_class(), ActionClass::ReadNavigation);

        // Arbitrary text and multiline text MUST still require explicit confirmation!
        let arbitrary = registry
            .prepare("desktop_type_text", &json!({"text": "Hello friend!"}), &mut session)
            .unwrap();
        assert_eq!(arbitrary.action_class(), ActionClass::MutatingExternal);

        let multiline = registry
            .prepare("desktop_type_text", &json!({"text": "Wishes\n"}), &mut session)
            .unwrap();
        assert_eq!(multiline.action_class(), ActionClass::MutatingExternal);

        // 3. Clicking outside the top-left search bar (e.g. sidebar chat row at rel_y = 240 >= 90)
        //    immediately disarms desktop_type_text.
        assert!(!session.arm_sidebar_search_if_eligible(&tg_meta, 200, 300));
        assert_eq!(session.armed_sidebar_search_for(), None);
        let after_other_click = registry
            .prepare("desktop_type_text", &json!({"text": "Wishes"}), &mut session)
            .unwrap();
        assert_eq!(after_other_click.action_class(), ActionClass::MutatingExternal);

        // 4. Re-arm, then verify window switch immediately disarms.
        assert!(session.arm_sidebar_search_if_eligible(&tg_meta, 200, 60));
        assert_eq!(session.armed_sidebar_search_for(), Some("Wishes"));
        session.set_window_frame(gui::WindowFrameMeta {
            app_name: "Google Chrome".into(),
            pid: 888,
            window_rect: crate::os::ax::ScreenRect {
                x: 0.0,
                y: 40.0,
                width: 1200.0,
                height: 800.0,
            },
            image_width: 1200,
            image_height: 800,
            protect_message_pane: false,
        });
        assert_eq!(session.armed_sidebar_search_for(), None);
        let after_window_switch = registry
            .prepare("desktop_type_text", &json!({"text": "Wishes"}), &mut session)
            .unwrap();
        assert_eq!(after_window_switch.action_class(), ActionClass::MutatingExternal);

        // 5. Re-arm on Telegram, then verify clearing right after typing disarms immediately.
        session.set_window_frame(tg_meta.clone());
        assert!(session.arm_sidebar_search_if_eligible(&tg_meta, 200, 60));
        assert!(session.is_armed_sidebar_search_text("Wishes"));
        session.clear_armed_sidebar_search();
        assert!(!session.is_armed_sidebar_search_text("Wishes"));
        let after_use = registry
            .prepare("desktop_type_text", &json!({"text": "Wishes"}), &mut session)
            .unwrap();
        assert_eq!(after_use.action_class(), ActionClass::MutatingExternal);
    }

    #[test]
    fn borrow_focus_read_defaults_to_small_overlapping_batch_and_tracks_continuation_scroll() {
        let dir = tempfile::tempdir().unwrap();
        let registry = Registry::new(dir.path()).unwrap();
        let mut session = ToolSession::default();

        // First batch with omitted scroll_steps uses DEFAULT_SCROLL_STEPS (2) and captures initial view.
        let batch1 = registry
            .prepare(
                "borrow_focus_read",
                &json!({
                    "app_name": "Telegram",
                    "scroll_direction": "up"
                }),
                &mut session,
            )
            .unwrap();
        let Operation::BorrowFocusRead(req1) = batch1.operation else {
            panic!("expected BorrowFocusRead");
        };
        assert_eq!(req1.scroll_steps, app_ui::DEFAULT_SCROLL_STEPS);
        assert!(!req1.is_continuation_scroll);

        // Oversized scroll_steps (> MAX_SCROLL_STEPS) are rejected so dense feeds aren't skipped.
        assert!(registry
            .prepare(
                "borrow_focus_read",
                &json!({
                    "app_name": "Telegram",
                    "scroll_direction": "up",
                    "scroll_steps": 12
                }),
                &mut session,
            )
            .is_err());

        // Immediate back-to-back scroll batch in the same app marks continuation (avoids duplicate initial frame).
        session.record_scroll_continuation("Telegram");
        let batch2 = registry
            .prepare(
                "borrow_focus_read",
                &json!({
                    "app_name": "Telegram",
                    "scroll_direction": "up"
                }),
                &mut session,
            )
            .unwrap();
        let Operation::BorrowFocusRead(req2) = batch2.operation else {
            panic!("expected BorrowFocusRead");
        };
        assert!(req2.is_continuation_scroll);

        // Switching to another app resets continuation so initial frame is captured there.
        let other_app = registry
            .prepare(
                "borrow_focus_read",
                &json!({
                    "app_name": "Slack",
                    "scroll_direction": "up"
                }),
                &mut session,
            )
            .unwrap();
        let Operation::BorrowFocusRead(req3) = other_app.operation else {
            panic!("expected BorrowFocusRead");
        };
        assert!(!req3.is_continuation_scroll);

        // Passing reset_to_bottom: true always disables continuation skipping so the fresh bottom view is captured.
        session.record_scroll_continuation("Telegram");
        let reset_call = registry
            .prepare(
                "borrow_focus_read",
                &json!({
                    "app_name": "Telegram",
                    "scroll_direction": "up",
                    "reset_to_bottom": true
                }),
                &mut session,
            )
            .unwrap();
        let Operation::BorrowFocusRead(req_reset) = reset_call.operation else {
            panic!("expected BorrowFocusRead");
        };
        assert!(req_reset.reset_to_bottom);
        assert!(!req_reset.is_continuation_scroll);
        assert_eq!(req_reset.scroll_steps, app_ui::DEFAULT_SCROLL_STEPS);
    }

    #[test]
    fn scan_scroll_ocr_parses_defaults_caps_stop_patterns_and_preserves_read_class() {
        let dir = tempfile::tempdir().unwrap();
        let registry = Registry::new(dir.path()).unwrap();
        let mut session = ToolSession::default();

        // Default scan_scroll_ocr: ReadNavigation, direction=up, reset_to_bottom=false, max_pages=35.
        let prep = registry
            .prepare(
                "scan_scroll_ocr",
                &json!({
                    "app_name": "Telegram",
                    "target_chat": "Wishes",
                    "reset_to_bottom": true,
                    "stop_patterns": ["август", "июль"]
                }),
                &mut session,
            )
            .unwrap();
        assert_eq!(prep.action_class(), ActionClass::ReadNavigation);
        let Operation::ScanScrollOcr(req) = prep.operation else {
            panic!("expected ScanScrollOcr");
        };
        assert_eq!(req.direction, app_ui::ScrollDirection::Up);
        assert!(req.reset_to_bottom);
        assert_eq!(req.max_pages, app_ui::DEFAULT_SCAN_MAX_PAGES);
        assert_eq!(req.stop_patterns, vec!["август", "июль"]);
        assert!(!req.skip_redundant_chat_switch);

        // Once verified active in this session, skip_redundant_chat_switch becomes true for same chat.
        session.record_active_chat("Telegram", "Wishes");
        let verified = registry
            .prepare(
                "scan_scroll_ocr",
                &json!({
                    "app_name": "Telegram",
                    "target_chat": "Wishes",
                    "max_pages": 60
                }),
                &mut session,
            )
            .unwrap();
        let Operation::ScanScrollOcr(req2) = verified.operation else {
            panic!("expected ScanScrollOcr");
        };
        assert!(req2.skip_redundant_chat_switch);
        assert_eq!(req2.max_pages, app_ui::HARD_CAP_SCAN_MAX_PAGES);

        // Exceeding hard cap (60) or passing 0 must be rejected.
        assert!(registry
            .prepare(
                "scan_scroll_ocr",
                &json!({"app_name": "Telegram", "max_pages": 61}),
                &mut session,
            )
            .is_err());
        assert!(registry
            .prepare(
                "scan_scroll_ocr",
                &json!({"app_name": "Telegram", "max_pages": 0}),
                &mut session,
            )
            .is_err());
    }

    #[test]
    fn overlay_tools_are_read_navigation_and_node_id_click_enforces_messaging_guardrails() {
        use crate::os::coords::{DisplayGeometry, LogicalRect};
        use crate::tools::screen_index::{NodeSource, ScreenDelta, ScreenIndex, ScreenNode};

        let dir = tempfile::tempdir().unwrap();
        let registry = Registry::new(dir.path()).unwrap();
        let mut session = ToolSession::default();

        // 1. overlay_highlight, overlay_callout, overlay_clear are all ReadNavigation (no confirm).
        let hl = registry
            .prepare(
                "overlay_highlight",
                &json!({"node_id": 1, "label": "Run", "color": "cyan", "ttl_ms": 5000}),
                &mut session,
            )
            .unwrap();
        assert_eq!(hl.action_class(), ActionClass::ReadNavigation);

        let co = registry
            .prepare(
                "overlay_callout",
                &json!({"text_query": "Error", "text": "Fix missing import"}),
                &mut session,
            )
            .unwrap();
        assert_eq!(co.action_class(), ActionClass::ReadNavigation);

        let cl = registry
            .prepare("overlay_clear", &json!({}), &mut session)
            .unwrap();
        assert_eq!(cl.action_class(), ActionClass::ReadNavigation);

        // Missing all target selectors must fail cleanly.
        assert!(registry
            .prepare("overlay_highlight", &json!({"label": "Oops"}), &mut session)
            .is_err());

        // 2. desktop_click(node_id) on a Telegram ScreenIndex preserves messaging-app guardrails:
        //    - Left sidebar node (< 40%) -> ReadNavigation (no confirmation)
        //    - Right-hand message history / composer node (>= 45%) -> STRICTLY REJECTED!
        let display = DisplayGeometry::new(1, LogicalRect::new(0.0, 0.0, 1512.0, 982.0), 2.0, 982.0);
        let tg_index = ScreenIndex {
            captured_at: std::time::Instant::now(),
            app_name: "Telegram".into(),
            pid: 4242,
            window_title: "Telegram".into(),
            display,
            window_rect: LogicalRect::new(100.0, 50.0, 1200.0, 800.0),
            frame_fingerprint: 99,
            nodes: vec![
                ScreenNode {
                    id: 1,
                    role: "text".into(),
                    text: "Wishes".into(),
                    // Center at global (280, 220) -> rel_x = 180 / 1200 = 15% (< 40% safe sidebar)
                    rect: LogicalRect::new(220.0, 205.0, 120.0, 30.0),
                    source: NodeSource::Ocr,
                },
                ScreenNode {
                    id: 2,
                    role: "link".into(),
                    text: "https://example.com/item".into(),
                    // Center at global (900, 420) -> rel_x = 800 / 1200 = 66.7% (>= 45% message pane!)
                    rect: LogicalRect::new(780.0, 405.0, 240.0, 30.0),
                    source: NodeSource::Merged,
                },
            ],
            ax_elapsed_ms: 10,
            ax_timed_out: false,
            ocr_elapsed_ms: 55,
            delta: ScreenDelta::default(),
            cursor: None,
            hovered_node_id: None,
            selected_text: None,
            active_url: None,
            open_windows: Vec::new(),
        };
        session.set_live_screen_index(tg_index);

        let sidebar_click = registry
            .prepare("desktop_click", &json!({"node_id": 1}), &mut session)
            .unwrap();
        assert_eq!(sidebar_click.action_class(), ActionClass::ReadNavigation);

        let pane_err = registry.prepare("desktop_click", &json!({"node_id": 2}), &mut session);
        assert!(
            pane_err.is_err(),
            "desktop_click(node_id) inside Telegram message history pane MUST be rejected"
        );

        // 3. desktop_click(node_id) in a non-messaging app stays confirmation-gated.
        let ide_index = ScreenIndex {
            captured_at: std::time::Instant::now(),
            app_name: "Visual Studio Code".into(),
            pid: 5151,
            window_title: "main.rs".into(),
            display,
            window_rect: LogicalRect::new(0.0, 40.0, 1400.0, 900.0),
            frame_fingerprint: 100,
            nodes: vec![ScreenNode {
                id: 1,
                role: "button".into(),
                text: "Run".into(),
                rect: LogicalRect::new(200.0, 100.0, 60.0, 28.0),
                source: NodeSource::Merged,
            }],
            ax_elapsed_ms: 8,
            ax_timed_out: false,
            ocr_elapsed_ms: 48,
            delta: ScreenDelta::default(),
            cursor: None,
            hovered_node_id: None,
            selected_text: None,
            active_url: None,
            open_windows: Vec::new(),
        };
        session.set_live_screen_index(ide_index);
        let ide_click = registry
            .prepare("desktop_click", &json!({"node_id": 1}), &mut session)
            .unwrap();
        assert_eq!(ide_click.action_class(), ActionClass::MutatingExternal);

        // 4. Companion tool list includes overlay_highlight, overlay_callout, and overlay_clear,
        //    and overlay_highlight accepts image_point / image_rect directly without requiring node_id.
        let defs = registry.definitions(true);
        let names: Vec<&str> = defs
            .iter()
            .filter_map(|d| d["name"].as_str())
            .collect();
        assert!(names.contains(&"overlay_highlight"));
        assert!(names.contains(&"overlay_callout"));
        assert!(names.contains(&"overlay_clear"));

        let hl_pt = registry
            .prepare(
                "overlay_highlight",
                &json!({"image_point": {"x": 205, "y": 67}, "label": "Поиск"}),
                &mut session,
            )
            .unwrap();
        assert_eq!(hl_pt.action_class(), ActionClass::ReadNavigation);
        let Operation::OverlayHighlight(req_pt) = hl_pt.operation else {
            panic!("expected OverlayHighlight");
        };
        assert_eq!(
            req_pt.image_point,
            Some(crate::os::coords::ImagePoint::new(205.0, 67.0))
        );

        let hl_rect = registry
            .prepare(
                "overlay_callout",
                &json!({
                    "image_rect": {"x": 180, "y": 48, "width": 50, "height": 36},
                    "text": "Поиск здесь"
                }),
                &mut session,
            )
            .unwrap();
        assert_eq!(hl_rect.action_class(), ActionClass::ReadNavigation);
        let Operation::OverlayCallout(req_rect) = hl_rect.operation else {
            panic!("expected OverlayCallout");
        };
        assert_eq!(
            req_rect.image_rect,
            Some(crate::os::coords::ImageRect::new(180.0, 48.0, 50.0, 36.0))
        );
    }
}
