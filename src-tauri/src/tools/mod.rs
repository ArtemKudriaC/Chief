mod cdp;
mod custom;
mod gui;
mod images;
mod shell;

use anyhow::{bail, Context, Result};
use cdp::Chrome;
use reqwest::Url;
use serde_json::{json, Map, Value};
use std::{
    collections::BTreeMap,
    path::Path,
    sync::{atomic::AtomicBool, Mutex},
};

use crate::hud::{new_card_id, Card, CardBody, ListRow};

pub struct Approval {
    pub summary: String,
    pub detail: Option<String>,
}

pub struct Prepared {
    pub operation: Operation,
    pub approval: Option<Approval>,
}

trait Tool: Send + Sync {
    fn definition(&self) -> Value;
    fn prepare(&self, arguments: &Value) -> Result<Prepared>;
}

pub struct Registry {
    tools: BTreeMap<String, Box<dyn Tool>>,
    chrome: Chrome,
    clipboard: Mutex<Option<arboard::Clipboard>>,
}

pub enum Operation {
    OpenUrl(Url),
    OpenApp(String),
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
    Desktop(gui::Action),
    Escalate,
}

#[derive(Default)]
pub struct ToolSession {
    gui: gui::Gui,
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
        let mut tools = BTreeMap::<String, Box<dyn Tool>>::new();
        for kind in Builtin::ALL {
            tools.insert(kind.name().into(), Box::new(kind));
        }
        for tool in custom::load(custom_dir) {
            match tools.entry(tool.name.clone()) {
                std::collections::btree_map::Entry::Vacant(entry) => {
                    entry.insert(Box::new(tool));
                }
                std::collections::btree_map::Entry::Occupied(entry) => {
                    tracing::warn!(name = entry.key(), "Duplicate custom tool name");
                }
            }
        }
        Ok(Self {
            tools,
            chrome: Chrome::new()?,
            clipboard: Mutex::new(None),
        })
    }

    pub fn definitions(&self, can_escalate: bool) -> Vec<Value> {
        self.tools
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
        let prepared = self
            .tools
            .get(name)
            .context("Unknown Chief tool")?
            .prepare(input)?;
        if matches!(prepared.operation, Operation::Desktop(_)) {
            session.gui.preflight()?;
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
            Operation::OpenUrl(url) => shell::open_url(url)?,
            Operation::OpenApp(name) => shell::open_app(name).await?,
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
                let data = session.gui.capture().await?;
                return Ok(Output {
                    content: vec![json!({
                        "type": "image",
                        "source": {"type": "base64", "media_type": "image/jpeg", "data": data},
                    })],
                    card: None,
                });
            }
            Operation::Desktop(action) => session.gui.act(action, cancel)?,
            Operation::Escalate => bail!("Escalation is handled by the model router"),
        };
        Ok(Output::text(reply))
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
    InspectImages,
    DesktopClick,
    DesktopDoubleClick,
    DesktopText,
    DesktopKeys,
    DesktopScroll,
    Escalate,
}

impl Builtin {
    const ALL: [Self; 16] = [
        Self::OpenUrl,
        Self::OpenApp,
        Self::ClipboardRead,
        Self::ClipboardWrite,
        Self::BrowserList,
        Self::BrowserOpen,
        Self::BrowserInspect,
        Self::BrowserClick,
        Self::SeeScreen,
        Self::InspectImages,
        Self::DesktopClick,
        Self::DesktopDoubleClick,
        Self::DesktopText,
        Self::DesktopKeys,
        Self::DesktopScroll,
        Self::Escalate,
    ];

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
            Self::InspectImages => "inspect_images",
            Self::DesktopClick => "desktop_click",
            Self::DesktopDoubleClick => "desktop_double_click",
            Self::DesktopText => "desktop_type_text",
            Self::DesktopKeys => "desktop_key_combo",
            Self::DesktopScroll => "desktop_scroll",
            Self::Escalate => "escalate",
        }
    }
}

impl Tool for Builtin {
    fn definition(&self) -> Value {
        if matches!(self, Self::InspectImages) {
            return json!({
                "name": self.name(),
                "description": "Inspect up to 12 user-requested local photos or images in memory",
                "input_schema":{"type":"object","properties":{
                    "paths":{"type":"array","items":{"type":"string"},"minItems":1,"maxItems":12}
                },"required":["paths"],"additionalProperties":false}
            });
        }
        const URL: [(&str, &str, &str); 1] = [("url", "string", "Absolute HTTP or HTTPS URL")];
        const TAB: (&str, &str, &str) = ("tab_id", "string", "Tab ID from browser_list_tabs");
        const XY: [(&str, &str, &str); 2] = [
            (
                "x",
                "integer",
                "X in the latest 1280 by 800 screenshot, from the left",
            ),
            ("y", "integer", "Y in the latest screenshot, from the top"),
        ];
        let (description, fields): (&str, &[(&str, &str, &str)]) = match self {
            Self::OpenUrl => ("Open a URL in the default browser", &URL),
            Self::OpenApp => (
                "Open an installed app by name",
                &[("name", "string", "Installed app name")],
            ),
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
            Self::DesktopClick => (
                "Click a location in the latest screen image after confirmation",
                &XY,
            ),
            Self::DesktopDoubleClick => (
                "Double-click a location in the latest screen image after confirmation",
                &XY,
            ),
            Self::DesktopText => (
                "Type text into the current desktop control after confirmation",
                &[("text", "string", "Text to type")],
            ),
            Self::DesktopKeys => (
                "Press a desktop keyboard shortcut after confirmation",
                &[("keys", "string", "For example Cmd+Shift+A or Escape")],
            ),
            Self::DesktopScroll => (
                "Scroll the desktop after confirmation",
                &[("lines", "integer", "Positive down, negative up")],
            ),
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
                let summary = format!("Open {name}");
                approved(Operation::OpenApp(name), summary)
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
            Self::InspectImages => read(Operation::InspectImages(images::paths(&input["paths"])?)),
            Self::DesktopClick | Self::DesktopDoubleClick => {
                let x = input["x"]
                    .as_u64()
                    .filter(|x| *x < 1280)
                    .context("Invalid screen X")? as u32;
                let y = input["y"]
                    .as_u64()
                    .filter(|y| *y < 800)
                    .context("Invalid screen Y")? as u32;
                let double = matches!(self, Self::DesktopDoubleClick);
                let verb = if double { "Double click" } else { "Click" };
                approved(
                    Operation::Desktop(gui::Action::Click { x, y, double }),
                    format!("{verb} at {x}, {y} on the desktop"),
                )
            }
            Self::DesktopKeys => {
                let raw = text("keys", 40)?;
                approved(
                    Operation::Desktop(gui::key_combo(&raw)?),
                    format!("Press {raw} in the active app"),
                )
            }
            Self::DesktopScroll => {
                let lines = input["lines"]
                    .as_i64()
                    .filter(|n| (-30..=30).contains(n) && *n != 0)
                    .context("Scroll must be between 1 and 30 lines in either direction")?
                    as i32;
                let direction = if lines > 0 { "down" } else { "up" };
                approved(
                    Operation::Desktop(gui::Action::Scroll { lines }),
                    format!("Scroll {direction} {} lines", lines.abs()),
                )
            }
            Self::Escalate => read(Operation::Escalate),
        })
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
