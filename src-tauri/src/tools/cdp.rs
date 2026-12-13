use anyhow::{bail, Context, Result};
use futures_util::{SinkExt, StreamExt};
use reqwest::{Client, Url};
use serde::Deserialize;
use serde_json::{json, Value};
use std::time::Duration;
use tokio_tungstenite::{
    connect_async_with_config,
    tungstenite::{protocol::WebSocketConfig, Message},
};

const ORIGIN: &str = "http://127.0.0.1:9222";

#[derive(Deserialize)]
struct Target {
    id: String,
    #[serde(rename = "type")]
    kind: String,
    title: String,
    url: String,
    #[serde(rename = "webSocketDebuggerUrl")]
    websocket: Option<String>,
}

pub struct Chrome {
    client: Client,
}

impl Chrome {
    pub fn new() -> Result<Self> {
        let client = Client::builder()
            .no_proxy()
            .redirect(reqwest::redirect::Policy::none())
            .timeout(Duration::from_secs(8))
            .build()?;
        Ok(Self { client })
    }

    async fn tabs(&self) -> Result<Vec<Target>> {
        let response = self
            .client
            .get(format!("{ORIGIN}/json/list"))
            .send()
            .await
            .context("Chrome is not listening for CDP on 127.0.0.1:9222")?
            .error_for_status()?;
        if response
            .content_length()
            .is_some_and(|length| length > 1024 * 1024)
        {
            bail!("Chrome target list is too large");
        }
        let mut bytes = Vec::new();
        let mut stream = response.bytes_stream();
        while let Some(chunk) = stream.next().await {
            let chunk = chunk?;
            if bytes.len() + chunk.len() > 1024 * 1024 {
                bail!("Chrome target list is too large");
            }
            bytes.extend_from_slice(&chunk);
        }
        let targets: Vec<Target> = serde_json::from_slice(&bytes)?;
        Ok(targets
            .into_iter()
            .filter(|tab| tab.kind == "page")
            .collect())
    }

    pub async fn list(&self) -> Result<Vec<(String, String, String)>> {
        Ok(self
            .tabs()
            .await?
            .into_iter()
            .take(30)
            .map(|tab| (tab.id, tab.title, tab.url))
            .collect())
    }

    pub async fn open(&self, url: Url) -> Result<String> {
        let encoded: String =
            url::form_urlencoded::byte_serialize(url.as_str().as_bytes()).collect();
        self.client
            .put(format!("{ORIGIN}/json/new?{encoded}"))
            .send()
            .await
            .context("Chrome is not listening for CDP on 127.0.0.1:9222")?
            .error_for_status()?;
        Ok("Opened a Chrome tab".into())
    }

    pub async fn inspect(&self, id: &str) -> Result<Value> {
        self.evaluate(id, r#"(() => {
            const selectorFor = (element) => {
              const parts = [];
              for (let node = element; node && node !== document.documentElement; node = node.parentElement) {
                const tag = node.localName;
                const siblings = Array.from(node.parentElement.children).filter(sibling => sibling.localName === tag);
                parts.unshift(CSS.escape(tag) + ":nth-of-type(" + (siblings.indexOf(node) + 1) + ")");
              }
              return "html > " + parts.join(" > ");
            };
            const text = (document.querySelector("main") || document.body)?.innerText || "";
            const elements = Array.from(document.querySelectorAll("a[href], button, [role=button]"))
              .filter(node => node.getClientRects().length && !node.disabled)
              .slice(0, 30)
              .map(node => ({
                selector: selectorFor(node),
                label: (node.getAttribute("aria-label") || node.innerText || "").trim().slice(0, 200),
                href: node.href
              }));
            return {url: location.href, title: document.title.slice(0, 200), text: text.slice(0, 6000), elements};
        })()"#.into()).await
    }

    pub async fn click(&self, id: &str, page: &Url, selector: &str, label: &str) -> Result<String> {
        let args = json!([page.as_str(), selector, label]);
        let result = self.evaluate(id, format!(r#"(([page, selector, label]) => {{
            if (location.href !== page) return false;
            const matches = document.querySelectorAll(selector);
            const element = matches[0];
            if (matches.length !== 1 || !element.matches("a[href], button, [role=button]")
                || element.disabled || !element.getClientRects().length) return false;
            const currentLabel = (element.getAttribute("aria-label") || element.innerText || "").trim().slice(0, 200);
            if (currentLabel !== label || (element.href && !/^https?:/.test(element.href))) return false;
            element.click();
            return true;
        }})({args})"#)).await?;
        if result != Value::Bool(true) {
            bail!("The confirmed browser element changed. Inspect the tab again.");
        }
        Ok(format!("Clicked {label}"))
    }

    async fn evaluate(&self, id: &str, expression: String) -> Result<Value> {
        let tab = self
            .tabs()
            .await?
            .into_iter()
            .find(|tab| tab.id == id)
            .context("Chrome tab not found")?;
        super::shell::web_url(&tab.url)?;
        let url = Url::parse(&tab.websocket.context("Missing Chrome debugger socket")?)?;
        if url.scheme() != "ws"
            || url.host_str() != Some("127.0.0.1")
            || url.port() != Some(9222)
            || url.path() != format!("/devtools/page/{id}")
            || !url.username().is_empty()
            || url.password().is_some()
            || url.query().is_some()
            || url.fragment().is_some()
        {
            bail!("Chrome returned an unexpected debugger address");
        }
        let config = WebSocketConfig::default()
            .max_message_size(Some(256 * 1024))
            .max_frame_size(Some(256 * 1024));
        tokio::time::timeout(Duration::from_secs(8), async {
            let (mut socket, _) =
                connect_async_with_config(url.as_str(), Some(config), true).await?;
            let payload = json!({"id": 1, "method": "Runtime.evaluate", "params": {
                "expression": expression, "returnByValue": true
            }});
            socket
                .send(Message::Text(payload.to_string().into()))
                .await?;
            while let Some(message) = socket.next().await {
                let message = message?;
                if !message.is_text() {
                    continue;
                }
                let response: Value = serde_json::from_str(message.to_text()?)?;
                if response["id"] != 1 {
                    continue;
                }
                if response.get("error").is_some()
                    || response["result"].get("exceptionDetails").is_some()
                {
                    bail!("Chrome could not complete the requested operation");
                }
                return response["result"]["result"]
                    .get("value")
                    .cloned()
                    .context("Chrome returned no result");
            }
            bail!("Chrome closed the debugging connection")
        })
        .await
        .context("Chrome debugging operation timed out")?
    }
}
