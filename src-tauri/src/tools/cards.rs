use anyhow::{bail, Context, Result};
use serde_json::{json, Value};

use crate::hud::{
    new_card_id, Action, ActionStyle, AgendaGroup, AgendaSlot, ArticleCard, Card, CardBody,
    CardLinkAction, CardSource, CardTable, CustomCard, CustomSection, ListRow, MessageDetailCard,
    MessageItem, MessageListCard, MetricTile, MiniChart, WeatherCard, WeatherDay, WeatherHour,
};
use crate::tools::shell::web_url;

pub fn tool_definition() -> Value {
    json!({
        "name": "show_card",
        "description": "Display a structured interactive card in the HUD alongside a brief 1-2 sentence reply. Supported kinds: message_list, message_detail, article, custom (metrics, bars/sparkline chart, table, collapsible sections, actions), agenda, list, weather. Never put raw HTML in fields; URLs must be https:// or http://.",
        "input_schema": {
            "type": "object",
            "properties": {
                "card": {
                    "type": "object",
                    "description": "Typed card object with 'kind' ('message_list' | 'message_detail' | 'article' | 'custom' | 'agenda' | 'list' | 'weather'), optional 'source' ({label, url?}), optional 'refresh_prompt', and kind-specific fields.",
                    "properties": {
                        "kind": {
                            "type": "string",
                            "enum": ["message_list", "message_detail", "article", "custom", "agenda", "list", "weather"]
                        },
                        "title": {"type": "string"},
                        "subtitle": {"type": "string"},
                        "badge": {"type": "string"},
                        "source": {
                            "type": "object",
                            "properties": {
                                "label": {"type": "string"},
                                "url": {"type": "string"}
                            },
                            "required": ["label"]
                        },
                        "refresh_prompt": {"type": "string"}
                    },
                    "required": ["kind"]
                }
            },
            "required": ["card"],
            "additionalProperties": false
        }
    })
}

pub fn parse_and_validate(input: &Value) -> Result<Card> {
    let raw = input
        .get("card")
        .and_then(Value::as_object)
        .context("Missing card object")?;
    let kind = raw
        .get("kind")
        .and_then(Value::as_str)
        .context("Missing card kind")?;

    let source = match raw.get("source") {
        None | Some(Value::Null) => None,
        Some(v) => Some(parse_source(v)?),
    };
    let refresh_prompt = opt_str(raw.get("refresh_prompt"), 400)?;

    let body = match kind {
        "message_list" => CardBody::MessageList(Box::new(parse_message_list(raw)?)),
        "message_detail" => CardBody::MessageDetail(Box::new(parse_message_detail(raw)?)),
        "article" => CardBody::Article(Box::new(parse_article(raw)?)),
        "custom" => CardBody::Custom(Box::new(parse_custom(raw)?)),
        "agenda" => parse_agenda(raw)?,
        "list" => parse_list(raw)?,
        "weather" => CardBody::Weather(Box::new(parse_weather(raw)?)),
        _ => bail!("Unsupported card kind “{kind}”"),
    };

    Ok(Card {
        id: new_card_id(kind),
        collapsed: false,
        source,
        refresh_prompt,
        body,
    })
}

fn parse_source(v: &Value) -> Result<CardSource> {
    let obj = v.as_object().context("Card source must be an object")?;
    let label = req_str(obj.get("label"), "source.label", 48)?;
    let url = match opt_str(obj.get("url"), 2048)? {
        Some(u) => Some(web_url(&u)?.to_string()),
        None => None,
    };
    Ok(CardSource { label, url })
}

fn parse_message_list(raw: &serde_json::Map<String, Value>) -> Result<MessageListCard> {
    let title = opt_str(raw.get("title"), 100)?.unwrap_or_else(|| "Messages".into());
    let badge = opt_str(raw.get("badge"), 32)?;
    let app = opt_str(raw.get("app"), 48)?;
    let arr = raw
        .get("items")
        .and_then(Value::as_array)
        .context("message_list requires an items array")?;
    if arr.is_empty() {
        bail!("message_list items cannot be empty");
    }
    let mut items = Vec::with_capacity(arr.len().min(20));
    for item in arr.iter().take(20) {
        let obj = item.as_object().context("Message item must be an object")?;
        let sender = req_str(obj.get("sender"), "item.sender", 80)?;
        let subject = opt_str(obj.get("subject"), 140)?;
        let preview = req_str(obj.get("preview"), "item.preview", 280)?;
        let timestamp = opt_str(obj.get("timestamp"), 32)?;
        let unread = obj.get("unread").and_then(Value::as_bool).unwrap_or(false);
        let prompt = opt_str(obj.get("prompt"), 400)?;
        items.push(MessageItem {
            sender,
            subject,
            preview,
            timestamp,
            unread,
            prompt,
        });
    }
    Ok(MessageListCard {
        title,
        badge,
        app,
        items,
    })
}

fn parse_message_detail(raw: &serde_json::Map<String, Value>) -> Result<MessageDetailCard> {
    let sender = req_str(raw.get("sender"), "sender", 80)?;
    let title = opt_str(raw.get("title"), 100)?.unwrap_or_else(|| sender.clone());
    let sender_meta = opt_str(raw.get("sender_meta"), 120)?;
    let timestamp = opt_str(raw.get("timestamp"), 40)?;
    let subject = opt_str(raw.get("subject"), 180)?.unwrap_or_default();
    let body = req_str(raw.get("body"), "body", 4000)?;
    let actions = parse_link_actions(raw.get("actions"))?;
    Ok(MessageDetailCard {
        title,
        sender,
        sender_meta,
        timestamp,
        subject,
        body,
        actions,
    })
}

fn parse_article(raw: &serde_json::Map<String, Value>) -> Result<ArticleCard> {
    let headline = req_str(raw.get("headline").or_else(|| raw.get("title")), "headline", 200)?;
    let title = opt_str(raw.get("title"), 100)?.unwrap_or_else(|| "Article".into());
    let published = opt_str(raw.get("published"), 48)?;
    let read_time = opt_str(raw.get("read_time"), 32)?;
    let url = match opt_str(raw.get("url"), 2048)? {
        Some(u) => Some(web_url(&u)?.to_string()),
        None => None,
    };
    let mut takeaways = Vec::new();
    if let Some(arr) = raw.get("takeaways").and_then(Value::as_array) {
        for item in arr.iter().take(10) {
            if let Some(s) = opt_str(Some(item), 300)? {
                takeaways.push(s);
            }
        }
    }
    let excerpt = opt_str(raw.get("excerpt"), 3000)?;
    Ok(ArticleCard {
        title,
        headline,
        published,
        read_time,
        url,
        takeaways,
        excerpt,
    })
}

fn parse_custom(raw: &serde_json::Map<String, Value>) -> Result<CustomCard> {
    let title = req_str(raw.get("title"), "title", 120)?;
    let subtitle = opt_str(raw.get("subtitle"), 160)?;
    let badge = opt_str(raw.get("badge"), 32)?;

    let mut metrics = Vec::new();
    if let Some(arr) = raw.get("metrics").and_then(Value::as_array) {
        for tile in arr.iter().take(4) {
            let obj = tile.as_object().context("Metric tile must be an object")?;
            let label = req_str(obj.get("label"), "metric.label", 48)?;
            let value = req_str(obj.get("value"), "metric.value", 48)?;
            let delta = opt_str(obj.get("delta"), 40)?;
            let tone = opt_str(obj.get("tone"), 16)?
                .filter(|t| matches!(t.as_str(), "positive" | "negative" | "neutral"));
            metrics.push(MetricTile {
                label,
                value,
                delta,
                tone,
            });
        }
    }

    let chart = match raw.get("chart") {
        None | Some(Value::Null) => None,
        Some(v) => Some(parse_chart(v)?),
    };

    let table = match raw.get("table") {
        None | Some(Value::Null) => None,
        Some(v) => Some(parse_table(v)?),
    };

    let mut sections = Vec::new();
    if let Some(arr) = raw.get("sections").and_then(Value::as_array) {
        for sec in arr.iter().take(6) {
            let obj = sec.as_object().context("Section must be an object")?;
            let label = req_str(obj.get("label"), "section.label", 80)?;
            let open = obj.get("open").and_then(Value::as_bool).unwrap_or(false);
            let mut bullets = Vec::new();
            if let Some(items) = obj.get("bullets").and_then(Value::as_array) {
                for b in items.iter().take(12) {
                    if let Some(s) = opt_str(Some(b), 280)? {
                        bullets.push(s);
                    }
                }
            }
            let mut kv = Vec::new();
            if let Some(pairs) = obj.get("kv").and_then(Value::as_array) {
                for pair in pairs.iter().take(12) {
                    if let Some(arr) = pair.as_array() {
                        if arr.len() >= 2 {
                            let k = req_str(arr.first(), "kv.key", 80)?;
                            let val = req_str(arr.get(1), "kv.value", 240)?;
                            kv.push((k, val));
                        }
                    } else if let Some(pobj) = pair.as_object() {
                        let k = req_str(pobj.get("key").or_else(|| pobj.get("label")), "kv.key", 80)?;
                        let val = req_str(pobj.get("value"), "kv.value", 240)?;
                        kv.push((k, val));
                    }
                }
            }
            if !bullets.is_empty() || !kv.is_empty() {
                sections.push(CustomSection {
                    label,
                    open,
                    bullets,
                    kv,
                });
            }
        }
    }

    let actions = parse_link_actions(raw.get("actions"))?;
    if metrics.is_empty() && chart.is_none() && table.is_none() && sections.is_empty() {
        bail!("custom card must include at least one of metrics, chart, table, or sections");
    }

    Ok(CustomCard {
        title,
        subtitle,
        badge,
        metrics,
        chart,
        table,
        sections,
        actions,
    })
}

fn parse_chart(v: &Value) -> Result<MiniChart> {
    let obj = v.as_object().context("chart must be an object")?;
    let kind = opt_str(obj.get("kind"), 16)?.unwrap_or_else(|| "bars".into());
    if !matches!(kind.as_str(), "bars" | "sparkline") {
        bail!("chart.kind must be 'bars' or 'sparkline'");
    }
    let title = opt_str(obj.get("title"), 80)?;
    let values_arr = obj
        .get("values")
        .and_then(Value::as_array)
        .context("chart.values must be a non-empty array of numbers")?;
    if values_arr.len() < 2 {
        bail!("chart.values needs at least 2 numeric points");
    }
    let mut values = Vec::with_capacity(values_arr.len().min(24));
    for item in values_arr.iter().take(24) {
        let num = item.as_f64().filter(|n| n.is_finite()).context("chart values must be finite numbers")?;
        values.push(num);
    }
    let mut labels = Vec::new();
    if let Some(arr) = obj.get("labels").and_then(Value::as_array) {
        for item in arr.iter().take(values.len()) {
            labels.push(opt_str(Some(item), 24)?.unwrap_or_default());
        }
    }
    Ok(MiniChart {
        kind,
        title,
        values,
        labels,
    })
}

fn parse_table(v: &Value) -> Result<CardTable> {
    let obj = v.as_object().context("table must be an object")?;
    let headers_arr = obj
        .get("headers")
        .and_then(Value::as_array)
        .context("table.headers must be an array")?;
    if headers_arr.is_empty() || headers_arr.len() > 6 {
        bail!("table.headers must have between 1 and 6 columns");
    }
    let mut headers = Vec::with_capacity(headers_arr.len());
    for h in headers_arr {
        headers.push(req_str(Some(h), "table.header", 48)?);
    }
    let rows_arr = obj
        .get("rows")
        .and_then(Value::as_array)
        .context("table.rows must be an array")?;
    let mut rows = Vec::with_capacity(rows_arr.len().min(12));
    for row in rows_arr.iter().take(12) {
        let cells = row.as_array().context("Each table row must be an array")?;
        let mut parsed = Vec::with_capacity(headers.len());
        for idx in 0..headers.len() {
            let cell = cells
                .get(idx)
                .map(|c| match c {
                    Value::String(s) => sanitize_text(s, 120),
                    Value::Number(n) => n.to_string(),
                    Value::Bool(b) => b.to_string(),
                    _ => String::new(),
                })
                .unwrap_or_default();
            parsed.push(cell);
        }
        rows.push(parsed);
    }
    Ok(CardTable { headers, rows })
}

fn parse_agenda(raw: &serde_json::Map<String, Value>) -> Result<CardBody> {
    let title = opt_str(raw.get("title"), 100)?.unwrap_or_else(|| "Agenda".into());
    let badge = opt_str(raw.get("badge"), 32)?;
    let groups_arr = raw
        .get("groups")
        .and_then(Value::as_array)
        .context("agenda requires a groups array")?;
    let mut groups = Vec::new();
    for g in groups_arr.iter().take(8) {
        let obj = g.as_object().context("Agenda group must be an object")?;
        let label = req_str(obj.get("label"), "group.label", 64)?;
        let slots_arr = obj
            .get("slots")
            .and_then(Value::as_array)
            .context("Agenda group requires slots")?;
        let mut slots = Vec::new();
        for s in slots_arr.iter().take(16) {
            let sobj = s.as_object().context("Agenda slot must be an object")?;
            slots.push(AgendaSlot {
                time: req_str(sobj.get("time"), "slot.time", 32)?,
                title: req_str(sobj.get("title"), "slot.title", 140)?,
                meta: opt_str(sobj.get("meta"), 180)?,
                action: None,
            });
        }
        groups.push(AgendaGroup { label, slots });
    }
    Ok(CardBody::Agenda {
        title,
        badge,
        groups,
    })
}

fn parse_list(raw: &serde_json::Map<String, Value>) -> Result<CardBody> {
    let title = req_str(raw.get("title"), "title", 100)?;
    let badge = opt_str(raw.get("badge"), 32)?;
    let rows_arr = raw
        .get("rows")
        .and_then(Value::as_array)
        .context("list requires a rows array")?;
    let mut rows = Vec::new();
    for r in rows_arr.iter().take(16) {
        let obj = r.as_object().context("List row must be an object")?;
        rows.push(ListRow {
            title: req_str(obj.get("title"), "row.title", 160)?,
            meta: opt_str(obj.get("meta"), 200)?,
            action: None,
        });
    }
    Ok(CardBody::List {
        title,
        badge,
        rows,
        actions: Vec::<Action>::new(),
    })
}

fn parse_weather(raw: &serde_json::Map<String, Value>) -> Result<WeatherCard> {
    let location = req_str(raw.get("location").or_else(|| raw.get("title")), "location", 100)?;
    let title = opt_str(raw.get("title"), 100)?.unwrap_or_else(|| location.clone());
    let condition = req_str(raw.get("condition"), "condition", 60)?;
    let sky = opt_str(raw.get("sky"), 24)?
        .filter(|s| {
            matches!(
                s.as_str(),
                "clear_day" | "clear_night" | "partly_cloudy" | "cloudy" | "rain" | "snow" | "storm" | "fog"
            )
        })
        .unwrap_or_else(|| "clear_day".into());
    let is_day = raw.get("is_day").and_then(Value::as_bool).unwrap_or(true);
    let temp_c = raw.get("temp_c").and_then(Value::as_f64).context("Missing temp_c")?;
    let feels_like_c = raw
        .get("feels_like_c")
        .and_then(Value::as_f64)
        .unwrap_or(temp_c);
    let high_c = raw.get("high_c").and_then(Value::as_f64).unwrap_or(temp_c);
    let low_c = raw.get("low_c").and_then(Value::as_f64).unwrap_or(temp_c);
    let wind_kmh = raw.get("wind_kmh").and_then(Value::as_f64).unwrap_or(0.0);
    let humidity_pct = raw
        .get("humidity_pct")
        .and_then(Value::as_u64)
        .map(|h| h.min(100) as u8);
    let hourly = raw
        .get("hourly")
        .and_then(|v| serde_json::from_value::<Vec<WeatherHour>>(v.clone()).ok())
        .unwrap_or_default()
        .into_iter()
        .take(24)
        .collect();
    let daily = raw
        .get("daily")
        .and_then(|v| serde_json::from_value::<Vec<WeatherDay>>(v.clone()).ok())
        .unwrap_or_default()
        .into_iter()
        .take(7)
        .collect();
    Ok(WeatherCard {
        title,
        location,
        condition,
        sky,
        is_day,
        temp_c,
        feels_like_c,
        high_c,
        low_c,
        wind_kmh,
        humidity_pct,
        hourly,
        daily,
    })
}

fn parse_link_actions(value: Option<&Value>) -> Result<Vec<CardLinkAction>> {
    let Some(arr) = value.and_then(Value::as_array) else {
        return Ok(Vec::new());
    };
    let mut actions = Vec::with_capacity(arr.len().min(4));
    for item in arr.iter().take(4) {
        let obj = item.as_object().context("Action must be an object")?;
        let label = req_str(obj.get("label"), "action.label", 48)?;
        let style = match obj.get("style").and_then(Value::as_str) {
            Some("primary") => ActionStyle::Primary,
            Some("danger") => ActionStyle::Danger,
            _ => ActionStyle::Secondary,
        };
        let url = match opt_str(obj.get("url"), 2048)? {
            Some(u) => Some(web_url(&u)?.to_string()),
            None => None,
        };
        let prompt = opt_str(obj.get("prompt"), 400)?;
        if url.is_none() && prompt.is_none() {
            bail!("Card action “{label}” must specify either a valid https:// url or a follow-up prompt");
        }
        actions.push(CardLinkAction {
            label,
            style,
            url,
            prompt,
        });
    }
    Ok(actions)
}

fn req_str(value: Option<&Value>, label: &str, max: usize) -> Result<String> {
    opt_str(value, max)?.with_context(|| format!("Missing or empty {label}"))
}

fn opt_str(value: Option<&Value>, max: usize) -> Result<Option<String>> {
    match value {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(s)) => {
            let clean = sanitize_text(s, max);
            Ok((!clean.is_empty()).then_some(clean))
        }
        Some(_) => bail!("Expected a text string"),
    }
}

fn sanitize_text(s: &str, max_chars: usize) -> String {
    let filtered: String = s.chars().filter(|&c| c != '\0').collect();
    let trimmed = filtered.trim();
    if trimmed.chars().count() <= max_chars {
        trimmed.to_owned()
    } else {
        let mut out: String = trimmed.chars().take(max_chars.saturating_sub(1)).collect();
        out.push('…');
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_javascript_and_non_http_urls() {
        let bad_article = json!({
            "card": {
                "kind": "article",
                "headline": "Test",
                "url": "javascript:alert(1)"
            }
        });
        assert!(parse_and_validate(&bad_article).is_err());

        let bad_source = json!({
            "card": {
                "kind": "custom",
                "title": "Metrics",
                "source": {"label": "Evil", "url": "file:///etc/passwd"},
                "metrics": [{"label": "CPU", "value": "1%"}]
            }
        });
        assert!(parse_and_validate(&bad_source).is_err());

        let bad_action = json!({
            "card": {
                "kind": "message_detail",
                "sender": "Alice",
                "body": "Hello",
                "actions": [{"label": "Click", "url": "javascript:void(0)"}]
            }
        });
        assert!(parse_and_validate(&bad_action).is_err());
    }

    #[test]
    fn validates_rich_message_article_and_custom_cards() {
        let msg_list = parse_and_validate(&json!({
            "card": {
                "kind": "message_list",
                "title": "Inbox",
                "badge": "Unread",
                "source": {"label": "Gmail", "url": "https://mail.google.com"},
                "refresh_prompt": "Check unread Gmail messages",
                "items": [
                    {"sender": "Maria", "subject": "Q4 Plan", "preview": "Updated numbers attached", "timestamp": "10:15", "unread": true}
                ]
            }
        }))
        .unwrap();
        assert_eq!(msg_list.source.unwrap().label, "Gmail");
        assert!(matches!(msg_list.body, CardBody::MessageList(_)));

        let custom = parse_and_validate(&json!({
            "card": {
                "kind": "custom",
                "title": "Laptop Comparison",
                "metrics": [
                    {"label": "M4 Pro", "value": "14-core", "delta": "+22%", "tone": "positive"},
                    {"label": "RAM", "value": "48 GB"}
                ],
                "chart": {"kind": "bars", "title": "Geekbench", "values": [18000, 22400], "labels": ["M3", "M4"]},
                "table": {"headers": ["Model", "Price"], "rows": [["Air", "$1299"], ["Pro", "$1999"]]},
                "sections": [{"label": "Notes", "bullets": ["Better battery", "Silent fan"]}],
                "actions": [{"label": "Compare specs", "prompt": "Compare battery life"}]
            }
        }))
        .unwrap();
        let CardBody::Custom(c) = custom.body else {
            panic!("expected custom card");
        };
        assert_eq!(c.metrics.len(), 2);
        assert_eq!(c.table.unwrap().rows.len(), 2);
        assert_eq!(c.chart.unwrap().values.len(), 2);
    }
}
