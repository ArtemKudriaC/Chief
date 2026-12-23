//! Frozen OS inputs for the existing binary's offline verification path.
use std::collections::VecDeque;
use std::sync::Arc;
use std::time::Instant;

use serde::Deserialize;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

use crate::brain::fast_path::{match_fast_path, match_fast_path_with_running, FastPathPlan};
use crate::brain::turn_gate::{classify_turn, Classification, RollingContext};
use crate::brain::{
    build_user_message_with_context, last_turn_involved_screen, register_round_one_crop,
    request_body_with_options, select_initial_model, Model, TurnRecord,
};
use crate::config::Config;
use crate::os::ax::{OpenWindowSummary, RunningAppRecord};
use crate::os::coords::{DisplayGeometry, LogicalPoint, LogicalRect};
use crate::os::live_capture::LiveFrame;
use crate::tools::screen_index::{
    compact_ax_role, decide_visual_attachment, decide_visual_attachment_with_history,
    decide_visual_attachment_with_truncation, should_attach_screen_context,
    should_attach_screen_context_in_dialogue, should_attach_screen_context_with_history,
    ScreenIndex, ScreenNode, VisualAttachDecision,
};
use crate::tools::sequence::{replay_verified_undo_edit, UiActBlocked};
use crate::tools::{Registry, ToolSession};

#[derive(Deserialize)]
struct Fixture {
    app_name: String,
    window_title: String,
    window_rect: LogicalRect,
    display: Display,
    active_url: Option<String>,
    nodes: Vec<Node>,
    open_windows: Vec<Window>,
}

#[derive(Deserialize)]
struct Display {
    id: u32,
    bounds: LogicalRect,
    scale: f64,
}

#[derive(Deserialize)]
struct Node {
    depth: usize,
    #[serde(flatten)]
    screen: ScreenNode,
}

#[derive(Deserialize)]
struct Window {
    app_name: String,
    title: String,
    rect: LogicalRect,
}

impl Fixture {
    fn index(&self) -> ScreenIndex {
        ScreenIndex {
            captured_at: Instant::now(),
            app_name: self.app_name.clone(),
            pid: 1,
            window_title: self.window_title.clone(),
            display: DisplayGeometry::new(
                self.display.id,
                self.display.bounds,
                self.display.scale,
                self.display.bounds.height,
            ),
            window_rect: self.window_rect,
            frame_fingerprint: 1,
            nodes: self
                .nodes
                .iter()
                .map(|node| ScreenNode {
                    role: compact_ax_role(&node.screen.role),
                    ..node.screen.clone()
                })
                .collect(),
            ax_elapsed_ms: 0,
            ax_timed_out: false,
            ocr_elapsed_ms: 0,
            delta: Default::default(),
            cursor: None,
            hovered_node_id: None,
            selected_text: None,
            active_url: self.active_url.clone(),
            screen_text: None,
            open_windows: self
                .open_windows
                .iter()
                .map(|window| OpenWindowSummary {
                    pid: 1,
                    app_name: window.app_name.clone(),
                    title: window.title.clone(),
                    rect: window.rect.into(),
                })
                .collect(),
        }
    }
}

fn dia() -> Fixture {
    serde_json::from_str(include_str!("fixtures/dia-gemini.json")).unwrap()
}

fn search_winner(index: &ScreenIndex) -> (usize, LogicalRect) {
    let Some(FastPathPlan::Highlight {
        node_id,
        label,
        from_ax,
        rect,
        ..
    }) = match_fast_path("Подсвети поиск", Some(index), &[])
    else {
        panic!("expected local AX highlight");
    };
    assert!(from_ax);
    assert_eq!(label, "Search chats");
    (node_id, rect)
}

#[test]
fn deep_web_ax_search_targets_the_depth_ten_button() {
    let fixture = dia();
    assert_eq!(
        fixture.active_url.as_deref(),
        Some("https://gemini.google.com/")
    );
    let (id, rect) = search_winner(&fixture.index());
    let node = fixture
        .nodes
        .iter()
        .find(|node| node.screen.id == id)
        .unwrap();
    assert_eq!((node.depth, node.screen.role.as_str()), (10, "AXButton"));
    assert_eq!(rect, LogicalRect::new(208.0, 89.0, 36.0, 36.0));
}

#[test]
fn search_ignores_the_deepseek_session_collision() {
    let mut index = dia().index();
    // The captured tab strip did not expose a Deepseek Session label. Reuse an
    // observed browser control for the adversarial label without changing the capture.
    if !index
        .nodes
        .iter()
        .any(|node| node.text == "Deepseek Session")
    {
        let control = index
            .nodes
            .iter_mut()
            .find(|node| node.text == "Go back")
            .unwrap();
        control.text = "Deepseek Session".into();
    }
    assert!(index
        .nodes
        .iter()
        .any(|node| node.text == "Deepseek Session"));
    search_winner(&index);
    index.nodes.retain(|node| node.text != "Search chats");
    assert!(match_fast_path("Подсвети поиск", Some(&index), &[]).is_none());
}

#[test]
fn phonetic_dia_aliases_wake_a_hidden_application() {
    let fixture = dia();
    let running = [RunningAppRecord {
        pid: 1,
        app_name: fixture.app_name,
        bundle_id: "company.thebrowser.dia".into(),
        hidden: true,
    }];
    for prompt in ["Открой Дія", "Перейди в D.U."] {
        let plan = match_fast_path_with_running(prompt, None, &[], &running).unwrap();
        assert_eq!(plan.tool_name(), "open_app");
        assert_eq!(
            plan,
            FastPathPlan::SwitchApp {
                pid: 1,
                app_name: "Dia".into(),
                from_background_apps: true,
            }
        );
    }
}

#[test]
fn clear_overlay_is_a_local_plan() {
    let plan = match_fast_path("Убери рамку", None, &[]).unwrap();
    assert_eq!(plan.tool_name(), "overlay");
    assert_eq!(plan, FastPathPlan::ClearOverlay);
}

#[tokio::test]
async fn single_action_routes_to_haiku_chains_to_sonnet_and_registers_round_one_window_vision() {
    let index = dia().index();
    let prompt = "Напиши сюда: что делать дальше";
    let running = ["Telegram".to_string()];
    assert_eq!(
        select_initial_model(&Config::default(), prompt, false, &running).id(),
        "claude-haiku-5-5"
    );
    for chain in ["Нажми Cmd+T, потом напиши привет", "Напиши привет в Telegram"] {
        assert_eq!(
            select_initial_model(&Config::default(), chain, false, &running).id(),
            "claude-sonnet-5-5"
        );
    }
    assert!(should_attach_screen_context(prompt, Some(&index.app_name)));
    assert!(matches!(
        decide_visual_attachment(prompt, &index),
        VisualAttachDecision::AttachLatestCrop { .. }
    ));

    // Blank pixels preserve the captured display geometry. No screenshot is stored.
    let width = (index.display.bounds.width * index.display.backing_scale).round() as u32;
    let height = (index.display.bounds.height * index.display.backing_scale).round() as u32;
    let frame = LiveFrame {
        display: index.display,
        width,
        height,
        bgra: Arc::new(vec![128; (width * height * 4) as usize]),
        fingerprint: 1,
    };
    let mut tools = ToolSession::default();
    let (jpeg, geometry) =
        register_round_one_crop(&mut tools, frame, index.window_rect, Vec::new())
            .await
            .expect("active-window Vision crop");
    assert_eq!(geometry.container, index.window_rect);
    assert_eq!(tools.attached_image_frame(), Some(&geometry));
    assert_eq!(
        geometry.image_point_to_logical(crate::os::coords::ImagePoint { x: 0.0, y: 0.0 }),
        Some(LogicalPoint {
            x: index.window_rect.x,
            y: index.window_rect.y
        }),
    );
    let round_one =
        build_user_message_with_context(prompt, Some(&jpeg), Some("[Live ScreenIndex] App: Dia"));
    assert!(round_one["content"]
        .as_array()
        .unwrap()
        .iter()
        .any(|block| { block["type"] == "image" && block["source"]["data"] == jpeg }));
}

#[test]
fn affirmative_immediately_after_a_screen_turn_starts_on_haiku_with_text_screen_context() {
    let index = dia().index();
    let history = VecDeque::from([TurnRecord {
        messages: vec![build_user_message_with_context(
            "Подсвети поиск",
            None,
            Some("[Screen context] Local GUI action"),
        )],
    }]);
    let previous_screen = last_turn_involved_screen(&history);
    assert!(previous_screen);
    let config = Config::default();
    assert_eq!(
        select_initial_model(&config, "Да.", previous_screen, &[]).id(),
        "claude-haiku-5-5"
    );
    assert!(should_attach_screen_context_with_history(
        "Да.",
        Some("Dia"),
        previous_screen
    ));
    assert!(matches!(
        decide_visual_attachment_with_history("Да.", &index, previous_screen),
        VisualAttachDecision::TextOnly
    ));
    assert_eq!(select_initial_model(&config, "Да.", false, &[]), Model::Haiku);
}

#[test]
fn informational_question_stays_on_haiku_without_a_screen() {
    let finder: Fixture = serde_json::from_str(include_str!("fixtures/finder.json")).unwrap();
    let prompt = "Сколько секунд в часе?";
    assert_eq!(
        select_initial_model(&Config::default(), prompt, true, &[]).id(),
        "claude-haiku-5-5"
    );
    assert!(!should_attach_screen_context_with_history(
        prompt,
        Some(&finder.app_name),
        true
    ));
}

#[test]
fn undo_is_local_after_journaling_a_verified_type_text_edit() {
    let text = "что делать дальше";
    let (pid, before, after) = replay_verified_undo_edit(dia().window_rect.into(), text);
    assert_eq!((pid, before.as_str(), after.as_str()), (1, "", text));
    let plan = match_fast_path("Откати", None, &[]).unwrap();
    assert_eq!(plan, FastPathPlan::UndoLastAction);
    assert_eq!(plan.tool_name(), "ui_act");
}

#[test]
fn messaging_input_guard_returns_an_explicit_unexecuted_batch() {
    let telegram: Fixture = serde_json::from_str(include_str!("fixtures/telegram.json")).unwrap();
    let mut session = ToolSession::default();
    session.set_live_screen_index(telegram.index());
    let input = json!({"steps": [
        {"op": "click", "target": {"rect_norm": {"x": 0.67, "y": 0.4, "width": 0.02, "height": 0.02}}},
        {"op": "type_text", "text": "не выполняй"},
    ]});
    let dir = tempfile::tempdir().unwrap();
    let registry = Registry::new(dir.path()).unwrap();
    let blocked = match registry.prepare("ui_act", &input, &mut session) {
        Ok(_) => panic!("guard unexpectedly prepared a right-pane click"),
        Err(error) => error
            .downcast::<UiActBlocked>()
            .expect("structured ui_act error"),
    };
    let payload = blocked.payload();
    assert_eq!(payload["ok"], false);
    assert_eq!(payload["blocked"], true);
    assert!(payload["reason"].as_str().unwrap().contains(">= 45%"));
    assert_eq!(payload["completed_steps"], 0);
    assert_eq!(payload["unexecuted_steps"], input["steps"]);
    assert!(payload["unconfirmed_step"].is_null());
}

fn static_prefix(body: &Value) -> Vec<u8> {
    serde_json::to_vec(&json!({"tools": body["tools"], "system": [body["system"][0]]})).unwrap()
}

#[test]
fn haiku_and_sonnet_static_cache_prefixes_are_frozen() {
    let dir = tempfile::tempdir().unwrap();
    let registry = Registry::new(dir.path()).unwrap();
    for (model, tool_count, digest) in [
        (Model::Haiku, 16, "594866ae9148bd80aae82125099d32bc33a51ed4638eeb390732c61f7970e869"),
        (Model::Sonnet, 16, "594866ae9148bd80aae82125099d32bc33a51ed4638eeb390732c61f7970e869"),
    ] {
        let build = |text, memory, voice, hint| {
            request_body_with_options(
                model,
                &[json!({"role": "user", "content": text})],
                registry.definitions_for_model(model, true).0,
                memory,
                voice,
                Some(hint),
                !voice,
            )
        };
        let one = build("Поиск", "A", false, "Hint A");
        let two = build("Ответь", "B", true, "Hint B");
        assert_eq!(
            one["system"][0]["text"].as_str().unwrap().chars().count(),
            4571
        );
        assert_eq!(
            one["tools"]
                .as_array()
                .unwrap()
                .iter()
                .filter(|tool| tool.get("type").is_none())
                .count(),
            tool_count
        );
        assert_ne!(one["system"][1], two["system"][1]);
        assert_eq!(static_prefix(&one), static_prefix(&two));
        let learned = crate::memory::upsert(
            crate::memory::TEMPLATE,
            crate::memory::Section::Preferences,
            "Browser",
            "Dia",
        )
        .unwrap();
        let three = request_body_with_options(
            model,
            &[json!({"role": "user", "content": "Поиск"})],
            registry.definitions_for_model(model, true).0,
            &learned,
            false,
            Some("Hint A"),
            true,
        );
        assert_eq!(static_prefix(&one), static_prefix(&three), "an auto-saved fact must not touch the cached prefix");
        assert!(three["system"][0]["cache_control"].is_object());
        assert!(three["system"][1].to_string().contains("Browser: Dia"));
        assert_eq!(
            format!("{:x}", Sha256::digest(static_prefix(&one))),
            digest,
            "{model:?}"
        );
    }
}

#[test]
fn multi_turn_browser_form_dialogue_stays_grounded_and_accepts_confirmation() {
    let index = dia().index();
    let start = Instant::now();
    let mut rolling = RollingContext::default();

    // Cold Turn 1 via hotkey (no magic screen keywords) on a dense Dia invoice form must attach
    // both ScreenIndex and the active-window crop immediately.
    let cold_invoice_check =
        "Э-э-э, посмотри курс и сравни, правильно ли я его за-заполнил на этот день .";
    assert!(should_attach_screen_context_in_dialogue(
        cold_invoice_check,
        Some("Dia"),
        false,
        false,
        true
    ));
    assert_eq!(
        decide_visual_attachment_with_truncation(cold_invoice_check, &index, false, true),
        VisualAttachDecision::AttachLatestCrop { reason: "truncated_screen_index" }
    );

    // Turn 1: user asks to check a dense Dia form (truncated ScreenIndex) -> screen + crop attached.
    assert!(should_attach_screen_context_in_dialogue(
        "Всё тут правильно запомнил я.",
        Some("Dia"),
        false,
        false,
        true
    ));
    assert_eq!(
        decide_visual_attachment_with_truncation("Всё тут правильно запомнил я.", &index, false, true),
        VisualAttachDecision::AttachLatestCrop { reason: "truncated_screen_index" }
    );
    rolling.note_screen_app("Dia", start);

    // Turns 2-5: clarifying follow-ups on the same Dia window keep screen + crop attached.
    for (offset_secs, prompt) in [
        (9, "Ну, например, э-э-э, курс правильный ?"),
        (13, "Валюты, да."),
        (19, "Курс NBP на этот день."),
        (24, "Так ты видишь ."),
    ] {
        let now = start + std::time::Duration::from_secs(offset_secs);
        let same_app = rolling.same_screen_app(Some("Dia"), now);
        assert!(same_app, "Dia dialogue should remain active at +{offset_secs}s");
        assert!(
            should_attach_screen_context_in_dialogue(prompt, Some("Dia"), true, same_app, true),
            "follow-up lost screen context: {prompt:?}"
        );
        assert_eq!(
            decide_visual_attachment_with_truncation(prompt, &index, true, true),
            VisualAttachDecision::AttachLatestCrop { reason: "truncated_screen_index" },
            "truncated form follow-up stayed blind TextOnly: {prompt:?}"
        );
        rolling.note_screen_app("Dia", now);
    }

    // Turn 6 -> Turn 7: Chief offers to verify or describes screen without trailing '?' and user says "Да.".
    let t6 = start + std::time::Duration::from_secs(30);
    let reply = "Да, вижу счёт в Dia. Могу проверить курс NBP на эту дату.";
    rolling.note_reply(reply, t6);
    rolling.note_screen_app("Dia", t6);

    let t7 = start + std::time::Duration::from_secs(36);
    assert!(rolling.awaiting_answer(t7));
    assert_eq!(
        classify_turn(
            "Да.",
            true,
            rolling.awaiting_answer(t7),
            rolling.same_screen_app(Some("Dia"), t7)
        ),
        Classification::Action
    );

    // Even if Chief's Turn 6 reply had no offer or '?', bare "Да." in an active non-AlwaysOn
    // screen dialogue or open text-only dialogue still passes through instead of being dropped.
    rolling.note_reply_with_action("Да, вижу открытую страницу с инвойсом в Dia.", false, t6);
    assert!(rolling.open_dialogue_without_action(t7));
    assert_eq!(
        classify_turn(
            "Да.",
            true,
            rolling.awaiting_answer(t7),
            rolling.same_screen_app(Some("Dia"), t7) || rolling.open_dialogue_without_action(t7)
        ),
        Classification::Action
    );
    assert_eq!(
        classify_turn(
            "Ага.",
            true,
            rolling.awaiting_answer(t7),
            rolling.open_dialogue_without_action(t7)
        ),
        Classification::Action
    );

    // Meta-commands like "Повтори." do not attach unnecessary screen captures.
    assert!(!should_attach_screen_context_in_dialogue("Повтори.", Some("Dia"), true, true, true));
}
