"use strict";

const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const pill = require("./pill.js");
const replyOverlay = require("./reply_overlay.js");

function run(events, start = pill.initial()) {
  return events.reduce((s, [event, now]) => pill.reduce(s, event, now ?? 0), start);
}

test("minimal Skydive indicator never renders partial or final transcripts in the top pill", () => {
  let s = run([[{ type: "state", phase: "listening" }]]);
  assert.equal(s.mode, "listening");
  assert.equal(s.label, "");
  s = run([[{ type: "transcript", text: "открой телег" }]], s);
  assert.equal(s.label, "", "partial/final transcripts stay hidden from top orb");
  s = run([[{ type: "state", phase: "thinking" }]], s);
  assert.equal(s.mode, "working");
  assert.equal(s.label, "");
  s = run([[{ type: "state", phase: "acting" }], [{ type: "progress", text: "Clicking Search" }]], s);
  assert.equal(s.mode, "working");
  assert.equal(s.captionOpen, false);
});

test("interrupt shows stopped mode for 1.2 s, then returns to idle", () => {
  let s = run([[{ type: "state", phase: "acting" }]]);
  s = run([[{ type: "state", phase: "idle" }, 1000], [{ type: "progress", text: "Остановлено." }, 1000]], s);
  assert.equal(s.mode, "stopped");
  assert.equal(s.label, "Остановлено.");
  s = pill.reduce(s, { type: "tick" }, 2199);
  assert.equal(s.mode, "stopped", "still showing just before 1.2 s");
  s = pill.reduce(s, { type: "tick" }, 2200);
  assert.equal(s.mode, "idle");
  assert.notEqual(s.label, "Остановлено.");
});

test("a new turn during the stop notice leaves stopped at once", () => {
  let s = run([[{ type: "progress", text: "Остановлено." }, 0]]);
  s = pill.reduce(s, { type: "state", phase: "listening" }, 300);
  assert.equal(s.mode, "listening");
});

test("text replies stream to the floating overlay and do not open a framed caption card", () => {
  let s = run([
    [{ type: "state", phase: "listening" }],
    [{ type: "state", phase: "thinking" }],
    [{ type: "assistant", delta: "Tomorrow: 3 meetings, ", reset: true }],
    [{ type: "assistant", delta: "first at 10:00.", reset: false }],
    [{ type: "state", phase: "idle" }],
  ]);
  assert.equal(s.captionOpen, false);
  assert.equal(s.reply, "Tomorrow: 3 meetings, first at 10:00.");
  assert.equal(s.label, "");
  s = pill.reduce(s, { type: "dismiss" });
  assert.equal(s.captionOpen, false);
});

test("the next turn clears previous reply state", () => {
  let s = run([[{ type: "assistant", delta: "Answer", reset: true }]]);
  assert.equal(s.reply, "Answer");
  s = pill.reduce(s, { type: "state", phase: "listening" });
  assert.equal(s.captionOpen, false);
  assert.equal(s.reply, "");
});

test("caption reading time is 5 s to 20 s", () => {
  assert.equal(pill.captionDismissMs(""), 5000);
  assert.equal(pill.captionDismissMs("x".repeat(100)), 7500);
  assert.equal(pill.captionDismissMs("x".repeat(5000)), 20000);
});

test("unknown events return the same state", () => {
  const s = pill.initial();
  assert.equal(pill.reduce(s, { type: "spend" }), s);
});

test("a memory notice shows for 2 s, survives the turn ending, and yields to listening", () => {
  let s = run([[{ type: "state", phase: "acting" }, 0], [{ type: "notice", text: "Запомнил: Browser: Dia" }, 100]]);
  assert.equal(s.mode, "notice");
  assert.equal(s.label, "Запомнил: Browser: Dia");
  s = pill.reduce(s, { type: "state", phase: "idle" }, 300);
  assert.equal(s.label, "Запомнил: Browser: Dia", "turn end keeps the notice");
  s = pill.reduce(s, { type: "tick" }, 2099);
  assert.equal(s.mode, "notice");
  s = pill.reduce(s, { type: "tick" }, 2100);
  assert.equal(s.mode, "idle");
  let t = run([[{ type: "notice", text: "Забыл: Browser: Dia" }, 0], [{ type: "state", phase: "listening" }, 500]]);
  assert.equal(t.mode, "listening");
  assert.equal(run([[{ type: "notice", text: "  " }, 0]]).mode, "idle");
});

test("pill visual states separate standby, open follow-up waiting, and active recording with Stop visibility", () => {
  // Standby (Always-On off): gray orb, Stop hidden.
  assert.deepEqual(
    pill.visualState({ mode: "idle", phase: "idle", alwaysOn: "off" }),
    { visual: "standby", stopVisible: false },
  );

  // Standby (Always-On listening): cyan orb, Stop hidden.
  assert.deepEqual(
    pill.visualState({ mode: "idle", phase: "idle", alwaysOn: "listening" }),
    { visual: "always_on", stopVisible: false },
  );

  // Open session waiting for user speech: distinct amber waiting state + Stop button visible,
  // even when Always-On is active and voiceCapture is set.
  assert.deepEqual(
    pill.visualState({
      mode: "idle",
      phase: "idle",
      followUpActive: true,
      voiceCapture: true,
      alwaysOn: "listening",
    }),
    { visual: "followup_waiting", stopVisible: true },
  );

  // Active speech recording: bright orange audio-reactive state + Stop button visible.
  assert.deepEqual(
    pill.visualState({
      mode: "listening",
      phase: "listening",
      followUpActive: false,
      voiceCapture: true,
      alwaysOn: "listening",
    }),
    { visual: "recording", stopVisible: true },
  );
});

test("style.css isolates Always-On standby from open follow-up waiting and active recording", () => {
  const css = fs.readFileSync(path.join(__dirname, "style.css"), "utf8");

  // Always-On standby rules MUST exclude open follow-up and active capture so they never paint over them.
  assert.match(
    css,
    /\.hud\[data-always-on="listening"\]\[data-mode="idle"\]:not\(\[data-followup\]\):not\(\[data-voice-capture\]\):not\(\.muted\)\s+\.orb\b/,
  );
  assert.match(
    css,
    /\.hud\[data-always-on="listening"\]\[data-mode="idle"\]:not\(\[data-followup\]\):not\(\[data-voice-capture\]\):not\(\.muted\)\s+\.orb-halo\b/,
  );
  assert.match(
    css,
    /\.hud\[data-always-on="paused"\]\[data-mode="idle"\]:not\(\[data-followup\]\):not\(\[data-voice-capture\]\)\s+\.orb\b/,
  );

  // Open follow-up waiting has its own calm amber breathing rule distinct from active recording.
  assert.match(
    css,
    /\.hud\[data-followup\]\[data-mode="idle"\]:not\(\.muted\)\s+\.orb\s*\{[^}]*orb-followup\b/s,
  );

  // Active voice-capture orange rule excludes silent follow-up waiting.
  assert.match(
    css,
    /\.hud\[data-voice-capture\]:not\(\[data-followup\]\):not\(\.muted\)\s+\.orb\b/,
  );
});

test("SkyDive reply overlay smoothly transitions mid-turn updates without keeping chat history", () => {
  let s = replyOverlay.initial();
  s = replyOverlay.reduce(s, { type: "stream", delta: "Проверяю курс NBP…", reset: true, surface: "light" });
  assert.equal(s.visible, true);
  assert.equal(s.surface, "light");
  assert.equal(s.current, "Проверяю курс NBP…");
  assert.equal(s.previous, "");
  assert.equal(s.superseded, false);

  // Mid-turn tool/escalation hold keeps previous text calmly dimmed instead of wiping instantly.
  s = replyOverlay.reduce(s, { type: "hold" });
  assert.equal(s.visible, true);
  assert.equal(s.superseded, true);
  assert.equal(s.current, "Проверяю курс NBP…");

  // Updated reply arrives: old thought glides into muted previous slot, new answer takes focus.
  const beforeSeq = s.swapSeq;
  s = replyOverlay.reduce(s, { type: "stream", delta: "Курс 4,0958 ", reset: true, surface: "light" });
  s = replyOverlay.reduce(s, { type: "stream", delta: "правильный для 09.12.2026.", reset: false });
  assert.equal(s.swapSeq, beforeSeq + 1);
  assert.equal(s.superseded, false);
  assert.equal(s.previous, "Проверяю курс NBP…");
  assert.equal(s.current, "Курс 4,0958 правильный для 09.12.2026.");

  // After the short hold window expires, previous collapses cleanly leaving only the current answer.
  s = replyOverlay.reduce(s, { type: "expire_previous" });
  assert.equal(s.previous, "");
  assert.equal(s.current, "Курс 4,0958 правильный для 09.12.2026.");

  // Explicit clear (new turn / Esc) wipes immediately.
  s = replyOverlay.reduce(s, { type: "clear" });
  assert.equal(s.visible, false);
  assert.equal(s.current, "");
  assert.equal(s.previous, "");
  assert.equal(s.surface, "light");
});

test("overlay.css ships adaptive frosted light theme for bright screens and light macOS", () => {
  const css = fs.readFileSync(path.join(__dirname, "overlay.css"), "utf8");
  assert.match(css, /\.reply-overlay\[data-surface="light"\]/);
  assert.match(css, /\.anchored-reply\[data-surface="light"\]/);
  assert.match(css, /@media\s*\(prefers-color-scheme:\s*light\)/);
  assert.match(css, /\.reply-prev\.is-clearing/);
  assert.match(css, /\.reply-text\.is-superseded/);
  assert.match(css, /\.reply-typing-dot/);
});

test("anchored placement picks clear side around menu-bar clock, Safari weather block, and second concurrent annotation", () => {
  const viewport = { width: 1512, height: 982 };

  // 1. Menu-bar clock at top-right -> below and shifted left, never covering clock, menu bar, or Chief pill.
  const clock = { x: 1384, y: 4, width: 112, height: 24 };
  const clockPlace = replyOverlay.chooseAnchoredPlacement({
    viewport,
    target: clock,
    compact: true,
    avoidRects: [],
  });
  assert.equal(clockPlace.side, "below");
  assert.ok(clockPlace.top >= 40, `below menu bar: got top=${clockPlace.top}`);
  assert.ok(clockPlace.left < clock.x, "shifted slightly left of top-right clock");
  assert.equal(clockPlace.overlap, 0);

  // Connector line stops cleanly outside the clock rect so digits remain unobstructed.
  const seg = replyOverlay.computeConnectorLine(clock, clockPlace.boxRect, clockPlace.side);
  assert.ok(seg.y2 >= clock.y + clock.height + 3, "line stops below clock digits");

  // 2. Safari weather block on left-center -> right side with locked maxWidth, zero overlap.
  const weather = { x: 220, y: 200, width: 320, height: 260 };
  const weatherPlace = replyOverlay.chooseAnchoredPlacement({
    viewport,
    target: weather,
    compact: false,
    avoidRects: [clockPlace.boxRect],
  });
  assert.equal(weatherPlace.side, "right");
  assert.ok(weatherPlace.left >= weather.x + weather.width + 12);
  assert.equal(weatherPlace.overlap, 0);

  // 3. Target hugged against the right edge -> flips to left side without overlapping target.
  const rightCard = { x: 1200, y: 320, width: 280, height: 180 };
  const leftPlace = replyOverlay.chooseAnchoredPlacement({
    viewport,
    target: rightCard,
    compact: false,
    avoidRects: [],
  });
  assert.equal(leftPlace.side, "left");
  assert.ok(leftPlace.left + leftPlace.boxRect.width <= rightCard.x - 10);
  assert.equal(leftPlace.overlap, 0);
});
