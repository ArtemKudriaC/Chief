"use strict";

const test = require("node:test");
const assert = require("node:assert/strict");
const pill = require("./pill.js");

function run(events, start = pill.initial()) {
  return events.reduce((s, [event, now]) => pill.reduce(s, event, now ?? 0), start);
}

test("listening shows the live transcript ticker, then working shows the action label", () => {
  let s = run([[{ type: "state", phase: "listening" }]]);
  assert.equal(s.mode, "listening");
  assert.equal(s.label, "Listening…");
  s = run([[{ type: "transcript", text: "открой телег" }]], s);
  assert.equal(s.label, "открой телег");
  s = run([[{ type: "state", phase: "thinking" }]], s);
  assert.equal(s.mode, "working");
  assert.equal(s.label, "Thinking…");
  s = run([[{ type: "state", phase: "acting" }], [{ type: "progress", text: "Clicking Search" }]], s);
  assert.equal(s.mode, "working");
  assert.equal(s.label, "Clicking Search");
  assert.equal(s.captionOpen, false);
});

test("interrupt shows Остановлено. for 1.2 s, then fades back to idle", () => {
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

test("a text reply opens the caption card; dismiss closes it", () => {
  let s = run([
    [{ type: "state", phase: "listening" }],
    [{ type: "state", phase: "thinking" }],
    [{ type: "assistant", delta: "Tomorrow: 3 meetings, ", reset: true }],
    [{ type: "assistant", delta: "first at 10:00.", reset: false }],
    [{ type: "state", phase: "idle" }],
  ]);
  assert.equal(s.captionOpen, true);
  assert.equal(s.reply, "Tomorrow: 3 meetings, first at 10:00.");
  assert.equal(s.label, "", "the pill drops the old command once the caption answers it");
  s = pill.reduce(s, { type: "dismiss" });
  assert.equal(s.captionOpen, false);
});

test("an action turn's short status stays in the pill and opens no caption", () => {
  const s = run([
    [{ type: "state", phase: "listening" }],
    [{ type: "state", phase: "acting" }],
    [{ type: "progress", text: "Готово." }],
    [{ type: "assistant", delta: "Готово.", reset: true }],
    [{ type: "state", phase: "idle" }],
  ]);
  assert.equal(s.captionOpen, false);
  assert.equal(s.mode, "idle");
  assert.equal(s.label, "Готово.");
});

test("an action turn that ends in a long error explanation still opens the caption", () => {
  const s = run([
    [{ type: "state", phase: "acting" }],
    [{ type: "assistant", delta: "I could not click Send: the Telegram window moved after capture, so the target shifted.", reset: true }],
  ]);
  assert.equal(s.captionOpen, true);
});

test("the next turn clears the previous caption", () => {
  let s = run([[{ type: "assistant", delta: "Answer", reset: true }]]);
  assert.equal(s.captionOpen, true);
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
