// Chief HUD — renders typed `chief:event` payloads from Rust. No framework,
// no bundler, no innerHTML from data (textContent only).
"use strict";

const { invoke } = window.__TAURI__.core;
const { listen } = window.__TAURI__.event;

const $ = (sel, root = document) => root.querySelector(sel);
const hud = $("#hud");
const stateEl = $("#state");
const turn = $("#turn");
const userEl = $("#user");
const assistantEl = $("#assistant");
const cardsEl = $("#cards");
const bars = [...document.querySelectorAll(".wave i")];
const MAX_CARDS = 4;

if (/Mac/i.test(navigator.platform)) document.documentElement.classList.add("macos");

// ---------------------------------------------------------------- auto height

let lastHeight = 0;
let resizeQueued = false;
const reportHeight = () => {
  resizeQueued = false;
  const h = Math.ceil(hud.getBoundingClientRect().height);
  if (h !== lastHeight) {
    lastHeight = h;
    invoke("hud_resize", { height: h }).catch(() => {});
  }
};
new ResizeObserver(() => {
  if (!resizeQueued) {
    resizeQueued = true;
    requestAnimationFrame(reportHeight);
  }
}).observe(hud);

// ---------------------------------------------------------------- waveform
// Idle: static bars, no animation loop (keeps idle CPU ~0).
// Active: rAF loop eases toward the latest mic level (Phase 3) or a synthetic pulse.

let phase = "idle";
let level = 0;          // last real RMS 0..1
let levelAt = 0;        // timestamp of last real level
let raf = 0;
const shape = [0.55, 0.85, 1, 0.8, 0.5];
const cur = bars.map(() => 0);

function waveTick(t) {
  const real = t - levelAt < 250;
  bars.forEach((b, i) => {
    let target;
    if (real) target = Math.min(1, level * 3.2) * shape[i];
    else if (phase === "thinking") target = 0.25 + 0.25 * Math.sin(t / 260 + i * 0.9);
    else target = (0.25 + 0.35 * Math.abs(Math.sin(t / 180 + i * 1.3))) * shape[i];
    cur[i] += (target - cur[i]) * 0.35;
    b.style.setProperty("--l", cur[i].toFixed(3));
  });
  raf = requestAnimationFrame(waveTick);
}

function setPhase(p, label) {
  phase = p;
  hud.dataset.phase = p;
  stateEl.textContent = label;
  if (p === "idle") {
    cancelAnimationFrame(raf);
    raf = 0;
    bars.forEach((b, i) => { cur[i] = 0; b.style.setProperty("--l", "0"); });
    assistantEl.classList.remove("streaming");
  } else if (!raf) {
    raf = requestAnimationFrame(waveTick);
  }
  if (p === "listening") {
    userEl.textContent = "";
    assistantEl.textContent = "";
  }
  syncTurn();
}

function syncTurn() {
  turn.hidden = !userEl.textContent && !assistantEl.textContent;
}

// ---------------------------------------------------------------- cards

const tpl = $("#tpl-card");

function el(tag, cls, text) {
  const n = document.createElement(tag);
  if (cls) n.className = cls;
  if (text != null) n.textContent = text;
  return n;
}

function button(cardId, action, small) {
  const b = el("button", `btn ${action.style}${small ? " sm" : ""}`, action.label);
  b.addEventListener("click", (e) => {
    e.stopPropagation();
    invoke("card_action", { cardId, actionId: action.id }).catch(console.error);
  });
  return b;
}

function actionsRow(cardId, actions) {
  const row = el("div", "actions");
  actions.forEach((a) => row.append(button(cardId, a)));
  return row;
}

function rowText(title, meta) {
  const t = el("div", "row-text");
  t.append(el("div", "row-title", title));
  if (meta) t.append(el("div", "row-meta", meta));
  return t;
}

const renderers = {
  list(c, body) {
    const rows = el("div", "rows");
    for (const r of c.rows) {
      const row = el("div", "row");
      row.append(rowText(r.title, r.meta));
      if (r.action) row.append(button(c.id, { ...r.action, id: `${r.action.id}:${c.rows.indexOf(r)}` }, true));
      rows.append(row);
    }
    body.append(rows);
    if (c.actions.length) body.append(actionsRow(c.id, c.actions));
  },

  detail(c, body) {
    if (c.subtitle) body.append(el("div", "subtitle", c.subtitle));
    body.append(el("p", "body-text", c.body));
    if (c.section) {
      const d = el("details", "section");
      d.append(el("summary", null, c.section.label), el("pre", null, c.section.body));
      body.append(d);
    }
    if (c.actions.length) body.append(actionsRow(c.id, c.actions));
  },

  agenda(c, body) {
    c.groups.forEach((g, gi) => {
      body.append(el("div", "group-label", g.label));
      g.slots.forEach((s, si) => {
        const slot = el("div", "slot");
        slot.append(el("span", "slot-time", s.time), rowText(s.title, s.meta));
        if (s.action) slot.append(button(c.id, { ...s.action, id: `${s.action.id}:${gi}.${si}` }, true));
        body.append(slot);
      });
    });
  },

  confirm(c, body, card) {
    card.classList.add("confirm");
    body.append(el("p", "summary", c.summary));
    if (c.detail) body.append(el("div", "mono", c.detail));
    const foot = el("div", "actions");
    foot.style.alignItems = "center";
    const hint = el("span", "hint", "Say “Yes” / “Да” or");
    hint.style.marginRight = "auto";
    const lock = (b) => b.addEventListener("click", () => foot.querySelectorAll("button").forEach((x) => (x.disabled = true)));
    const yes = button(c.id, c.primary);
    const no = button(c.id, c.secondary);
    lock(yes); lock(no);
    foot.append(hint, no, yes);
    body.append(foot);
  },
};

function renderCard(c) {
  const card = tpl.content.firstElementChild.cloneNode(true);
  card.dataset.id = c.id;
  card.dataset.kind = c.kind;
  if (c.collapsed) card.classList.add("collapsed");
  $(".card-title", card).textContent = c.title;
  const badge = $(".badge", card);
  if (c.badge) { badge.textContent = c.badge; badge.hidden = false; }
  const body = $(".card-body", card);
  (renderers[c.kind] || (() => body.append(el("p", "body-text", `Unknown card: ${c.kind}`))))(c, body, card);

  $(".card-head", card).addEventListener("click", () => card.classList.toggle("collapsed"));
  $(".dismiss", card).addEventListener("click", (e) => {
    e.stopPropagation();
    removeCard(c.id, true);
  });
  return card;
}

function upsertCard(c) {
  const next = renderCard(c);
  const prev = cardsEl.querySelector(`[data-id="${CSS.escape(c.id)}"]`);
  if (prev) {
    if (prev.classList.contains("collapsed") !== !!c.collapsed) next.classList.toggle("collapsed", prev.classList.contains("collapsed"));
    next.style.animation = "none";
    prev.replaceWith(next);
    return;
  }
  cardsEl.prepend(next);
  const live = [...cardsEl.children].filter((n) => !n.classList.contains("leaving"));
  live.slice(MAX_CARDS).forEach((n) => removeCard(n.dataset.id, true));
}

function removeCard(id, notify) {
  const card = cardsEl.querySelector(`[data-id="${CSS.escape(id)}"]`);
  if (!card || card.classList.contains("leaving")) return;
  card.classList.add("leaving");
  card.addEventListener("animationend", () => card.remove(), { once: true });
  if (notify) invoke("card_dismissed", { cardId: id }).catch(() => {});
}

// ---------------------------------------------------------------- events from rust

const handlers = {
  state: (e) => setPhase(e.phase, e.label),
  transcript(e) {
    userEl.textContent = e.text;
    userEl.classList.toggle("partial", !e.is_final);
    syncTurn();
  },
  assistant(e) {
    if (e.reset) assistantEl.textContent = e.delta;
    else assistantEl.textContent += e.delta;
    assistantEl.classList.add("streaming");
    syncTurn();
  },
  card: (e) => upsertCard(e.card),
  dismiss_card: (e) => removeCard(e.id, false),
  clear_cards: () => [...cardsEl.children].forEach((n) => removeCard(n.dataset.id, false)),
  level(e) { level = e.rms; levelAt = performance.now(); },
  mic(e) {
    hud.classList.toggle("muted", !e.enabled);
    $("#btn-mic").setAttribute("aria-pressed", String(e.enabled));
    $("#btn-mic").title = e.enabled ? "Mute mic" : "Unmute mic";
  },
  spend() {},
};

// Ask Rust for a state snapshot only once the listener is live (no lost events).
listen("chief:event", ({ payload }) => {
  const h = handlers[payload.type];
  if (h) h(payload);
}).then(() => invoke("hud_ready")).catch(console.error);

// ---------------------------------------------------------------- header buttons

$("#btn-stop").addEventListener("click", () => invoke("stop"));
$("#btn-mic").addEventListener("click", () => invoke("mic_toggle"));
$("#btn-close").addEventListener("click", () => invoke("hud_hide"));

// Debug: ⌥-click the name pushes sample cards (also: tray menu / global shortcut).
$(".name").addEventListener("click", (e) => { if (e.altKey) invoke("debug_push_samples"); });

reportHeight();
