"use strict";

const { invoke } = window.__TAURI__.core;
const { listen } = window.__TAURI__.event;

const $ = (selector, root = document) => root.querySelector(selector);
const root = document.documentElement;
const hud = $("#hud");
const hudContent = $("#hud-content");
const caption = $("#caption");
const content = $("#content");
const stateEl = $("#state");
const whisperBadge = $("#whisper-badge");
const visionBadge = $("#vision-badge");
const visionBadgeLabel = $("#vision-badge-label");
const turn = $("#turn");
const userEl = $("#user");
const assistantEl = $("#assistant");
const summaryToggle = $("#btn-summary-toggle");
const sourcesEl = $("#sources");
const cardsEl = $("#cards");
const stopButton = $("#btn-stop");
const micButton = $("#btn-mic");
const copyButton = $("#btn-copy");
const composer = $("#composer");
const textInput = $("#text-input");
const regionPreview = $("#region-preview");
const regionThumb = $("#region-thumb");
const regionMeta = $("#region-meta");
const tpl = $("#tpl-card");
const bars = [...document.querySelectorAll(".wave i")];
const reducedMotion = matchMedia("(prefers-reduced-motion: reduce)");
const MAX_CARDS = 4;

if (/Mac/i.test(navigator.platform)) root.classList.add("macos");

let maxHeight = Math.max(280, Math.floor(screen.height * 0.55));
root.style.setProperty("--hud-max-height", `${maxHeight}px`);

let sentHeight = 0;
let sentExpanded = false;
let pendingResize = 0;
let resizing = false;

function syncScrollEdges() {
  const canScroll = content.scrollHeight - content.clientHeight > 3;
  content.toggleAttribute("data-more-above", canScroll && content.scrollTop > 1);
  content.toggleAttribute(
    "data-more-below",
    canScroll && content.scrollHeight - content.clientHeight - content.scrollTop > 2,
  );
}

function reportHeight() {
  pendingResize = 0;
  if (resizing) return;

  const height = Math.ceil(Math.min(hudContent.scrollHeight, maxHeight));
  const expanded = !caption.hidden;
  if (height === sentHeight && expanded === sentExpanded) return;
  sentHeight = height;
  sentExpanded = expanded;
  resizing = true;

  invoke("hud_resize", { height, expanded }).then((limit) => {
    if (Number.isFinite(limit) && limit !== maxHeight) {
      maxHeight = limit;
      root.style.setProperty("--hud-max-height", `${limit}px`);
    }
  }).catch(console.error).finally(() => {
    resizing = false;
    const latest = Math.ceil(Math.min(hudContent.scrollHeight, maxHeight));
    if (latest !== sentHeight) queueResize();
  });
}

function queueResize() {
  if (!pendingResize) pendingResize = requestAnimationFrame(reportHeight);
}

hud.style.height = `${hudContent.offsetHeight}px`;
new ResizeObserver(() => {
  hud.style.height = `${hudContent.offsetHeight}px`;
  syncScrollEdges();
}).observe(hudContent);
new ResizeObserver(queueResize).observe(hud);
new ResizeObserver(syncScrollEdges).observe(content);
new ResizeObserver(syncScrollEdges).observe(cardsEl);
new ResizeObserver(syncScrollEdges).observe(turn);
content.addEventListener("scroll", syncScrollEdges, { passive: true });

let phase = "idle";
let pill = window.ChiefPill.initial();
let stopTimer = 0;
let noticeTimer = 0;
let dismissTimer = 0;
let captionHovered = false;
let captionShown = false;
let micEnabled = true;
let voiceCapture = false;
let followUpActive = false;
let whisperMode = false;
let assistantRaw = "";
let summaryExpanded = false;
let sourceUrls = [];
let levelAt = -Infinity;
let raf = 0;
const levelHistory = bars.map(() => 0);
const amplitudes = bars.map(() => 0);

function pushAudioLevel(raw) {
  const value = Number.isFinite(raw) ? Math.max(0, Math.min(1, raw)) : 0;
  levelHistory.shift();
  levelHistory.push(value);
  levelAt = performance.now();
  if (reducedMotion.matches) {
    bars.forEach((bar, index) => {
      bar.style.setProperty("--l", levelHistory[index].toFixed(3));
    });
  }
}

function waveTick(time) {
  const stale = time - levelAt > 160;
  bars.forEach((bar, index) => {
    const target = stale ? 0 : levelHistory[index];
    const rate = target > amplitudes[index] ? 0.55 : 0.25;
    amplitudes[index] += (target - amplitudes[index]) * rate;
    if (target === 0 && amplitudes[index] < 0.01) amplitudes[index] = 0;
    bar.style.setProperty("--l", amplitudes[index].toFixed(3));
  });
  raf = requestAnimationFrame(waveTick);
}

function syncWave() {
  const voice = phase === "speaking" || ((phase === "listening" || voiceCapture || followUpActive) && micEnabled);
  if (voice && !reducedMotion.matches) {
    if (!raf) raf = requestAnimationFrame(waveTick);
    return;
  }

  cancelAnimationFrame(raf);
  raf = 0;
  bars.forEach((bar, index) => {
    levelHistory[index] = 0;
    amplitudes[index] = 0;
    bar.style.removeProperty("--l");
  });
}

reducedMotion.addEventListener("change", syncWave);

function applyPill(event) {
  pill = window.ChiefPill.reduce(pill, event, performance.now());
  hud.dataset.mode = pill.mode;
  stateEl.textContent = followUpActive && pill.mode === "idle" ? "Listening…" : pill.label;
  stateEl.title = stateEl.textContent;
  if (pill.mode === "stopped" && !stopTimer) {
    stopTimer = setTimeout(() => {
      stopTimer = 0;
      applyPill({ type: "tick" });
    }, window.ChiefPill.STOP_MS);
  }
  syncContent();
}

function setPhase(next, label) {
  if (next !== phase && next === "listening") {
    whisperMode = false;
    whisperBadge.hidden = true;
    hud.removeAttribute("data-whisper");
    visionBadge.hidden = true;
    hud.removeAttribute("data-vision");
    userEl.textContent = "";
    userEl.classList.remove("partial");
    assistantRaw = "";
    summaryExpanded = false;
    sourceUrls = [];
    assistantEl.replaceChildren();
    assistantEl.classList.remove("is-clamped");
    summaryToggle.hidden = true;
    renderSources([]);
    content.scrollTop = 0;
  }
  phase = next;
  hud.dataset.phase = next;
  hud.setAttribute("aria-label", label);
  applyPill({ type: "state", phase: next });
  syncWave();
  syncSummaryClamp();
  queueResize();
}

function hasConfirmCard() {
  return Boolean($(".card[data-kind='confirm']:not(.leaving)", cardsEl));
}

function syncDismissTimer() {
  clearTimeout(dismissTimer);
  dismissTimer = 0;
  const idleReply = phase === "idle" && pill.captionOpen && !cardsEl.childElementCount && composer.hidden;
  if (idleReply && !captionHovered) {
    dismissTimer = setTimeout(dismissCaption, window.ChiefPill.captionDismissMs(assistantRaw));
  }
}

function dismissCaption() {
  clearTimeout(dismissTimer);
  dismissTimer = 0;
  [...cardsEl.children]
    .filter((card) => card.dataset.kind !== "confirm")
    .forEach((card) => removeCard(card.dataset.id, true));
  applyPill({ type: "dismiss" });
}

function syncContent() {
  const showTurn = pill.captionOpen && Boolean(assistantRaw.trim() || sourceUrls.length);
  turn.hidden = !showTurn;
  content.hidden = turn.hidden && !cardsEl.childElementCount;
  caption.hidden = content.hidden && composer.hidden;
  if (caption.hidden !== !captionShown) {
    captionShown = !caption.hidden;
    invoke("hud_caption", { visible: captionShown }).catch(console.error);
    queueResize();
  }
  const working = pill.mode === "working" || pill.mode === "speaking";
  stopButton.hidden = !working && !hasConfirmCard() && !followUpActive;
  const activeTurn = phase === "thinking" || phase === "acting" || phase === "speaking";
  micButton.title = hasConfirmCard()
    ? "Speak to confirm (“Yes” / “Да”)"
    : activeTurn
    ? "Interrupt and speak (⌥Space)"
    : followUpActive
    ? "Listening for follow-up…"
    : (micEnabled ? "Mute mic" : "Unmute mic");
  syncDismissTimer();
  syncScrollEdges();
}

function renderSources(urls) {
  const unique = [];
  for (const url of urls) {
    if (typeof url === "string" && /^https?:\/\//i.test(url) && !unique.includes(url)) {
      unique.push(url);
    }
  }
  sourcesEl.replaceChildren();
  if (!unique.length) {
    sourcesEl.hidden = true;
    return;
  }
  for (const url of unique.slice(0, 6)) {
    const pill = el("button", "source-pill", window.ChiefMarkdown.domainLabel(url));
    pill.type = "button";
    pill.title = url;
    pill.addEventListener("click", () => invoke("hud_open_url", { url }).catch(console.error));
    sourcesEl.append(pill);
  }
  sourcesEl.hidden = false;
}

function isActivelyStreaming() {
  return phase === "thinking" || phase === "speaking";
}

function syncSummaryClamp() {
  if (!assistantRaw.trim()) {
    assistantEl.classList.remove("is-clamped");
    summaryToggle.hidden = true;
    return;
  }
  // Never truncate or show "Show more" while tokens are actively streaming:
  // expand cleanly up to the comfortable display-clamped HUD height.
  if (isActivelyStreaming()) {
    assistantEl.classList.remove("is-clamped");
    summaryToggle.hidden = true;
    return;
  }
  const hasCards = cardsEl.childElementCount > 0;
  const baseCapPx = hasCards ? 260 : 440; // ~15-18 full rendered lines before collapsing
  const displayCapPx = Math.max(200, Math.floor(maxHeight - 110));
  const collapseThresholdPx = Math.min(baseCapPx, displayCapPx);
  assistantEl.style.setProperty("--assistant-collapsed-max", `${collapseThresholdPx}px`);

  // Measure actual rendered height without clamp so short/medium replies never show "Show more".
  assistantEl.classList.remove("is-clamped");
  const overflows = assistantEl.scrollHeight > collapseThresholdPx + 6;
  if (overflows) {
    assistantEl.classList.toggle("is-clamped", !summaryExpanded);
    summaryToggle.hidden = false;
    summaryToggle.textContent = summaryExpanded ? "Show less ∧" : "Show more ∨";
  } else {
    assistantEl.classList.remove("is-clamped");
    summaryToggle.hidden = true;
  }
}

function renderAssistant() {
  if (!assistantRaw.trim()) {
    assistantEl.replaceChildren();
    summaryToggle.hidden = true;
    renderSources(sourceUrls);
    return;
  }
  const { html, urls } = window.ChiefMarkdown.renderMarkdown(assistantRaw);
  assistantEl.innerHTML = html;
  assistantEl.querySelectorAll(".md-link[data-href]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const url = btn.getAttribute("data-href");
      if (url) invoke("hud_open_url", { url }).catch(console.error);
    });
  });
  renderSources([...sourceUrls, ...urls]);
  requestAnimationFrame(() => {
    syncSummaryClamp();
    queueResize();
  });
}

summaryToggle.addEventListener("click", () => {
  summaryExpanded = !summaryExpanded;
  syncSummaryClamp();
  queueResize();
});

function el(tag, className, value) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (value != null) node.textContent = value;
  return node;
}

function button(cardId, action, confirm = false) {
  const style = action.style === "danger" ? "danger" : action.style === "primary" ? "primary" : "secondary";
  const control = el("button", `btn ${style}`, action.label);
  control.type = "button";
  control.addEventListener("click", async () => {
    const peers = confirm ? control.parentElement.querySelectorAll("button") : [];
    peers.forEach((peer) => { peer.disabled = true; });
    try {
      await invoke("card_action", { cardId, actionId: action.id });
    } catch (error) {
      console.error(error);
      peers.forEach((peer) => { peer.disabled = false; });
    }
  });
  return control;
}

function actionsRow(cardId, actions) {
  const row = el("div", "actions");
  actions.forEach((action) => row.append(button(cardId, action)));
  return row;
}

function rowText(title, meta) {
  const text = el("div", "row-text");
  text.append(el("div", "row-title", title));
  if (meta) text.append(el("div", "row-meta", meta));
  return text;
}

const renderers = {
  list(card, body) {
    const rows = el("div", "rows");
    card.rows.forEach((item, index) => {
      const row = el("div", "row");
      row.append(rowText(item.title, item.meta));
      if (item.action) {
        row.append(button(card.id, { ...item.action, id: `${item.action.id}:${index}` }));
      }
      rows.append(row);
    });
    body.append(rows);
    if (card.actions.length) body.append(actionsRow(card.id, card.actions));
  },

  detail(card, body) {
    if (card.subtitle) body.append(el("div", "subtitle", card.subtitle));
    body.append(el("p", "body-text", card.body));
    if (card.section) {
      const section = el("details", "section");
      const summary = el("summary", null);
      const chevron = $(".chevron", tpl.content).cloneNode(true);
      summary.append(chevron, el("span", null, card.section.label));
      const tag = card.section.format === "log" ? "pre" : "p";
      section.append(summary, el(tag, "inset", card.section.body));
      body.append(section);
    }
    if (card.actions.length) body.append(actionsRow(card.id, card.actions));
  },

  agenda(card, body) {
    card.groups.forEach((group, groupIndex) => {
      const section = el("section", "agenda-group");
      section.append(el("h3", "group-label", group.label));
      group.slots.forEach((item, index) => {
        const slot = el("div", "row slot");
        slot.append(el("span", "slot-time", item.time), rowText(item.title, item.meta));
        if (item.action) {
          slot.append(button(card.id, { ...item.action, id: `${item.action.id}:${groupIndex}.${index}` }));
        }
        section.append(slot);
      });
      body.append(section);
    });
  },

  confirm(card, body) {
    body.append(el("p", "body-text", card.summary));
    if (card.detail) body.append(el("pre", "inset", card.detail));
    if (card.section) {
      const section = el("details", "section");
      const summary = el("summary", null);
      const chevron = $(".chevron", tpl.content).cloneNode(true);
      summary.append(chevron, el("span", null, card.section.label));
      const tag = card.section.format === "log" ? "pre" : "p";
      section.append(summary, el(tag, "inset", card.section.body));
      body.append(section);
    }
    const foot = el("div", "actions");
    const voiceHint = el("button", "voice-hint");
    voiceHint.type = "button";
    voiceHint.dataset.confirmHint = "";
    voiceHint.title = "Click or press ⌥Space to confirm by voice";
    voiceHint.append(
      el("span", "voice-dot"),
      el("span", "voice-hint-text", "Say “Yes” or “Да”"),
    );
    voiceHint.addEventListener("click", () => {
      invoke("hud_confirm_voice", { cardId: card.id }).catch(console.error);
    });
    foot.append(voiceHint, button(card.id, card.secondary, true), button(card.id, card.primary, true));
    body.append(foot);
  },
  ...(window.ChiefCards ? window.ChiefCards.renderers : {}),
};

const cardCtx = {
  openUrl: (url) => invoke("hud_open_url", { url }).catch(console.error),
  sendPrompt: (prompt) => invoke("hud_card_prompt", { prompt }).catch(console.error),
  chevron: () => $(".chevron", tpl.content).cloneNode(true),
  onResize: () => queueResize(),
};

function setCollapsed(card, collapsed) {
  $(".card-toggle", card).setAttribute("aria-expanded", String(!collapsed));
  $(".card-body", card).hidden = collapsed;
}

function syncPrimary() {
  $(".is-primary", cardsEl)?.classList.remove("is-primary");

  // A pending confirmation takes precedence over routine card actions.
  const cards = [...cardsEl.children].filter((card) => !card.classList.contains("leaving"));
  const confirmation = cards.find((card) => card.dataset.kind === "confirm");
  const candidates = confirmation ? [confirmation] : cards;
  for (const card of candidates) {
    const action = $(".card-body:not([hidden]) .btn.primary", card);
    if (action) {
      action.classList.add("is-primary");
      break;
    }
  }
}

function renderCard(data, previous) {
  const card = tpl.content.firstElementChild.cloneNode(true);
  card.dataset.id = data.id;
  card.dataset.kind = data.kind;
  $(".card-title", card).textContent = data.title;

  const badge = $(".badge", card);
  badge.textContent = data.kind === "confirm" ? "Needs you" : data.badge ?? "";
  badge.hidden = !badge.textContent;

  const sourceChip = $(".source-chip", card);
  if (data.source && data.source.label) {
    sourceChip.hidden = false;
    sourceChip.textContent = data.source.url ? `${data.source.label} ↗` : data.source.label;
    if (data.source.url) {
      sourceChip.title = data.source.url;
      sourceChip.addEventListener("click", () => cardCtx.openUrl(data.source.url));
    } else {
      sourceChip.disabled = true;
    }
  }

  const refreshBtn = $(".refresh", card);
  if (data.refresh_prompt) {
    refreshBtn.hidden = false;
    refreshBtn.addEventListener("click", () => cardCtx.sendPrompt(data.refresh_prompt));
  }

  const body = $(".card-body", card);
  body.id = `card-body-${data.id}`;
  renderers[data.kind](data, body, cardCtx);
  setCollapsed(card, previous ? $(".card-body", previous).hidden : data.collapsed);
  if (previous) {
    const section = $(".section", card);
    if (section) section.open = $(".section", previous)?.open ?? false;
    card.style.animation = "none";
  }

  const toggle = $(".card-toggle", card);
  toggle.setAttribute("aria-controls", body.id);
  toggle.addEventListener("click", () => {
    setCollapsed(card, !body.hidden);
    syncPrimary();
  });
  $(".dismiss", card).addEventListener("click", () => removeCard(data.id, true));
  return card;
}

function findCard(id) {
  return cardsEl.querySelector(`[data-id="${CSS.escape(id)}"]`);
}

function upsertCard(data) {
  if (!Object.prototype.hasOwnProperty.call(renderers, data.kind)) return;

  const previous = findCard(data.id);
  const next = renderCard(data, previous);
  if (previous) previous.replaceWith(next);
  else cardsEl.prepend(next);

  const live = [...cardsEl.children].filter((card) => !card.classList.contains("leaving"));
  live.slice(MAX_CARDS).forEach((card) => removeCard(card.dataset.id, true));

  syncPrimary();
  syncSummaryClamp();
  syncContent();

  if (!previous && data.kind === "confirm") {
    const offset = next.getBoundingClientRect().top - content.getBoundingClientRect().top;
    if (offset > content.clientHeight / 2 || offset < 0) content.scrollTop += offset;
  }
}

function removeCard(id, notify) {
  const card = findCard(id);
  if (!card || card.classList.contains("leaving")) return;
  card.classList.add("leaving");
  card.setAttribute("inert", "");
  // Hidden or reduced-motion views may finish before an animation event is delivered.
  const finish = () => {
    card.remove();
    syncSummaryClamp();
    syncContent();
  };
  if (content.hidden || reducedMotion.matches) {
    finish();
  } else {
    const timeout = setTimeout(finish, 200);
    card.addEventListener("animationend", (event) => {
      if (event.animationName !== "card-out") return;
      clearTimeout(timeout);
      finish();
    });
  }
  syncPrimary();
  syncContent();
  if (notify) invoke("card_dismissed", { cardId: id }).catch(console.error);
}

const handlers = {
  state: (event) => setPhase(event.phase, event.label),
  transcript(event) {
    userEl.textContent = event.text;
    userEl.classList.toggle("partial", !event.is_final);
    applyPill({ type: "transcript", text: event.text });
  },
  assistant(event) {
    if (event.reset) {
      assistantRaw = event.delta;
      summaryExpanded = false;
      sourceUrls = [];
    } else {
      assistantRaw += event.delta;
    }
    renderAssistant();
    applyPill(event);
  },
  progress(event) {
    applyPill(event);
  },
  notice(event) {
    applyPill(event);
    clearTimeout(noticeTimer);
    noticeTimer = setTimeout(() => applyPill({ type: "tick" }), window.ChiefPill.NOTICE_MS + 20);
  },
  sources(event) {
    sourceUrls = Array.isArray(event.urls) ? event.urls : [];
    renderAssistant();
    syncContent();
  },
  card: (event) => upsertCard(event.card),
  confirm_status(event) {
    const card = findCard(event.id);
    if (!card) return;
    const hintBtn = $("[data-confirm-hint]", card);
    if (!hintBtn) return;
    const label = $(".voice-hint-text", hintBtn);
    const listening = Boolean(event.listening);
    hintBtn.classList.toggle("is-listening", listening);
    hintBtn.classList.toggle("is-hint", !listening && Boolean(event.hint));
    if (listening) {
      label.textContent = "Listening for “Yes” / “Да”…";
    } else if (event.hint) {
      label.textContent = event.hint;
    } else {
      label.textContent = "Say “Yes” or “Да”";
    }
    queueResize();
  },
  dismiss_card: (event) => removeCard(event.id, false),
  clear_cards: () => [...cardsEl.children].forEach((card) => removeCard(card.dataset.id, false)),
  clear_stale_cards: () => [...cardsEl.children]
    .filter((card) => card.dataset.kind !== "confirm")
    .forEach((card) => removeCard(card.dataset.id, false)),
  voice_capture(event) {
    voiceCapture = event.active;
    hud.toggleAttribute("data-voice-capture", voiceCapture);
    syncWave();
  },
  follow_up(event) {
    followUpActive = Boolean(event.active);
    hud.toggleAttribute("data-followup", followUpActive);
    applyPill({ type: "tick" });
    syncWave();
  },
  whisper_mode(event) {
    whisperMode = Boolean(event.active);
    whisperBadge.hidden = !whisperMode;
    hud.toggleAttribute("data-whisper", whisperMode);
    queueResize();
  },
  screen_captured(event) {
    const active = Boolean(event.active);
    const label = (typeof event.label === "string" && event.label.trim()) ? event.label.trim() : "Screen";
    visionBadgeLabel.textContent = label;
    visionBadge.title = `Chief saw ${label} for this turn`;
    visionBadge.hidden = !active;
    hud.toggleAttribute("data-vision", active);
    queueResize();
  },
  level(event) {
    pushAudioLevel(event.rms);
  },
  mic(event) {
    micEnabled = event.enabled;
    hud.classList.toggle("muted", !micEnabled);
    micButton.setAttribute("aria-pressed", String(micEnabled));
    syncWave();
    syncContent();
  },
  dismiss_caption: () => dismissCaption(),
};

function setComposerOpen(open) {
  composer.hidden = !open;
  syncContent();
  if (open) {
    requestAnimationFrame(() => {
      textInput.focus();
      textInput.select();
    });
  } else {
    textInput.blur();
    textInput.value = "";
  }
  queueResize();
}

function setRegionPreview(payload) {
  if (payload && payload.thumbnail) {
    regionThumb.src = payload.thumbnail;
    regionMeta.textContent = payload.width && payload.height
      ? `Screen region · ${payload.width}×${payload.height}`
      : "Screen region attached";
    regionPreview.hidden = false;
    textInput.placeholder = "Ask about this selection…";
  } else {
    regionThumb.removeAttribute("src");
    regionMeta.textContent = "";
    regionPreview.hidden = true;
    textInput.placeholder = "Ask Chief silently…";
  }
  queueResize();
}

// Request the initial state only after the listeners are ready.
Promise.all([
  listen("chief:event", ({ payload }) => {
    if (Object.prototype.hasOwnProperty.call(handlers, payload.type)) handlers[payload.type](payload);
  }),
  listen("chief:audio-level", ({ payload }) => {
    if (payload && typeof payload.level === "number") pushAudioLevel(payload.level);
  }),
  listen("chief:transcript-partial", ({ payload }) => {
    if (phase !== "listening" || !payload || typeof payload.text !== "string") return;
    const text = payload.text.trim();
    if (!text) return;
    userEl.textContent = text;
    userEl.classList.add("partial");
    applyPill({ type: "transcript", text });
  }),
  listen("chief:text-input", ({ payload }) => {
    if (payload && typeof payload.open === "boolean") setComposerOpen(payload.open);
  }),
  listen("chief:region", ({ payload }) => {
    setRegionPreview(payload);
  }),
]).then(() => invoke("hud_ready")).catch(console.error);

stopButton.addEventListener("click", () => invoke("stop").catch(console.error));
micButton.addEventListener("click", () => invoke("mic_toggle").catch(console.error));
$("#btn-menu").addEventListener("click", () => invoke("hud_menu").catch(console.error));
$("#btn-close").addEventListener("click", dismissCaption);
copyButton.addEventListener("click", () => {
  const text = assistantEl.innerText.trim() || assistantRaw.trim();
  if (!text) return;
  invoke("hud_copy", { text }).then(() => {
    copyButton.classList.add("is-done");
    setTimeout(() => copyButton.classList.remove("is-done"), 1200);
  }).catch(console.error);
});
caption.addEventListener("mouseenter", () => {
  captionHovered = true;
  syncDismissTimer();
});
caption.addEventListener("mouseleave", () => {
  captionHovered = false;
  syncDismissTimer();
});
$("#btn-region-clear").addEventListener("click", () => invoke("hud_clear_region").catch(console.error));
$("#btn-composer-mic").addEventListener("click", () => invoke("hud_start_voice_input").catch(console.error));

composer.addEventListener("submit", (event) => {
  event.preventDefault();
  const prompt = textInput.value.trim();
  textInput.value = "";
  if (!prompt) {
    invoke("hud_close_input").catch(console.error);
    return;
  }
  invoke("hud_submit_text", { prompt }).catch(console.error);
});

textInput.addEventListener("keydown", (event) => {
  if (event.key === "Escape") {
    event.preventDefault();
    textInput.value = "";
    invoke("hud_close_input").catch(console.error);
  }
});

window.addEventListener("keydown", (event) => {
  if (event.key !== "Escape" || event.target === textInput) return;
  event.preventDefault();
  if (phase === "idle" && !hasConfirmCard() && !caption.hidden) dismissCaption();
  else invoke("hud_interrupt").catch(console.error);
});

queueResize();

window.addEventListener("keydown", (event) => {
  if ((event.metaKey || event.ctrlKey) && event.key === ",") {
    event.preventDefault();
    invoke("open_settings").catch(console.error);
  }
}, true);
