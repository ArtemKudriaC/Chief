"use strict";

const { invoke } = window.__TAURI__.core;
const { listen } = window.__TAURI__.event;
const SVG_NS = "http://www.w3.org/2000/svg";

const svg = document.getElementById("overlay-svg");
const labelsRoot = document.getElementById("overlay-labels");
const anchoredRoot = document.getElementById("anchored-replies");
const replyOverlay = document.getElementById("reply-overlay");
const replyPrevEl = document.getElementById("reply-prev");
const replyTextEl = document.getElementById("reply-text");
const cursorEl = document.getElementById("chief-cursor");
const cursorSvg = cursorEl?.querySelector(".chief-cursor-svg");
const cursorPulse = document.getElementById("chief-cursor-pulse");
const active = new Map();
const anchoredEntries = new Map();
const ReplyState = window.ChiefReplyOverlay;

// Hotspot (5.5, 5.0) in viewBox="0 0 28 28" scaled to 24×24 pt rendered SVG.
const CURSOR_HOTSPOT_X = (5.5 * 24) / 28;
const CURSOR_HOTSPOT_Y = (5.0 * 24) / 28;
let cursorVisible = false;
let cursorPulseTimer = 0;
let replyState = ReplyState.initial();
let replyFadeTimer = 0;
let replyHideTimer = 0;
let replyPrevFadeTimer = 0;
let replyPrevClearTimer = 0;
let replyHoldTimer = 0;
let replySwapAnimTimer = 0;

function clamp(val, min, max) {
  return Math.max(min, Math.min(max, val));
}

function createSvgEl(tag, attrs = {}) {
  const el = document.createElementNS(SVG_NS, tag);
  for (const [k, v] of Object.entries(attrs)) {
    el.setAttribute(k, String(v));
  }
  return el;
}

function removeEntry(id, animate = true) {
  const entry = active.get(id);
  if (!entry) return;
  if (entry.timer) clearTimeout(entry.timer);
  active.delete(id);

  const cleanup = () => {
    entry.svgEl?.remove();
    entry.labelEl?.remove();
  };

  if (!animate) {
    cleanup();
    return;
  }
  entry.svgEl?.classList.add("is-fading");
  entry.labelEl?.classList.add("is-fading");
  setTimeout(cleanup, 270);
}

function clearAll() {
  for (const id of [...active.keys()]) {
    removeEntry(id, false);
  }
  for (const id of [...anchoredEntries.keys()]) {
    dismissAnchoredReply(id, false);
  }
  svg.replaceChildren();
  labelsRoot.replaceChildren();
  anchoredRoot?.replaceChildren();
  hideCursor(false);
  clearReply();
}

function moveCursor({ point, pulse }) {
  if (!cursorEl || !point || !Number.isFinite(point.x) || !Number.isFinite(point.y)) return;
  const tx = point.x - CURSOR_HOTSPOT_X;
  const ty = point.y - CURSOR_HOTSPOT_Y;
  if (!cursorVisible) {
    // First appearance: snap to target without flying in from (0, 0).
    cursorEl.classList.add("is-instant");
    cursorEl.style.transform = `translate3d(${tx.toFixed(2)}px, ${ty.toFixed(2)}px, 0)`;
    // Force layout flush so the fade-in and subsequent glides animate smoothly.
    void cursorEl.offsetWidth;
    cursorEl.classList.remove("is-instant");
    cursorEl.classList.add("is-visible");
    cursorVisible = true;
  } else {
    cursorEl.style.transform = `translate3d(${tx.toFixed(2)}px, ${ty.toFixed(2)}px, 0)`;
  }

  if (pulse && cursorSvg && cursorPulse) {
    clearTimeout(cursorPulseTimer);
    cursorSvg.classList.remove("is-clicking");
    cursorPulse.classList.remove("is-pulsing");
    void cursorSvg.offsetWidth;
    cursorSvg.classList.add("is-clicking");
    cursorPulse.classList.add("is-pulsing");
    cursorPulseTimer = setTimeout(() => {
      cursorSvg.classList.remove("is-clicking");
      cursorPulse.classList.remove("is-pulsing");
    }, 340);
  }
}

function hideCursor(animate = true) {
  if (!cursorEl) return;
  clearTimeout(cursorPulseTimer);
  cursorVisible = false;
  if (!animate) {
    cursorEl.classList.add("is-instant");
  }
  cursorEl.classList.remove("is-visible");
  cursorSvg?.classList.remove("is-clicking");
  cursorPulse?.classList.remove("is-pulsing");
  if (!animate) {
    void cursorEl.offsetWidth;
    cursorEl.classList.remove("is-instant");
  }
}

function clearReplyTimers() {
  clearTimeout(replyFadeTimer);
  clearTimeout(replyHideTimer);
  clearTimeout(replyPrevFadeTimer);
  clearTimeout(replyPrevClearTimer);
  clearTimeout(replyHoldTimer);
  clearTimeout(replySwapAnimTimer);
  replyFadeTimer = 0;
  replyHideTimer = 0;
  replyPrevFadeTimer = 0;
  replyPrevClearTimer = 0;
  replyHoldTimer = 0;
  replySwapAnimTimer = 0;
}

function schedulePreviousFade() {
  clearTimeout(replyPrevFadeTimer);
  clearTimeout(replyPrevClearTimer);
  replyPrevFadeTimer = 0;
  replyPrevClearTimer = 0;
  if (!replyState.previous || !replyPrevEl) return;
  replyPrevEl.classList.remove("is-clearing");
  replyPrevFadeTimer = setTimeout(() => {
    if (!replyPrevEl || replyPrevEl.hidden) return;
    replyPrevEl.classList.add("is-clearing");
    replyPrevClearTimer = setTimeout(() => {
      replyState = ReplyState.reduce(replyState, { type: "expire_previous" });
      if (replyPrevEl) {
        replyPrevEl.hidden = true;
        replyPrevEl.classList.remove("is-clearing");
        replyPrevEl.textContent = "";
      }
    }, ReplyState.PREV_CLEAR_ANIM_MS);
  }, ReplyState.PREV_HOLD_MS);
}

function paintReplyOverlay(swapped) {
  if (!replyOverlay || !replyTextEl) return;
  if (replyState.surface) {
    replyOverlay.setAttribute("data-surface", replyState.surface);
  } else {
    replyOverlay.removeAttribute("data-surface");
  }
  if (!replyState.visible || !replyState.current.trim()) {
    replyOverlay.hidden = true;
    replyOverlay.classList.remove("is-fading");
    replyTextEl.textContent = "";
    replyTextEl.classList.remove("is-long", "is-superseded", "is-swapping");
    if (replyPrevEl) {
      replyPrevEl.hidden = true;
      replyPrevEl.classList.remove("is-clearing");
      replyPrevEl.textContent = "";
    }
    return;
  }

  const trimmed = replyState.current.trim();
  replyOverlay.classList.toggle("is-fading", replyState.fadingOut);
  replyOverlay.hidden = false;
  replyTextEl.textContent = trimmed;
  replyTextEl.classList.toggle("is-long", trimmed.length > 160);
  replyTextEl.classList.toggle("is-superseded", replyState.superseded);

  if (replyPrevEl) {
    if (replyState.previous) {
      replyPrevEl.textContent = replyState.previous;
      replyPrevEl.hidden = false;
    } else {
      replyPrevEl.hidden = true;
      replyPrevEl.classList.remove("is-clearing");
      replyPrevEl.textContent = "";
    }
  }

  if (swapped) {
    clearTimeout(replySwapAnimTimer);
    replyTextEl.classList.remove("is-swapping");
    void replyTextEl.offsetWidth;
    replyTextEl.classList.add("is-swapping");
    replySwapAnimTimer = setTimeout(() => {
      replyTextEl.classList.remove("is-swapping");
    }, 260);
    schedulePreviousFade();
  }
}

function renderReplyText({ delta, reset, surface }) {
  if (!replyOverlay || !replyTextEl) return;
  clearTimeout(replyFadeTimer);
  clearTimeout(replyHideTimer);
  clearTimeout(replyHoldTimer);
  replyFadeTimer = 0;
  replyHideTimer = 0;
  replyHoldTimer = 0;

  const prevSwapSeq = replyState.swapSeq;
  replyState = ReplyState.reduce(replyState, { type: "stream", delta, reset, surface });
  if (!replyState.visible) {
    clearReplyTimers();
  }
  paintReplyOverlay(replyState.swapSeq !== prevSwapSeq);
}

function holdReply() {
  if (!replyOverlay || !replyState.visible || !replyState.current.trim()) return;
  clearTimeout(replyFadeTimer);
  clearTimeout(replyHideTimer);
  clearTimeout(replyHoldTimer);
  replyFadeTimer = 0;
  replyHideTimer = 0;
  replyState = ReplyState.reduce(replyState, { type: "hold" });
  paintReplyOverlay(false);
  replyHoldTimer = setTimeout(() => {
    if (replyState.superseded) {
      finishReply({ auto_fade_ms: 2500 });
    }
  }, ReplyState.HOLD_TIMEOUT_MS);
}

function finishReply({ auto_fade_ms }) {
  if (!replyOverlay || replyOverlay.hidden || !replyState.current.trim()) return;
  clearTimeout(replyFadeTimer);
  clearTimeout(replyHideTimer);
  clearTimeout(replyHoldTimer);
  const delay = Number.isFinite(auto_fade_ms) ? Math.max(2500, auto_fade_ms) : 6000;
  replyFadeTimer = setTimeout(() => {
    replyState = ReplyState.reduce(replyState, { type: "fade_out" });
    replyOverlay.classList.add("is-fading");
    replyHideTimer = setTimeout(() => {
      clearReply();
    }, 560);
  }, delay);
}

function clearReply() {
  clearReplyTimers();
  replyState = ReplyState.reduce(replyState, { type: "clear" });
  paintReplyOverlay(false);
}

function updateAnchoredConnector(entry) {
  if (!entry || !entry.connectorLine || !entry.el) return;
  const domBox = entry.el.getBoundingClientRect();
  const captionBox =
    domBox.width > 4 && domBox.height > 4
      ? { x: domBox.left, y: domBox.top, width: domBox.width, height: domBox.height }
      : entry.placement.boxRect;
  const seg = ReplyState.computeConnectorLine(entry.target, captionBox, entry.placement.side);
  entry.connectorLine.setAttribute("x1", seg.x1.toFixed(1));
  entry.connectorLine.setAttribute("y1", seg.y1.toFixed(1));
  entry.connectorLine.setAttribute("x2", seg.x2.toFixed(1));
  entry.connectorLine.setAttribute("y2", seg.y2.toFixed(1));
  if (entry.connectorDot) {
    entry.connectorDot.setAttribute("cx", seg.x2.toFixed(1));
    entry.connectorDot.setAttribute("cy", seg.y2.toFixed(1));
  }
}

function dismissAnchoredReply(id, animate = true) {
  const entry = anchoredEntries.get(id);
  if (!entry) return;
  clearTimeout(entry.fadeTimer);
  clearTimeout(entry.removeTimer);
  anchoredEntries.delete(id);

  const cleanup = () => {
    entry.svgGroup?.remove();
    entry.el?.remove();
  };
  if (!animate) {
    cleanup();
    return;
  }
  entry.svgGroup?.classList.add("is-fading");
  entry.el?.classList.add("is-fading");
  entry.removeTimer = setTimeout(cleanup, 440);
}

function startAnchoredReply({ id, display_id, rect, style, color, surface, initial_text, streaming }) {
  if (!id || !rect || !anchoredRoot) return;
  const accent = color || "#38BDF8";
  const compact = style === "compact_pointer";

  const existing = anchoredEntries.get(id);
  if (existing) {
    // In-place update at the same target: preserve locked position & wrapping, reset timers.
    clearTimeout(existing.fadeTimer);
    clearTimeout(existing.removeTimer);
    existing.fadeTimer = 0;
    existing.removeTimer = 0;
    existing.svgGroup?.classList.remove("is-fading");
    existing.el?.classList.remove("is-fading");
    if (surface === "light" || surface === "dark") {
      existing.surface = surface;
      existing.el.setAttribute("data-surface", surface);
    }
    existing.streaming = Boolean(streaming);
    if (typeof initial_text === "string" && initial_text.trim()) {
      existing.rawText = initial_text.trim();
      existing.textSpan.textContent = existing.rawText;
      existing.el.hidden = false;
    }
    existing.dotEl.hidden = !existing.streaming;
    updateAnchoredConnector(existing);
    return;
  }

  // Avoid overlapping any other active anchored captions on this display.
  const avoidRects = [];
  for (const other of anchoredEntries.values()) {
    if (other.el && !other.el.hidden) {
      const r = other.el.getBoundingClientRect();
      if (r.width > 4 && r.height > 4) {
        avoidRects.push({ x: r.left, y: r.top, width: r.width, height: r.height });
        continue;
      }
    }
    avoidRects.push(other.placement.boxRect);
  }

  const placement = ReplyState.chooseAnchoredPlacement({
    viewport: { width: window.innerWidth, height: window.innerHeight },
    target: rect,
    compact,
    avoidRects,
  });

  // Build unified SVG group (soft accent around target + crisp connector line + endpoint dot).
  const g = createSvgEl("g", { class: "anchored-group" });
  g.style.setProperty("--accent", accent);

  const pad = compact ? 3 : 4;
  const ax = Math.max(1, rect.x - pad);
  const ay = Math.max(1, rect.y - pad);
  const aw = Math.max(12, rect.width + pad * 2);
  const ah = Math.max(12, rect.height + pad * 2);
  const rx = Math.min(compact ? 7 : 10, Math.min(aw, ah) / 4);

  const accentRect = createSvgEl("rect", {
    class: "anchored-target-accent",
    x: ax,
    y: ay,
    width: aw,
    height: ah,
    rx,
    fill: accent,
    stroke: accent,
  });
  const connectorLine = createSvgEl("line", {
    class: "anchored-connector",
    stroke: accent,
  });
  const connectorDot = createSvgEl("circle", {
    class: "anchored-connector-dot",
    r: compact ? 3 : 2.5,
    fill: accent,
  });
  g.appendChild(accentRect);
  g.appendChild(connectorLine);
  g.appendChild(connectorDot);
  svg.appendChild(g);

  // Build locked caption container (pure textContent + inline luminous typing dot).
  const el = document.createElement("div");
  el.className = `anchored-reply${compact ? " is-compact" : ""}`;
  el.style.setProperty("--accent", accent);
  el.style.left = `${placement.left}px`;
  el.style.top = `${placement.top}px`;
  el.style.maxWidth = `${placement.maxWidth}px`;
  if (surface === "light" || surface === "dark") {
    el.setAttribute("data-surface", surface);
  }

  const textSpan = document.createElement("span");
  textSpan.className = "anchored-reply-text";
  textSpan.setAttribute("dir", "auto");
  const initialTrimmed = typeof initial_text === "string" ? initial_text.trim() : "";
  textSpan.textContent = initialTrimmed;

  const dotEl = document.createElement("span");
  dotEl.className = "reply-typing-dot";
  dotEl.setAttribute("aria-hidden", "true");
  dotEl.hidden = !streaming;

  el.appendChild(textSpan);
  el.appendChild(dotEl);
  el.hidden = !initialTrimmed && !streaming;
  anchoredRoot.appendChild(el);

  const entry = {
    id,
    displayId: display_id,
    target: rect,
    style,
    color: accent,
    surface: surface || null,
    placement,
    el,
    textSpan,
    dotEl,
    svgGroup: g,
    connectorLine,
    connectorDot,
    rawText: initialTrimmed,
    streaming: Boolean(streaming),
    fadeTimer: 0,
    removeTimer: 0,
  };
  anchoredEntries.set(id, entry);
  updateAnchoredConnector(entry);
}

function streamAnchoredReplyDelta({ id, delta, reset, streaming }) {
  const entry = anchoredEntries.get(id);
  if (!entry) return;
  clearTimeout(entry.fadeTimer);
  clearTimeout(entry.removeTimer);
  entry.fadeTimer = 0;
  entry.removeTimer = 0;
  entry.svgGroup?.classList.remove("is-fading");
  entry.el?.classList.remove("is-fading");

  if (reset) {
    entry.rawText = typeof delta === "string" ? delta : "";
  } else if (typeof delta === "string") {
    entry.rawText += delta;
  }
  const trimmed = entry.rawText.trim();
  entry.streaming = Boolean(streaming);
  entry.textSpan.textContent = trimmed;
  entry.dotEl.hidden = !entry.streaming;
  entry.el.hidden = !trimmed && !entry.streaming;
  // Promote compact style to multi-line readable style only if text clearly becomes multi-line.
  if (trimmed.length > 36 || trimmed.includes("\n")) {
    entry.el.classList.remove("is-compact");
  }
  updateAnchoredConnector(entry);
}

function finishAnchoredReply({ id, auto_fade_ms }) {
  const entry = anchoredEntries.get(id);
  if (!entry) return;
  entry.streaming = false;
  entry.dotEl.hidden = true;
  if (!entry.rawText.trim()) {
    dismissAnchoredReply(id, false);
    return;
  }
  updateAnchoredConnector(entry);
  clearTimeout(entry.fadeTimer);
  clearTimeout(entry.removeTimer);
  const delay = Number.isFinite(auto_fade_ms) ? Math.max(12000, auto_fade_ms) : 12000;
  entry.fadeTimer = setTimeout(() => {
    dismissAnchoredReply(id, true);
  }, delay);
}

function placeEdgeClampedBadge(el, rect, preferAbove = true) {
  const vw = window.innerWidth;
  const vh = window.innerHeight;
  const margin = 12;
  const gap = 10;

  labelsRoot.appendChild(el);
  const box = el.getBoundingClientRect();
  const bw = Math.min(box.width || 180, vw - margin * 2);
  const bh = box.height || 30;

  const targetCx = rect.x + rect.width / 2;
  const left = clamp(targetCx - bw / 2, margin, Math.max(margin, vw - bw - margin));

  const aboveTop = rect.y - bh - gap;
  const belowTop = rect.y + rect.height + gap;
  let top;
  let placedAbove;
  if (preferAbove && aboveTop >= margin) {
    top = aboveTop;
    placedAbove = true;
  } else if (belowTop + bh <= vh - margin) {
    top = belowTop;
    placedAbove = false;
  } else {
    top = clamp(aboveTop, margin, Math.max(margin, vh - bh - margin));
    placedAbove = top < rect.y;
  }

  el.style.left = `${Math.round(left)}px`;
  el.style.top = `${Math.round(top)}px`;
  return { left, top, width: bw, height: bh, placedAbove };
}

function renderHighlight({ id, rect, label, color, ttl_ms }) {
  removeEntry(id, false);
  const pad = 4;
  const x = Math.max(1, rect.x - pad);
  const y = Math.max(1, rect.y - pad);
  const w = Math.max(12, rect.width + pad * 2);
  const h = Math.max(12, rect.height + pad * 2);
  const rx = Math.min(10, Math.min(w, h) / 4);

  const g = createSvgEl("g", { class: "hl-group" });
  g.style.setProperty("--accent", color);

  const pulse = createSvgEl("rect", {
    class: "hl-pulse",
    x,
    y,
    width: w,
    height: h,
    rx,
    stroke: color,
  });
  const box = createSvgEl("rect", {
    class: "hl-box",
    x,
    y,
    width: w,
    height: h,
    rx,
    fill: color,
    stroke: color,
  });

  g.appendChild(pulse);
  g.appendChild(box);
  svg.appendChild(g);

  let labelEl = null;
  if (label && label.trim()) {
    labelEl = document.createElement("div");
    labelEl.className = "pill";
    labelEl.style.setProperty("--accent", color);
    labelEl.textContent = label.trim();
    placeEdgeClampedBadge(labelEl, { x, y, width: w, height: h }, true);
  }

  const timer = setTimeout(() => removeEntry(id, true), ttl_ms || 6000);
  active.set(id, { svgEl: g, labelEl, timer });
}

function renderCallout({ id, rect, text, color, ttl_ms }) {
  removeEntry(id, false);
  const pad = 3;
  const x = Math.max(1, rect.x - pad);
  const y = Math.max(1, rect.y - pad);
  const w = Math.max(12, rect.width + pad * 2);
  const h = Math.max(12, rect.height + pad * 2);

  const g = createSvgEl("g", { class: "hl-group" });
  g.style.setProperty("--accent", color);

  const anchor = createSvgEl("rect", {
    class: "callout-anchor",
    x,
    y,
    width: w,
    height: h,
    rx: 8,
    fill: color,
    stroke: color,
  });
  g.appendChild(anchor);

  const calloutEl = document.createElement("div");
  calloutEl.className = "callout";
  calloutEl.style.setProperty("--accent", color);
  calloutEl.textContent = text;

  const placed = placeEdgeClampedBadge(calloutEl, { x, y, width: w, height: h }, true);

  // Draw crisp directional arrow from callout badge edge to the target control edge.
  const startX = placed.left + placed.width / 2;
  const startY = placed.placedAbove ? placed.top + placed.height : placed.top;
  const endX = clamp(startX, x + 6, x + w - 6);
  const endY = placed.placedAbove ? y - 2 : y + h + 2;

  const line = createSvgEl("line", {
    class: "callout-arrow",
    x1: startX,
    y1: startY,
    x2: endX,
    y2: endY,
    stroke: color,
  });
  const tipDir = placed.placedAbove ? -1 : 1;
  const tip = createSvgEl("polyline", {
    class: "callout-arrow",
    points: `${endX - 5},${endY + tipDir * 6} ${endX},${endY} ${endX + 5},${endY + tipDir * 6}`,
    stroke: color,
  });
  g.appendChild(line);
  g.appendChild(tip);
  svg.appendChild(g);

  const timer = setTimeout(() => removeEntry(id, true), ttl_ms || 6000);
  active.set(id, { svgEl: g, labelEl: calloutEl, timer });
}

function renderActionPreview({ id, kind, from, to, label, color, ttl_ms }) {
  removeEntry(id, false);
  const g = createSvgEl("g", { class: "hl-group" });
  g.style.setProperty("--accent", color);

  if (kind === "drag" && to) {
    const line = createSvgEl("line", {
      class: "preview-trajectory",
      x1: from.x,
      y1: from.y,
      x2: to.x,
      y2: to.y,
      stroke: color,
    });
    const startDot = createSvgEl("circle", {
      class: "preview-dot",
      cx: from.x,
      cy: from.y,
      r: 6,
      fill: color,
    });
    const endRing = createSvgEl("circle", {
      class: "preview-reticle",
      cx: to.x,
      cy: to.y,
      r: 14,
      stroke: color,
    });
    g.appendChild(line);
    g.appendChild(startDot);
    g.appendChild(endRing);
  } else if (kind === "reticle") {
    const outer = createSvgEl("circle", {
      class: "preview-reticle",
      cx: from.x,
      cy: from.y,
      r: 18,
      stroke: color,
    });
    const inner = createSvgEl("circle", {
      class: "preview-dot",
      cx: from.x,
      cy: from.y,
      r: 4,
      fill: color,
    });
    g.appendChild(outer);
    g.appendChild(inner);
  } else {
    // Safe read-navigation 0ms click ripple
    const ripple = createSvgEl("circle", {
      class: "preview-ripple",
      cx: from.x,
      cy: from.y,
      r: 14,
      stroke: color,
    });
    g.appendChild(ripple);
  }

  svg.appendChild(g);
  let labelEl = null;
  if (label && label.trim()) {
    labelEl = document.createElement("div");
    labelEl.className = "pill";
    labelEl.style.setProperty("--accent", color);
    labelEl.textContent = label.trim();
    const anchor = kind === "drag" && to ? to : from;
    placeEdgeClampedBadge(labelEl, { x: anchor.x - 16, y: anchor.y - 16, width: 32, height: 32 }, true);
  }

  const timer = setTimeout(() => removeEntry(id, true), ttl_ms || 500);
  active.set(id, { svgEl: g, labelEl, timer });
}

function renderSteps({ steps, current_index, color }) {
  clearAll();
  if (!Array.isArray(steps) || steps.length === 0) return;

  const g = createSvgEl("g", { class: "hl-group" });
  g.style.setProperty("--accent", color);
  const vw = window.innerWidth;
  const vh = window.innerHeight;

  const activeStep = steps[current_index] || steps.find((s) => s.active);
  if (activeStep && activeStep.rect) {
    const r = activeStep.rect;
    const pad = 6;
    const sx = Math.max(0, r.x - pad);
    const sy = Math.max(0, r.y - pad);
    const sw = Math.max(16, r.width + pad * 2);
    const sh = Math.max(16, r.height + pad * 2);
    const maskId = `chief-spotlight-${Date.now()}`;
    const defs = createSvgEl("defs");
    const mask = createSvgEl("mask", { id: maskId });
    mask.appendChild(createSvgEl("rect", { x: 0, y: 0, width: vw, height: vh, fill: "white" }));
    mask.appendChild(createSvgEl("rect", { x: sx, y: sy, width: sw, height: sh, rx: 10, fill: "black" }));
    defs.appendChild(mask);
    g.appendChild(defs);

    g.appendChild(createSvgEl("rect", {
      class: "spotlight-backdrop",
      x: 0,
      y: 0,
      width: vw,
      height: vh,
      mask: `url(#${maskId})`,
    }));

    g.appendChild(createSvgEl("rect", {
      class: "hl-pulse",
      x: sx,
      y: sy,
      width: sw,
      height: sh,
      rx: 10,
      stroke: color,
    }));
    g.appendChild(createSvgEl("rect", {
      class: "hl-box",
      x: sx,
      y: sy,
      width: sw,
      height: sh,
      rx: 10,
      fill: color,
      stroke: color,
    }));
  }

  svg.appendChild(g);

  const stepLabels = [];
  for (const step of steps) {
    const r = step.rect;
    if (!r) continue;
    const pin = document.createElement("div");
    pin.className = `step-pin${step.active ? " is-active" : ""}${step.completed ? " is-done" : ""}`;
    pin.style.setProperty("--accent", color);
    pin.textContent = step.completed ? "✓" : String(step.index + 1);
    pin.style.left = `${Math.round(clamp(r.x - 10, 8, vw - 30))}px`;
    pin.style.top = `${Math.round(clamp(r.y - 10, 8, vh - 30))}px`;
    labelsRoot.appendChild(pin);
    stepLabels.push(pin);

    if (step.active && step.instruction) {
      const card = document.createElement("div");
      card.className = "callout step-instruction";
      card.style.setProperty("--accent", color);
      card.textContent = `Step ${step.index + 1}/${steps.length}: ${step.instruction}`;
      placeEdgeClampedBadge(card, r, true);
      stepLabels.push(card);
    }
  }

  active.set("coach-steps", {
    svgEl: g,
    labelEl: { remove: () => stepLabels.forEach((el) => el.remove()), classList: { add: () => {} } },
    timer: null,
  });
}

listen("chief:overlay", ({ payload }) => {
  if (!payload || !payload.action) return;
  switch (payload.action) {
    case "highlight":
      renderHighlight(payload);
      break;
    case "callout":
      renderCallout(payload);
      break;
    case "action_preview":
      renderActionPreview(payload);
      break;
    case "steps":
      renderSteps(payload);
      break;
    case "cursor_move":
      moveCursor(payload);
      break;
    case "cursor_hide":
      hideCursor(true);
      break;
    case "reply_text":
      renderReplyText(payload);
      break;
    case "reply_hold":
      holdReply();
      break;
    case "reply_finish":
      finishReply(payload);
      break;
    case "reply_clear":
      clearReply();
      break;
    case "anchored_reply_start":
      startAnchoredReply(payload);
      break;
    case "anchored_reply_delta":
      streamAnchoredReplyDelta(payload);
      break;
    case "anchored_reply_finish":
      finishAnchoredReply(payload);
      break;
    case "anchored_reply_dismiss":
      dismissAnchoredReply(payload.id, true);
      break;
    case "clear":
      clearAll();
      break;
  }
})
  .then(() => invoke("overlay_ready"))
  .catch(console.error);
