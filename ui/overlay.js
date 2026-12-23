"use strict";

const { invoke } = window.__TAURI__.core;
const { listen } = window.__TAURI__.event;
const SVG_NS = "http://www.w3.org/2000/svg";

const svg = document.getElementById("overlay-svg");
const labelsRoot = document.getElementById("overlay-labels");
const anchoredRoot = document.getElementById("anchored-replies");
const caretLayer = document.getElementById("caret-layer");
const replyOverlay = document.getElementById("reply-overlay");
const replyTextEl = document.getElementById("reply-text");
const replyVisibleEl = document.getElementById("reply-visible");
const replyGhostEl = document.getElementById("reply-ghost");
const replyCaretEl = document.getElementById("reply-caret");
const cursorEl = document.getElementById("chief-cursor");
const cursorSvg = cursorEl?.querySelector(".chief-cursor-svg");
const cursorPulse = document.getElementById("chief-cursor-pulse");
const active = new Map();
const anchoredEntries = new Map();
const ReplyState = window.ChiefReplyOverlay;

// Hotspot (5.5, 5.0) in viewBox="0 0 28 28" scaled to 24×24 pt rendered SVG.
const CURSOR_HOTSPOT_X = (5.5 * 24) / 28;
const CURSOR_HOTSPOT_Y = (5.0 * 24) / 28;
const CARET_RADIUS = 3.5;

let cursorVisible = false;
let cursorPulseTimer = 0;
let replyState = ReplyState.initial();
let replyTw = ReplyState.createTypewriter({ compact: false, reducedMotion: prefersReducedMotion() });
let replyFadeTimer = 0;
let replyHideTimer = 0;
let replyCaretHideTimer = 0;
let replyCaretShown = false;

let twRafId = 0;
let twLastTs = 0;

function prefersReducedMotion() {
  return Boolean(window.matchMedia?.("(prefers-reduced-motion: reduce)")?.matches);
}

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
    if (prefersReducedMotion()) {
      cursorEl.classList.add("is-instant");
      cursorEl.style.transform = `translate3d(${tx.toFixed(2)}px, ${ty.toFixed(2)}px, 0)`;
      void cursorEl.offsetWidth;
      cursorEl.classList.remove("is-instant");
      cursorEl.classList.add("is-visible");
    } else {
      // Smoothly glide into the target edge from a short nearby offset on the same display.
      const start = ReplyState.computeCursorApproachStart(
        { x: tx, y: ty },
        { width: window.innerWidth, height: window.innerHeight },
      );
      cursorEl.classList.add("is-instant");
      cursorEl.style.transform = `translate3d(${start.x.toFixed(2)}px, ${start.y.toFixed(2)}px, 0)`;
      void cursorEl.offsetWidth;
      cursorEl.classList.remove("is-instant");
      cursorEl.style.transform = `translate3d(${tx.toFixed(2)}px, ${ty.toFixed(2)}px, 0)`;
      cursorEl.classList.add("is-visible");
    }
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

/* ---- DOM-Range typing caret positioning ---- */

function measureCaretPosition(visibleSpan, ghostSpan, tw) {
  const visNode = visibleSpan?.firstChild;
  const visText = visNode && visNode.nodeType === Node.TEXT_NODE ? visNode.nodeValue || "" : "";
  const ghostNode = ghostSpan?.firstChild;
  const ghostText = ghostNode && ghostNode.nodeType === Node.TEXT_NODE ? ghostNode.nodeValue || "" : "";

  if (visText.length > 0) {
    // When the just-revealed grapheme is a newline, place the caret cleanly at the start of the
    // next line using the first grapheme of the ghost span.
    if (visText.endsWith("\n") && ghostText.length > 0) {
      const nextG = tw?.graphemes?.[tw.visibleCount] || ghostText[0];
      const range = document.createRange();
      range.setStart(ghostNode, 0);
      range.setEnd(ghostNode, Math.min(nextG.length, ghostText.length));
      const rect = range.getClientRects()[0] || range.getBoundingClientRect();
      if (rect && rect.height > 0) {
        return { x: rect.left + CARET_RADIUS, y: rect.top + rect.height / 2 };
      }
    }

    // Measure the last visible grapheme via Range so wrapped lines & emoji resolve accurately.
    let endOff = visText.length;
    const count = tw ? Math.min(tw.visibleCount, tw.graphemes.length) : 0;
    for (let gIdx = count - 1; gIdx >= Math.max(0, count - 4); gIdx -= 1) {
      const g = tw.graphemes[gIdx];
      const startOff = Math.max(0, endOff - g.length);
      if (g !== "\n" && g !== "\r" && g !== "\r\n") {
        const range = document.createRange();
        range.setStart(visNode, startOff);
        range.setEnd(visNode, endOff);
        const rects = range.getClientRects();
        const rect = rects.length > 0 ? rects[rects.length - 1] : range.getBoundingClientRect();
        if (rect && rect.height > 0 && (rect.width > 0 || startOff === 0)) {
          return { x: rect.right + 7, y: rect.top + rect.height / 2 };
        }
      }
      endOff = startOff;
    }

    const spanRects = visibleSpan.getClientRects();
    if (spanRects.length > 0) {
      const last = spanRects[spanRects.length - 1];
      if (last.height > 0) {
        return { x: last.right + 7, y: last.top + last.height / 2 };
      }
    }
  }

  if (ghostText.length > 0) {
    const firstG = tw?.graphemes?.[0] || ghostText[0];
    const range = document.createRange();
    range.setStart(ghostNode, 0);
    range.setEnd(ghostNode, Math.min(firstG.length, ghostText.length));
    const rect = range.getClientRects()[0] || range.getBoundingClientRect();
    if (rect && rect.height > 0) {
      return { x: rect.left + CARET_RADIUS, y: rect.top + rect.height / 2 };
    }
  }
  return null;
}

function syncCaretElement(caretEl, visibleSpan, ghostSpan, tw, surface, wasShown) {
  if (!caretEl) return false;
  if (surface === "light" || surface === "dark") {
    caretEl.setAttribute("data-surface", surface);
  } else {
    caretEl.removeAttribute("data-surface");
  }
  const pos = measureCaretPosition(visibleSpan, ghostSpan, tw);
  if (!pos) return wasShown;
  const cx = clamp(pos.x - CARET_RADIUS, 2, window.innerWidth - CARET_RADIUS * 2 - 2);
  const cy = clamp(pos.y - CARET_RADIUS, 2, window.innerHeight - CARET_RADIUS * 2 - 2);
  if (!wasShown) {
    caretEl.hidden = false;
    caretEl.classList.add("is-instant");
    caretEl.style.transform = `translate3d(${cx.toFixed(1)}px, ${cy.toFixed(1)}px, 0)`;
    void caretEl.offsetWidth;
    caretEl.classList.remove("is-instant");
    caretEl.classList.add("is-visible");
    return true;
  }
  caretEl.hidden = false;
  caretEl.style.transform = `translate3d(${cx.toFixed(1)}px, ${cy.toFixed(1)}px, 0)`;
  caretEl.classList.add("is-visible");
  return true;
}

function fadeOutCaret(caretEl, onHidden) {
  if (!caretEl) return 0;
  caretEl.classList.remove("is-visible");
  return setTimeout(() => {
    caretEl.hidden = true;
    if (onHidden) onHidden();
  }, prefersReducedMotion() ? 10 : 260);
}

function hideCaretImmediately(caretEl) {
  if (!caretEl) return;
  caretEl.classList.remove("is-visible");
  caretEl.hidden = true;
}

/* ---- Shared rAF typewriter loop (runs only while at least one reply is revealing) ---- */

function scheduleTypewriterTick() {
  if (twRafId) return;
  twLastTs = 0;
  twRafId = requestAnimationFrame(runTypewriterFrame);
}

function runTypewriterFrame(ts) {
  twRafId = 0;
  const elapsed = twLastTs ? Math.max(4, ts - twLastTs) : 16;
  twLastTs = ts;

  let needsMore = false;

  // 1. Floating reply typewriter
  if (replyState.visible && !replyTw.aborted && !replyTw.completed && replyTw.graphemes.length > 0) {
    const step = ReplyState.stepTypewriter(replyTw, elapsed);
    if (step.changed || !replyCaretShown) {
      replyVisibleEl.textContent = step.visibleText;
      replyGhostEl.textContent = step.remainingText;
      if (step.typing && !prefersReducedMotion()) {
        clearTimeout(replyCaretHideTimer);
        replyCaretHideTimer = 0;
        replyCaretShown = syncCaretElement(
          replyCaretEl,
          replyVisibleEl,
          replyGhostEl,
          replyTw,
          replyState.surface,
          replyCaretShown,
        );
      }
    }
    if (step.completedNow) {
      finishFloatingAfterTypewriter(step.autoFadeMs);
    } else if (replyTw.visibleCount < replyTw.graphemes.length) {
      needsMore = true;
    }
  }

  // 2. Anchored replies typewriters
  for (const entry of anchoredEntries.values()) {
    if (entry.tw.aborted || entry.tw.completed || entry.tw.graphemes.length === 0) continue;
    const step = ReplyState.stepTypewriter(entry.tw, elapsed);
    if (step.changed || !entry.caretShown) {
      entry.visibleSpan.textContent = step.visibleText;
      entry.ghostSpan.textContent = step.remainingText;
      if (entry.el.hidden) {
        entry.el.hidden = false;
      }
      if (!entry.connectorTriggered) {
        triggerAnchoredConnectorDraw(entry);
      }
      if (step.typing && !prefersReducedMotion()) {
        clearTimeout(entry.caretHideTimer);
        entry.caretHideTimer = 0;
        entry.caretShown = syncCaretElement(
          entry.caretEl,
          entry.visibleSpan,
          entry.ghostSpan,
          entry.tw,
          entry.surface,
          entry.caretShown,
        );
      }
    }
    if (step.completedNow) {
      finishAnchoredAfterTypewriter(entry, step.autoFadeMs);
    } else if (entry.tw.visibleCount < entry.tw.graphemes.length) {
      needsMore = true;
    }
  }

  if (needsMore) {
    twRafId = requestAnimationFrame(runTypewriterFrame);
  } else {
    twLastTs = 0;
  }
}

/* ---- Floating borderless reply ---- */

function clearReplyTimers() {
  clearTimeout(replyFadeTimer);
  clearTimeout(replyHideTimer);
  clearTimeout(replyCaretHideTimer);
  replyFadeTimer = 0;
  replyHideTimer = 0;
  replyCaretHideTimer = 0;
}

function finishFloatingAfterTypewriter(autoFadeMs) {
  if (!replyOverlay || replyOverlay.hidden || !replyState.current.trim()) return;
  clearTimeout(replyCaretHideTimer);
  replyCaretHideTimer = fadeOutCaret(replyCaretEl, () => {
    replyCaretShown = false;
  });
  clearTimeout(replyFadeTimer);
  clearTimeout(replyHideTimer);
  const delay = Number.isFinite(autoFadeMs) ? Math.max(2500, autoFadeMs) : 6000;
  replyFadeTimer = setTimeout(() => {
    replyState = ReplyState.reduce(replyState, { type: "fade_out" });
    replyOverlay.classList.add("is-fading");
    replyHideTimer = setTimeout(() => {
      clearReply();
    }, 460);
  }, delay);
}

function renderReplyText({ delta, reset, surface }) {
  if (!replyOverlay || !replyTextEl || !replyVisibleEl || !replyGhostEl) return;
  clearTimeout(replyFadeTimer);
  clearTimeout(replyHideTimer);
  clearTimeout(replyCaretHideTimer);
  replyFadeTimer = 0;
  replyHideTimer = 0;
  replyCaretHideTimer = 0;

  replyState = ReplyState.reduce(replyState, { type: "stream", delta, reset, surface });
  if (replyState.surface) {
    replyOverlay.setAttribute("data-surface", replyState.surface);
  } else {
    replyOverlay.removeAttribute("data-surface");
  }
  if (!replyState.visible || !replyState.current.trim()) {
    clearReply();
    return;
  }

  replyOverlay.classList.remove("is-fading");
  replyTextEl.classList.toggle("is-long", replyState.current.trim().length > 160);
  if (reset) {
    replyTw = ReplyState.createTypewriter({
      compact: false,
      reducedMotion: prefersReducedMotion(),
    });
    replyCaretShown = false;
    hideCaretImmediately(replyCaretEl);
  }
  ReplyState.enqueueTypewriter(replyTw, { delta, reset });
  replyOverlay.hidden = false;

  if (prefersReducedMotion()) {
    const full = replyTw.graphemes.join("");
    replyVisibleEl.textContent = full;
    replyGhostEl.textContent = "";
    hideCaretImmediately(replyCaretEl);
    replyCaretShown = false;
    return;
  }

  // Paint initial ghost layout immediately so wrapping is locked before the first rAF tick.
  replyVisibleEl.textContent = replyTw.graphemes.slice(0, replyTw.visibleCount).join("");
  replyGhostEl.textContent = replyTw.graphemes.slice(replyTw.visibleCount).join("");
  scheduleTypewriterTick();
}

function finishReply({ auto_fade_ms }) {
  if (!replyOverlay || !replyState.visible || !replyState.current.trim()) return;
  const res = ReplyState.markTypewriterFinish(replyTw, auto_fade_ms);
  if (res.readyToFinish) {
    finishFloatingAfterTypewriter(res.autoFadeMs);
  } else {
    scheduleTypewriterTick();
  }
}

function clearReply() {
  clearReplyTimers();
  ReplyState.abortTypewriter(replyTw);
  replyState = ReplyState.reduce(replyState, { type: "clear" });
  replyCaretShown = false;
  hideCaretImmediately(replyCaretEl);
  if (replyOverlay) {
    replyOverlay.hidden = true;
    replyOverlay.classList.remove("is-fading");
  }
  if (replyVisibleEl) replyVisibleEl.textContent = "";
  if (replyGhostEl) replyGhostEl.textContent = "";
  replyTextEl?.classList.remove("is-long");
}

/* ---- Element-anchored SkyDive replies ---- */

function updateAnchoredConnectorGeometry(entry) {
  if (!entry || !entry.connectorLine || !entry.el) return 0;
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
  const len = Math.max(1, Math.hypot(seg.x2 - seg.x1, seg.y2 - seg.y1));
  entry.connectorLine.style.strokeDasharray = `${len.toFixed(1)}`;
  if (!entry.connectorDrawn) {
    entry.connectorLine.style.strokeDashoffset = `${len.toFixed(1)}`;
  }
  return len;
}

function triggerAnchoredConnectorDraw(entry) {
  if (!entry || entry.connectorTriggered) return;
  entry.connectorTriggered = true;
  clearTimeout(entry.connectorTimer);
  updateAnchoredConnectorGeometry(entry);
  if (prefersReducedMotion()) {
    entry.connectorLine.classList.add("is-visible", "is-drawn");
    entry.connectorDot.classList.add("is-drawn");
    entry.connectorDrawn = true;
    return;
  }
  const delayMs = entry.compact ? 140 : 80;
  entry.connectorTimer = setTimeout(() => {
    if (!anchoredEntries.has(entry.id)) return;
    updateAnchoredConnectorGeometry(entry);
    entry.connectorLine.classList.add("is-visible");
    // Flush stroke-dashoffset before transitioning to 0 so the stroke visibly draws toward target.
    void entry.connectorLine.getBoundingClientRect();
    entry.connectorLine.classList.add("is-drawn");
    entry.connectorDot.classList.add("is-drawn");
    entry.connectorDrawn = true;
  }, delayMs);
}

function finishAnchoredAfterTypewriter(entry, autoFadeMs) {
  if (!entry || !anchoredEntries.has(entry.id)) return;
  clearTimeout(entry.caretHideTimer);
  entry.caretHideTimer = fadeOutCaret(entry.caretEl, () => {
    entry.caretShown = false;
  });
  if (!entry.rawText.trim()) {
    dismissAnchoredReply(entry.id, false);
    return;
  }
  updateAnchoredConnectorGeometry(entry);
  clearTimeout(entry.fadeTimer);
  clearTimeout(entry.removeTimer);
  const delay = Number.isFinite(autoFadeMs) ? Math.max(12000, autoFadeMs) : 12000;
  entry.fadeTimer = setTimeout(() => {
    dismissAnchoredReply(entry.id, true);
  }, delay);
}

function dismissAnchoredReply(id, animate = true) {
  const entry = anchoredEntries.get(id);
  if (!entry) return;
  clearTimeout(entry.fadeTimer);
  clearTimeout(entry.removeTimer);
  clearTimeout(entry.connectorTimer);
  clearTimeout(entry.caretHideTimer);
  ReplyState.abortTypewriter(entry.tw);
  hideCaretImmediately(entry.caretEl);
  anchoredEntries.delete(id);

  const cleanup = () => {
    entry.svgGroup?.remove();
    entry.el?.remove();
    entry.caretEl?.remove();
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
  const initialTrimmed = typeof initial_text === "string" ? initial_text.trim() : "";

  const existing = anchoredEntries.get(id);
  if (existing) {
    // In-place update at the same target: preserve locked position & wrapping, reset timers.
    clearTimeout(existing.fadeTimer);
    clearTimeout(existing.removeTimer);
    clearTimeout(existing.caretHideTimer);
    existing.fadeTimer = 0;
    existing.removeTimer = 0;
    existing.caretHideTimer = 0;
    existing.svgGroup?.classList.remove("is-fading");
    existing.el?.classList.remove("is-fading");
    if (surface === "light" || surface === "dark") {
      existing.surface = surface;
      existing.el.setAttribute("data-surface", surface);
    }
    if (initialTrimmed) {
      existing.rawText = initialTrimmed;
      existing.tw = ReplyState.createTypewriter({
        compact: existing.compact,
        reducedMotion: prefersReducedMotion(),
      });
      ReplyState.enqueueTypewriter(existing.tw, { delta: initialTrimmed, reset: true });
      existing.caretShown = false;
      hideCaretImmediately(existing.caretEl);
      existing.el.hidden = false;
      existing.visibleSpan.textContent = existing.tw.graphemes.slice(0, existing.tw.visibleCount).join("");
      existing.ghostSpan.textContent = existing.tw.graphemes.slice(existing.tw.visibleCount).join("");
      if (!existing.connectorTriggered) {
        triggerAnchoredConnectorDraw(existing);
      } else {
        updateAnchoredConnectorGeometry(existing);
      }
      if (!prefersReducedMotion()) {
        scheduleTypewriterTick();
      }
    }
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

  // Build unified SVG group (soft accent around target + animated connector line + endpoint dot).
  const g = createSvgEl("g", { class: "anchored-group" });
  g.style.setProperty("--accent", accent);

  const pad = compact ? 3 : 4;
  const ax = Math.max(1, rect.x - pad);
  const ay = Math.max(1, rect.y - pad);
  const aw = Math.max(12, rect.width + pad * 2);
  const ah = Math.max(12, rect.height + pad * 2);
  const rx = Math.min(compact ? 7 : 10, Math.min(aw, ah) / 4);

  const accentRect = createSvgEl("rect", {
    class: `anchored-target-accent${compact ? " is-compact" : ""}`,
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
    r: compact ? 2.8 : 2.4,
    fill: accent,
  });
  g.appendChild(accentRect);
  g.appendChild(connectorLine);
  g.appendChild(connectorDot);
  svg.appendChild(g);

  // Build borderless locked-origin caption container (textContent-only visible + ghost spans).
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

  const visibleSpan = document.createElement("span");
  visibleSpan.className = "tw-visible";
  const ghostSpan = document.createElement("span");
  ghostSpan.className = "tw-ghost";
  ghostSpan.setAttribute("aria-hidden", "true");

  textSpan.appendChild(visibleSpan);
  textSpan.appendChild(ghostSpan);
  el.appendChild(textSpan);
  el.hidden = !initialTrimmed;
  anchoredRoot.appendChild(el);

  const caretEl = document.createElement("div");
  caretEl.className = "typing-caret";
  caretEl.hidden = true;
  if (surface === "light" || surface === "dark") {
    caretEl.setAttribute("data-surface", surface);
  }
  caretLayer?.appendChild(caretEl);

  const tw = ReplyState.createTypewriter({
    compact,
    reducedMotion: prefersReducedMotion(),
  });

  const entry = {
    id,
    displayId: display_id,
    target: rect,
    style,
    compact,
    color: accent,
    surface: surface || null,
    placement,
    el,
    textSpan,
    visibleSpan,
    ghostSpan,
    caretEl,
    caretShown: false,
    svgGroup: g,
    connectorLine,
    connectorDot,
    connectorTriggered: false,
    connectorDrawn: false,
    connectorTimer: 0,
    rawText: initialTrimmed,
    tw,
    fadeTimer: 0,
    removeTimer: 0,
    caretHideTimer: 0,
  };
  anchoredEntries.set(id, entry);

  if (initialTrimmed) {
    ReplyState.enqueueTypewriter(entry.tw, { delta: initialTrimmed, reset: true });
    entry.visibleSpan.textContent = entry.tw.graphemes.slice(0, entry.tw.visibleCount).join("");
    entry.ghostSpan.textContent = entry.tw.graphemes.slice(entry.tw.visibleCount).join("");
    triggerAnchoredConnectorDraw(entry);
    if (!prefersReducedMotion() && (streaming || entry.tw.visibleCount < entry.tw.graphemes.length)) {
      scheduleTypewriterTick();
    }
  }
}

function streamAnchoredReplyDelta({ id, delta, reset }) {
  const entry = anchoredEntries.get(id);
  if (!entry) return;
  const raw = typeof delta === "string" ? delta : "";
  if (!raw || (reset && !raw.trim())) return;

  clearTimeout(entry.fadeTimer);
  clearTimeout(entry.removeTimer);
  clearTimeout(entry.caretHideTimer);
  entry.fadeTimer = 0;
  entry.removeTimer = 0;
  entry.caretHideTimer = 0;
  entry.svgGroup?.classList.remove("is-fading");
  entry.el?.classList.remove("is-fading");

  if (reset) {
    entry.rawText = raw.trim();
    entry.tw = ReplyState.createTypewriter({
      compact: entry.compact && entry.rawText.length <= 24 && !entry.rawText.includes("\n"),
      reducedMotion: prefersReducedMotion(),
    });
    entry.caretShown = false;
    hideCaretImmediately(entry.caretEl);
  } else {
    entry.rawText += raw;
  }

  const trimmed = entry.rawText.trim();
  if (!trimmed) return;
  if (trimmed.length > 36 || trimmed.includes("\n")) {
    entry.el.classList.remove("is-compact");
    entry.compact = false;
    entry.tw.compact = false;
  }

  ReplyState.enqueueTypewriter(entry.tw, { delta: reset ? trimmed : raw, reset });
  entry.el.hidden = false;
  entry.visibleSpan.textContent = entry.tw.graphemes.slice(0, entry.tw.visibleCount).join("");
  entry.ghostSpan.textContent = entry.tw.graphemes.slice(entry.tw.visibleCount).join("");

  if (!entry.connectorTriggered) {
    triggerAnchoredConnectorDraw(entry);
  } else {
    updateAnchoredConnectorGeometry(entry);
  }

  if (prefersReducedMotion()) {
    entry.visibleSpan.textContent = entry.tw.graphemes.join("");
    entry.ghostSpan.textContent = "";
    hideCaretImmediately(entry.caretEl);
    entry.caretShown = false;
    return;
  }
  scheduleTypewriterTick();
}

function finishAnchoredReply({ id, auto_fade_ms }) {
  const entry = anchoredEntries.get(id);
  if (!entry) return;
  if (!entry.rawText.trim()) {
    dismissAnchoredReply(id, false);
    return;
  }
  const res = ReplyState.markTypewriterFinish(entry.tw, auto_fade_ms);
  if (res.readyToFinish) {
    finishAnchoredAfterTypewriter(entry, res.autoFadeMs);
  } else {
    scheduleTypewriterTick();
  }
}

/* ---- Existing highlight / callout / preview / steps renderers ---- */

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
