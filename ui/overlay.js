"use strict";

const { invoke } = window.__TAURI__.core;
const { listen } = window.__TAURI__.event;
const SVG_NS = "http://www.w3.org/2000/svg";

const svg = document.getElementById("overlay-svg");
const labelsRoot = document.getElementById("overlay-labels");
const active = new Map();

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
  svg.replaceChildren();
  labelsRoot.replaceChildren();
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
    case "clear":
      clearAll();
      break;
  }
})
  .then(() => invoke("overlay_ready"))
  .catch(console.error);
