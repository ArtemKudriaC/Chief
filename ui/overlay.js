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

listen("chief:overlay", ({ payload }) => {
  if (!payload || !payload.action) return;
  switch (payload.action) {
    case "highlight":
      renderHighlight(payload);
      break;
    case "callout":
      renderCallout(payload);
      break;
    case "clear":
      clearAll();
      break;
  }
})
  .then(() => invoke("overlay_ready"))
  .catch(console.error);
