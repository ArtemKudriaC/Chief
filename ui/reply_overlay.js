"use strict";

(function (global) {
  const PREV_HOLD_MS = 3200;
  const PREV_CLEAR_ANIM_MS = 400;
  const HOLD_TIMEOUT_MS = 6000;

  function initial() {
    return {
      current: "",
      previous: "",
      superseded: false,
      surface: null,
      visible: false,
      fadingOut: false,
      swapSeq: 0,
    };
  }

  function normalizeSurface(surface) {
    return surface === "light" || surface === "dark" ? surface : null;
  }

  function reduce(prev, action) {
    if (!action || typeof action.type !== "string") return prev;
    switch (action.type) {
      case "stream": {
        const nextSurface = normalizeSurface(action.surface) ?? prev.surface;
        const delta = typeof action.delta === "string" ? action.delta : "";
        if (action.reset) {
          const nextTrimmed = delta.trim();
          if (!nextTrimmed) {
            return {
              ...initial(),
              surface: nextSurface,
            };
          }
          const prevTrimmed = prev.current.trim();
          const changed = Boolean(prevTrimmed) && prevTrimmed !== nextTrimmed;
          return {
            current: delta,
            previous: changed ? prevTrimmed : prev.previous,
            superseded: false,
            surface: nextSurface,
            visible: true,
            fadingOut: false,
            swapSeq: changed ? prev.swapSeq + 1 : prev.swapSeq,
          };
        }
        if (prev.superseded && delta.trim()) {
          const prevTrimmed = prev.current.trim();
          return {
            current: delta,
            previous: prevTrimmed,
            superseded: false,
            surface: nextSurface,
            visible: true,
            fadingOut: false,
            swapSeq: prevTrimmed ? prev.swapSeq + 1 : prev.swapSeq,
          };
        }
        const combined = prev.current + delta;
        return {
          ...prev,
          current: combined,
          superseded: prev.superseded && !delta.trim(),
          surface: nextSurface,
          visible: Boolean(combined.trim()),
          fadingOut: false,
        };
      }
      case "hold": {
        if (!prev.current.trim()) return prev;
        return {
          ...prev,
          superseded: true,
          visible: true,
          fadingOut: false,
        };
      }
      case "expire_previous": {
        if (!prev.previous) return prev;
        return {
          ...prev,
          previous: "",
        };
      }
      case "fade_out": {
        if (!prev.visible) return prev;
        return {
          ...prev,
          fadingOut: true,
        };
      }
      case "clear":
        return {
          ...initial(),
          surface: prev.surface,
        };
      default:
        return prev;
    }
  }

  function clampNum(val, min, max) {
    return Math.max(min, Math.min(max, val));
  }

  function rectOverlapArea(a, b) {
    const x0 = Math.max(a.x, b.x);
    const y0 = Math.max(a.y, b.y);
    const x1 = Math.min(a.x + a.width, b.x + b.width);
    const y1 = Math.min(a.y + a.height, b.y + b.height);
    if (x1 <= x0 || y1 <= y0) return 0;
    return (x1 - x0) * (y1 - y0);
  }

  /**
   * Picks a locked side (`right | left | below | above`), coordinates, and wrapping maxWidth
   * around `target` without overlapping `target`, macOS menu bar, Chief top pill, or other active
   * anchored captions on the same display.
   */
  function chooseAnchoredPlacement({
    viewport,
    target,
    compact = false,
    avoidRects = [],
  }) {
    const vw = Math.max(320, viewport?.width || 1440);
    const vh = Math.max(240, viewport?.height || 900);
    const margin = 14;
    const gap = compact ? 16 : 14;
    const menuBarH = 34;
    const safeTop = menuBarH + 6;
    const menuBarRect = { x: 0, y: 0, width: vw, height: menuBarH };
    const chiefPillRect = { x: vw / 2 - 84, y: 0, width: 168, height: 60 };
    const obstacles = [menuBarRect, chiefPillRect, ...avoidRects.filter(Boolean)];

    const minW = compact ? 96 : 180;
    const maxWCap = compact ? 220 : Math.min(340, Math.max(220, Math.floor(vw * 0.30)));
    const estW = compact ? 116 : maxWCap;
    const estH = compact ? 44 : 124;

    const nearTop = target.y <= 46;
    const nearRight = target.x + target.width > vw * 0.72;

    const candidates = [];
    const pushCandidate = (side, left, top, availW, availH, baseScore) => {
      if (availW < minW || availH < 36) return;
      const maxWidth = Math.floor(Math.min(maxWCap, availW));
      const boxW = Math.min(estW, maxWidth);
      const boxH = Math.min(estH, availH);
      const clampedLeft = Math.round(clampNum(left, margin, Math.max(margin, vw - boxW - margin)));
      const clampedTop = Math.round(clampNum(top, safeTop, Math.max(safeTop, vh - boxH - margin)));
      const boxRect = { x: clampedLeft, y: clampedTop, width: boxW, height: boxH };

      let overlap = rectOverlapArea(boxRect, target) * 4;
      for (const obs of obstacles) {
        overlap += rectOverlapArea(boxRect, obs);
      }
      const score = baseScore - overlap * 10 + Math.min(availW, maxWCap) * 0.25;
      candidates.push({
        side,
        left: clampedLeft,
        top: clampedTop,
        maxWidth,
        boxRect,
        compact,
        overlap,
        score,
      });
    };

    // 1. Right of target
    {
      const left = target.x + target.width + gap;
      const availW = vw - margin - left;
      const top = clampNum(target.y, safeTop, Math.max(safeTop, vh - estH - margin));
      pushCandidate("right", left, top, availW, vh - margin - safeTop, nearTop ? 120 : 240);
    }

    // 2. Left of target
    {
      const availW = target.x - gap - margin;
      const boxW = Math.min(estW, Math.max(minW, Math.min(maxWCap, availW)));
      const left = target.x - gap - boxW;
      const top = clampNum(target.y, safeTop, Math.max(safeTop, vh - estH - margin));
      pushCandidate("left", left, top, availW, vh - margin - safeTop, nearTop ? 140 : 200);
    }

    // 3. Below target (menu-bar clock prefers below + slightly left of target)
    {
      const top = Math.max(safeTop, target.y + target.height + gap);
      const availH = vh - margin - top;
      const availW = vw - margin * 2;
      const boxW = Math.min(estW, maxWCap);
      const rawLeft = nearRight
        ? target.x - boxW * 0.55
        : target.x + target.width / 2 - boxW / 2;
      pushCandidate("below", rawLeft, top, availW, availH, nearTop ? 620 : 140);
    }

    // 4. Above target
    {
      const availH = target.y - gap - safeTop;
      const top = target.y - gap - estH;
      const availW = vw - margin * 2;
      const boxW = Math.min(estW, maxWCap);
      const rawLeft = target.x + target.width / 2 - boxW / 2;
      pushCandidate("above", rawLeft, top, availW, availH, nearTop ? 20 : 90);
    }

    if (candidates.length === 0) {
      const fallbackMaxW = Math.min(maxWCap, vw - margin * 2);
      const left = Math.round(clampNum(target.x, margin, Math.max(margin, vw - fallbackMaxW - margin)));
      const top = Math.round(clampNum(target.y + target.height + gap, safeTop, Math.max(safeTop, vh - estH - margin)));
      return {
        side: "below",
        left,
        top,
        maxWidth: fallbackMaxW,
        boxRect: { x: left, y: top, width: Math.min(estW, fallbackMaxW), height: estH },
        compact,
        overlap: 0,
      };
    }

    candidates.sort((a, b) => b.score - a.score);
    const best = candidates[0];
    return {
      side: best.side,
      left: best.left,
      top: best.top,
      maxWidth: best.maxWidth,
      boxRect: best.boxRect,
      compact: best.compact,
      overlap: best.overlap,
    };
  }

  /**
   * Computes a crisp short connector line from the caption box edge to the outer edge of `target`
   * (stopping 4 px outside `target` so digits, text, and controls remain unobstructed).
   */
  function computeConnectorLine(target, captionBox, side) {
    const pad = 4;
    const tCx = target.x + target.width / 2;
    const tCy = target.y + target.height / 2;
    const cCx = captionBox.x + captionBox.width / 2;
    const cCy = captionBox.y + captionBox.height / 2;

    if (side === "right") {
      const x1 = captionBox.x;
      const y1 = clampNum(tCy, captionBox.y + 12, captionBox.y + captionBox.height - 12);
      const x2 = target.x + target.width + pad;
      const y2 = clampNum(y1, target.y + 6, target.y + target.height - 6);
      return { x1, y1, x2, y2 };
    }
    if (side === "left") {
      const x1 = captionBox.x + captionBox.width;
      const y1 = clampNum(tCy, captionBox.y + 12, captionBox.y + captionBox.height - 12);
      const x2 = target.x - pad;
      const y2 = clampNum(y1, target.y + 6, target.y + target.height - 6);
      return { x1, y1, x2, y2 };
    }
    if (side === "above") {
      const x1 = clampNum(tCx, captionBox.x + 14, captionBox.x + captionBox.width - 14);
      const y1 = captionBox.y + captionBox.height;
      const x2 = clampNum(cCx, target.x + 8, target.x + target.width - 8);
      const y2 = target.y - pad;
      return { x1, y1, x2, y2 };
    }
    // "below" (e.g. menu-bar clock: starts near top-right of caption when caption is left of clock)
    const x1 = clampNum(tCx, captionBox.x + 14, captionBox.x + captionBox.width - 14);
    const y1 = captionBox.y;
    const x2 = clampNum(cCx, target.x + 8, target.x + target.width - 8);
    const y2 = target.y + target.height + pad;
    return { x1, y1, x2, y2 };
  }

  const api = {
    PREV_HOLD_MS,
    PREV_CLEAR_ANIM_MS,
    HOLD_TIMEOUT_MS,
    initial,
    reduce,
    chooseAnchoredPlacement,
    computeConnectorLine,
  };
  if (typeof module === "object" && module.exports) module.exports = api;
  else global.ChiefReplyOverlay = api;
})(typeof window === "undefined" ? globalThis : window);
