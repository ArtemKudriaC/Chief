"use strict";

(function (global) {
  const graphemeSegmenter =
    typeof Intl !== "undefined" && typeof Intl.Segmenter === "function"
      ? new Intl.Segmenter(undefined, { granularity: "grapheme" })
      : null;

  function initial() {
    return {
      current: "",
      surface: null,
      visible: false,
      fadingOut: false,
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
          if (!delta.trim()) {
            return {
              ...initial(),
              surface: nextSurface,
            };
          }
          return {
            current: delta.trimStart(),
            surface: nextSurface,
            visible: true,
            fadingOut: false,
          };
        }
        const combined = prev.current + delta;
        if (!combined.trim()) {
          return {
            ...initial(),
            surface: nextSurface,
          };
        }
        return {
          ...prev,
          current: combined,
          surface: nextSurface,
          visible: true,
          fadingOut: false,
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

  /**
   * Splits `text` into user-perceived grapheme clusters so typewriter reveal never breaks
   * combining diacritics, Cyrillic sequences, emoji, or CRLF pairs.
   */
  function segmentGraphemes(text) {
    if (typeof text !== "string" || text.length === 0) return [];
    if (graphemeSegmenter) {
      return Array.from(graphemeSegmenter.segment(text), (seg) => seg.segment);
    }
    return Array.from(text);
  }

  /**
   * Target reveal duration in milliseconds calibrated to SkyDive pacing:
   * - compact short answer ("17:40", ~5 graphemes): ~180 ms (fast, crisp reveal)
   * - 3-line forecast (~90-130 graphemes): ~900-1150 ms (~1 s total)
   * - longer text: smoothly capped at 1450 ms
   */
  function typewriterDurationMs(graphemeCount, compact = false) {
    if (!Number.isFinite(graphemeCount) || graphemeCount <= 0) return 0;
    if (compact && graphemeCount <= 16) {
      return Math.round(clampNum(graphemeCount * 36, 140, 420));
    }
    if (graphemeCount <= 20) {
      return Math.round(clampNum(graphemeCount * 28, 180, 520));
    }
    return Math.round(clampNum(520 + (graphemeCount - 20) * 5.2, 520, 1450));
  }

  function createTypewriter({ compact = false, reducedMotion = false } = {}) {
    return {
      compact: Boolean(compact),
      reducedMotion: Boolean(reducedMotion),
      graphemes: [],
      visibleCount: 0,
      carry: 0,
      finishRequested: false,
      pendingFinishMs: null,
      completed: false,
      aborted: false,
    };
  }

  function enqueueTypewriter(tw, { delta = "", reset = false } = {}) {
    const raw = typeof delta === "string" ? delta : "";
    if (reset) {
      const normalized = raw.trim() ? raw.trimStart() : "";
      tw.graphemes = segmentGraphemes(normalized);
      tw.visibleCount = tw.reducedMotion ? tw.graphemes.length : 0;
      tw.carry = 0;
      tw.finishRequested = false;
      tw.pendingFinishMs = null;
      tw.completed = false;
      tw.aborted = false;
      return tw;
    }
    if (!raw) return tw;
    const incoming = segmentGraphemes(raw);
    if (incoming.length === 0) return tw;
    tw.graphemes.push(...incoming);
    if (tw.reducedMotion) {
      tw.visibleCount = tw.graphemes.length;
    }
    tw.completed = false;
    tw.aborted = false;
    return tw;
  }

  /**
   * Signals that no more chunks will arrive and supplies `autoFadeMs` for the reading timer.
   * The reading timer MUST NOT start until the grapheme queue drains completely.
   */
  function markTypewriterFinish(tw, autoFadeMs) {
    tw.finishRequested = true;
    tw.pendingFinishMs = autoFadeMs;
    if (tw.aborted) {
      return { readyToFinish: false, autoFadeMs: null };
    }
    if (tw.visibleCount >= tw.graphemes.length) {
      tw.completed = true;
      return { readyToFinish: true, autoFadeMs: tw.pendingFinishMs };
    }
    return { readyToFinish: false, autoFadeMs: null };
  }

  function stepTypewriter(tw, elapsedMs) {
    if (tw.aborted) {
      return {
        changed: false,
        visibleText: "",
        remainingText: "",
        typing: false,
        completedNow: false,
        autoFadeMs: null,
      };
    }
    const total = tw.graphemes.length;
    const prevCount = tw.visibleCount;
    if (tw.reducedMotion) {
      tw.visibleCount = total;
    } else if (tw.visibleCount < total) {
      const dt = Number.isFinite(elapsedMs) && elapsedMs > 0 ? Math.min(elapsedMs, 100) : 16;
      const duration = Math.max(120, typewriterDurationMs(total, tw.compact));
      const ratePerMs = total / duration;
      if (tw.visibleCount === 0) {
        // Reveal the first grapheme immediately so there is no blank startup frame.
        tw.visibleCount = Math.min(total, Math.max(1, Math.floor(ratePerMs * dt)));
        tw.carry = 0;
      } else {
        tw.carry += ratePerMs * dt;
        const step = Math.floor(tw.carry);
        if (step >= 1) {
          tw.carry -= step;
          tw.visibleCount = Math.min(total, tw.visibleCount + step);
        }
      }
    }
    const changed = tw.visibleCount !== prevCount;
    const drained = tw.visibleCount >= total;
    let completedNow = false;
    if (drained && tw.finishRequested && !tw.completed) {
      tw.completed = true;
      completedNow = true;
    }
    return {
      changed,
      visibleText: tw.graphemes.slice(0, tw.visibleCount).join(""),
      remainingText: tw.graphemes.slice(tw.visibleCount).join(""),
      typing: !drained || (!tw.finishRequested && total > 0),
      completedNow,
      autoFadeMs: completedNow ? tw.pendingFinishMs : null,
    };
  }

  function abortTypewriter(tw) {
    tw.graphemes = [];
    tw.visibleCount = 0;
    tw.carry = 0;
    tw.finishRequested = false;
    tw.pendingFinishMs = null;
    tw.completed = false;
    tw.aborted = true;
    return tw;
  }

  /**
   * Computes a gentle nearby approach origin (~56 px offset toward viewport center, clamped inside
   * the display) so Chief's virtual cursor smoothly glides into the target edge on first appearance
   * instead of popping straight onto the target or flying from (0, 0).
   */
  function computeCursorApproachStart(targetPt, viewport) {
    const vw = Math.max(320, viewport?.width || 1440);
    const vh = Math.max(240, viewport?.height || 900);
    const dx = vw * 0.5 - targetPt.x;
    const dy = vh * 0.5 - targetPt.y;
    const dist = Math.hypot(dx, dy);
    const offset = 56;
    const ux = dist > 1 ? dx / dist : -0.7;
    const uy = dist > 1 ? dy / dist : 0.7;
    return {
      x: Math.round(clampNum(targetPt.x + ux * offset, 10, vw - 26)),
      y: Math.round(clampNum(targetPt.y + uy * offset, 10, vh - 26)),
    };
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
    const gap = compact ? 18 : 16;
    const menuBarH = 34;
    const safeTop = menuBarH + 8;
    const menuBarRect = { x: 0, y: 0, width: vw, height: menuBarH };
    const chiefPillRect = { x: vw / 2 - 84, y: 0, width: 168, height: 60 };
    const obstacles = [menuBarRect, chiefPillRect, ...avoidRects.filter(Boolean)];

    const minW = compact ? 76 : 180;
    const maxWCap = compact ? 200 : Math.min(340, Math.max(220, Math.floor(vw * 0.30)));
    const estW = compact ? 88 : maxWCap;
    const estH = compact ? 30 : 124;

    const nearTop = target.y <= 46;
    const nearRight = target.x + target.width > vw * 0.72;

    const candidates = [];
    const pushCandidate = (side, left, top, availW, availH, baseScore) => {
      if (availW < minW || availH < 28) return;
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
        ? target.x - boxW * 0.45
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
   * Computes a crisp short connector line from just outside the caption letters to the outer edge
   * of `target` (stopping 4 px outside `target` so digits, text, and controls remain unobstructed).
   */
  function computeConnectorLine(target, captionBox, side) {
    const targetPad = 4;
    const captionPad = 4;
    const tCx = target.x + target.width / 2;
    const tCy = target.y + target.height / 2;
    const cCx = captionBox.x + captionBox.width / 2;
    const insetX = Math.min(10, Math.max(2, captionBox.width * 0.2));
    const insetY = Math.min(10, Math.max(2, captionBox.height * 0.25));
    const targetInsetX = Math.min(8, Math.max(2, target.width * 0.2));
    const targetInsetY = Math.min(6, Math.max(2, target.height * 0.2));

    if (side === "right") {
      const x1 = captionBox.x - captionPad;
      const y1 = clampNum(tCy, captionBox.y + insetY, captionBox.y + captionBox.height - insetY);
      const x2 = target.x + target.width + targetPad;
      const y2 = clampNum(y1, target.y + targetInsetY, target.y + target.height - targetInsetY);
      return { x1, y1, x2, y2 };
    }
    if (side === "left") {
      const x1 = captionBox.x + captionBox.width + captionPad;
      const y1 = clampNum(tCy, captionBox.y + insetY, captionBox.y + captionBox.height - insetY);
      const x2 = target.x - targetPad;
      const y2 = clampNum(y1, target.y + targetInsetY, target.y + target.height - targetInsetY);
      return { x1, y1, x2, y2 };
    }
    if (side === "above") {
      const x1 = clampNum(tCx, captionBox.x + insetX, captionBox.x + captionBox.width - insetX);
      const y1 = captionBox.y + captionBox.height + captionPad;
      const x2 = clampNum(cCx, target.x + targetInsetX, target.x + target.width - targetInsetX);
      const y2 = target.y - targetPad;
      return { x1, y1, x2, y2 };
    }
    // "below" (e.g. menu-bar clock: starts just above top-right of caption when caption is left of clock)
    const x1 = clampNum(tCx, captionBox.x + insetX, captionBox.x + captionBox.width - insetX);
    const y1 = captionBox.y - captionPad;
    const x2 = clampNum(cCx, target.x + targetInsetX, target.x + target.width - targetInsetX);
    const y2 = target.y + target.height + targetPad;
    return { x1, y1, x2, y2 };
  }

  const api = {
    initial,
    reduce,
    segmentGraphemes,
    typewriterDurationMs,
    createTypewriter,
    enqueueTypewriter,
    markTypewriterFinish,
    stepTypewriter,
    abortTypewriter,
    computeCursorApproachStart,
    chooseAnchoredPlacement,
    computeConnectorLine,
  };
  if (typeof module === "object" && module.exports) module.exports = api;
  else global.ChiefReplyOverlay = api;
})(typeof window === "undefined" ? globalThis : window);
