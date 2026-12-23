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

  const api = {
    PREV_HOLD_MS,
    PREV_CLEAR_ANIM_MS,
    HOLD_TIMEOUT_MS,
    initial,
    reduce,
  };
  if (typeof module === "object" && module.exports) module.exports = api;
  else global.ChiefReplyOverlay = api;
})(typeof window === "undefined" ? globalThis : window);
