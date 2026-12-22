"use strict";

(function (global) {
  const STOP_LABEL = "Остановлено.";
  const STOP_MS = 1200;
  const NOTICE_MS = 2000;

  function initial() {
    return {
      phase: "idle",
      mode: "idle",
      label: "",
      progress: "",
      stoppedAt: 0,
      notice: "",
      noticeAt: 0,
      actionTurn: false,
      reply: "",
      captionOpen: false,
    };
  }

  function modeFor(phase) {
    if (phase === "listening") return "listening";
    if (phase === "thinking" || phase === "acting") return "working";
    if (phase === "speaking") return "speaking";
    return "idle";
  }

  // Skydive minimal top indicator: never renders live partial/final transcripts in the top pill.
  // Replies stream directly in the click-through floating text overlay instead of a framed caption card.
  function labelFor(state) {
    if (state.mode === "stopped") return STOP_LABEL;
    if (state.mode === "notice") return state.notice;
    return "";
  }

  function reduce(prev, event, now = 0) {
    const s = { ...prev };
    switch (event.type) {
      case "state": {
        const next = event.phase;
        if (next === "listening" && s.phase !== "listening") {
          s.reply = "";
          s.actionTurn = false;
          s.captionOpen = false;
        }
        if (next === "acting") s.actionTurn = true;
        if (next !== "idle") {
          s.progress = "";
          s.stoppedAt = 0;
        }
        s.phase = next;
        const holdsNotice = s.mode === "notice" && next !== "listening" && now - s.noticeAt < NOTICE_MS;
        if (!holdsNotice && (s.mode !== "stopped" || next !== "idle")) s.mode = modeFor(next);
        break;
      }
      case "transcript":
        // Live partial/final transcripts are intentionally omitted from the minimal top orb.
        break;
      case "progress": {
        const text = typeof event.text === "string" ? event.text.trim() : "";
        if (text === STOP_LABEL) {
          s.mode = "stopped";
          s.stoppedAt = now;
          s.progress = "";
        } else {
          s.progress = text;
        }
        break;
      }
      case "assistant":
        s.reply = event.reset ? event.delta || "" : s.reply + (event.delta || "");
        s.captionOpen = false;
        break;
      case "notice": {
        const text = typeof event.text === "string" ? event.text.trim() : "";
        if (!text) return prev;
        s.mode = "notice";
        s.notice = text;
        s.noticeAt = now;
        break;
      }
      case "tick":
        if (s.mode === "stopped" && now - s.stoppedAt >= STOP_MS) s.mode = modeFor(s.phase);
        if (s.mode === "notice" && now - s.noticeAt >= NOTICE_MS) s.mode = modeFor(s.phase);
        break;
      case "dismiss":
        s.captionOpen = false;
        break;
      default:
        return prev;
    }
    s.label = labelFor(s);
    return s;
  }

  function captionDismissMs(text) {
    const chars = typeof text === "string" ? text.trim().length : 0;
    return Math.min(20000, Math.max(5000, 3000 + chars * 45));
  }

  /**
   * Resolves the pill's semantic visual state and Stop-button visibility so
   * standby, open follow-up waiting, and active recording stay strictly distinct
   * even when Always-On listening is enabled.
   */
  function visualState({
    mode = "idle",
    phase = "idle",
    followUpActive = false,
    voiceCapture = false,
    alwaysOn = "off",
    micEnabled = true,
    hasConfirmCard = false,
  } = {}) {
    const stopVisible = Boolean(
      mode === "listening" || mode === "working" || mode === "speaking" || voiceCapture || followUpActive || hasConfirmCard,
    );
    if (mode === "stopped") return { visual: "stopped", stopVisible };
    if (phase === "thinking") return { visual: "thinking", stopVisible };
    if (phase === "acting") return { visual: "acting", stopVisible };
    if (phase === "speaking" || mode === "speaking") return { visual: "speaking", stopVisible };
    if (!micEnabled) return { visual: "muted", stopVisible };
    if (mode === "listening" || (voiceCapture && !followUpActive)) {
      return { visual: "recording", stopVisible };
    }
    if (followUpActive && mode === "idle") {
      return { visual: "followup_waiting", stopVisible };
    }
    if (alwaysOn === "listening") return { visual: "always_on", stopVisible };
    if (alwaysOn === "paused") return { visual: "always_on_paused", stopVisible };
    return { visual: "standby", stopVisible };
  }

  const api = { STOP_LABEL, STOP_MS, NOTICE_MS, initial, reduce, captionDismissMs, visualState };
  if (typeof module === "object" && module.exports) module.exports = api;
  else global.ChiefPill = api;
})(typeof window === "undefined" ? globalThis : window);
