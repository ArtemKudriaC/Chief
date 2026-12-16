"use strict";

(function (global) {
  const STOP_LABEL = "Остановлено.";
  const STOP_MS = 1200;
  const NOTICE_MS = 2000;
  const ACTION_ECHO_MAX_CHARS = 80;
  const WORK_LABELS = { thinking: "Thinking…", acting: "Working…", speaking: "Speaking…" };

  function initial() {
    return {
      phase: "idle",
      mode: "idle",
      label: "",
      transcript: "",
      progress: "",
      stoppedAt: 0,
      notice: "",
      noticeAt: 0,
      actionTurn: false,
      reply: "",
      captionOpen: false,
    };
  }

  function isActionEcho(state) {
    const text = state.reply.trim();
    return state.actionTurn && text.length > 0 && text.length <= ACTION_ECHO_MAX_CHARS && !text.includes("\n");
  }

  function modeFor(phase) {
    if (phase === "listening") return "listening";
    if (phase === "thinking" || phase === "acting") return "working";
    if (phase === "speaking") return "speaking";
    return "idle";
  }

  function idleLabel(state) {
    if (isActionEcho(state)) return state.reply.trim();
    if (state.reply.trim()) return "";
    return state.progress || state.transcript || "";
  }

  function labelFor(state) {
    if (state.mode === "stopped") return STOP_LABEL;
    if (state.mode === "notice") return state.notice;
    if (state.mode === "listening") return state.transcript || "Listening…";
    if (state.mode === "working" || state.mode === "speaking") {
      return state.progress || WORK_LABELS[state.phase] || "Working…";
    }
    return idleLabel(state);
  }

  function reduce(prev, event, now = 0) {
    const s = { ...prev };
    switch (event.type) {
      case "state": {
        const next = event.phase;
        if (next === "listening" && s.phase !== "listening") {
          s.transcript = "";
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
        s.transcript = typeof event.text === "string" ? event.text.trim() : "";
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
        s.captionOpen = s.reply.trim().length > 0 && !isActionEcho(s);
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

  const api = { STOP_LABEL, STOP_MS, NOTICE_MS, initial, reduce, captionDismissMs };
  if (typeof module === "object" && module.exports) module.exports = api;
  else global.ChiefPill = api;
})(typeof window === "undefined" ? globalThis : window);
