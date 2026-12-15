"use strict";

const { invoke } = window.__TAURI__.core;
const { listen } = window.__TAURI__.event;
const $ = (selector, root = document) => root.querySelector(selector);

const tabs = [...document.querySelectorAll('[role="tab"]')];
const paneTitle = $("#pane-title");
const statusPill = $("#status");
const statusText = $("#status-text");
const busy = new Set();

let statusTimer = 0;
let brainDebounce = 0;
let keyStatus = "Not set";
let savedMemory = "";
let recordingSlot = null;
const shortcuts = { ptt: "", text: "", region: "" };

function announce(text, error = false) {
  clearTimeout(statusTimer);
  if (!text) {
    statusPill.classList.remove("is-visible");
    statusPill.removeAttribute("data-error");
    return;
  }
  statusText.textContent = text;
  statusPill.toggleAttribute("data-error", error);
  statusPill.classList.add("is-visible");
  statusTimer = setTimeout(() => {
    statusPill.classList.remove("is-visible");
  }, error ? 4200 : 1500);
}

function node(tag, text, className) {
  const el = document.createElement(tag);
  if (text != null) el.textContent = text;
  if (className) el.className = className;
  return el;
}

function svgIcon(id, className) {
  const ns = "http://www.w3.org/2000/svg";
  const svg = document.createElementNS(ns, "svg");
  svg.setAttribute("aria-hidden", "true");
  svg.setAttribute("fill", "currentColor");
  if (className) svg.setAttribute("class", className);
  const use = document.createElementNS(ns, "use");
  use.setAttribute("href", `#${id}`);
  svg.append(use);
  return svg;
}

// ---------------------------------------------------------------- navigation

function selectTab(tab) {
  stopRecording();
  for (const candidate of tabs) {
    const active = candidate === tab;
    candidate.setAttribute("aria-selected", String(active));
    candidate.tabIndex = active ? 0 : -1;
    document.getElementById(candidate.getAttribute("aria-controls")).hidden = !active;
  }
  paneTitle.textContent = tab.dataset.title || tab.textContent.trim();
  $(".pane-scroll").scrollTop = 0;
  if (tab.id === "tab-memory") {
    refreshMemory().catch((error) => announce(String(error), true));
  }
}

for (const tab of tabs) {
  tab.addEventListener("click", () => selectTab(tab));
  tab.addEventListener("keydown", (event) => {
    if (!["ArrowUp", "ArrowDown", "ArrowLeft", "ArrowRight", "Home", "End"].includes(event.key)) return;
    event.preventDefault();
    const index = tabs.indexOf(tab);
    const step = event.key === "ArrowDown" || event.key === "ArrowRight" ? 1 : -1;
    const next = event.key === "Home" ? 0
      : event.key === "End" ? tabs.length - 1
      : (index + step + tabs.length) % tabs.length;
    selectTab(tabs[next]);
    tabs[next].focus();
  });
}

// ---------------------------------------------------------------- models & anthropic

const modelNames = [
  ["claude-haiku-5-5", "Claude Haiku 5.5"],
  ["claude-sonnet-5-5", "Claude Sonnet 5.5"],
  ["claude-opus-5-5", "Claude Opus 5.5"],
];
for (const id of ["#primary", "#escalation"]) {
  for (const [value, name] of modelNames) $(id).add(new Option(name, value));
}

const roleLabels = {
  stt: "Transcription",
  wake_word: "Wake word",
  vad: "Speech detection",
  english_tts: "English voice",
  russian_tts: "Russian voice",
};

const statusLabels = {
  active: "Active",
  downloaded: "Ready",
  not_installed: "Not installed",
};

function formatSize(bytes) {
  return `${(bytes / 1e6).toFixed(bytes < 1e6 ? 1 : 0)} MB`;
}

async function saveBrainNow() {
  clearTimeout(brainDebounce);
  const daily = $("#daily").valueAsNumber;
  const monthly = $("#monthly").valueAsNumber;
  if (!Number.isFinite(daily) || !Number.isFinite(monthly) || daily < 0 || monthly < 0) {
    announce("Enter valid non-negative spending caps", true);
    return;
  }
  try {
    await invoke("settings_save_brain", {
      brain: {
        primary: $("#primary").value,
        escalation: $("#escalation").value,
        web_search: $("#web-search").checked,
      },
      budget: {
        daily_cap_usd: daily,
        monthly_cap_usd: monthly,
      },
    });
    announce("Saved");
  } catch (error) {
    announce(String(error), true);
  }
}

function scheduleBrainSave() {
  clearTimeout(brainDebounce);
  brainDebounce = setTimeout(saveBrainNow, 400);
}

$("#primary").addEventListener("change", saveBrainNow);
$("#escalation").addEventListener("change", saveBrainNow);
$("#web-search").addEventListener("change", saveBrainNow);
for (const id of ["#daily", "#monthly"]) {
  $(id).addEventListener("input", scheduleBrainSave);
  $(id).addEventListener("blur", () => {
    if (brainDebounce) saveBrainNow();
  });
}

// ---------------------------------------------------------------- keychain API key

function syncKeyRow(editing = false) {
  const storedInKeychain = keyStatus === "Keychain";
  const envSet = keyStatus === "Environment";
  const dot = $("#key-dot");
  const statusEl = $("#key-status");
  const replaceBtn = $("#key-replace");
  const removeBtn = $("#key-remove");
  const form = $("#key-form");
  const cancelBtn = $("#key-cancel");

  dot.classList.toggle("is-ok", storedInKeychain || envSet);
  dot.classList.toggle("is-warn", !storedInKeychain && !envSet);

  if (storedInKeychain) {
    statusEl.textContent = "Stored in Keychain";
  } else if (envSet) {
    statusEl.textContent = "From environment variable";
  } else {
    statusEl.textContent = "Not configured";
  }

  const showEditor = editing || !storedInKeychain;
  replaceBtn.hidden = showEditor;
  removeBtn.hidden = !storedInKeychain;
  form.hidden = !showEditor;
  cancelBtn.hidden = !storedInKeychain;
  $("#key-save").disabled = !$("#key").value.trim();

  if (editing) {
    requestAnimationFrame(() => $("#key").focus());
  }
}

$("#key-replace").addEventListener("click", () => {
  $("#key").value = "";
  syncKeyRow(true);
});

$("#key-cancel").addEventListener("click", () => {
  $("#key").value = "";
  syncKeyRow(false);
});

$("#key").addEventListener("input", () => {
  $("#key-save").disabled = !$("#key").value.trim();
});

$("#key-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const value = $("#key").value.trim();
  if (!value) return;
  const btn = $("#key-save");
  btn.disabled = true;
  try {
    await invoke("settings_key", { key: value });
    $("#key").value = "";
    keyStatus = "Keychain";
    syncKeyRow(false);
    announce("Saved");
  } catch (error) {
    announce(String(error), true);
    btn.disabled = false;
  }
});

$("#key-remove").addEventListener("click", async () => {
  try {
    await invoke("settings_key", { key: null });
    await refresh();
    announce("Key removed");
  } catch (error) {
    announce(String(error), true);
  }
});

// ---------------------------------------------------------------- voice output (Qwen3-TTS / Edge Neural / Piper / Off)

const QWEN_SPEAKERS = [
  ["ryan", "Ryan (Male · Default)"],
  ["aiden", "Aiden (Male · Sunny)"],
  ["serena", "Serena (Female · Warm)"],
  ["vivian", "Vivian (Female · Bright)"],
  ["uncle_fu", "Uncle Fu (Male · Mellow)"],
  ["dylan", "Dylan (Male · Youthful)"],
  ["eric", "Eric (Male · Lively)"],
  ["ono_anna", "Ono Anna (Female · Playful)"],
  ["sohee", "Sohee (Female · Warm)"],
];

const PROVIDER_DESCS = {
  qwen: "Local Qwen3-TTS 0.6B on Apple Silicon Metal (~30 ms streaming TTFA, auto-unloads when idle)",
  edge: "Cloud Edge Neural TTS with optional offline Piper fallback",
  piper: "Lightweight offline VITS neural voices stored in ~/.chief/models",
  macos: "Built-in macOS system voice via /usr/bin/say, no downloads",
  off: "Voice replies disabled; responses appear silently in the HUD",
};

const VOICE_PRESETS = {
  edge: {
    ru: [
      ["ru-RU-DmitryNeural", "Dmitry (Russian)"],
      ["ru-RU-SvetlanaNeural", "Svetlana (Russian)"],
      ["en-US-AndrewMultilingualNeural", "Andrew Multilingual (RU + EN)"],
      ["en-US-AvaMultilingualNeural", "Ava Multilingual (RU + EN)"],
    ],
    en: [
      ["en-US-AndrewMultilingualNeural", "Andrew Multilingual"],
      ["en-US-AriaNeural", "Aria (English)"],
      ["en-US-AvaMultilingualNeural", "Ava Multilingual"],
    ],
  },
  piper: {
    ru: [["vits-piper-ru_RU-irina-medium", "Irina (Offline)"]],
    en: [["vits-piper-en_US-lessac-medium", "Lessac (Offline)"]],
  },
};

let cachedModels = [];
let qwenStatus = {
  binary_installed: false,
  model_installed: false,
  ready: false,
  running: false,
  download_size_label: "~1.2 GB",
};
let qwenInstalling = false;
let voiceState = {
  provider: "qwen",
  qwenVoice: "ryan",
  idleUnloadSecs: 180,
  voiceRu: "ru-RU-DmitryNeural",
  voiceEn: "en-US-AndrewMultilingualNeural",
  rate: 1.1,
};

function populateVoiceSelect(selectEl, options, selected) {
  selectEl.replaceChildren();
  for (const [value, label] of options) {
    selectEl.add(new Option(label, value));
  }
  const hasSelected = options.some(([value]) => value === selected);
  if (hasSelected) {
    selectEl.value = selected;
  } else if (options.length) {
    selectEl.value = options[0][0];
  }
}

function closestRateOption(rate) {
  const choices = [0.9, 1, 1.1, 1.25];
  let best = 1.1;
  let bestDiff = Infinity;
  for (const c of choices) {
    const diff = Math.abs(c - rate);
    if (diff < bestDiff) {
      bestDiff = diff;
      best = c;
    }
  }
  return String(best);
}

function renderQwenStatus() {
  const pill = $("#qwen-status-pill");
  const label = $("#qwen-status-label");
  const desc = $("#qwen-status-desc");
  const btn = $("#btn-install-qwen");
  if (qwenInstalling) {
    pill.classList.remove("is-active");
    label.textContent = "Downloading…";
    btn.hidden = true;
    return;
  }
  if (qwenStatus.ready) {
    pill.classList.add("is-active");
    label.textContent = "Installed";
    desc.textContent = qwenStatus.binary_path
      ? `${qwenStatus.binary_path} · qwen3-tts-0.6b`
      : "speech.cpp Metal runtime and qwen3-tts-0.6b ready";
    btn.hidden = true;
  } else {
    pill.classList.remove("is-active");
    label.textContent = "Not installed";
    if (!qwenStatus.binary_installed) {
      desc.textContent = "Installs speech.cpp (Metal) into ~/.chief/bin and pulls qwen3-tts-0.6b";
    } else {
      desc.textContent = "speech.cpp found · model qwen3-tts-0.6b not downloaded yet";
    }
    btn.textContent = `Download ${qwenStatus.download_size_label || "~1.2 GB"}`;
    btn.disabled = false;
    btn.hidden = false;
  }
}

function syncVoiceUI() {
  const provider = $("#tts-provider").value;
  voiceState.provider = provider;
  const isOff = provider === "off";
  const isQwen = provider === "qwen";
  const isEdge = provider === "edge";
  const isPiper = provider === "piper";
  const isMacos = provider === "macos";

  $("#tts-provider-desc").textContent = PROVIDER_DESCS[provider] || PROVIDER_DESCS.qwen;
  $("#row-qwen-voice").hidden = !isQwen;
  $("#row-qwen-status").hidden = !isQwen;
  $("#row-voice-ru").hidden = isOff || isQwen || isMacos;
  $("#row-voice-en").hidden = isOff || isQwen || isMacos;
  $("#row-voice-speed").hidden = isOff;
  $("#tts-rate-wrap").hidden = !isEdge;
  $("#voice-speed-label").textContent = isEdge ? "Speech speed" : "Voice preview";

  if (isQwen) {
    populateVoiceSelect($("#qwen-voice"), QWEN_SPEAKERS, voiceState.qwenVoice);
    renderQwenStatus();
  } else if (!isOff) {
    const presets = VOICE_PRESETS[provider] || VOICE_PRESETS.edge;
    populateVoiceSelect($("#tts-voice-ru"), presets.ru, isPiper ? presets.ru[0][0] : voiceState.voiceRu);
    populateVoiceSelect($("#tts-voice-en"), presets.en, isPiper ? presets.en[0][0] : voiceState.voiceEn);
    $("#tts-rate").value = closestRateOption(voiceState.rate);
  }

  // Show Piper delete-weights row only when Piper (Offline) is selected and weights exist on disk.
  const installedPiper = cachedModels.filter(
    (m) => (m.role === "english_tts" || m.role === "russian_tts") && m.status !== "not_installed",
  );
  const cleanupRow = $("#row-piper-cleanup");
  if (isPiper && installedPiper.length > 0) {
    const bytes = installedPiper.reduce((sum, m) => sum + (m.size_bytes || 0), 0);
    $("#piper-cleanup-desc").textContent = `${installedPiper.length} voice${installedPiper.length > 1 ? "s" : ""} installed (${formatSize(bytes)})`;
    cleanupRow.hidden = false;
  } else {
    cleanupRow.hidden = true;
  }

  showCatalog(cachedModels);
}

async function saveVoiceNow() {
  const provider = $("#tts-provider").value;
  if (provider === "qwen") {
    voiceState.qwenVoice = $("#qwen-voice").value || "ryan";
  } else if (provider === "edge") {
    voiceState.voiceRu = $("#tts-voice-ru").value;
    voiceState.voiceEn = $("#tts-voice-en").value;
  }
  const rate = Number($("#tts-rate").value) || 1.1;
  const voiceBargeIn = $("#voice-barge-in").checked;
  const voiceFollowupSecs = Number($("#voice-followup-secs").value) || 0;
  voiceState.rate = rate;
  try {
    await invoke("settings_save_voice", {
      provider,
      qwenVoice: voiceState.qwenVoice,
      ttsIdleUnloadSecs: voiceState.idleUnloadSecs,
      voiceRu: voiceState.voiceRu,
      voiceEn: voiceState.voiceEn,
      rate,
      voiceBargeIn,
      voiceFollowupSecs,
    });
    announce("Saved");
  } catch (error) {
    announce(String(error), true);
  }
}

$("#tts-provider").addEventListener("change", () => {
  syncVoiceUI();
  saveVoiceNow();
});
$("#qwen-voice").addEventListener("change", () => {
  if ($("#tts-provider").value === "qwen") {
    voiceState.qwenVoice = $("#qwen-voice").value;
    saveVoiceNow();
  }
});
$("#tts-voice-ru").addEventListener("change", () => {
  if ($("#tts-provider").value === "edge") {
    voiceState.voiceRu = $("#tts-voice-ru").value;
    saveVoiceNow();
  }
});
$("#tts-voice-en").addEventListener("change", () => {
  if ($("#tts-provider").value === "edge") {
    voiceState.voiceEn = $("#tts-voice-en").value;
    saveVoiceNow();
  }
});
$("#tts-rate").addEventListener("change", saveVoiceNow);
$("#voice-barge-in").addEventListener("change", saveVoiceNow);
$("#voice-followup-secs").addEventListener("change", saveVoiceNow);

$("#btn-install-qwen").addEventListener("click", async () => {
  if (qwenInstalling) return;
  qwenInstalling = true;
  renderQwenStatus();
  $("#qwen-status-desc").textContent = "Starting download…";
  try {
    qwenStatus = await invoke("settings_install_qwen");
    announce("Qwen3-TTS ready");
  } catch (error) {
    announce(String(error), true);
  } finally {
    qwenInstalling = false;
    renderQwenStatus();
  }
});

listen("chief:qwen-install", ({ payload }) => {
  if (!payload) return;
  if (payload.detail) {
    $("#qwen-status-desc").textContent = payload.detail;
  }
  if (typeof payload.percent === "number") {
    $("#qwen-status-label").textContent = `${payload.percent}%`;
  }
});

$("#btn-test-voice").addEventListener("click", async () => {
  const btn = $("#btn-test-voice");
  btn.disabled = true;
  const prevLabel = btn.textContent;
  btn.textContent = "Playing…";
  try {
    await invoke("settings_test_voice", {
      provider: $("#tts-provider").value,
      qwenVoice: voiceState.qwenVoice,
      voiceRu: voiceState.voiceRu,
      voiceEn: voiceState.voiceEn,
      rate: Number($("#tts-rate").value) || 1.1,
    });
  } catch (error) {
    announce(String(error), true);
  } finally {
    btn.textContent = prevLabel;
    btn.disabled = false;
  }
});

$("#btn-delete-piper").addEventListener("click", async () => {
  if (!window.confirm("Delete offline Piper voice weights from ~/.chief/models to free disk space?")) return;
  const btn = $("#btn-delete-piper");
  btn.disabled = true;
  try {
    await invoke("settings_delete_piper_voices");
    announce("Piper voices deleted");
    await refresh(true);
  } catch (error) {
    announce(String(error), true);
  } finally {
    btn.disabled = false;
  }
});

// ---------------------------------------------------------------- local speech models

function showCatalog(models) {
  const list = $("#catalog");
  list.replaceChildren();
  const showPiper = $("#tts-provider").value === "piper";
  const visible = models.filter((model) => {
    const isPiper = model.role === "english_tts" || model.role === "russian_tts";
    return showPiper || !isPiper;
  });
  for (const model of visible) {
    const item = node("li", null, "model-item");
    item.dataset.model = model.id;

    const main = node("div", null, "model-main");
    const info = node("div", null, "row-info");
    info.append(
      node("span", model.display_name, "row-label"),
      node("span", `${roleLabels[model.role] || model.role} · ${formatSize(model.size_bytes)} · ${model.ram_estimate}`, "row-desc"),
    );

    const right = node("div", null, "row-control row-actions");
    const pill = node("span", null, `status-pill${model.status === "active" ? " is-active" : ""}`);
    if (model.status === "active") pill.append(node("span", null, "pill-dot"));
    pill.append(node("span", statusLabels[model.status] || model.status));
    right.append(pill);

    const addBtn = (label, action, cls) => {
      const btn = node("button", label, cls);
      btn.type = "button";
      btn.disabled = busy.has(model.id) && action !== "cancel";
      btn.addEventListener("click", () => modelAction(model, action));
      right.append(btn);
    };

    if (model.downloading) {
      addBtn("Cancel", "cancel", "btn-ghost");
    } else if (model.status === "not_installed") {
      addBtn("Download", "download", "btn-ghost");
    } else {
      if (model.status !== "active") addBtn("Use", "use", "btn-ghost");
      if (model.role.endsWith("_tts")) addBtn("Test", "test", "btn-ghost");
      addBtn("Delete", "delete", "btn-danger");
    }

    main.append(info, right);

    const progressBox = node("div", null, "model-progress");
    progressBox.hidden = !model.downloading;
    const track = node("div", null, "progress-track");
    const fill = node("div", null, "progress-fill");
    track.append(fill);
    const detail = node("span", "Starting download…", "progress-label");
    progressBox.append(track, detail);

    item.append(main, progressBox);
    list.append(item);
  }
}

async function modelAction(model, action) {
  if (action === "delete" && !window.confirm(`Delete ${model.display_name}?`)) return;
  if (action === "cancel") {
    try { await invoke("settings_model", { id: model.id, action }); }
    catch (error) { announce(String(error), true); }
    return;
  }
  busy.add(model.id);
  if (action === "download") {
    const item = document.querySelector(`[data-model="${CSS.escape(model.id)}"]`);
    if (item) {
      const actions = item.querySelector(".row-actions");
      const cancel = node("button", "Cancel", "btn-ghost");
      cancel.type = "button";
      cancel.addEventListener("click", () => modelAction(model, "cancel"));
      actions.replaceChildren(cancel);
      item.querySelector(".model-progress").hidden = false;
    }
  }
  try {
    await invoke("settings_model", { id: model.id, action });
    if (action === "download") announce(`${model.display_name} installed`);
    else if (action === "use" || action === "delete") announce("Saved");
  } catch (error) {
    announce(String(error), true);
  } finally {
    busy.delete(model.id);
    refresh(true).catch((error) => announce(String(error), true));
  }
}

listen("chief:model-progress", ({ payload }) => {
  const item = document.querySelector(`[data-model="${CSS.escape(payload.id)}"]`);
  if (!item) return;
  const box = item.querySelector(".model-progress");
  box.hidden = false;
  box.querySelector(".progress-fill").style.width = `${Math.max(0, Math.min(100, payload.percent || 0))}%`;
  box.querySelector(".progress-label").textContent = `${formatSize(payload.bytes)} of ${formatSize(payload.total)}`;
}).catch((error) => announce(String(error), true));

// ---------------------------------------------------------------- keycap shortcuts (General)

const KEYCAP_MAP = {
  commandorcontrol: "⌘",
  cmdorctrl: "⌘",
  command: "⌘",
  cmd: "⌘",
  super: "⌘",
  meta: "⌘",
  alt: "⌥",
  option: "⌥",
  shift: "⇧",
  control: "⌃",
  ctrl: "⌃",
  escape: "Esc",
  esc: "Esc",
  space: "Space",
  enter: "↩",
  return: "↩",
  backspace: "⌫",
  delete: "⌦",
  tab: "⇥",
  up: "↑",
  arrowup: "↑",
  down: "↓",
  arrowdown: "↓",
  left: "←",
  arrowleft: "←",
  right: "→",
  arrowright: "→",
};

function renderKeycaps(container, accelerator) {
  container.replaceChildren();
  const raw = (accelerator || "").trim();
  if (!raw) return false;
  const parts = raw.split("+").map((p) => p.trim()).filter(Boolean);
  if (!parts.length) return false;
  const group = node("span", null, "keycap-group");
  for (const part of parts) {
    const glyph = KEYCAP_MAP[part.toLowerCase()] || (part.length === 1 ? part.toUpperCase() : part);
    group.append(node("kbd", glyph, "keycap"));
  }
  container.append(group);
  return true;
}

function renderShortcutSlot(slot) {
  const btn = $(`[data-shortcut="${slot}"]`);
  const clearBtn = $(`[data-clear="${slot}"]`);
  const value = shortcuts[slot];
  if (recordingSlot === slot) {
    btn.classList.add("is-recording");
    btn.classList.remove("is-empty");
    btn.textContent = "Press shortcut…";
    clearBtn.hidden = false;
    return;
  }
  btn.classList.remove("is-recording");
  const hasValue = renderKeycaps(btn, value);
  btn.classList.toggle("is-empty", !hasValue);
  if (!hasValue) btn.textContent = "Not set";
  clearBtn.hidden = !hasValue;
}

function stopRecording() {
  if (!recordingSlot) return;
  const prev = recordingSlot;
  recordingSlot = null;
  renderShortcutSlot(prev);
}

function codeToAcceleratorKey(code) {
  if (/^Key[A-Z]$/.test(code)) return code.slice(3);
  if (/^Digit[0-9]$/.test(code)) return code.slice(5);
  if (/^F([1-9]|1[0-2])$/.test(code)) return code;
  const map = {
    Space: "Space",
    Escape: "Escape",
    Enter: "Enter",
    Tab: "Tab",
    Backspace: "Backspace",
    Delete: "Delete",
    ArrowUp: "Up",
    ArrowDown: "Down",
    ArrowLeft: "Left",
    ArrowRight: "Right",
    Minus: "Minus",
    Equal: "Equal",
    BracketLeft: "BracketLeft",
    BracketRight: "BracketRight",
    Backslash: "Backslash",
    Semicolon: "Semicolon",
    Quote: "Quote",
    Comma: "Comma",
    Period: "Period",
    Slash: "Slash",
    Backquote: "Backquote",
  };
  return map[code] || null;
}

async function saveGeneral(prevShortcuts, prevLogin) {
  try {
    await invoke("settings_general", {
      shortcut: shortcuts.ptt,
      textInput: shortcuts.text,
      screenRegion: shortcuts.region,
      launchAtLogin: $("#login").checked,
    });
    announce("Saved");
  } catch (error) {
    if (prevShortcuts) Object.assign(shortcuts, prevShortcuts);
    if (typeof prevLogin === "boolean") $("#login").checked = prevLogin;
    for (const slot of ["ptt", "text", "region"]) renderShortcutSlot(slot);
    announce(String(error), true);
  }
}

for (const slot of ["ptt", "text", "region"]) {
  $(`[data-shortcut="${slot}"]`).addEventListener("click", () => {
    if (recordingSlot === slot) {
      stopRecording();
      return;
    }
    stopRecording();
    recordingSlot = slot;
    renderShortcutSlot(slot);
  });

  $(`[data-clear="${slot}"]`).addEventListener("click", () => {
    const prev = { ...shortcuts };
    if (recordingSlot === slot) recordingSlot = null;
    shortcuts[slot] = "";
    renderShortcutSlot(slot);
    saveGeneral(prev);
  });
}

window.addEventListener("keydown", (event) => {
  if (!recordingSlot) return;
  event.preventDefault();
  event.stopPropagation();

  // Ignore bare modifier presses until a non-modifier key is pressed.
  if (["Shift", "Alt", "Control", "Meta"].includes(event.key)) return;

  const hasModifier = event.metaKey || event.ctrlKey || event.altKey || event.shiftKey;
  if (!hasModifier && event.code === "Escape") {
    stopRecording();
    return;
  }
  if (!hasModifier && (event.code === "Backspace" || event.code === "Delete")) {
    const slot = recordingSlot;
    const prev = { ...shortcuts };
    recordingSlot = null;
    shortcuts[slot] = "";
    renderShortcutSlot(slot);
    saveGeneral(prev);
    return;
  }
  if (!hasModifier) {
    announce("Include ⌘, ⌥, ⌃, or ⇧ in global shortcuts", true);
    return;
  }

  const key = codeToAcceleratorKey(event.code);
  if (!key) return;

  const mods = [];
  if (event.metaKey) mods.push("CommandOrControl");
  if (event.ctrlKey) mods.push("Control");
  if (event.altKey) mods.push("Alt");
  if (event.shiftKey) mods.push("Shift");

  const slot = recordingSlot;
  const prev = { ...shortcuts };
  recordingSlot = null;
  shortcuts[slot] = [...mods, key].join("+");
  renderShortcutSlot(slot);
  saveGeneral(prev);
}, true);

window.addEventListener("blur", stopRecording);

window.addEventListener("keydown", (event) => {
  if (!recordingSlot && (event.metaKey || event.ctrlKey) && event.key === ",") {
    event.preventDefault();
    invoke("open_settings").catch(console.error);
  }
}, true);

$("#login").addEventListener("change", () => {
  const prevLogin = !$("#login").checked;
  saveGeneral(null, prevLogin);
});

// ---------------------------------------------------------------- Voice & Audio (ASR, Mic, TTS)

const audioView = {
  whisper: null,
  devices: [],
  metalActive: false,
  downloading: false,
  backend: "whisper",
};

const ASR_BACKEND_DESCS = {
  whisper: "Whisper large-v3-turbo quantized (RU/EN) on Apple Silicon Metal",
  "sherpa-onnx": "Lightweight sherpa-onnx transducer fallback",
};

const REPLY_PROVIDER_DESCS = {
  macos: "Built-in macOS system voice, no downloads required",
  qwen: "Local Qwen3-TTS 0.6B on Apple Silicon Metal",
};

function renderWhisperState() {
  const whisper = audioView.whisper;
  const pill = $("#whisper-status-pill");
  const label = $("#whisper-status-label");
  const dot = $("#whisper-status-dot");
  const desc = $("#whisper-model-desc");
  const downloadBtn = $("#btn-whisper-download");
  const cancelBtn = $("#btn-whisper-cancel");
  const removeBtn = $("#btn-whisper-remove");
  const progressRow = $("#whisper-progress-row");
  const fill = $("#whisper-progress-fill");
  const progressLabel = $("#whisper-progress-label");

  const status = whisper?.status || "not_installed";
  const downloading = status === "downloading" || audioView.downloading;
  pill.classList.toggle("is-active", status === "installed" && !downloading);
  dot.hidden = status !== "installed" && !downloading;
  downloadBtn.hidden = downloading || status === "installed";
  cancelBtn.hidden = !downloading;
  removeBtn.hidden = downloading || status === "not_installed";
  progressRow.hidden = !downloading;

  if (downloading) {
    label.textContent = `Downloading ${whisper?.percent || 0}%`;
    fill.style.width = `${Math.max(0, Math.min(100, whisper?.percent || 0))}%`;
    const got = (whisper?.bytes_downloaded || 0) / 1e6;
    const total = (whisper?.total_bytes || 574041195) / 1e6;
    progressLabel.textContent = `${got.toFixed(0)} MB of ${total.toFixed(0)} MB`;
    desc.textContent = whisper?.path || "ggml-large-v3-turbo-q5_0.bin";
  } else if (status === "installed") {
    label.textContent = "Installed";
    desc.textContent = `${whisper.path} · ${formatSize(whisper.bytes || whisper.expected_bytes)}`;
  } else if (status === "size_mismatch") {
    label.textContent = "Corrupted";
    desc.textContent = `Size mismatch (${formatSize(whisper.bytes || 0)} of ${formatSize(whisper.expected_bytes)}); download again`;
  } else if (status === "corrupted") {
    label.textContent = "Corrupted";
    desc.textContent = whisper.state?.detail || "Model file is unreadable";
  } else {
    label.textContent = "Not installed";
    desc.textContent = `ggml-large-v3-turbo-q5_0.bin · ${formatSize(whisper?.expected_bytes || 574041195)}`;
  }
  renderEngineState();
}

function renderEngineState() {
  const pill = $("#asr-engine-pill");
  const label = $("#asr-engine-label");
  const desc = $("#asr-engine-desc");
  const backend = $("#asr-backend").value;
  const installed = audioView.whisper?.status === "installed";
  pill.classList.toggle("is-active", backend === "whisper" && installed && audioView.metalActive);
  if (backend === "sherpa-onnx") {
    label.textContent = "sherpa-onnx";
    desc.textContent = "sherpa-onnx fallback is active for transcription";
  } else if (installed) {
    label.textContent = "Whisper Metal active";
    desc.textContent = "Whisper large-v3-turbo runs locally on Apple Silicon Metal";
  } else {
    label.textContent = "Needs model";
    desc.textContent = "Download the Whisper model or switch the backend to sherpa-onnx";
  }
}

async function saveAsr() {
  try {
    await invoke("settings_save_asr", {
      backend: $("#asr-backend").value,
      whisperModelPath: null,
    });
    audioView.backend = $("#asr-backend").value;
    $("#asr-backend-desc").textContent = ASR_BACKEND_DESCS[audioView.backend];
    renderEngineState();
    announce("Saved");
  } catch (error) {
    announce(String(error), true);
  }
}

let micSaveTimer = 0;
async function saveMicrophone() {
  clearTimeout(micSaveTimer);
  const ms = Number($("#vad-hangover").value) || 700;
  try {
    await invoke("settings_save_microphone", {
      preferredInput: $("#mic-device").value,
      voiceProcessing: $("#voice-processing").checked,
      minSilenceDurationMs: ms,
    });
    announce("Saved");
  } catch (error) {
    announce(String(error), true);
  }
}

function scheduleMicrophoneSave() {
  clearTimeout(micSaveTimer);
  micSaveTimer = setTimeout(saveMicrophone, 300);
}

async function saveReplyVoice() {
  try {
    await invoke("settings_save_tts", {
      voiceReplies: $("#voice-replies").checked,
      provider: $("#voice-reply-provider").value,
    });
    $("#voice-reply-provider-desc").textContent =
      REPLY_PROVIDER_DESCS[$("#voice-reply-provider").value] || REPLY_PROVIDER_DESCS.macos;
    announce("Saved");
  } catch (error) {
    announce(String(error), true);
  }
}

$("#asr-backend").addEventListener("change", saveAsr);

$("#btn-whisper-download").addEventListener("click", async () => {
  if (audioView.downloading) return;
  audioView.downloading = true;
  renderWhisperState();
  try {
    const whisper = await invoke("settings_download_whisper");
    audioView.whisper = whisper;
    announce("Whisper model installed");
  } catch (error) {
    const message = String(error);
    announce(message.includes("cancelled") ? "Download cancelled" : message, !message.includes("cancelled"));
  } finally {
    audioView.downloading = false;
    refresh(true).catch((error) => announce(String(error), true));
  }
});

$("#btn-whisper-cancel").addEventListener("click", async () => {
  try {
    await invoke("settings_cancel_whisper");
  } catch (error) {
    announce(String(error), true);
  }
});

$("#btn-whisper-remove").addEventListener("click", async () => {
  if (!window.confirm("Remove the downloaded Whisper model from disk?")) return;
  try {
    audioView.whisper = await invoke("settings_remove_whisper");
    announce("Whisper model removed");
  } catch (error) {
    announce(String(error), true);
  } finally {
    refresh(true).catch((error) => announce(String(error), true));
  }
});

$("#mic-device").addEventListener("change", saveMicrophone);
$("#voice-processing").addEventListener("change", saveMicrophone);
$("#vad-hangover").addEventListener("input", () => {
  $("#vad-hangover-value").textContent = $("#vad-hangover").value;
  scheduleMicrophoneSave();
});
$("#voice-replies").addEventListener("change", saveReplyVoice);
$("#voice-reply-provider").addEventListener("change", saveReplyVoice);

$("#btn-test-reply-voice").addEventListener("click", async () => {
  const btn = $("#btn-test-reply-voice");
  const prev = btn.textContent;
  btn.disabled = true;
  btn.textContent = "Playing…";
  try {
    await invoke("settings_test_tts");
  } catch (error) {
    announce(String(error), true);
  } finally {
    btn.disabled = false;
    btn.textContent = prev;
  }
});

listen("chief:whisper-progress", ({ payload }) => {
  if (!payload) return;
  if (audioView.whisper) {
    audioView.whisper.status = "downloading";
    audioView.whisper.percent = payload.percent || 0;
    audioView.whisper.bytes_downloaded = payload.bytes_downloaded || 0;
    audioView.whisper.total_bytes = payload.total_bytes || 574041195;
    if (audioView.whisper.state) {
      audioView.whisper.state = {
        downloading: {
          bytes_downloaded: audioView.whisper.bytes_downloaded,
          total_bytes: audioView.whisper.total_bytes,
          percent: audioView.whisper.percent,
        },
      };
    }
  }
  renderWhisperState();
});

let micMeterRunning = false;
async function startMicMeter() {
  if (micMeterRunning || document.hidden) return;
  micMeterRunning = true;
  try {
    await invoke("settings_mic_meter_start");
  } catch (error) {
    micMeterRunning = false;
  }
}
function stopMicMeter() {
  if (!micMeterRunning) return;
  micMeterRunning = false;
  invoke("settings_mic_meter_stop").catch(() => {});
  $("#mic-level-fill").style.width = "0%";
  $("#mic-level-label").textContent = "Idle";
}
listen("chief:settings-mic-level", ({ payload }) => {
  const level = Math.max(0, Math.min(1, Number(payload?.level) || 0));
  $("#mic-level-fill").style.width = `${Math.round(level * 100)}%`;
  const rms = Number(payload?.rms) || 0;
  $("#mic-level-label").textContent = rms < 0.0005 ? "Silent" : `${Math.round(level * 100)}%`;
}).catch(() => {});
window.addEventListener("pagehide", stopMicMeter);
window.addEventListener("beforeunload", stopMicMeter);
document.addEventListener("visibilitychange", () => {
  if (document.hidden) stopMicMeter();
  else startMicMeter();
});

function renderAudioView(view) {
  const { config } = view;
  audioView.whisper = view.whisper;
  audioView.devices = view.input_devices || [];
  audioView.metalActive = Boolean(view.metal_whisper_active);
  audioView.backend = config.audio.asr_backend === "sherpa-onnx" ? "sherpa-onnx" : "whisper";
  $("#asr-backend").value = audioView.backend;
  $("#asr-backend-desc").textContent = ASR_BACKEND_DESCS[audioView.backend];

  const deviceSelect = $("#mic-device");
  deviceSelect.replaceChildren();
  const devices = [...audioView.devices];
  const configured = config.audio.preferred_input || "";
  if (configured && !devices.some((d) => d.toLowerCase() === configured.toLowerCase())) {
    devices.unshift(configured);
  }
  if (!devices.length) devices.push(configured || "MacBook Pro Microphone");
  for (const name of devices) deviceSelect.add(new Option(name, name));
  deviceSelect.value = devices.find((d) => d.toLowerCase() === configured.toLowerCase()) || devices[0];

  $("#voice-processing").checked = Boolean(config.audio.voice_processing);
  const pause = Math.max(400, Math.min(1500, Number(config.audio.min_silence_duration_ms) || 700));
  $("#vad-hangover").value = String(pause);
  $("#vad-hangover-value").textContent = String(pause);

  $("#voice-replies").checked = Boolean(config.tts?.voice_replies);
  const provider = config.audio.tts_provider || config.tts?.provider || "qwen";
  const replySelect = $("#voice-reply-provider");
  if (![...replySelect.options].some((option) => option.value === provider)) {
    replySelect.add(new Option(PROVIDER_DESCS[provider] ? `${provider} (from Models)` : provider, provider));
  }
  replySelect.value = provider;
  $("#voice-reply-provider-desc").textContent = REPLY_PROVIDER_DESCS[provider] || PROVIDER_DESCS[provider] || "Configured in Models";
  renderWhisperState();
  startMicMeter();
}

// ---------------------------------------------------------------- memory, playbooks & tools

function syncMemoryEditorState() {
  const value = $("#memory-text").value;
  const lines = value ? value.split("\n").length : 0;
  const badge = $("#memory-lines");
  badge.textContent = `${lines} / 100 lines`;
  badge.classList.toggle("is-over", lines > 100);
  $("#memory-save").disabled = value === savedMemory;
}

async function saveMemory() {
  const text = $("#memory-text").value;
  if (text === savedMemory) return;
  const btn = $("#memory-save");
  btn.disabled = true;
  try {
    await invoke("settings_save_memory", { text });
    savedMemory = text;
    syncMemoryEditorState();
    announce("Saved");
  } catch (error) {
    announce(String(error), true);
    syncMemoryEditorState();
  }
}

$("#memory-text").addEventListener("input", syncMemoryEditorState);
$("#memory-text").addEventListener("keydown", (event) => {
  if ((event.metaKey || event.ctrlKey) && event.key.toLowerCase() === "s") {
    event.preventDefault();
    saveMemory();
  }
});
$("#memory-form").addEventListener("submit", (event) => {
  event.preventDefault();
  saveMemory();
});

function showPlaybooks(playbooks) {
  const list = $("#playbooks-list");
  list.replaceChildren();
  if (!playbooks.length) {
    list.append(node("li", "No saved playbooks yet.", "empty-note"));
    return;
  }
  for (const playbook of playbooks) {
    const item = node("li", null, "entry-item");
    const details = node("details", null, "entry-details");
    const summary = node("summary", null, "entry-summary");

    const left = node("div", null, "entry-left");
    left.append(svgIcon("ico-chevron", "entry-chevron"));
    const info = node("div", null, "row-info");
    info.append(
      node("span", playbook.name, "row-label"),
      node("span", playbook.trigger || "No trigger description", "row-desc"),
    );
    left.append(info);
    summary.append(left);

    const body = node("div", null, "entry-body");
    const editor = node("textarea", null, "entry-editor");
    editor.spellcheck = false;
    editor.value = playbook.content;

    const actions = node("div", null, "entry-actions");
    const delBtn = node("button", "Delete", "btn-danger");
    delBtn.type = "button";
    const saveBtn = node("button", "Save", "btn-save");
    saveBtn.type = "button";
    saveBtn.disabled = true;

    let savedContent = playbook.content;
    const syncDirty = () => { saveBtn.disabled = editor.value === savedContent; };
    const doSave = async () => {
      if (editor.value === savedContent) return;
      saveBtn.disabled = true;
      try {
        await invoke("settings_save_playbook", { name: playbook.name, content: editor.value });
        savedContent = editor.value;
        syncDirty();
        announce("Saved");
      } catch (error) {
        announce(String(error), true);
        syncDirty();
      }
    };

    editor.addEventListener("input", syncDirty);
    editor.addEventListener("keydown", (event) => {
      if ((event.metaKey || event.ctrlKey) && event.key.toLowerCase() === "s") {
        event.preventDefault();
        doSave();
      }
    });
    saveBtn.addEventListener("click", doSave);

    delBtn.addEventListener("click", async () => {
      if (!window.confirm(`Delete playbook “${playbook.name}”?`)) return;
      try {
        await invoke("settings_delete_playbook", { name: playbook.name });
        announce("Playbook deleted");
        await refreshMemory();
      } catch (error) {
        announce(String(error), true);
      }
    });

    actions.append(delBtn, saveBtn);
    body.append(editor, actions);
    details.append(summary, body);
    item.append(details);
    list.append(item);
  }
}

function showTools(tools) {
  const list = $("#tools-list");
  list.replaceChildren();
  if (!tools.length) {
    list.append(node("li", "No saved custom tools yet.", "empty-note"));
    return;
  }
  for (const tool of tools) {
    const item = node("li", null, "entry-item");
    const details = node("details", null, "entry-details");
    const summary = node("summary", null, "entry-summary");

    const left = node("div", null, "entry-left");
    left.append(svgIcon("ico-chevron", "entry-chevron"));
    const info = node("div", null, "row-info");
    info.append(
      node("span", tool.name, "row-label"),
      node("span", tool.description || "Custom tool", "row-desc"),
    );
    left.append(info);

    const meta = [
      tool.interpreter ? tool.interpreter : tool.kind,
      tool.needs_confirm ? "confirms" : "auto",
    ].join(" · ");
    summary.append(left, node("span", meta, "status-pill"));

    const body = node("div", null, "entry-body");
    body.append(node("pre", tool.preview, "code-preview"));
    const actions = node("div", null, "entry-actions");
    const delBtn = node("button", "Delete tool", "btn-danger");
    delBtn.type = "button";
    delBtn.addEventListener("click", async () => {
      if (!window.confirm(`Delete custom tool “${tool.name}”?`)) return;
      try {
        await invoke("settings_delete_tool", { name: tool.name });
        announce("Tool deleted");
        await refreshMemory();
      } catch (error) {
        announce(String(error), true);
      }
    });
    actions.append(delBtn);
    body.append(actions);
    details.append(summary, body);
    item.append(details);
    list.append(item);
  }
}

async function openChiefDir() {
  try {
    await invoke("settings_open_chief_dir");
  } catch (error) {
    announce(String(error), true);
  }
}

$("#open-chief-dir").addEventListener("click", openChiefDir);
$("#sidebar-open-chief").addEventListener("click", openChiefDir);
$("#btn-run-wizard").addEventListener("click", async () => {
  try {
    await invoke("settings_open_onboarding");
  } catch (error) {
    announce(String(error), true);
  }
});

// ---------------------------------------------------------------- hydration

async function refresh(catalogOnly = false) {
  const view = await invoke("settings_view");
  cachedModels = view.models;
  if (view.qwen_status) {
    qwenStatus = view.qwen_status;
  }
  if (view.whisper) {
    renderAudioView(view);
  }
  if (catalogOnly) {
    syncVoiceUI();
    return;
  }

  const { config } = view;
  $("#primary").value = config.brain.primary;
  $("#escalation").value = config.brain.escalation;
  $("#daily").value = config.budget.daily_cap_usd;
  $("#monthly").value = config.budget.monthly_cap_usd;
  $("#web-search").checked = config.brain.web_search;

  voiceState.provider = config.audio.tts_provider || "qwen";
  renderAudioView(view);
  voiceState.qwenVoice = config.audio.qwen_voice || "ryan";
  voiceState.idleUnloadSecs = Number.isFinite(config.audio.tts_idle_unload_secs)
    ? config.audio.tts_idle_unload_secs
    : 180;
  voiceState.voiceRu = config.audio.tts_voice_ru || "ru-RU-DmitryNeural";
  voiceState.voiceEn = config.audio.tts_voice_en || "en-US-AndrewMultilingualNeural";
  voiceState.rate = Number.isFinite(config.audio.tts_rate) ? config.audio.tts_rate : 1.1;
  $("#tts-provider").value = voiceState.provider;
  $("#voice-barge-in").checked = config.audio.voice_barge_in !== false;
  const fSecs = Number.isFinite(config.audio.voice_followup_secs) ? config.audio.voice_followup_secs : 7;
  const validFollowup = ["0", "5", "7", "10"];
  $("#voice-followup-secs").value = validFollowup.includes(String(fSecs)) ? String(fSecs) : "7";
  syncVoiceUI();

  shortcuts.ptt = config.shortcuts.push_to_talk || "";
  shortcuts.text = config.shortcuts.text_input || "";
  shortcuts.region = config.shortcuts.screen_region || "";
  for (const slot of ["ptt", "text", "region"]) renderShortcutSlot(slot);

  renderKeycaps($("#stop-shortcut"), config.shortcuts.kill_switch || "CommandOrControl+Shift+Escape");
  $("#login").checked = view.launch_at_login;

  keyStatus = view.key_status;
  syncKeyRow(false);
}

async function refreshMemory() {
  const view = await invoke("settings_memory_view");
  $("#chief-dir-label").title = `${view.chief_dir}/memory.md`;
  savedMemory = view.memory;
  $("#memory-text").value = view.memory;
  syncMemoryEditorState();
  showPlaybooks(view.playbooks);
  showTools(view.tools);
}

refresh().catch((error) => announce(String(error), true));
refreshMemory().catch((error) => announce(String(error), true));
