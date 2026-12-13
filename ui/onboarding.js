"use strict";

const { invoke } = window.__TAURI__.core;
const { listen } = window.__TAURI__.event;
const $ = (selector, root = document) => root.querySelector(selector);

let step = 1;
let keyStatus = "Missing";
let replacingKey = false;
let verifyingKey = false;
let requestedSystemPerm = false;
let permissions = { microphone: "not_determined", accessibility: false, screen_recording: false };
let models = [];
let permTimer = 0;

const ROLE_LABELS = {
  vad: "Silero VAD",
  wake_word: "Wake word",
  stt: "Whisper STT",
  english_tts: "English voice",
  russian_tts: "Russian voice",
};

const KEYCAP_MAP = {
  commandorcontrol: "⌘", cmdorctrl: "⌘", command: "⌘", cmd: "⌘", super: "⌘", meta: "⌘",
  alt: "⌥", option: "⌥", shift: "⇧", control: "⌃", ctrl: "⌃",
  escape: "Esc", esc: "Esc", space: "Space", enter: "↩", return: "↩",
};

function node(tag, text, className) {
  const el = document.createElement(tag);
  if (text != null) el.textContent = text;
  if (className) el.className = className;
  return el;
}

function formatMb(bytes) {
  return `${(bytes / 1e6).toFixed(bytes < 10e6 ? 1 : 0)} MB`;
}

function renderKeycaps(container, accelerator) {
  container.replaceChildren();
  const raw = (accelerator || "").trim();
  if (!raw) {
    container.append(node("span", "Disabled", "row-desc"));
    return;
  }
  const group = node("span", null, "keycap-group");
  for (const part of raw.split("+").map((p) => p.trim()).filter(Boolean)) {
    const glyph = KEYCAP_MAP[part.toLowerCase()] || (part.length === 1 ? part.toUpperCase() : part);
    group.append(node("kbd", glyph, "keycap"));
  }
  container.append(group);
}

// ---------------------------------------------------------------- step navigation

function hasConfiguredKey() {
  return keyStatus !== "Missing" && keyStatus !== "Keychain unavailable";
}

function stopPermPolling() {
  if (permTimer) {
    clearInterval(permTimer);
    permTimer = 0;
  }
}

function syncPermPolling() {
  stopPermPolling();
  if (step === 2 && document.visibilityState === "visible") {
    permTimer = setInterval(() => {
      if (step !== 2 || document.visibilityState !== "visible") {
        stopPermPolling();
        return;
      }
      invoke("check_permissions")
        .then((snap) => {
          permissions = snap;
          renderPermissions();
          syncFooter();
        })
        .catch(console.error);
    }, 1000);
  }
}

document.addEventListener("visibilitychange", syncPermPolling);
window.addEventListener("beforeunload", stopPermPolling);

function setStep(next) {
  step = Math.max(1, Math.min(4, next));
  for (let i = 1; i <= 4; i++) {
    $(`#step-${i}`).hidden = i !== step;
    const dot = $(`[data-dot="${i}"]`);
    dot.classList.toggle("is-active", i === step);
    dot.classList.toggle("is-done", i < step);
  }
  $("#step-counter").textContent = `${step} / 4`;
  if (step === 1) renderStep1();
  if (step === 2) {
    invoke("check_permissions").then((snap) => {
      permissions = snap;
      renderPermissions();
      syncFooter();
    }).catch(console.error);
    renderPermissions();
  }
  if (step === 3) renderModels();
  syncPermPolling();
  syncFooter();
}

function syncFooter() {
  const backBtn = $("#btn-back");
  const nextBtn = $("#btn-next");
  backBtn.hidden = step === 1;

  if (step === 1) {
    const showInput = replacingKey || !hasConfiguredKey();
    nextBtn.textContent = verifyingKey
      ? "Verifying…"
      : (showInput ? "Verify & Continue" : "Continue");
    nextBtn.disabled = verifyingKey || (showInput && !$("#api-key-input").value.trim());
  } else if (step === 2) {
    nextBtn.textContent = "Continue";
    nextBtn.disabled = permissions.microphone !== "granted";
  } else if (step === 3) {
    const allReady = models.length > 0 && models.every((m) => m.status === "ready");
    nextBtn.textContent = allReady ? "Continue" : "Continue while downloading";
    nextBtn.disabled = false;
  } else {
    nextBtn.textContent = "Start using Chief";
    nextBtn.disabled = false;
  }
}

// ---------------------------------------------------------------- Step 1: API Key

function showKeyError(msg) {
  const el = $("#key-error");
  el.textContent = msg || "";
  el.hidden = !msg;
}

function renderStep1() {
  const configured = hasConfiguredKey() && !replacingKey;
  $("#key-stored-group").hidden = !configured;
  $("#key-input-group").hidden = configured;
  if (configured) {
    $("#key-stored-label").textContent =
      keyStatus === "Keychain" ? "Stored in Keychain" : `Using ${keyStatus}`;
    showKeyError("");
  } else {
    requestAnimationFrame(() => $("#api-key-input").focus());
  }
  syncFooter();
}

$("#btn-key-replace").addEventListener("click", () => {
  replacingKey = true;
  $("#api-key-input").value = "";
  showKeyError("");
  renderStep1();
});

$("#api-key-input").addEventListener("input", () => {
  showKeyError("");
  syncFooter();
});

$("#api-key-input").addEventListener("keydown", (event) => {
  if (event.key === "Enter") {
    event.preventDefault();
    if (!$("#btn-next").disabled) $("#btn-next").click();
  }
});

$("#btn-console").addEventListener("click", () => {
  invoke("onboarding_open_url", { url: "https://console.anthropic.com/settings/keys" })
    .catch((err) => showKeyError(String(err)));
});

// ---------------------------------------------------------------- Step 2: Permissions

function renderPermControl(container, granted, label, onClick) {
  container.replaceChildren();
  if (granted) {
    const pill = node("span", null, "status-pill is-ok");
    pill.append(node("span", null, "pill-dot"), node("span", "Granted"));
    container.append(pill);
    return;
  }
  const btn = node("button", label, "btn-ghost");
  btn.type = "button";
  btn.addEventListener("click", onClick);
  container.append(btn);
}

function renderPermissions() {
  const micGranted = permissions.microphone === "granted";
  const micLabel = permissions.microphone === "denied" || permissions.microphone === "restricted"
    ? "Open Settings"
    : "Grant";
  renderPermControl($("#perm-mic-ctrl"), micGranted, micLabel, () => triggerPerm("microphone"));
  renderPermControl($("#perm-ax-ctrl"), permissions.accessibility, "Grant", () => triggerPerm("accessibility"));
  renderPermControl($("#perm-screen-ctrl"), permissions.screen_recording, "Grant", () => triggerPerm("screen_recording"));

  const showRestart = requestedSystemPerm && (!permissions.accessibility || !permissions.screen_recording);
  $("#restart-bar").hidden = !showRestart;
}

async function triggerPerm(kind) {
  if (kind === "accessibility" || kind === "screen_recording") {
    requestedSystemPerm = true;
  }
  try {
    permissions = await invoke("request_permission", { kind });
    renderPermissions();
    syncFooter();
  } catch (error) {
    console.error(error);
  }
}

$("#btn-relaunch").addEventListener("click", () => {
  stopPermPolling();
  invoke("relaunch_app", { step: 2 }).catch(console.error);
});

// ---------------------------------------------------------------- Step 3: Models & Top Pill

function syncBackgroundPill() {
  const pill = $("#bg-dl-pill");
  const text = $("#bg-dl-text");
  if (!models.length) {
    pill.hidden = true;
    return;
  }
  const totalBytes = models.reduce((sum, m) => sum + (m.total_bytes || 0), 0);
  const doneBytes = models.reduce(
    (sum, m) => sum + (m.status === "ready" ? (m.total_bytes || 0) : (m.downloaded_bytes || 0)),
    0,
  );
  const active = models.some((m) => m.status === "downloading" || m.status === "extracting");
  const allReady = models.every((m) => m.status === "ready");

  if (active) {
    const pct = totalBytes > 0 ? Math.min(99, Math.round((doneBytes * 100) / totalBytes)) : 0;
    pill.hidden = false;
    pill.classList.add("is-busy");
    pill.classList.remove("is-ready");
    text.textContent = `Downloading speech · ${pct}%`;
  } else if (allReady && step !== 3) {
    pill.hidden = false;
    pill.classList.remove("is-busy");
    pill.classList.add("is-ready");
    text.textContent = "Speech ready";
  } else {
    pill.hidden = true;
  }
}

function renderModels() {
  const list = $("#model-list");
  list.replaceChildren();
  for (const m of models) {
    const li = node("li", null, "model-row");
    const top = node("div", null, "model-top");
    const info = node("div", null, "row-info");
    const role = ROLE_LABELS[m.role] || m.role;
    const sizeText = m.status === "downloading"
      ? `${formatMb(m.downloaded_bytes)} / ${formatMb(m.total_bytes)}`
      : formatMb(m.total_bytes);
    info.append(
      node("span", `${role} · ${m.display_name}`, "row-label"),
      node("span", sizeText, "row-desc"),
    );

    const ctrl = node("div", null, "row-control");
    if (m.status === "ready") {
      const pill = node("span", null, "status-pill is-ok");
      pill.append(node("span", null, "pill-dot"), node("span", "Ready"));
      ctrl.append(pill);
    } else if (m.status === "downloading") {
      const pct = m.total_bytes > 0 ? Math.round((m.downloaded_bytes * 100) / m.total_bytes) : 0;
      ctrl.append(node("span", `${pct}%`, "status-pill"));
    } else if (m.status === "extracting") {
      ctrl.append(node("span", "Extracting…", "status-pill"));
    } else if (m.status === "error") {
      ctrl.append(node("span", "Failed", "status-pill is-err"));
      const retry = node("button", "Retry", "btn-ghost");
      retry.type = "button";
      retry.addEventListener("click", () => {
        invoke("download_speech_models", { modelId: m.model_id })
          .then((updated) => { models = updated; renderModels(); syncBackgroundPill(); })
          .catch(console.error);
      });
      ctrl.append(retry);
    } else {
      ctrl.append(node("span", "Queued", "status-pill"));
    }

    top.append(info, ctrl);
    li.append(top);

    if (m.status === "downloading" || m.status === "extracting") {
      const track = node("div", null, "progress-track");
      const fill = node("div", null, "progress-fill");
      const pct = m.status === "extracting"
        ? 100
        : (m.total_bytes > 0 ? Math.min(100, (m.downloaded_bytes * 100) / m.total_bytes) : 0);
      fill.style.width = `${pct}%`;
      track.append(fill);
      li.append(track);
    }

    if (m.status === "error" && m.error) {
      li.append(node("p", m.error, "model-err"));
    }

    list.append(li);
  }
}

// ---------------------------------------------------------------- Step 4 & Footer actions

$("#btn-try-voice").addEventListener("click", () => {
  invoke("onboarding_try_voice").catch(console.error);
});

$("#btn-back").addEventListener("click", () => {
  if (step > 1) setStep(step - 1);
});

$("#btn-next").addEventListener("click", async () => {
  if (step === 1) {
    const needsSave = replacingKey || !hasConfiguredKey();
    if (needsSave) {
      const key = $("#api-key-input").value.trim();
      if (!key) return;
      verifyingKey = true;
      showKeyError("");
      syncFooter();
      try {
        await invoke("onboarding_verify_key", { key });
        keyStatus = "Keychain";
        replacingKey = false;
        $("#api-key-input").value = "";
        setStep(2);
      } catch (error) {
        showKeyError(String(error));
      } finally {
        verifyingKey = false;
        syncFooter();
      }
      return;
    }
    setStep(2);
  } else if (step === 2) {
    setStep(3);
  } else if (step === 3) {
    setStep(4);
  } else {
    stopPermPolling();
    $("#btn-next").disabled = true;
    try {
      await invoke("onboarding_finish");
    } catch (error) {
      console.error(error);
      $("#btn-next").disabled = false;
    }
  }
});

// ---------------------------------------------------------------- Bootstrap

listen("chief:onboarding-model", ({ payload }) => {
  if (!payload || !payload.model_id) return;
  const idx = models.findIndex((m) => m.model_id === payload.model_id);
  if (idx >= 0) models[idx] = payload;
  else models.push(payload);
  if (step === 3) renderModels();
  syncBackgroundPill();
  if (step === 3) syncFooter();
}).catch(console.error);

invoke("onboarding_state").then((view) => {
  keyStatus = view.key_status;
  permissions = view.permissions;
  models = view.models || [];
  renderKeycaps($("#sc-ptt"), view.shortcuts.push_to_talk);
  renderKeycaps($("#sc-text"), view.shortcuts.text_input);
  renderKeycaps($("#sc-region"), view.shortcuts.screen_region);

  setStep(view.step || 1);
  syncBackgroundPill();

  // Kick off background speech model downloads immediately if any are missing.
  if (models.some((m) => m.status !== "ready")) {
    invoke("download_speech_models", { modelId: null })
      .then((updated) => {
        models = updated;
        if (step === 3) renderModels();
        syncBackgroundPill();
      })
      .catch(console.error);
  }
}).catch(console.error);
