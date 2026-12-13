"use strict";

const { invoke } = window.__TAURI__.core;
const { listen } = window.__TAURI__.event;
const $ = (selector) => document.querySelector(selector);
const tabs = [...document.querySelectorAll('[role="tab"]')];
const status = $("#status");
const busy = new Set();

function announce(text, error = false) {
  status.hidden = !text;
  status.textContent = text;
  status.toggleAttribute("data-error", error);
}

function selectTab(tab) {
  for (const candidate of tabs) {
    const active = candidate === tab;
    candidate.setAttribute("aria-selected", String(active));
    candidate.tabIndex = active ? 0 : -1;
    document.getElementById(candidate.getAttribute("aria-controls")).hidden = !active;
  }
  if (tab.id === "tab-memory") {
    refreshMemory().catch((error) => announce(String(error), true));
  }
}

for (const tab of tabs) {
  tab.addEventListener("click", () => selectTab(tab));
  tab.addEventListener("keydown", (event) => {
    if (!["ArrowLeft", "ArrowRight", "Home", "End"].includes(event.key)) return;
    event.preventDefault();
    const index = tabs.indexOf(tab);
    const next = event.key === "Home" ? 0 : event.key === "End" ? tabs.length - 1
      : (index + (event.key === "ArrowRight" ? 1 : -1) + tabs.length) % tabs.length;
    selectTab(tabs[next]);
    tabs[next].focus();
  });
}

function node(tag, text, className) {
  const result = document.createElement(tag);
  if (text) result.textContent = text;
  if (className) result.className = className;
  return result;
}

const modelNames = [
  ["claude-haiku-5-5", "Claude Haiku 5.5"],
  ["claude-sonnet-5-5", "Claude Sonnet 5.5"],
  ["claude-opus-5-5", "Claude Opus 5.5"],
];
for (const id of ["#primary", "#escalation"]) {
  for (const [value, name] of modelNames) $(id).add(new Option(name, value));
}

const labels = {
  stt: "Transcription", wake_word: "Wake word", vad: "Speech detection",
  english_tts: "English voice", russian_tts: "Russian voice",
  active: "Active", downloaded: "Downloaded", not_installed: "Not installed",
};

function showCatalog(models) {
  const list = $("#catalog");
  list.replaceChildren();
  for (const model of models) {
    const item = node("li", null, "model");
    item.dataset.model = model.id;
    const heading = node("div", null, "row");
    heading.append(node("span", model.display_name, "model-title"), node("span", labels[model.status], "muted"));
    const actions = node("div", null, "actions");
    const add = (label, action, kind) => {
      const button = node("button", label, kind);
      button.type = "button";
      button.disabled = busy.has(model.id) && action !== "cancel";
      button.addEventListener("click", () => modelAction(model, action));
      actions.append(button);
    };
    if (model.downloading) {
      add("Cancel download", "cancel");
    } else if (model.status === "not_installed") {
      add("Download", "download", "primary");
    } else {
      if (model.status !== "active") add("Use", "use");
      if (model.role.endsWith("_tts")) add("Test voice", "test");
      add("Delete model", "delete", "quiet");
    }
    const progress = document.createElement("progress");
    progress.max = 100;
    progress.className = "progress";
    progress.hidden = !model.downloading;
    progress.setAttribute("aria-label", `Downloading ${model.display_name}`);
    const detail = node("p", null, "muted progress-label");
    detail.hidden = !model.downloading;
    item.append(heading,
      node("p", `${labels[model.role]} · ${size(model.size_bytes)} download · ${model.ram_estimate}`, "muted"),
      progress, detail, actions);
    list.append(item);
  }
}

function size(bytes) {
  return `${(bytes / 1e6).toFixed(bytes < 1e6 ? 1 : 0)} MB`;
}

async function refresh(catalogOnly = false) {
  const view = await invoke("settings_view");
  showCatalog(view.models);
  if (catalogOnly) return;
  const { config } = view;
  $("#primary").value = config.brain.primary;
  $("#escalation").value = config.brain.escalation;
  $("#daily").value = config.budget.daily_cap_usd;
  $("#monthly").value = config.budget.monthly_cap_usd;
  $("#web-search").checked = config.brain.web_search;
  $("#ptt").value = config.shortcuts.push_to_talk;
  $("#text-shortcut").value = config.shortcuts.text_input;
  $("#region-shortcut").value = config.shortcuts.screen_region;
  $("#stop-shortcut").textContent = config.shortcuts.kill_switch;
  $("#login").checked = view.launch_at_login;
  $("#key-status").textContent = view.key_status;
  $("#key-remove").disabled = view.key_status !== "Keychain";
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
    const actions = item.querySelector(".actions");
    const cancel = node("button", "Cancel download");
    cancel.addEventListener("click", () => modelAction(model, "cancel"));
    actions.replaceChildren(cancel);
    item.querySelector("progress").hidden = false;
  }
  try {
    await invoke("settings_model", { id: model.id, action });
    announce(action === "download" ? `${model.display_name} installed` : "");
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
  const progress = item.querySelector("progress");
  progress.hidden = false;
  progress.value = payload.percent;
  const label = item.querySelector(".progress-label");
  label.hidden = false;
  label.textContent = `${size(payload.bytes)} of ${size(payload.total)}`;
}).catch((error) => announce(String(error), true));

function onSave(id, action) {
  $(id).addEventListener("submit", async (event) => {
    event.preventDefault();
    if (event.submitter) event.submitter.disabled = true;
    try {
      await action();
      announce("Saved");
    } catch (error) {
      announce(String(error), true);
    } finally {
      if (event.submitter) event.submitter.disabled = false;
    }
  });
}

onSave("#brain-form", () => invoke("settings_save_brain", {
  brain: { primary: $("#primary").value, escalation: $("#escalation").value, web_search: $("#web-search").checked },
  budget: { daily_cap_usd: $("#daily").valueAsNumber, monthly_cap_usd: $("#monthly").valueAsNumber },
}));
onSave("#general-form", () => invoke("settings_general", {
  shortcut: $("#ptt").value,
  textInput: $("#text-shortcut").value,
  screenRegion: $("#region-shortcut").value,
  launchAtLogin: $("#login").checked,
}));
onSave("#key-form", async () => {
  await invoke("settings_key", { key: $("#key").value });
  $("#key").value = "";
  $("#key-status").textContent = "Keychain";
  $("#key-remove").disabled = false;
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

function updateMemoryLineCount() {
  const value = $("#memory-text").value;
  const count = value ? value.split("\n").length : 0;
  $("#memory-lines").textContent = `${count} / 100 lines`;
}

function showPlaybooks(playbooks) {
  const list = $("#playbooks-list");
  list.replaceChildren();
  if (!playbooks.length) {
    list.append(node("li", "No saved playbooks yet.", "empty-note"));
    return;
  }
  for (const playbook of playbooks) {
    const item = node("li", null, "entry");
    const head = node("div", null, "row");
    head.append(node("span", playbook.name, "entry-title"), node("span", playbook.trigger || "No trigger", "muted"));
    const details = node("details", null, "entry-details");
    details.append(node("summary", "View & edit markdown"));
    const editor = document.createElement("textarea");
    editor.className = "code-input";
    editor.rows = 8;
    editor.spellcheck = false;
    editor.value = playbook.content;
    const actions = node("div", null, "actions");
    const delBtn = node("button", "Delete", "quiet");
    delBtn.type = "button";
    delBtn.addEventListener("click", async () => {
      if (!window.confirm(`Delete playbook “${playbook.name}”?`)) return;
      try {
        await invoke("settings_delete_playbook", { name: playbook.name });
        announce(`Deleted playbook “${playbook.name}”`);
        await refreshMemory();
      } catch (error) {
        announce(String(error), true);
      }
    });
    const saveBtn = node("button", "Save playbook", "primary");
    saveBtn.type = "button";
    saveBtn.addEventListener("click", async () => {
      saveBtn.disabled = true;
      try {
        await invoke("settings_save_playbook", { name: playbook.name, content: editor.value });
        announce(`Saved playbook “${playbook.name}”`);
        await refreshMemory();
      } catch (error) {
        announce(String(error), true);
      } finally {
        saveBtn.disabled = false;
      }
    });
    actions.append(delBtn, saveBtn);
    details.append(editor, actions);
    item.append(head, details);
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
    const item = node("li", null, "entry");
    const head = node("div", null, "row");
    const meta = [
      tool.interpreter ? `${tool.kind} (${tool.interpreter})` : tool.kind,
      tool.needs_confirm ? "confirms" : "auto-run",
    ].join(" · ");
    head.append(node("span", tool.name, "entry-title"), node("span", meta, "muted"));
    const desc = node("p", tool.description, "muted");
    const details = node("details", null, "entry-details");
    details.append(node("summary", tool.kind === "script" ? "View script" : "View command"));
    details.append(node("pre", tool.preview, "code-preview"));
    const actions = node("div", null, "actions");
    const delBtn = node("button", "Delete tool", "quiet");
    delBtn.type = "button";
    delBtn.addEventListener("click", async () => {
      if (!window.confirm(`Delete custom tool “${tool.name}”?`)) return;
      try {
        await invoke("settings_delete_tool", { name: tool.name });
        announce(`Deleted custom tool “${tool.name}”`);
        await refreshMemory();
      } catch (error) {
        announce(String(error), true);
      }
    });
    actions.append(delBtn);
    item.append(head, desc, details, actions);
    list.append(item);
  }
}

async function refreshMemory() {
  const view = await invoke("settings_memory_view");
  $("#chief-dir-label").textContent = view.chief_dir;
  $("#memory-text").value = view.memory;
  updateMemoryLineCount();
  showPlaybooks(view.playbooks);
  showTools(view.tools);
}

$("#memory-text").addEventListener("input", updateMemoryLineCount);
onSave("#memory-form", () => invoke("settings_save_memory", { text: $("#memory-text").value }));
$("#open-chief-dir").addEventListener("click", async () => {
  try {
    await invoke("settings_open_chief_dir");
  } catch (error) {
    announce(String(error), true);
  }
});

refresh().catch((error) => announce(String(error), true));
refreshMemory().catch((error) => announce(String(error), true));
