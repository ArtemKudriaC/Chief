"use strict";

const { invoke } = window.__TAURI__.core;
const { listen } = window.__TAURI__.event;

const card = document.getElementById("confirm-card");
const summaryEl = document.getElementById("confirm-summary");
const detailEl = document.getElementById("confirm-detail");
const voiceBtn = document.getElementById("confirm-voice");
const voiceText = document.getElementById("confirm-voice-text");
const btnCancel = document.getElementById("btn-cancel");
const btnCancelLabel = document.getElementById("btn-cancel-label");
const btnApprove = document.getElementById("btn-approve");
const btnApproveLabel = document.getElementById("btn-approve-label");

let activeId = null;
let settled = false;

function reportHeight() {
  if (card.hidden) return;
  const h = Math.ceil(card.getBoundingClientRect().height + 16);
  if (Number.isFinite(h) && h > 0) {
    invoke("confirm_resize", { height: h }).catch(console.error);
  }
}

async function resolve(actionId) {
  if (!activeId || settled) return;
  settled = true;
  btnApprove.disabled = true;
  btnCancel.disabled = true;
  const cardId = activeId;
  try {
    await invoke("card_action", { cardId, actionId });
  } catch (err) {
    console.error(err);
    settled = false;
    btnApprove.disabled = false;
    btnCancel.disabled = false;
  }
}

function showPayload(p) {
  activeId = p.id;
  settled = false;
  summaryEl.textContent = p.summary || p.title || "Confirm action";
  if (p.detail && p.detail.trim()) {
    detailEl.textContent = p.detail.trim();
    detailEl.hidden = false;
  } else {
    detailEl.textContent = "";
    detailEl.hidden = true;
  }
  btnApproveLabel.textContent = p.primary_label || "Approve";
  btnCancelLabel.textContent = p.secondary_label || "Cancel";
  btnApprove.classList.toggle("danger", p.primary_style === "danger");
  btnApprove.classList.toggle("primary", p.primary_style !== "danger");
  btnApprove.disabled = false;
  btnCancel.disabled = false;
  setVoiceState(Boolean(p.voice_listening), null);
  card.hidden = false;
  requestAnimationFrame(() => {
    reportHeight();
    btnApprove.focus({ preventScroll: true });
  });
}

function setVoiceState(listening, hint) {
  voiceBtn.classList.toggle("is-listening", listening);
  if (listening) {
    voiceText.textContent = "Слушаю «Да» / «Нет»…";
  } else if (hint) {
    voiceText.textContent = hint;
  } else {
    voiceText.textContent = "Да / Нет";
  }
}

function hidePanel() {
  activeId = null;
  settled = true;
  card.hidden = true;
}

btnApprove.addEventListener("click", () => resolve("confirm.yes"));
btnCancel.addEventListener("click", () => resolve("confirm.no"));
voiceBtn.addEventListener("click", () => {
  if (activeId) invoke("hud_confirm_voice", { cardId: activeId }).catch(console.error);
});

window.addEventListener("keydown", (event) => {
  if (!activeId || settled) return;
  if (event.key === "Enter") {
    event.preventDefault();
    resolve("confirm.yes");
  } else if (event.key === "Escape") {
    event.preventDefault();
    resolve("confirm.no");
  }
});

listen("chief:confirm", ({ payload }) => {
  if (!payload || !payload.action) return;
  switch (payload.action) {
    case "show":
      showPayload(payload);
      break;
    case "voice_status":
      if (activeId && payload.id === activeId) {
        setVoiceState(Boolean(payload.listening), payload.hint || null);
      }
      break;
    case "hide":
      hidePanel();
      break;
  }
})
  .then(() => invoke("confirm_ready"))
  .catch(console.error);
