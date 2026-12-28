"use strict";

let sessionId = `chat-${Math.floor(10000 + Math.random() * 90000)}`;

function escapeHtml(value) {
  return String(value ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#39;");
}

function formatMessage(raw) {
  let html = escapeHtml(raw);
  html = html.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
  html = html.replace(/`([^`]+)`/g, "<code>$1</code>");
  html = html.replace(/\n\n/g, "</p><p>");
  html = html.replace(/\n/g, "<br>");
  return `<p>${html}</p>`;
}

async function checkHealth() {
  const dot = document.getElementById("statusDot");
  const text = document.getElementById("statusText");
  try {
    const resp = await fetch("/api/v1/health");
    const data = await resp.json();
    if (resp.ok && data.status === "healthy") {
      dot.className = "status-dot online";
      text.textContent = "Online · Ready to help";
    } else {
      dot.className = "status-dot offline";
      text.textContent = "Degraded";
    }
  } catch {
    dot.className = "status-dot offline";
    text.textContent = "Offline";
  }
}

function scrollToBottom() {
  const box = document.getElementById("messages");
  box.scrollTop = box.scrollHeight;
}

function addUserMessage(text) {
  const box = document.getElementById("messages");
  const row = document.createElement("div");
  row.className = "msg-row user";
  row.innerHTML = `<div class="bubble"><p>${escapeHtml(text)}</p></div>`;
  box.appendChild(row);
  scrollToBottom();
}

function addTypingIndicator() {
  const box = document.getElementById("messages");
  const row = document.createElement("div");
  row.className = "msg-row assistant";
  row.id = "typingRow";
  row.innerHTML = `
    <div class="bubble">
      <div class="typing" aria-label="Thinking">
        <span></span><span></span><span></span>
      </div>
    </div>`;
  box.appendChild(row);
  scrollToBottom();
}

function removeTypingIndicator() {
  const row = document.getElementById("typingRow");
  if (row) row.remove();
}

function addAssistantMessage(data) {
  const box = document.getElementById("messages");
  const row = document.createElement("div");
  row.className = "msg-row assistant";

  const label = data.needs_escalation
    ? `Escalated to human · ${data.latency_ms} ms`
    : `${data.route_queue} · ${data.latency_ms} ms`;

  const toolsText = data.tools_used && data.tools_used.length
    ? data.tools_used.join(", ")
    : "none";
  const sourcesText = data.retrieved_sources && data.retrieved_sources.length
    ? [...new Set(data.retrieved_sources.map((s) => s.source))].join(", ")
    : "none";

  const detailsId = `details-${Date.now()}-${Math.floor(Math.random() * 1000)}`;
  row.innerHTML = `
    <div class="bubble">${formatMessage(data.response)}</div>
    <div class="msg-meta">
      <span>${escapeHtml(label)}</span>
      <button type="button" class="details-toggle" data-target="${detailsId}">Details</button>
    </div>
    <div class="details-box" id="${detailsId}">
      <div><strong>Intent:</strong> ${escapeHtml(data.intent)} (${Math.round(Number(data.confidence) * 100)}%)</div>
      <div><strong>Tools used:</strong> ${escapeHtml(toolsText)}</div>
      <div><strong>Sources:</strong> ${escapeHtml(sourcesText)}</div>
    </div>
  `;

  row.querySelector(".details-toggle").addEventListener("click", (e) => {
    const target = document.getElementById(e.currentTarget.dataset.target);
    if (target) target.classList.toggle("open");
  });

  box.appendChild(row);
  scrollToBottom();
}

function addErrorMessage(msg) {
  const box = document.getElementById("messages");
  const row = document.createElement("div");
  row.className = "msg-row assistant error";
  row.innerHTML = `<div class="bubble"><p>Sorry, something went wrong: ${escapeHtml(msg)}</p></div>`;
  box.appendChild(row);
  scrollToBottom();
}

async function sendMessage(text) {
  const input = document.getElementById("chatInput");
  const sendBtn = document.getElementById("sendBtn");
  const customerId = document.getElementById("customerSelect").value;
  const quick = document.getElementById("quickActions");
  if (quick) quick.remove();

  addUserMessage(text);
  input.value = "";
  sendBtn.disabled = true;
  addTypingIndicator();

  try {
    const resp = await fetch("/api/v1/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        session_id: sessionId,
        customer_id: customerId,
        message: text,
      }),
    });
    const data = await resp.json().catch(() => ({}));
    removeTypingIndicator();
    if (!resp.ok) {
      throw new Error(data.detail || `HTTP ${resp.status}`);
    }
    addAssistantMessage(data);
  } catch (err) {
    removeTypingIndicator();
    addErrorMessage(err.message);
  } finally {
    sendBtn.disabled = false;
    input.focus();
  }
}

function resetChat() {
  sessionId = `chat-${Math.floor(10000 + Math.random() * 90000)}`;
  document.getElementById("messages").innerHTML = `
    <div class="msg-row assistant">
      <div class="bubble">
        <p>Hi! How can I help you today? You can ask about an order (like <code>ORD-1001</code>), refunds, shipping, or technical help.</p>
      </div>
    </div>
    <div class="quick-actions" id="quickActions">
      <button type="button" class="quick-btn" data-prompt="Where is my order ORD-1001?">Track my order</button>
      <button type="button" class="quick-btn" data-prompt="I want a refund for order ORD-1001">Request a refund</button>
      <button type="button" class="quick-btn" data-prompt="How long does standard shipping take?">Shipping info</button>
      <button type="button" class="quick-btn" data-prompt="The app keeps crashing on my phone">App help</button>
      <button type="button" class="quick-btn" data-prompt="Please connect me to a human agent">Talk to a human</button>
    </div>
  `;
  bindQuickButtons();
  document.getElementById("chatInput").focus();
}

function bindQuickButtons() {
  document.querySelectorAll(".quick-btn").forEach((btn) => {
    btn.addEventListener("click", () => sendMessage(btn.dataset.prompt));
  });
}

document.addEventListener("DOMContentLoaded", () => {
  checkHealth();
  bindQuickButtons();

  document.getElementById("newChatBtn").addEventListener("click", resetChat);
  document.getElementById("chatForm").addEventListener("submit", (e) => {
    e.preventDefault();
    const text = document.getElementById("chatInput").value.trim();
    if (text) sendMessage(text);
  });
});
