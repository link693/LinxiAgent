const state = {
  sessionId: null,
  busy: false,
};

const $ = (id) => document.getElementById(id);
const thread = $("thread");
const sessionList = $("sessionList");
const input = $("input");
const btnSend = $("btnSend");

async function api(path, options = {}) {
  const res = await fetch(path, {
    headers: { "Content-Type": "application/json", ...(options.headers || {}) },
    ...options,
  });
  if (!res.ok) {
    const text = await res.text();
    throw new Error(text || res.statusText);
  }
  return res.json();
}

function renderSessions(sessions, currentId) {
  sessionList.innerHTML = "";
  if (!sessions.length) {
    sessionList.innerHTML = `<p class="meta" style="padding:8px;color:var(--muted)">还没有会话</p>`;
    return;
  }
  for (const s of sessions) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "session-item" + (s.id === currentId ? " active" : "");
    btn.innerHTML = `<span class="name">${escapeHtml(s.title || "未命名")}</span>
      <span class="meta">${s.turns || 0} 轮 · ${s.updated_at || ""}</span>`;
    btn.onclick = () => switchSession(s.id);
    sessionList.appendChild(btn);
  }
}

function escapeHtml(str) {
  return String(str)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

// 轻量 Markdown 渲染：仅助手消息使用；先转义 HTML 再转换，防注入
function renderMarkdown(src) {
  const inline = (s) => s
    .replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>")
    .replace(/`([^`]+)`/g, "<code>$1</code>");
  const out = [];
  let list = null;
  const closeList = () => {
    if (list) { out.push(`</${list}>`); list = null; }
  };
  for (const line of escapeHtml(src).split("\n")) {
    let m = line.match(/^\s{0,3}#{1,6}\s+(.+)/);
    if (m) {
      closeList();
      out.push(`<p class="md-h">${inline(m[1])}</p>`);
      continue;
    }
    m = line.match(/^\s*[*\-+]\s+(.+)/);
    if (m) {
      if (list !== "ul") { closeList(); out.push("<ul>"); list = "ul"; }
      out.push(`<li>${inline(m[1])}</li>`);
      continue;
    }
    m = line.match(/^\s*\d+[.、)]\s+(.+)/);
    if (m) {
      if (list !== "ol") { closeList(); out.push("<ol>"); list = "ol"; }
      out.push(`<li>${inline(m[1])}</li>`);
      continue;
    }
    if (!line.trim()) { closeList(); continue; }
    closeList();
    out.push(`<p>${inline(line)}</p>`);
  }
  closeList();
  return out.join("");
}

function renderMessages(messages) {
  thread.innerHTML = "";
  if (!messages.length) {
    thread.innerHTML = `<div class="empty">暂无消息</div>`;
    return;
  }
  for (const m of messages) appendBubble(m.role, m.content, false);
  thread.scrollTop = thread.scrollHeight;
}

function appendBubble(role, content, animateType = false) {
  const empty = thread.querySelector(".empty");
  if (empty) empty.remove();

  const wrap = document.createElement("div");
  wrap.className = `msg ${role}`;
  wrap.innerHTML = `<div class="who">${role === "user" ? "你" : "Linxi"}</div><div class="bubble"></div>`;
  const bubble = wrap.querySelector(".bubble");
  thread.appendChild(wrap);

  // 用户消息保持纯文本；助手消息渲染 Markdown
  const render = () => {
    if (role === "assistant") bubble.innerHTML = renderMarkdown(content);
    else bubble.textContent = content;
  };

  if (!animateType) {
    render();
    thread.scrollTop = thread.scrollHeight;
    return wrap;
  }

  wrap.classList.add("typing");
  let i = 0;
  const step = () => {
    i = Math.min(content.length, i + Math.max(1, Math.floor(content.length / 60)));
    bubble.textContent = content.slice(0, i);
    thread.scrollTop = thread.scrollHeight;
    if (i < content.length) requestAnimationFrame(step);
    else {
      wrap.classList.remove("typing");
      render();
    }
  };
  requestAnimationFrame(step);
  return wrap;
}

function setTitle(session) {
  $("title").textContent = (session && session.title) || "新对话";
  $("hint").textContent = session && session.turns
    ? `共 ${session.turns} 轮`
    : "";
}

async function refreshSessions() {
  const data = await api("/api/sessions");
  state.sessionId = data.current_id || (data.sessions[0] && data.sessions[0].id);
  renderSessions(data.sessions, state.sessionId);
  if (state.sessionId) {
    const detail = await api(`/api/sessions/${state.sessionId}/switch`, { method: "POST" });
    setTitle(detail.session);
    renderMessages(detail.messages);
  }
}

async function switchSession(id) {
  if (state.busy || id === state.sessionId) return;
  const detail = await api(`/api/sessions/${id}/switch`, { method: "POST" });
  state.sessionId = id;
  const list = await api("/api/sessions");
  renderSessions(list.sessions, id);
  setTitle(detail.session);
  renderMessages(detail.messages);
}

async function newSession() {
  if (state.busy) return;
  const data = await api("/api/sessions", {
    method: "POST",
    body: JSON.stringify({ title: "新对话" }),
  });
  state.sessionId = data.id;
  renderSessions(data.sessions, data.id);
  setTitle({ title: "新对话", turns: 0 });
  renderMessages([]);
  input.focus();
}

async function clearSession() {
  if (!state.sessionId || state.busy) return;
  await api(`/api/sessions/${state.sessionId}/clear`, { method: "POST" });
  renderMessages([]);
  setTitle({ title: $("title").textContent, turns: 0 });
}

async function send() {
  const text = input.value.trim();
  if (!text || state.busy) return;
  if (!state.sessionId) await newSession();

  state.busy = true;
  btnSend.disabled = true;
  input.value = "";
  autosize();

  appendBubble("user", text, false);
  const wait = appendBubble("assistant", "……", false);
  wait.querySelector(".bubble").textContent = "回复中…";

  try {
    const data = await api("/api/chat", {
      method: "POST",
      body: JSON.stringify({ message: text, session_id: state.sessionId }),
    });
    state.sessionId = data.session_id;
    wait.remove();
    appendBubble("assistant", data.answer || "（没有生成内容）", true);
    renderSessions(data.sessions, state.sessionId);
    setTitle(data.session);
  } catch (err) {
    wait.querySelector(".bubble").textContent = "出错了：" + err.message;
  } finally {
    state.busy = false;
    btnSend.disabled = false;
    input.focus();
  }
}

function autosize() {
  input.style.height = "auto";
  input.style.height = Math.min(140, input.scrollHeight) + "px";
}

$("form").addEventListener("submit", (e) => {
  e.preventDefault();
  send();
});

input.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) {
    e.preventDefault();
    send();
  }
});

input.addEventListener("input", autosize);
$("btnNew").onclick = newSession;
$("btnClear").onclick = clearSession;

refreshSessions().catch((e) => {
  thread.innerHTML = `<div class="empty">启动失败：${escapeHtml(e.message)}</div>`;
});
