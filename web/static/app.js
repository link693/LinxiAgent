const state = {
  sessionId: null,
  busy: false,
  images: [], // data URLs pending send
};

const $ = (id) => document.getElementById(id);
const thread = $("thread");
const sessionList = $("sessionList");
const input = $("input");
const btnSend = $("btnSend");
const fileImg = $("fileImg");
const attachRow = $("attachRow");
const attachPreview = $("attachPreview");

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

function renderAttachPreview() {
  attachPreview.innerHTML = "";
  if (!state.images.length) {
    attachRow.hidden = true;
    return;
  }
  attachRow.hidden = false;
  for (const url of state.images) {
    const img = document.createElement("img");
    img.src = url;
    img.alt = "待发送";
    attachPreview.appendChild(img);
  }
}

function clearImages() {
  state.images = [];
  if (fileImg) fileImg.value = "";
  renderAttachPreview();
}

function readFileAsDataUrl(file) {
  return new Promise((resolve, reject) => {
    if (!file.type.startsWith("image/")) {
      reject(new Error("请选择图片文件"));
      return;
    }
    if (file.size > 8 * 1024 * 1024) {
      reject(new Error("图片过大（限制 8MB）"));
      return;
    }
    const reader = new FileReader();
    reader.onload = () => resolve(reader.result);
    reader.onerror = () => reject(new Error("读取图片失败"));
    reader.readAsDataURL(file);
  });
}

function renderMessages(messages) {
  thread.innerHTML = "";
  if (!messages.length) {
    thread.innerHTML = `<div class="empty">暂无消息</div>`;
    return;
  }
  for (const m of messages) appendBubble(m.role, m.content, false, m.images || []);
  thread.scrollTop = thread.scrollHeight;
}

function appendBubble(role, content, animateType = false, images = []) {
  const empty = thread.querySelector(".empty");
  if (empty) empty.remove();

  const wrap = document.createElement("div");
  wrap.className = `msg ${role}`;
  wrap.innerHTML = `<div class="who">${role === "user" ? "你" : "Linxi"}</div><div class="bubble"></div>`;
  const bubble = wrap.querySelector(".bubble");
  thread.appendChild(wrap);

  const paintImages = () => {
    if (!images.length) return;
    let box = bubble.querySelector(".bubble-imgs");
    if (!box) {
      box = document.createElement("div");
      box.className = "bubble-imgs";
      bubble.prepend(box);
    }
    box.innerHTML = "";
    for (const url of images) {
      const img = document.createElement("img");
      img.src = url;
      img.alt = "图片";
      box.appendChild(img);
    }
  };

  // 用户消息保持纯文本；助手消息渲染 Markdown
  const render = () => {
    if (role === "assistant") bubble.innerHTML = renderMarkdown(content);
    else {
      // 展示时去掉末尾的 [图片] 标记（已有缩略图）
      let text = content || "";
      if (images.length) text = text.replace(/\n?\[图片(×\d+)?\]\s*$/, "").trim();
      bubble.textContent = text;
      paintImages();
    }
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
  clearImages();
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
  clearImages();
  input.focus();
}

async function clearSession() {
  if (!state.sessionId || state.busy) return;
  await api(`/api/sessions/${state.sessionId}/clear`, { method: "POST" });
  renderMessages([]);
  setTitle({ title: $("title").textContent, turns: 0 });
  clearImages();
}

async function send() {
  const text = input.value.trim();
  const images = state.images.slice();
  if ((!text && !images.length) || state.busy) return;
  if (!state.sessionId) await newSession();

  state.busy = true;
  btnSend.disabled = true;
  input.value = "";
  clearImages();
  autosize();

  appendBubble("user", text || "请根据图片回答问题。", false, images);
  const wait = appendBubble("assistant", "……", false);
  wait.querySelector(".bubble").textContent = "回复中…";

  try {
    const data = await api("/api/chat", {
      method: "POST",
      body: JSON.stringify({
        message: text,
        session_id: state.sessionId,
        images,
      }),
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
$("btnClearImg").onclick = clearImages;

fileImg.addEventListener("change", async () => {
  const file = fileImg.files && fileImg.files[0];
  if (!file) return;
  try {
    const url = await readFileAsDataUrl(file);
    state.images = [url];
    renderAttachPreview();
  } catch (err) {
    alert(err.message);
    fileImg.value = "";
  }
});

refreshSessions().catch((e) => {
  thread.innerHTML = `<div class="empty">启动失败：${escapeHtml(e.message)}</div>`;
});
