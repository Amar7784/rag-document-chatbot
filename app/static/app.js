const $ = (s) => document.querySelector(s);
const messages = $("#messages");
const SESSION_KEY = "docchat-session";

function escapeHtml(s) {
  return String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

// In the public demo, uploads live in a private workspace tied to this browser tab.
function sessionHeaders(extra = {}) {
  const sid = sessionStorage.getItem(SESSION_KEY);
  return sid ? { ...extra, "X-DocChat-Session": sid } : extra;
}

// When the server has API_TOKEN set, ask for the token once and remember it in this browser.
const TOKEN_KEY = "docchat-token";
async function apiFetch(path, options = {}) {
  const headers = { ...sessionHeaders(options.headers) };
  const token = localStorage.getItem(TOKEN_KEY);
  if (token) headers.Authorization = `Bearer ${token}`;
  const res = await fetch(path, { ...options, headers });
  if (res.status === 401) {
    const entered = prompt("This DocChat needs an API token:");
    if (entered) { localStorage.setItem(TOKEN_KEY, entered.trim()); return apiFetch(path, options); }
  }
  return res;
}

async function readJson(res) {
  try { return await res.json(); } catch { return { detail: res.statusText || `HTTP ${res.status}` }; }
}

function addMessage(role, html, extraClass = "") {
  $("#empty")?.remove();
  const el = document.createElement("div");
  el.className = `msg ${role} ${extraClass}`;
  el.innerHTML = `<div class="bubble">${html}</div>`;
  messages.appendChild(el);
  messages.scrollTop = messages.scrollHeight;
  return el;
}

function renderAnswer(data) {
  if (data.refused) {
    return `<div class="badge">Not in the documents</div><div>${escapeHtml(data.answer)}</div>
      <div class="meta">Best match score ${data.top_score.toFixed(2)} · ${data.latency_ms} ms</div>`;
  }
  const text = escapeHtml(data.answer).replace(/\[(\d+)\]/g, '<span class="cite">$1</span>');
  const sources = data.sources.map((s) => `
    <div class="source">
      <div class="head"><span><span class="cite">${s.n}</span> ${escapeHtml(s.document)}${s.section ? " · " + escapeHtml(s.section) : ""}</span>
      <span class="score">score ${s.score.toFixed(2)}</span></div>
      <div class="snippet">${escapeHtml(s.snippet)}</div>
    </div>`).join("");
  return `<div>${text}</div><div class="sources">${sources}</div>
    <div class="meta">${data.sources.length} source${data.sources.length === 1 ? "" : "s"} · ${data.latency_ms} ms</div>`;
}

async function ask(question) {
  addMessage("user", escapeHtml(question));
  const pending = addMessage("bot", '<span class="typing">Searching the documents…</span>');
  $("#send").disabled = true;
  try {
    const res = await apiFetch("/api/ask", {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ question }),
    });
    const data = await readJson(res);
    if (!res.ok) throw new Error(data.detail || res.statusText);
    pending.querySelector(".bubble").innerHTML = renderAnswer(data);
    if (data.refused) pending.classList.add("refused");
  } catch (err) {
    pending.querySelector(".bubble").innerHTML = `<span class="badge">Error</span><div>${escapeHtml(err.message || err)}</div>`;
  } finally {
    $("#send").disabled = false;
    messages.scrollTop = messages.scrollHeight;
  }
}

function safeUrl(u) {
  try { const url = new URL(u); return url.protocol === "https:" || url.protocol === "http:" ? url.href : null; } catch { return null; }
}

async function loadSidebar() {
  const [health, docs] = await Promise.all([
    fetch("/api/health").then((r) => r.json()),
    apiFetch("/api/documents").then((r) => (r.ok ? r.json() : [])),
  ]);
  $("#docs").innerHTML = docs.map((d) => `<li><span>${escapeHtml(d.name)}${d.private ? ' <em class="tag">yours</em>' : ""}</span><span class="count">${d.chunks} chunks</span></li>`).join("");
  $("#stats").innerHTML = `
    <dt>LLM</dt><dd>${escapeHtml(health.llm_provider)}</dd>
    <dt>Embeddings</dt><dd>${escapeHtml(health.embedding_provider)}</dd>
    <dt>Vector store</dt><dd>FAISS · ${health.chunks} chunks</dd>
    <dt>Refusal below</dt><dd>${health.similarity_threshold}</dd>`;
  if (!health.allow_uploads) $(".upload").hidden = true;
  if (health.demo_mode) {
    $("#demo-note").hidden = false;
    $("#demo-note").textContent = `Live demo. Files you add stay private to this browser tab and are deleted after ${health.demo_session_minutes} minutes (up to ${health.demo_max_uploads} files, ${health.max_upload_mb} MB each).`;
  }
  const links = [];
  const project = safeUrl(health.project_url), author = safeUrl(health.author_url);
  if (project) links.push(`<a href="${escapeHtml(project)}" target="_blank" rel="noopener">Source code on GitHub</a>`);
  if (health.author_name) {
    links.push(author ? `Built by <a href="${escapeHtml(author)}" target="_blank" rel="noopener">${escapeHtml(health.author_name)}</a>` : `Built by ${escapeHtml(health.author_name)}`);
  }
  $("#links").innerHTML = links.map((l) => `<div>${l}</div>`).join("");
}

$("#ask").addEventListener("submit", (e) => {
  e.preventDefault();
  const q = $("#question").value.trim();
  if (q.length < 2) return;
  $("#question").value = "";
  ask(q);
});
document.querySelectorAll(".suggestions button").forEach((b) => b.addEventListener("click", () => ask(b.textContent)));

$("#file").addEventListener("change", async (e) => {
  const file = e.target.files[0];
  if (!file) return;
  const form = new FormData();
  form.append("file", file);
  $("#upload-status").textContent = `Indexing ${file.name}…`;
  try {
    const res = await apiFetch("/api/documents", { method: "POST", body: form });
    const data = await readJson(res);
    if (res.ok && data.session) sessionStorage.setItem(SESSION_KEY, data.session);
    $("#upload-status").textContent = res.ok
      ? `Added ${data.uploaded} · ${data.chunks} chunks indexed. Ask a question about it.`
      : data.detail;
  } catch (err) {
    $("#upload-status").textContent = `Upload failed: ${err.message || err}`;
  }
  e.target.value = "";
  loadSidebar();
});

loadSidebar();
