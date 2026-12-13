const $ = (s) => document.querySelector(s);
const messages = $("#messages");

function escapeHtml(s) {
  return s.replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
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
    const res = await fetch("/api/ask", {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ question }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || res.statusText);
    pending.querySelector(".bubble").innerHTML = renderAnswer(data);
    if (data.refused) pending.classList.add("refused");
  } catch (err) {
    pending.querySelector(".bubble").innerHTML = `<span class="badge">Error</span><div>${escapeHtml(String(err.message || err))}</div>`;
  } finally {
    $("#send").disabled = false;
    messages.scrollTop = messages.scrollHeight;
  }
}

async function loadSidebar() {
  const [health, docs] = await Promise.all([fetch("/api/health").then((r) => r.json()), fetch("/api/documents").then((r) => r.json())]);
  $("#docs").innerHTML = docs.map((d) => `<li><span>${escapeHtml(d.name)}</span><span class="count">${d.chunks} chunks</span></li>`).join("");
  $("#stats").innerHTML = `
    <dt>LLM</dt><dd>${health.llm_provider}</dd>
    <dt>Embeddings</dt><dd>${health.embedding_provider}</dd>
    <dt>Vector store</dt><dd>FAISS · ${health.chunks} chunks</dd>
    <dt>Refusal below</dt><dd>${health.similarity_threshold}</dd>`;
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
  const res = await fetch("/api/documents", { method: "POST", body: form });
  const data = await res.json();
  $("#upload-status").textContent = res.ok ? `Added ${data.uploaded} · ${data.chunks} chunks indexed` : data.detail;
  e.target.value = "";
  loadSidebar();
});

loadSidebar();
