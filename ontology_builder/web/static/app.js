let projectId = localStorage.getItem("ob_project_id") || "";
let currentData = null;
let sending = false;

function escapeHtml(s) {
  return String(s ?? "").replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

function switchMode(mode) {
  closePops();
  document.getElementById("mode-chat").classList.toggle("active", mode === "chat");
  document.getElementById("mode-review").classList.toggle("active", mode === "review");
  document.getElementById("view-chat").classList.toggle("active", mode === "chat");
  document.getElementById("view-review").classList.toggle("active", mode === "review");
}

function switchReviewTab(tab, btn) {
  btn.parentElement.querySelectorAll("button").forEach(b => b.classList.remove("active"));
  btn.classList.add("active");
  ["graph", "rules", "json"].forEach(k => {
    document.getElementById("review-" + k).hidden = k !== tab;
  });
}

function togglePop(id) {
  const el = document.getElementById(id);
  const open = el.hidden;
  closePops();
  if (open) el.hidden = false;
}

function closePops() {
  document.querySelectorAll(".popover").forEach(p => p.hidden = true);
}

async function ensureProject() {
  if (projectId) {
    const chk = await fetch(`/api/projects/${encodeURIComponent(projectId)}`);
    if (chk.ok) {
      currentData = await chk.json();
      renderAll();
      return;
    }
  }
  await createNewProject();
}

async function createNewProject() {
  if (sending) return;
  closePops();
  const resp = await fetch("/api/projects", { method: "POST" });
  if (!resp.ok) return;
  const data = await resp.json();
  projectId = data.projectId;
  localStorage.setItem("ob_project_id", projectId);
  await refreshProject();
  switchMode("chat");
}

function handleComposerKey(event) {
  if (event.key === "Enter" && !event.isComposing && event.keyCode !== 229) {
    event.preventDefault();
    sendMessage();
  }
}

async function refreshProject() {
  if (!projectId) return;
  const resp = await fetch(`/api/projects/${encodeURIComponent(projectId)}`);
  if (!resp.ok) return;
  currentData = await resp.json();
  renderAll();
}

function renderAll() {
  if (!currentData) return;
  const ont = currentData.ontology || {};
  const q = currentData.quality || {};

  // Topbar meta
  const meta = currentData.uploadedFiles.length
    ? `${currentData.uploadedFiles.length} 份资料 · v${ont.version || 1}`
    : `v${ont.version || 1}`;
  document.getElementById("project-meta").textContent = meta;

  // Uploaded files tray
  document.getElementById("file-tray").innerHTML = (currentData.uploadedFiles || []).map(f =>
    `<span class="attached-pill">${escapeHtml(f)}</span>`
  ).join("");

  // Quality popover
  document.getElementById("diag-lint").textContent = q.valid ? "通过" : `${q.errorCount} 项错误`;
  document.getElementById("diag-bloat").textContent = `${((q.schemaBloatRate || 0) * 100).toFixed(1)}%`;
  document.getElementById("diag-own").textContent = `${((q.ownershipMountRate || 0) * 100).toFixed(0)}%`;
  document.getElementById("diag-docs").textContent = `${currentData.segmentCount || 0} / ${currentData.toolSignatureCount || 0}`;

  // Chat history
  const hist = currentData.chatHistory || [];
  document.getElementById("empty-hero").hidden = hist.length > 0;
  const list = document.getElementById("chat-list");
  list.hidden = hist.length === 0;
  if (!sending) {
    list.innerHTML = "";
    hist.forEach(m => appendTurn(m.role === "user" ? "user" : "bot", m.content, m.traces || []));
  }

  // Review tab
  document.getElementById("review-title").textContent = `${ont.displayName || "本体审阅"} · v${ont.version || 1}`;
  renderDynamicGraph(ont);
  renderRules(ont);
  document.getElementById("json-pre").textContent = JSON.stringify(ont, null, 2);
}

function appendTurn(role, text, traces) {
  const list = document.getElementById("chat-list");
  const wrap = document.createElement("div");
  wrap.className = "turn " + role;
  const b = document.createElement("div");
  b.className = "bubble";
  b.textContent = text;
  wrap.appendChild(b);

  if (role === "bot" && traces && traces.length) {
    const row = document.createElement("div");
    row.className = "tool-chip-row";
    traces.forEach(t => {
      const chip = document.createElement("span");
      chip.className = "tool-chip";
      chip.innerHTML = `<span class="${t.ok ? "ok" : "fail"}">●</span> ${escapeHtml(t.toolName)} · ${t.latencyMs}ms`;
      row.appendChild(chip);
    });
    wrap.appendChild(row);
  }
  list.appendChild(wrap);
}

function renderDynamicGraph(ont) {
  const box = document.getElementById("review-graph");
  const ots = ont.objectTypes || [];
  const lts = ont.linkTypes || [];
  if (!ots.length) {
    box.innerHTML = `<div class="empty-box">暂无实体与关系</div>`;
    return;
  }
  const cols = Math.min(3, ots.length);
  const w = Math.max(680, cols * 240);
  const rows = Math.ceil(ots.length / cols);
  const h = Math.max(220, rows * 165 + 48);
  const pos = {};
  ots.forEach((ot, i) => {
    const c = i % cols;
    const r = Math.floor(i / cols);
    pos[ot.apiName] = { x: 30 + c * 235, y: 34 + r * 155, c, r };
  });

  const edgePaths = [];
  const edgeLabels = [];
  lts.forEach((lt, idx) => {
    const s = pos[lt.sourceObjectType];
    const t = pos[lt.targetObjectType];
    if (!s || !t) return;
    if (lt.sourceObjectType === lt.targetObjectType) {
      const sx = s.x + 145, sy = s.y;
      const ex = s.x + 190, ey = s.y + 32;
      const cx = s.x + 215, cy = s.y - 26;
      edgePaths.push(
        `<path d="M ${sx} ${sy} Q ${cx} ${cy} ${ex} ${ey}" fill="none" stroke="#d92d4b" stroke-opacity="0.6" stroke-width="1.8" />`
      );
      edgeLabels.push(`
        <rect x="${cx - 46}" y="${cy - 8}" width="84" height="20" rx="10" fill="#fff" stroke="#f1cdd6" />
        <text x="${cx - 4}" y="${cy + 6}" text-anchor="middle" font-size="10.5" fill="#71717a">${escapeHtml(lt.forwardName)}</text>
      `);
      return;
    }
    const x1 = s.x + 95, y1 = s.y + 52, x2 = t.x + 95, y2 = t.y + 52;
    const span = Math.abs(s.c - t.c) > 1 || Math.abs(s.r - t.r) > 1;
    const bend = span ? -58 : ((idx % 2 === 0 ? -1 : 1) * 20);
    const cx = (x1 + x2) / 2;
    const cy = (y1 + y2) / 2 + bend;
    const lx = 0.25 * x1 + 0.5 * cx + 0.25 * x2;
    const ly = 0.25 * y1 + 0.5 * cy + 0.25 * y2;
    edgePaths.push(
      `<path d="M ${x1} ${y1} Q ${cx} ${cy} ${x2} ${y2}" fill="none" stroke="#d92d4b" stroke-opacity="0.58" stroke-width="1.8" />`
    );
    edgeLabels.push(`
      <rect x="${lx - 42}" y="${ly - 11}" width="84" height="20" rx="10" fill="#fff" stroke="#f1cdd6" />
      <text x="${lx}" y="${ly + 3}" text-anchor="middle" font-size="10.5" fill="#71717a">${escapeHtml(lt.forwardName)}</text>
    `);
  });

  const nodesSvg = ots.map(ot => {
    const p = pos[ot.apiName];
    const propCount = Object.keys(ot.properties || {}).length;
    return `
      <rect x="${p.x}" y="${p.y}" width="190" height="104" rx="16" fill="#ffffff" stroke="#e4e4e7" stroke-width="1.4" />
      <circle cx="${p.x + 18}" cy="${p.y + 24}" r="4.5" fill="#d92d4b" />
      <text x="${p.x + 30}" y="${p.y + 29}" font-size="13.5" font-weight="600" fill="#18181b">${escapeHtml(ot.apiName)}</text>
      <text x="${p.x + 18}" y="${p.y + 52}" font-size="11.5" fill="#71717a">${escapeHtml(ot.displayName)}</text>
      <text x="${p.x + 18}" y="${p.y + 74}" font-size="11" fill="#52525b" font-family="monospace">PK: ${escapeHtml(ot.primaryKey)}</text>
      <text x="${p.x + 18}" y="${p.y + 92}" font-size="11" fill="#71717a">${propCount} 属性</text>
    `;
  }).join("");

  box.innerHTML = `<svg viewBox="0 0 ${w} ${h}" style="width:100%;height:auto;">${edgePaths.join("")}${nodesSvg}${edgeLabels.join("")}</svg>`;
}

function renderRules(ont) {
  const el = document.getElementById("review-rules");
  const ats = ont.actionTypes || [];
  if (!ats.length) {
    el.innerHTML = `<div class="empty-box">暂无动作与护栏规则</div>`;
    return;
  }
  el.innerHTML = ats.map(at => {
    const toolTag = at.toolBinding && at.toolBinding.toolName
      ? ` <span class="rule-tag">绑定工具: <code>${escapeHtml(at.toolBinding.toolName)}</code></span>`
      : "";
    const criteria = (at.submissionCriteria || []).map(sc => `
      <div class="rule-card">
        <div><b>${escapeHtml(sc.criterionId)}</b> · <span style="color:var(--muted);">${escapeHtml(sc.failureMessage)}</span></div>
        <div style="margin-top:4px;font-size:12px;"><code>${escapeHtml(JSON.stringify(sc.condition))}</code></div>
      </div>
    `).join("");
    const unformalized = (at.unformalizedCriteria || []).map(uc => `
      <div class="rule-card unformalized">
        <div><span class="rule-tag warn">需人工确认（未形式化）</span> ${escapeHtml(uc.text)}</div>
        <div style="margin-top:4px;font-size:12px;color:var(--muted);">原因：${escapeHtml(uc.reason)}</div>
      </div>
    `).join("");
    const body = (criteria + unformalized) || `<div class="empty-box" style="padding:14px;">无前置规则</div>`;
    return `<div style="margin-bottom:14px;"><h4 style="margin:0 0 8px;font-size:14px;">${escapeHtml(at.displayName)} (<code>${escapeHtml(at.apiName)}</code>)${toolTag}</h4>${body}</div>`;
  }).join("");
}

async function uploadFiles(fileList) {
  if (!fileList || !fileList.length) return;
  if (!projectId) await ensureProject();
  const fd = new FormData();
  for (const f of fileList) fd.append("files", f);
  const resp = await fetch(`/api/projects/${encodeURIComponent(projectId)}/upload`, {
    method: "POST",
    body: fd,
  });
  const data = await resp.json().catch(() => ({}));
  if (!resp.ok) {
    alert(data.detail || "上传失败");
    return;
  }
  document.getElementById("file-input").value = "";
  await refreshProject();
  const diff = data.signatureDiff;
  if (diff) {
    const parts = [];
    if (diff.addedTools && diff.addedTools.length) parts.push(`新增工具: ${diff.addedTools.join(", ")}`);
    if (diff.changedTools && diff.changedTools.length) parts.push(`签名变更: ${diff.changedTools.map(c => c.name).join(", ")}`);
    if (diff.removedTools && diff.removedTools.length) parts.push(`已移除工具: ${diff.removedTools.join(", ")}`);
    if (parts.length) {
      document.getElementById("empty-hero").hidden = true;
      const list = document.getElementById("chat-list");
      list.hidden = false;
      appendTurn("bot", `工具签名已更新（${parts.join("；")}）`, []);
    }
  }
}

async function sendMessage() {
  if (sending) return;
  const input = document.getElementById("msg-input");
  const message = input.value.trim();
  if (!message) return;
  input.value = "";

  sending = true;
  document.getElementById("send-btn").disabled = true;
  document.getElementById("empty-hero").hidden = true;
  const list = document.getElementById("chat-list");
  list.hidden = false;
  appendTurn("user", message, []);

  const typingWrap = document.createElement("div");
  typingWrap.className = "turn bot";
  typingWrap.innerHTML = `<div class="bubble typing">正在检索并建模...</div>`;
  list.appendChild(typingWrap);
  window.scrollTo({ top: document.body.scrollHeight, behavior: "smooth" });

  let chatError = "";
  try {
    const resp = await fetch(`/api/projects/${encodeURIComponent(projectId)}/chat`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ message }),
    });
    if (!resp.ok) {
      const errBody = await resp.json().catch(() => ({}));
      chatError = errBody.detail || `请求失败 (HTTP ${resp.status})`;
    }
  } catch (err) {
    chatError = `网络请求异常：${err && err.message ? err.message : String(err)}`;
  } finally {
    sending = false;
    document.getElementById("send-btn").disabled = false;
    await refreshProject();
    if (chatError) {
      input.value = message;
      document.getElementById("empty-hero").hidden = true;
      list.hidden = false;
      appendTurn("bot", `请求未完成：${chatError}`, []);
    }
    window.scrollTo({ top: document.body.scrollHeight, behavior: "smooth" });
  }
}

async function runVerbPlan() {
  if (sending) return;
  if (!projectId) await ensureProject();
  const btn = document.getElementById("run-plan-btn");
  sending = true;
  if (btn) btn.disabled = true;
  document.getElementById("send-btn").disabled = true;
  document.getElementById("empty-hero").hidden = true;
  const list = document.getElementById("chat-list");
  list.hidden = false;

  const typingWrap = document.createElement("div");
  typingWrap.className = "turn bot";
  typingWrap.innerHTML = `<div class="bubble typing">正在按动作清单逐条构建...</div>`;
  list.appendChild(typingWrap);
  window.scrollTo({ top: document.body.scrollHeight, behavior: "smooth" });

  let runError = "";
  let resData = null;
  try {
    const resp = await fetch(`/api/projects/${encodeURIComponent(projectId)}/run-verb-plan`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({}),
    });
    resData = await resp.json().catch(() => ({}));
    if (!resp.ok) {
      runError = resData.detail || `请求失败 (HTTP ${resp.status})`;
    } else if (resData.error) {
      runError = resData.error;
    }
  } catch (err) {
    runError = `网络请求异常：${err && err.message ? err.message : String(err)}`;
  } finally {
    sending = false;
    if (btn) btn.disabled = false;
    document.getElementById("send-btn").disabled = false;
    await refreshProject();
    if (runError) {
      document.getElementById("empty-hero").hidden = true;
      list.hidden = false;
      appendTurn("bot", `动作清单构建未完成：${runError}`, []);
    } else if (resData && (!resData.items || !resData.items.length)) {
      document.getElementById("empty-hero").hidden = true;
      list.hidden = false;
      appendTurn("bot", "当前没有待处理的动作清单条目（请先上传写工具签名，或所有条目已完成）。", []);
    }
    window.scrollTo({ top: document.body.scrollHeight, behavior: "smooth" });
  }
}

function exportOntology() {
  if (!projectId) return;
  window.location.href = `/api/projects/${encodeURIComponent(projectId)}/export`;
}

document.addEventListener("click", (e) => {
  if (!e.target.closest(".popover") && !e.target.closest(".topbar-right")) closePops();
});

ensureProject();
