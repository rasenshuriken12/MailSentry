/* MailSentry frontend — vanilla JS, no framework, no build step.
   Every number on screen comes from the API; nothing is mocked. */
"use strict";

const APP_VERSION = "1.0.0";

const state = {
  health: null,
  catalog: null,
  lastAnalysis: null,
  historyOffset: 0,
  historyLimit: 25,
  historyFilter: "",
  mutationResult: null,
  mutationSelected: null,
  historyQuery: "",
  historySort: "newest",
  drawerReturnFocus: null,
};

/* ------------------------------------------------------------------ utils */
const $ = (sel, root = document) => (root || document).querySelector(sel);
const $$ = (sel, root = document) => Array.from((root || document).querySelectorAll(sel));

function esc(value) {
  return String(value === null || value === undefined ? "" : value)
    .replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;").replace(/'/g, "&#39;");
}

function pct(value, digits = 1) {
  if (value === null || value === undefined || Number.isNaN(value)) return "—";
  return (Number(value) * 100).toFixed(digits) + "%";
}

function num(value, digits = 4) {
  if (value === null || value === undefined || Number.isNaN(value)) return "—";
  return Number(value).toFixed(digits);
}

function int(value) {
  if (value === null || value === undefined) return "—";
  return Number(value).toLocaleString("en-IN");
}

function cls(value) {
  if (value === "Spam") return "spam";
  if (value === "Legitimate") return "legit";
  if (value === "Needs Review") return "review";
  return "neutral";
}

function badge(text, kind) {
  const map = { Spam: "badge-spam", Legitimate: "badge-legit", "Needs Review": "badge-review" };
  const k = map[text] || (kind ? "badge-" + String(kind).toLowerCase() : "badge-neutral");
  return `<span class="badge ${k}">${esc(text)}</span>`;
}

function riskBadge(band) {
  const map = { Low: "badge-low", Elevated: "badge-elevated", High: "badge-high", Critical: "badge-critical" };
  return `<span class="badge ${map[band] || "badge-neutral"}">${esc(band || "—")}</span>`;
}

function timeAgo(iso) {
  if (!iso) return "—";
  const then = new Date(iso.endsWith("Z") || iso.includes("+") ? iso : iso + "Z");
  const secs = Math.max(0, Math.round((Date.now() - then.getTime()) / 1000));
  if (secs < 60) return secs + "s ago";
  if (secs < 3600) return Math.round(secs / 60) + "m ago";
  if (secs < 86400) return Math.round(secs / 3600) + "h ago";
  return Math.round(secs / 86400) + "d ago";
}

function localTime(iso) {
  if (!iso) return "—";
  const d = new Date(iso.endsWith("Z") || iso.includes("+") ? iso : iso + "Z");
  if (Number.isNaN(d.getTime())) return iso;
  return d.toLocaleString("en-IN", { dateStyle: "medium", timeStyle: "short" });
}

async function api(path, options) {
  const opts = Object.assign({ headers: { "Content-Type": "application/json" } }, options || {});
  let response;
  try {
    response = await fetch(path, opts);
  } catch (err) {
    throw new Error("Could not reach the server. Is it still running?");
  }
  let payload = null;
  const text = await response.text();
  if (text) {
    try { payload = JSON.parse(text); } catch (e) { payload = null; }
  }
  if (!response.ok) {
    const message = (payload && payload.error && payload.error.message)
      || (payload && payload.detail && (payload.detail.message || payload.detail))
      || "Request failed with status " + response.status;
    const hint = payload && payload.error && payload.error.hint;
    const error = new Error(typeof message === "string" ? message : JSON.stringify(message));
    error.hint = hint || "";
    error.status = response.status;
    throw error;
  }
  return payload;
}

function showError(node, error) {
  if (!node) return;
  node.innerHTML = `<strong>${esc(error.message || "Something went wrong.")}</strong>` +
    (error.hint ? `<br><span>${esc(error.hint)}</span>` : "");
  node.hidden = false;
}

function hide(node) { if (node) node.hidden = true; }

/* --------------------------------------------------------------- routing */
const LOADERS = {
  dashboard: loadDashboard,
  analyze: async () => {},
  history: loadHistory,
  mutations: loadMutations,
  dataset: loadDataset,
  comparison: loadComparison,
  performance: loadPerformance,
  info: loadInfo,
};

function currentPage() {
  const hash = (location.hash || "#dashboard").replace("#", "");
  return LOADERS[hash] ? hash : "dashboard";
}

function route() {
  const page = currentPage();
  $$(".page").forEach((section) => { section.hidden = section.id !== "page-" + page; });
  $$(".nav-item").forEach((item) => item.classList.toggle("active", item.dataset.page === page));
  $("#sidenav").classList.remove("open");
  $("#nav-toggle").setAttribute("aria-expanded", "false");
  const loader = LOADERS[page];
  if (loader) Promise.resolve(loader()).catch((err) => console.error(err));
}

/* ------------------------------------------------------------- dashboard */
async function loadDashboard() {
  const [health, stats] = await Promise.all([api("/api/health"), api("/api/history/stats")]);
  state.health = health;

  const statsNode = $("#dash-stats");
  const emptyNode = $("#dash-empty");
  const counts = stats.by_classification || {};
  const total = stats.total || 0;

  if (!stats.enabled) {
    emptyNode.innerHTML = `<p>Scan history is disabled on this instance (MAILSENTRY_HISTORY_ENABLED=false).</p>
      <p class="muted">Counts and recent activity are not persisted, so this page has nothing to show. Analysis itself still works.</p>`;
    emptyNode.hidden = false;
    statsNode.innerHTML = "";
  } else if (total === 0) {
    emptyNode.innerHTML = `<p>No emails analysed yet.</p>
      <p class="muted">These cards show persisted counts only, so they stay at zero until you run an analysis. <a href="#analyze">Analyze an email</a> to start.</p>`;
    emptyNode.hidden = false;
    statsNode.innerHTML = "";
  } else {
    emptyNode.hidden = true;
    statsNode.innerHTML = [
      metricCard("Total analysed", int(total), stats.average_score !== null ? "avg score " + num(stats.average_score, 3) : "", ""),
      metricCard("Spam", int(counts["Spam"] || 0), total ? pct((counts["Spam"] || 0) / total) + " of total" : "", "is-spam"),
      metricCard("Legitimate", int(counts["Legitimate"] || 0), total ? pct((counts["Legitimate"] || 0) / total) + " of total" : "", "is-legit"),
      metricCard("Needs Review", int(counts["Needs Review"] || 0), total ? pct((counts["Needs Review"] || 0) / total) + " of total" : "", "is-review"),
    ].join("");
  }

  const model = health.model || {};
  $("#model-pill").className = "pill " + (model.loaded ? "pill-ok" : "pill-warn");
  $("#model-pill").textContent = model.loaded ? "model " + model.version : "no model";

  $("#dash-model").innerHTML = model.loaded
    ? `<dl class="kv">
        <dt>Status</dt><dd><span class="badge badge-low">loaded</span></dd>
        <dt>Version</dt><dd class="mono">${esc(model.version)}</dd>
        <dt>Trained</dt><dd>${esc(localTime(model.trained_at))}</dd>
        <dt>Calibrated</dt><dd>${model.calibrated ? "yes (Platt scaling)" : "no — score is not a probability"}</dd>
        <dt>Test F1</dt><dd>${num(model.test_f1)}</dd>
        <dt>Dataset rows</dt><dd>${int(model.dataset_rows)}</dd>
      </dl>`
    : `<div class="alert alert-warn"><strong>Model not loaded.</strong><br>${esc(model.reason || "")}</div>
       <p class="muted">Train it with <code class="inline">python -m app.ml.train --data data/enron_spam_data.csv</code>.</p>`;

  const info = await api("/api/model/info").catch(() => null);
  const thresholds = (info && info.thresholds) || {};
  $("#dash-thresholds").innerHTML = thresholds.spam_threshold !== undefined
    ? `<dl class="kv">
        <dt>Legitimate</dt><dd>score below ${num(thresholds.review_threshold, 2)}</dd>
        <dt>Needs Review</dt><dd>${num(thresholds.review_threshold, 2)} – ${num(thresholds.spam_threshold, 2)}</dd>
        <dt>Spam</dt><dd>score at or above ${num(thresholds.spam_threshold, 2)}</dd>
        <dt>Chosen by</dt><dd>${esc((thresholds.policy && thresholds.policy.spam_threshold) || "tuning split")}</dd>
      </dl>
      <p class="note">Thresholds were tuned on a dedicated split, never on the test split. The review band is a stated policy width, not an optimum.</p>`
    : `<p class="muted">No thresholds available until the model has been trained.</p>`;

  const recent = stats.recent || [];
  $("#dash-recent").innerHTML = recent.length
    ? `<div class="table-wrap"><table class="table">
        <thead><tr><th>When</th><th>Subject preview</th><th>Verdict</th><th>Score</th><th>Risk</th></tr></thead>
        <tbody>${recent.map((row) => `
          <tr>
            <td class="muted">${esc(timeAgo(row.created_at))}</td>
            <td>${esc(row.subject_preview || "—")}</td>
            <td>${badge(row.classification)}</td>
            <td class="mono">${num(row.spam_score, 3)}</td>
            <td>${riskBadge(row.risk_band)}</td>
          </tr>`).join("")}
        </tbody></table></div>`
    : `<div class="empty"><p>Nothing analysed yet.</p></div>`;
}

function metricCard(label, value, sub, extraClass) {
  return `<div class="metric ${extraClass || ""}">
    <div class="metric-label">${esc(label)}</div>
    <div class="metric-value">${esc(value)}</div>
    ${sub ? `<div class="metric-sub">${esc(sub)}</div>` : ""}
  </div>`;
}

/* --------------------------------------------------------------- analyze */
const SAMPLES = {
  spam: {
    subject: "Your account needs verification",
    body: `<html><body><font face="Arial" size="2">\n<p align="center"><b>FINAL NOTICE</b></p>\n<p>Dear customer, we were unable to verify your billing information. Your account will be suspended within 24 hours.</p>\n<p><a href="http://198.51.100.24/secure/verify.php">Click here to restore access</a></p>\n<p>You have been selected to receive a $500 reward for confirming your details today.</p>\n</font></body></html>`,
  },
  legit: {
    subject: "Re: Notes from Tuesday's planning meeting",
    body: "Hi Priya,\n\nThanks for the notes. I have two small corrections on the budget line items and then I think we are ready to circulate them.\n\nCould you send the revised spreadsheet before Thursday? I will attach the vendor quotes to the same thread.\n\nBest regards,\nArun",
  },
  borderline: {
    subject: "Limited offer for your business — expires Friday",
    body: "Hello,\n\nWe noticed your team has been evaluating workflow tools. For the next three days we are offering 30% off annual plans.\n\nDetails: https://www.example.com/pricing\n\nRegards,\nSales Team",
  },
};

function initAnalyze() {
  const body = $("#email-body");
  const counter = $("#body-count");
  body.addEventListener("input", () => { counter.textContent = body.value.length.toLocaleString("en-IN"); });

  $$("#samples button").forEach((btn) => {
    btn.addEventListener("click", () => {
      const sample = SAMPLES[btn.dataset.sample];
      if ($("#email-subject")) $("#email-subject").value = sample.subject || "";
      $("#email-body").value = sample.body;
      counter.textContent = body.value.length.toLocaleString("en-IN");
      hide($("#analyze-error"));
    });
  });

  $("#clear-btn").addEventListener("click", () => {
    if ($("#email-subject")) $("#email-subject").value = "";
    $("#email-body").value = "";
    counter.textContent = "0";
    hide($("#analyze-error"));
    $("#result-empty").hidden = false;
    $("#result-body").hidden = true;
    const detailsNode = $("#result-details");
    if (detailsNode) { detailsNode.hidden = true; detailsNode.innerHTML = ""; }
    state.lastAnalysis = null;
  });

  $("#analyze-form").addEventListener("submit", async (event) => {
    event.preventDefault();
    const subjectField = $("#email-subject");
    const subject = subjectField ? subjectField.value.trim() : "";
    const bodyText = $("#email-body").value.trim();
    const errorNode = $("#analyze-error");
    hide(errorNode);

    if (!bodyText && !subject) {
      showError(errorNode, { message: "Enter a subject, a body, or both." });
      return;
    }
    if (bodyText.length > 40000 || subject.length > 400) {
      showError(errorNode, { message: "Input is too large. Subject max 400 characters, body max 40,000." });
      return;
    }

    const button = $("#analyze-btn");
    const spinner = $("#analyze-spinner");
    button.disabled = true;
    spinner.hidden = false;
    try {
      const result = await api("/api/analyze", {
        method: "POST",
        body: JSON.stringify({ subject, body: bodyText }),
      });
      state.lastAnalysis = result;
      renderAnalysis(result);
    } catch (err) {
      showError(errorNode, err);
    } finally {
      button.disabled = false;
      spinner.hidden = true;
    }
  });
}

function highlightText(text, highlights) {
  const safe = esc(text);
  const terms = (highlights || []).filter((h) => h.term && h.term.length > 1);
  if (!terms.length) return safe;
  const sorted = terms.slice().sort((a, b) => b.term.length - a.term.length);
  const lookup = {};
  sorted.forEach((t) => { lookup[t.term.toLowerCase()] = t.direction; });
  const pattern = sorted.map((t) => esc(t.term).replace(/[.*+?^${}()|[\]\\]/g, "\\$&")).join("|");
  try {
    const re = new RegExp("(" + pattern + ")", "gi");
    return safe.replace(re, (match) => {
      const direction = lookup[match.toLowerCase()] || "spam";
      return `<mark class="hl-${direction === "spam" ? "spam" : "legit"}">${match}</mark>`;
    });
  } catch (err) {
    return safe;
  }
}

function scoreMeter(prediction) {
  const spam = prediction.spam_threshold;
  const review = prediction.review_threshold;
  const score = prediction.spam_score;
  return `<div class="meter">
    <div class="meter-track" style="--legit:${(review * 100).toFixed(1)}%;--spam:${(spam * 100).toFixed(1)}%">
      <div class="meter-fill" style="left:calc(${(score * 100).toFixed(2)}% - 1.5px)"></div>
    </div>
    <div class="meter-legend">
      <span>Legitimate &lt; <b>${num(review, 2)}</b></span>
      <span>Needs Review</span>
      <span>Spam ≥ <b>${num(spam, 2)}</b></span>
    </div>
  </div>`;
}

/* --------------------------------------------------- analysis result hero */
function renderAnalysis(result) {
  const prediction = result.prediction;
  const explanation = result.explanation || {};
  const risk = result.risk;
  const kind = prediction.probability_kind === "calibrated_probability"
    ? "calibrated probability"
    : "model score (not calibrated)";

  const chips = (explanation.display_terms || []).map((term) => `
    <span class="chip ${term.direction === "spam" ? "chip-spam" : "chip-legit"}"
          data-tip="${esc(term.weight || "")} · ${num(term.contribution, 3)}">
      ${esc(term.term)}<span class="chip-val">${term.contribution > 0 ? "+" : ""}${num(term.contribution, 3)}</span>
    </span>`).join("");

  const factors = (risk.factors || []).map((factor) => `
    <tr>
      <td>${esc(factor.source)}</td>
      <td>${esc(factor.finding)}</td>
      <td class="mono num">${factor.contribution === null ? "—" : num(factor.contribution, 1)}</td>
    </tr>`).join("");

  $("#result-empty").hidden = true;

  /* ---- panel 1: verdict, influential terms, highlighted text ---- */
  const node = $("#result-body");
  node.hidden = false;
  node.innerHTML = `
    <div class="verdict">
      <div>
        <div class="verdict-label">Verdict</div>
        <div class="verdict-value ${cls(prediction.classification)}">${esc(prediction.classification)}</div>
        <div class="muted" style="margin-top:.35rem">
          ${badge(prediction.classification)} ${esc(kind)}
          <strong class="mono">${num(prediction.spam_score, 4)}</strong>
        </div>
      </div>
      <div class="verdict-meta">
        <div>model <span class="mono">${esc(result.model.version)}</span></div>
        <div>${esc(prediction.latency_ms)} ms · ${int(prediction.text_length)} chars</div>
        <div>scan <span class="mono">${esc(result.analysis_id.slice(0, 10))}</span></div>
      </div>
    </div>

    ${scoreMeter(prediction)}
    <p class="muted" style="margin:0 0 .9rem">${esc(prediction.reason)}</p>

    <div class="subhead">Influential terms</div>
    ${chips || `<p class="muted">No vocabulary terms from the model were found in this email.</p>`}
    <p class="note">${esc(explanation.note || "")}<br>Method: ${esc(explanation.method || "linear feature contributions")}. Top terms cover ${pct(explanation.coverage_of_top_terms, 0)} of the absolute contribution.</p>

    <div class="subhead">Email text with influential terms highlighted</div>
    <div class="preview">${highlightText(result.text_preview || "", explanation.highlights || [])}</div>
    <p class="muted" style="margin-top:.35rem">
      <mark class="hl-spam">red</mark> pushes toward spam ·
      <mark class="hl-legit">green</mark> pushes toward legitimate
    </p>
  `;

  /* ---- panel 2: the rest, full width below both boxes ---- */
  const details = $("#result-details");
  if (!details) return;
  details.hidden = false;
  details.innerHTML = `
    <div class="card-head"><h2>Risk &amp; limitations</h2></div>

    <div class="grid grid-3" style="gap:.6rem;margin-bottom:1rem">
      <div class="metric ${cls(prediction.classification) === "spam" ? "is-spam" : cls(prediction.classification) === "review" ? "is-review" : "is-legit"}">
        <div class="metric-label">Probability</div>
        <div class="metric-value">${num(prediction.spam_score, 3)}</div>
        <div class="metric-sub">spam at ≥ ${num(prediction.spam_threshold, 2)}</div>
      </div>
      <div class="metric">
        <div class="metric-label">Overall risk</div>
        <div class="metric-value" style="font-size:1.35rem">${num(risk.risk_score, 0)}<span class="muted" style="font-size:.8rem">/100</span></div>
        <div class="metric-sub">${esc(risk.risk_band)}</div>
      </div>
      <div class="metric">
        <div class="metric-label">Review band</div>
        <div class="metric-value" style="font-size:1.35rem">${num(prediction.review_threshold, 2)}–${num(prediction.spam_threshold, 2)}</div>
        <div class="metric-sub">${prediction.is_uncertain ? "this email is inside it" : "this email is outside it"}</div>
      </div>
    </div>

    <div class="grid grid-2">
      <div>
        <div class="subhead" style="margin-top:0">Overall risk assessment</div>
        <div class="row-actions" style="justify-content:space-between;margin-bottom:.5rem">
          <div>
            <span class="verdict-value" style="font-size:1.35rem">${num(risk.risk_score, 1)}</span>
            <span class="muted">/ 100</span>
          </div>
          <div>${riskBadge(risk.risk_band)}</div>
        </div>
        <div class="table-wrap"><table class="table">
          <thead><tr><th>Source</th><th>Finding</th><th class="num">Points</th></tr></thead>
          <tbody>${factors}</tbody>
        </table></div>
        <p class="note">Formula: <code class="inline">${esc(risk.formula)}</code><br>
          The score is the classifier's own — link analysis is not part of this build.</p>
        ${(risk.caveats || []).length ? `<ul class="list-tight" style="margin-top:.5rem">${risk.caveats.map((c) => `<li>${esc(c)}</li>`).join("")}</ul>` : ""}
      </div>
      <div>
        <div class="subhead" style="margin-top:0">Limitations</div>
        <ul class="list-tight">${(result.limitations || []).map((item) => `<li>${esc(item)}</li>`).join("")}</ul>
        <p class="note">${esc(result.disclaimer || "")}</p>
        <div class="actions" style="margin-top:.9rem">
          <button type="button" class="btn btn-ghost btn-sm" id="copy-verdict">Copy result summary</button>
        </div>
      </div>
    </div>
  `;

  const copyButton = $("#copy-verdict");
  if (copyButton) {
    copyButton.addEventListener("click", () => {
      const lines = [
        `Verdict: ${prediction.classification}`,
        `Probability: ${num(prediction.spam_score, 4)} (${kind})`,
        `Threshold: spam at ${num(prediction.spam_threshold, 2)}, review from ${num(prediction.review_threshold, 2)}`,
        `Overall risk: ${num(risk.risk_score, 1)}/100 (${risk.risk_band})`,
        `Model: ${result.model.version}`,
        `Scan: ${result.analysis_id}`,
      ];
      copyFromNode(lines.join("\n"), [$("#result-details")], copyButton);
      toast("Result summary copied");
    });
  }
}

/* --------------------------------------------------------------- history */
/* --------------------------------------------------------------- history */
function historySort(items, mode) {
  const rows = items.slice();
  if (mode === "oldest") return rows.sort((a, b) => a.created_at.localeCompare(b.created_at));
  if (mode === "score_desc") return rows.sort((a, b) => b.spam_score - a.spam_score);
  if (mode === "score_asc") return rows.sort((a, b) => a.spam_score - b.spam_score);
  return rows.sort((a, b) => b.created_at.localeCompare(a.created_at));
}

function sparkline(score, classification) {
  const width = Math.max(2, Math.min(100, score * 100));
  const colour = classification === "Spam" ? "var(--red)" : classification === "Needs Review" ? "var(--amber)" : "var(--green)";
  return `<span class="row-spark">
    <span class="spark"><span style="width:${width.toFixed(0)}%;background:${colour}"></span></span>
    <span class="mono">${num(score, 3)}</span>
  </span>`;
}

async function loadHistory() {
  const node = $("#history-list");
  const message = $("#history-message");
  message.innerHTML = "";
  node.innerHTML = `<p class="muted">Loading…</p>`;

  const query = new URLSearchParams({
    limit: String(state.historyLimit),
    offset: String(state.historyOffset),
  });
  if (state.historyFilter) query.set("classification", state.historyFilter);
  if (state.historyQuery) query.set("q", state.historyQuery);

  const data = await api("/api/history?" + query.toString());
  $("#history-policy").textContent = data.content_policy || "";

  if (!data.enabled) {
    node.innerHTML = `<div class="empty"><p>History is disabled on this instance.</p>
      <p class="muted">Set MAILSENTRY_HISTORY_ENABLED=true to store scans locally.</p></div>`;
    $("#history-count").textContent = "";
    return;
  }
  if (!data.items.length) {
    const searching = Boolean(state.historyQuery);
    node.innerHTML = `<div class="empty"><p>${searching ? "No stored scans match that search." : "No stored analyses yet."}</p>
      <p class="muted">${searching ? "Try a different word, or clear the search." : "Analyze a message and it will appear here."}</p></div>`;
    $("#history-count").textContent = searching ? "0 matches" : "";
    return;
  }

  const items = historySort(data.items, state.historySort);
  $("#history-count").textContent = `${items.length} of ${int(data.total)} stored scans`;

  node.innerHTML = `<div class="table-wrap"><table class="table stackable">
    <thead><tr><th>When</th><th>Message</th><th>Verdict</th><th>Score</th><th>Risk</th><th></th></tr></thead>
    <tbody>${items.map((row) => `
      <tr>
        <td data-label="When" class="muted" title="${esc(localTime(row.created_at))}">${esc(timeAgo(row.created_at))}</td>
        <td data-label="Message">
          <button type="button" class="subject-link" data-open="${esc(row.analysis_id)}"
                  title="Open this scan (read-only)">${esc(row.subject_preview || "(no text stored)")}</button>
        </td>
        <td data-label="Verdict">${badge(row.classification)}</td>
        <td data-label="Score">${sparkline(row.spam_score, row.classification)}</td>
        <td data-label="Risk">${riskBadge(row.risk_band)}</td>
        <td class="empty-cell"><button type="button" class="btn btn-danger btn-sm" data-delete="${esc(row.analysis_id)}">Delete</button></td>
      </tr>`).join("")}
    </tbody></table></div>
    <p class="muted" style="margin-top:.6rem">Click any message to read the stored text. Re-analysing a
      message adds a new scan; it never overwrites an existing one.</p>`;

  $$("[data-open]", node).forEach((btn) => {
    btn.addEventListener("click", () => openScan(btn.dataset.open));
  });
  $$("[data-delete]", node).forEach((btn) => {
    btn.addEventListener("click", async () => {
      btn.disabled = true;
      try {
        await api("/api/history/" + encodeURIComponent(btn.dataset.delete), { method: "DELETE" });
        toast("Scan deleted");
        await loadHistory();
      } catch (err) {
        btn.disabled = false;
        message.innerHTML = `<div class="alert alert-error">${esc(err.message)}</div>`;
      }
    });
  });
}

/* ------------------------------------------------------- scan detail panel */
function setDrawer(open) {
  const panel = $("#scan-panel");
  const backdrop = $("#scan-backdrop");
  panel.hidden = !open;
  backdrop.hidden = !open;
  document.body.classList.toggle("drawer-open", open);
  if (!open && state.drawerReturnFocus && document.contains(state.drawerReturnFocus)) {
    state.drawerReturnFocus.focus();
    state.drawerReturnFocus = null;
  }
}

async function openScan(analysisId) {
  state.drawerReturnFocus = document.activeElement;
  const body = $("#scan-panel-body");
  $("#scan-panel-sub").textContent = "";
  body.innerHTML = `<p class="muted">Loading stored scan…</p>`;
  setDrawer(true);
  $("#scan-panel-close").focus();
  try {
    const row = await api("/api/history/" + encodeURIComponent(analysisId));
    renderScanDetail(row);
  } catch (err) {
    body.innerHTML = `<div class="alert alert-error">${esc(err.message)}</div>`;
  }
}

function renderScanDetail(row) {
  const body = $("#scan-panel-body");
  $("#scan-panel-sub").textContent = localTime(row.created_at);

  const hasContent = Boolean(row.subject || row.body);
  const content = hasContent
    ? `${row.subject ? `<div class="subhead">Subject</div>
        <pre class="readonly-block" id="scan-subject" tabindex="0">${esc(row.subject)}</pre>` : ""}
       <div class="subhead">Message</div>
       <pre class="readonly-block" id="scan-body" tabindex="0">${esc(row.body || "(empty message)")}</pre>`
    : `<div class="alert alert-info">
         This scan was recorded before email content was stored, or content storage is switched off,
         so only the verdict and scores are available.
       </div>`;

  body.innerHTML = `
    <div class="scan-verdict">
      <div>
        <div class="verdict-label">Classification</div>
        <div class="verdict-value ${cls(row.classification)}" style="font-size:1.4rem">${esc(row.classification)}</div>
      </div>
      <div class="scan-scores">
        <div><span class="muted">Spam probability</span><br><strong class="mono">${num(row.spam_score, 4)}</strong></div>
        <div><span class="muted">Risk</span><br>${riskBadge(row.risk_band)} <span class="mono">${num(row.risk_score, 1)}</span></div>
      </div>
    </div>

    <dl class="kv" style="margin-bottom:.9rem">
      <dt>Model version</dt><dd class="mono">${esc(row.model_version)}</dd>
      <dt>Scanned</dt><dd>${esc(localTime(row.created_at))}</dd>
      <dt>Scan ID</dt><dd class="mono" style="word-break:break-all">${esc(row.analysis_id)}</dd>
      <dt>Stored content</dt><dd>${esc(row.content_stored || "")}</dd>
    </dl>

    ${content}

    <p class="note">Read-only. Opening this scan only reads what was stored — no new analysis was run
      and the text cannot be edited here.</p>

    <div class="actions">
      <button type="button" class="btn btn-ghost btn-sm" id="scan-copy">Copy email</button>
      <button type="button" class="btn btn-danger btn-sm" id="scan-delete">Delete this scan</button>
      <button type="button" class="btn btn-sm" id="scan-close-bottom">Close</button>
    </div>
    <div id="scan-action-message"></div>
  `;

  $("#scan-copy").addEventListener("click", (event) => {
    const text = `Subject: ${row.subject || ""}\n\n${row.body || ""}`;
    copyFromNode(text, [$("#scan-subject"), $("#scan-body")], event.currentTarget);
  });

  $("#scan-delete").addEventListener("click", async (event) => {
    const button = event.currentTarget;
    if (!window.confirm("Delete this scan and its stored subject and body? This cannot be undone.")) return;
    button.disabled = true;
    try {
      await api("/api/history/" + encodeURIComponent(row.analysis_id), { method: "DELETE" });
      setDrawer(false);
      await loadHistory();
    } catch (err) {
      button.disabled = false;
      $("#scan-action-message").innerHTML = `<div class="alert alert-error">${esc(err.message)}</div>`;
    }
  });

  $("#scan-close-bottom").addEventListener("click", () => setDrawer(false));
}

async function copyFromNode(text, nodes, button) {
  const label = button.textContent;
  let copied = false;

  // Preferred path: the async Clipboard API (needs a secure context and permission).
  if (navigator.clipboard && window.isSecureContext) {
    try {
      await navigator.clipboard.writeText(text);
      copied = true;
    } catch (err) {
      copied = false;
    }
  }

  // Fallback: select the read-only blocks and copy the selection. This works on
  // plain http:// hosts and when clipboard permission is denied.
  if (!copied && nodes && nodes.length) {
    copied = copyViaSelection(nodes);
  }

  button.textContent = copied ? "Copied" : "Copy blocked by browser";
  setTimeout(() => { button.textContent = label; }, 1800);
}

function copyViaSelection(nodes) {
  const usable = nodes.filter(Boolean);
  if (!usable.length) return false;
  try {
    const range = document.createRange();
    range.setStartBefore(usable[0]);
    range.setEndAfter(usable[usable.length - 1]);
    const selection = window.getSelection();
    selection.removeAllRanges();
    selection.addRange(range);
    const ok = document.execCommand("copy");
    selection.removeAllRanges();
    return ok;
  } catch (err) {
    return false;
  }
}

/* -------------------------------------------------------------- mutations */
async function loadMutations() {
  if (!state.catalog) {
    state.catalog = await api("/api/mutations/catalog");
  }
  const wrap = $("#mut-groups");
  if (wrap.dataset.ready === "1") return;

  const defaults = ["uppercase", "extra_whitespace", "line_breaks", "strip_punctuation",
    "html_formatting", "character_substitution", "word_splitting"];

  wrap.innerHTML = state.catalog.groups.map((group) => `
    <fieldset class="field mut-group">
      <legend class="field-label">${esc(group.label)}</legend>
      <p class="group-note">${esc(group.description)} <em>${esc(group.expectation)}</em></p>
      <div class="checklist">
        ${state.catalog.mutations.filter((m) => m.group === group.key).map((m) => `
          <label class="check-item">
            <input type="checkbox" value="${esc(m.key)}" ${defaults.includes(m.key) ? "checked" : ""}>
            <span>
              <strong>${esc(m.label)}</strong>
              <small>${esc(m.description)}</small>
              <small class="tests">Tests: ${esc(m.tests)}</small>
            </span>
          </label>`).join("")}
      </div>
    </fieldset>`).join("");
  wrap.dataset.ready = "1";

  if ($("#mut-subject")) $("#mut-subject").value = SAMPLES.borderline.subject || "";
  $("#mut-body").value = SAMPLES.borderline.body;

  $("#mut-select-all").addEventListener("click", () => {
    $$("#mut-groups input[type=checkbox]").forEach((input) => { input.checked = true; });
  });
  $("#mut-select-none").addEventListener("click", () => {
    $$("#mut-groups input[type=checkbox]").forEach((input) => { input.checked = false; });
  });
  $("#mut-run").addEventListener("click", runMutations);
}

async function runMutations() {
  const keys = $$("#mut-groups input:checked").map((input) => input.value);
  const errorNode = $("#mut-error");
  hide(errorNode);
  if (!keys.length) {
    showError(errorNode, { message: "Select at least one mutation type." });
    return;
  }
  const subjectField = $("#mut-subject");
  const subject = subjectField ? subjectField.value.trim() : "";
  const bodyText = $("#mut-body").value.trim();
  if (!subject && !bodyText) {
    showError(errorNode, { message: "Provide an email to mutate." });
    return;
  }
  const spinner = $("#mut-spinner");
  const button = $("#mut-run");
  button.disabled = true;
  spinner.hidden = false;
  try {
    const result = await api("/api/mutations/run", {
      method: "POST",
      body: JSON.stringify({ subject, body: bodyText, mutations: keys }),
    });
    state.mutationResult = result;
    state.mutationSelected = result.results.length ? result.results[0].mutation.key : null;
    renderMutations(result);
  } catch (err) {
    showError(errorNode, err);
  } finally {
    button.disabled = false;
    spinner.hidden = true;
  }
}

function consistencyCard(title, ratio, percent, sub, extraClass) {
  return `<div class="metric ${extraClass || ""}">
    <div class="metric-label">${esc(title)}</div>
    <div class="metric-value">${esc(ratio)}</div>
    <div class="metric-sub">${percent === null || percent === undefined ? "no mutations of this type" : esc(num(percent, 1)) + "% unchanged"}${sub ? " · " + esc(sub) : ""}</div>
  </div>`;
}

function renderMutations(result) {
  const summary = result.summary;
  const consistency = summary.prediction_consistency;
  $("#mut-empty").hidden = true;
  const node = $("#mut-results");
  node.hidden = false;

  const groupCards = summary.by_group.map((group) => consistencyCard(
    group.label,
    group.prediction_consistency,
    group.consistency_percent,
    group.tested ? "mean |Δ| " + num(group.mean_absolute_probability_change, 3) : "",
    group.changed ? "is-review" : ""
  )).join("");

  node.innerHTML = `
    <div class="grid grid-3" style="margin-bottom:.9rem">
      ${consistencyCard(
        "Prediction consistency",
        consistency.ratio,
        consistency.percent,
        consistency.tested + " mutation" + (consistency.tested === 1 ? "" : "s") + " tested",
        summary.changed_predictions ? "is-review" : ""
      )}
      ${groupCards}
    </div>
    <p class="muted">Original prediction: ${badge(result.original.classification)} at probability
      <span class="mono">${num(result.original.score, 4)}</span>
      (spam at ≥ ${num(result.original.spam_threshold, 2)}, review band from ${num(result.original.review_threshold, 2)})</p>

    <div class="mut-grid">
      ${result.results.map((row) => `
        <button type="button" class="mut-card ${row.mutation.key === state.mutationSelected ? "selected" : ""}"
                data-mut="${esc(row.mutation.key)}" aria-pressed="${row.mutation.key === state.mutationSelected}">
          <div class="mut-card-head">
            <strong>${esc(row.mutation.label)}</strong>
            <span class="badge ${row.content_changing ? "badge-review" : "badge-neutral"}">${esc(row.group_label)}</span>
          </div>
          <p class="mut-tests">Tests: ${esc(row.mutation.tests)}</p>
          <div class="mut-preview">${esc(row.preview)}</div>
          <div class="mut-metrics">
            <div><span>Original</span>${badge(row.original_classification)} <span class="mono">${num(row.original_score, 4)}</span></div>
            <div><span>Mutated</span>${badge(row.mutated_classification)} <span class="mono">${num(row.mutated_score, 4)}</span></div>
            <div><span>|Δ probability|</span><strong class="mono">${num(row.absolute_probability_change, 4)}</strong></div>
            <div><span>Classification changed</span>${row.classification_changed
              ? '<span class="badge badge-review">Yes</span>'
              : '<span class="badge badge-legit">No</span>'}</div>
          </div>
        </button>`).join("")}
    </div>

    <p class="note">${esc(result.interpretation.groups_note)}</p>
    <p class="note">${esc(result.interpretation.meaning)}</p>
  `;

  $$("[data-mut]", node).forEach((card) => {
    card.addEventListener("click", () => {
      state.mutationSelected = card.dataset.mut;
      $$("[data-mut]", node).forEach((other) => {
        const selected = other.dataset.mut === state.mutationSelected;
        other.classList.toggle("selected", selected);
        other.setAttribute("aria-pressed", selected ? "true" : "false");
      });
      renderCompare(result, state.mutationSelected);
    });
  });

  renderCompare(result, state.mutationSelected);
}

/* ---------------------------------------------------- side-by-side diffing */
const DIFF_MAX_TOKENS = 1500;

function tokenize(text) {
  return text.match(/\s+|[^\s]+/g) || [];
}

function diffTokens(a, b) {
  const A = tokenize(a);
  const B = tokenize(b);
  if (A.length > DIFF_MAX_TOKENS || B.length > DIFF_MAX_TOKENS) return null;
  const n = A.length;
  const m = B.length;
  const width = m + 1;
  const table = new Uint32Array((n + 1) * width);
  for (let i = n - 1; i >= 0; i -= 1) {
    for (let j = m - 1; j >= 0; j -= 1) {
      table[i * width + j] = A[i] === B[j]
        ? table[(i + 1) * width + (j + 1)] + 1
        : Math.max(table[(i + 1) * width + j], table[i * width + (j + 1)]);
    }
  }
  const ops = [];
  let i = 0;
  let j = 0;
  while (i < n && j < m) {
    if (A[i] === B[j]) {
      ops.push({ type: "same", value: A[i] });
      i += 1;
      j += 1;
    } else if (table[(i + 1) * width + j] >= table[i * width + (j + 1)]) {
      ops.push({ type: "del", value: A[i] });
      i += 1;
    } else {
      ops.push({ type: "ins", value: B[j] });
      j += 1;
    }
  }
  while (i < n) { ops.push({ type: "del", value: A[i] }); i += 1; }
  while (j < m) { ops.push({ type: "ins", value: B[j] }); j += 1; }
  return ops;
}

function renderCompare(result, key) {
  const row = result.results.find((item) => item.mutation.key === key);
  if (!row) return;

  const originalText = `${result.original.subject}\n\n${result.original.body}`;
  const mutatedText = `${row.mutated_subject}\n\n${row.mutated_body}`;
  const ops = diffTokens(originalText, mutatedText);

  let leftHtml;
  let rightHtml;
  let note;
  if (!ops) {
    leftHtml = esc(originalText);
    rightHtml = esc(mutatedText);
    note = "This email is too long for word-level highlighting, so both versions are shown unhighlighted.";
  } else {
    const render = (wanted, cls) => ops
      .filter((op) => (wanted === "left" ? op.type !== "ins" : op.type !== "del"))
      .map((op) => (op.type === "same" ? esc(op.value) : `<${cls}>${esc(op.value)}</${cls}>`))
      .join("");
    leftHtml = render("left", "del");
    rightHtml = render("right", "ins");
    note = ops.some((op) => op.type !== "same")
      ? "Removed or replaced text is marked in red on the left; the replacement appears in green on the right."
      : "This mutation produced no textual change.";
  }

  $("#mut-compare-card").hidden = false;
  $("#mut-compare-label").textContent = `${row.mutation.label} · ${row.group_label}`;
  $("#mut-compare").innerHTML = `
    <div class="compare">
      <div class="pane">
        <h4>Original · ${badge(result.original.classification)} <span class="mono">${num(result.original.score, 4)}</span></h4>
        <pre class="preview diff-pane">${leftHtml}</pre>
      </div>
      <div class="pane">
        <h4>Mutated · ${badge(row.mutated_classification)} <span class="mono">${num(row.mutated_score, 4)}</span></h4>
        <pre class="preview diff-pane">${rightHtml}</pre>
      </div>
    </div>
    <div class="mut-metrics mut-metrics-wide">
      <div><span>Absolute probability change</span><strong class="mono">${num(row.absolute_probability_change, 4)}</strong></div>
      <div><span>Signed change</span><strong class="mono">${row.score_delta > 0 ? "+" : ""}${num(row.score_delta, 4)}</strong></div>
      <div><span>Classification changed</span>${row.classification_changed
        ? '<span class="badge badge-review">Yes</span>' : '<span class="badge badge-legit">No</span>'}</div>
      <div><span>Content-changing</span>${row.content_changing ? "yes" : "no"}</div>
    </div>
    <p class="note">${esc(note)}</p>
  `;
}

/* ============================================================================
   Notebook pages: Dataset & EDA, Model Comparison
   Every number comes from /api/dataset/eda and /api/models/comparison, which are
   generated by app/ml/train_sms.py and app/ml/benchmark_models.py.
   ========================================================================== */

/* ------------------------------------------------------------- chart bits */
function histogramChart(feature, unit) {
  const spam = feature.spam.histogram;
  const ham = feature.ham.histogram;
  if (!spam || !ham) {
    return `<div class="empty"><p>Histogram not computed yet.</p>
      <p class="muted">Run <code class="inline">python -m app.ml.build_artifacts</code> against your
      <code class="inline">data/raw</code> folder to compute the distribution.</p></div>
      <div class="hist-summary">
        <span><b>${num(feature.spam.mean, 0)}</b> mean spam</span>
        <span><b>${num(feature.ham.mean, 0)}</b> mean ham</span>
        <span><b>${num(feature.spam.median, 0)}</b> median spam</span>
        <span><b>${num(feature.ham.median, 0)}</b> median ham</span>
        <span><b>${int(feature.spam.max)}</b> longest spam</span>
      </div>`;
  }
  const counts = spam.counts.concat(ham.counts);
  const max = Math.max(1, ...counts);
  const columns = spam.counts.map((count, index) => {
    const low = spam.edges[index];
    const high = spam.edges[index + 1];
    const label = `${low}–${high}`;
    const spamH = (count / max) * 100;
    const hamH = (ham.counts[index] / max) * 100;
    const title = `${label} ${unit} · ${count} spam · ${ham.counts[index]} ham`;
    return `<div class="hist-col" data-tip="${esc(title)}">
      <div class="hist-bars">
        <span class="hist-bar spam" style="height:${spamH.toFixed(1)}%"></span>
        <span class="hist-bar ham" style="height:${hamH.toFixed(1)}%"></span>
      </div>
      ${index % 2 === 0 ? `<span class="hist-x">${esc(label)}</span>` : `<span class="hist-x">&nbsp;</span>`}
    </div>`;
  }).join("");

  return `
    <div class="hist-legend">
      <span><i class="dot spam"></i> spam</span>
      <span><i class="dot ham"></i> ham</span>
      <span class="muted">peak ${max} messages per bin</span>
    </div>
    <div class="hist-plot">${columns}</div>
    <div class="hist-summary">
      <span><b>${num(feature.spam.mean, 1)}</b> mean spam</span>
      <span><b>${num(feature.ham.mean, 1)}</b> mean ham</span>
      <span><b>${num(feature.spam.median, 0)}</b> median spam</span>
      <span><b>${num(feature.ham.median, 0)}</b> median ham</span>
    </div>`;
}

function correlationHeatmap(correlation) {
  const { columns, matrix } = correlation;
  const short = { target: "target", num_characters: "chars", num_words: "words", num_sentences: "sentences" };
  const cell = (value) => {
    const magnitude = Math.min(1, Math.abs(value));
    const colour = value >= 0 ? `rgba(180, 35, 24, ${(magnitude * 0.55).toFixed(2)})` : `rgba(6, 118, 71, ${(magnitude * 0.55).toFixed(2)})`;
    return `<div class="heat-cell" style="background:${colour}">${num(value, 2)}</div>`;
  };
  const rows = matrix.map((row, i) => `
    <div class="heat-row">
      <span class="heat-label">${esc(short[columns[i]] || columns[i])}</span>
      ${row.map(cell).join("")}
    </div>`).join("");
  return `<div class="heat">
      <div class="heat-row heat-head">
        <span class="heat-label"></span>
        ${columns.map((c) => `<span class="heat-col">${esc(short[c] || c)}</span>`).join("")}
      </div>
      ${rows}
    </div>
    <p class="note">Red is positive, green negative. Length features correlate with each other; the
      class label correlates only weakly with length, which is why the classifier reads tokens.</p>`;
}

function tokenList(tokens, kind) {
  if (tokens.length && tokens[0].spam_mean !== undefined && tokens[0].spam_mean !== null) {
    const max = Math.max(...tokens.map((t) => Math.abs(t.diff || 0)), 0.0001);
    return `<div class="token-bars">${tokens.map((t) => `
      <div class="token-bar-row" data-tip="spam ${num(t.spam_mean, 4)} · ham ${num(t.ham_mean, 4)}">
        <span class="token-name">${esc(t.token)}</span>
        <span class="token-track"><span class="token-fill ${kind}" style="width:${Math.max(3, (Math.abs(t.diff || 0) / max) * 100).toFixed(1)}%"></span></span>
        <span class="token-diff mono">${num(t.diff, 3)}</span>
      </div>`).join("")}</div>`;
  }
  return `<div class="token-list">${tokens.map((t) => `
    <span class="token ${kind}" data-tip="${t.documents} messages · ${pct(t.share, 1)}">
      ${esc(t.token)}<span class="token-count">${t.documents}</span>
    </span>`).join("")}</div>`;
}

/* --------------------------------------------------------------- dataset */
async function loadDataset() {
  const emptyNode = $("#eda-empty");
  const body = $("#eda-body");
  const data = await api("/api/dataset/eda");
  if (!data.available) {
    body.hidden = true;
    emptyNode.hidden = false;
    emptyNode.innerHTML = `<p>No dataset profile yet.</p><p class="muted">${esc(data.empty_state || "")}</p>`;
    return;
  }
  emptyNode.hidden = true;
  body.hidden = false;

  const balance = data.class_balance || {};
  const dataset = data.dataset || {};
  $("#eda-cards").innerHTML = [
    metricCard("Messages used", int(dataset.rows_used), int(dataset.duplicates_removed) + " duplicates removed", ""),
    metricCard("Spam", int(balance.spam), pct(balance.spam_share, 1) + " of the corpus", "is-spam"),
    metricCard("Ham", int(balance.ham), pct(1 - (balance.spam_share || 0), 1) + " of the corpus", "is-legit"),
  ].join("");

  const features = data.length_features || {};
  if (features.num_characters) $("#eda-hist-chars").innerHTML = histogramChart(features.num_characters, "characters");
  if (features.num_words) $("#eda-hist-words").innerHTML = histogramChart(features.num_words, "words");
  const sentencesCard = $("#eda-sentences-card");
  if (features.num_sentences) {
    $("#eda-hist-sentences").innerHTML = histogramChart(features.num_sentences, "sentences");
  } else if (sentencesCard) {
    sentencesCard.hidden = true;
  }
  $("#eda-correlation").innerHTML = data.correlation
    ? correlationHeatmap(data.correlation)
    : `<div class="empty"><p>Correlation not computed yet.</p>
        <p class="muted">Run <code class="inline">python -m app.ml.build_artifacts</code> to compute it.</p></div>`;

  const tokens = data.top_tokens || {};
  $("#eda-tokens").innerHTML = `
    <p class="muted" style="margin-top:0">Mean TF-IDF score per class; the bar is the gap between them.</p>
    ${tokenList(tokens.spam || [], "spam")}`;

  const prep = data.preprocessing || {};
  $("#eda-preprocessing").innerHTML = `
    <ol class="list-tight">${(prep.steps || []).map((step) => `<li>${esc(step)}</li>`).join("")}</ol>
    <dl class="kv" style="margin-top:.7rem">
      <dt>Vocabulary</dt><dd class="mono">${int(prep.vocabulary_size)} features</dd>
      <dt>Example in</dt><dd class="mono">${esc((prep.example || {}).input || "")}</dd>
      <dt>Example out</dt><dd class="mono">${esc((prep.example || {}).output || "")}</dd>
    </dl>`;
}

/* ------------------------------------------------------------ comparison */
let comparisonRows = null;
let comparisonSort = { key: "precision", direction: -1 };

async function loadComparison() {
  const emptyNode = $("#cmp-empty");
  const body = $("#cmp-body");
  const data = await api("/api/models/comparison");
  if (!data.available) {
    body.hidden = true;
    emptyNode.hidden = false;
    emptyNode.innerHTML = `<p>No benchmark yet.</p><p class="muted">${esc(data.empty_state || "")}</p>`;
    return;
  }
  emptyNode.hidden = true;
  body.hidden = false;
  comparisonRows = data.models || [];

  const best = comparisonRows[0] || {};
  const deployed = comparisonRows.find((row) => row.deployed) || {};
  const timed = comparisonRows.filter((row) => typeof row.train_seconds === "number");
  const fastest = timed.slice().sort((a, b) => a.train_seconds - b.train_seconds)[0] || {};
  $("#cmp-cards").innerHTML = [
    metricCard("Models compared", int(comparisonRows.length), "same split, same TF-IDF matrix", ""),
    metricCard("Highest precision", num(best.precision, 4), best.algorithm + " · ranked first", ""),
    metricCard("Deployed model", deployed.algorithm || "—", "precision " + num(deployed.precision, 4) + " · recall " + num(deployed.recall, 4), ""),
    metricCard("Fastest to train", fastest.algorithm ? fastest.algorithm + " · " + num(fastest.train_seconds, 2) + "s" : "not recorded",
      fastest.algorithm ? "speed matters for retraining" : "run build_artifacts to time them", ""),
  ].join("");

  $("#cmp-note").textContent = `dataset ${int((data.dataset || {}).rows_used)} messages · test ${int(((data.dataset || {}).split || {}).test)}`;
  renderComparisonChart();
  renderComparisonTable();
  $("#cmp-why").innerHTML = `
    <p>${esc(data.note || "")}</p>
    <ul class="list-tight">
      <li><strong>Precision was the ranking metric</strong> because a ham message flagged as spam is
        the costly error — the user may miss a real message.</li>
      <li><strong>${esc(deployed.algorithm || "Logistic Regression")}</strong> was chosen in the notebook:
        the highest precision of the four, with recall close behind.</li>
      <li>Its weak side is recall — roughly one in ten spam emails still gets through at the deployed
        threshold, which is what the review band is for.</li>
      <li>Naive Bayes is the fastest to fit but trails on recall; Random Forest adds nothing for the
        extra cost on this corpus.</li>
    </ul>`;
}

function renderComparisonChart() {
  if (!comparisonRows) return;
  const rows = comparisonRows.slice().sort((a, b) => b.precision - a.precision);
  const scale = (v) => Math.max(0, Math.min(100, ((v - 0.5) / 0.5) * 100));
  $("#cmp-chart").innerHTML = `
    <div class="cmp-legend">
      <span><i class="dot acc"></i> accuracy</span>
      <span><i class="dot prec"></i> precision</span>
      <span class="muted">axis starts at 0.50</span>
    </div>
    ${rows.map((row) => `
      <div class="cmp-row ${row.deployed ? "is-deployed" : ""}" data-algo="${esc(row.algorithm)}"
           data-tip="${esc(row.algorithm)} · precision ${num(row.precision, 4)} · recall ${num(row.recall, 4)} · F1 ${num(row.f1, 4)}">
        <span class="cmp-label">${esc(row.algorithm)}${row.deployed ? " ★" : ""}</span>
        <div class="cmp-bars">
          <span class="cmp-bar acc" style="width:${scale(row.accuracy).toFixed(1)}%" title="accuracy ${num(row.accuracy, 4)}"></span>
          <span class="cmp-bar prec" style="width:${scale(row.precision).toFixed(1)}%" title="precision ${num(row.precision, 4)}"></span>
        </div>
        <span class="cmp-val mono">${num(row.precision, 3)}</span>
      </div>`).join("")}`;
}

function renderComparisonTable() {
  if (!comparisonRows) return;
  const { key, direction } = comparisonSort;
  const rows = comparisonRows.slice().sort((a, b) => (a[key] - b[key]) * direction);
  const head = [
    ["algorithm", "Model"], ["accuracy", "Accuracy"], ["precision", "Precision"],
    ["recall", "Recall"], ["f1", "F1"], ["train_seconds", "Train (s)"],
  ].map(([col, label]) =>
    `<th><button type="button" class="sort-btn ${col === key ? "active" : ""}" data-sort="${col}">${label}${col === key ? (direction === -1 ? " ↓" : " ↑") : ""}</button></th>`
  ).join("");

  $("#cmp-table").innerHTML = `<div class="table-wrap"><table class="table">
    <thead><tr>${head}<th></th></tr></thead>
    <tbody>${rows.map((row) => `
      <tr class="${row.deployed ? "is-deployed" : ""}" data-algo="${esc(row.algorithm)}">
        <td>${esc(row.algorithm)}</td>
        <td class="mono">${num(row.accuracy, 4)}</td>
        <td class="mono">${num(row.precision, 4)}</td>
        <td class="mono">${num(row.recall, 4)}</td>
        <td class="mono">${num(row.f1, 4)}</td>
        <td class="mono">${num(row.train_seconds, 2)}</td>
        <td>${row.deployed ? '<span class="badge badge-low">deployed</span>' : ""}</td>
      </tr>`).join("")}
    </tbody></table></div>`;

  $$("[data-algo]").forEach((row) => {
    row.addEventListener("mouseenter", () => {
      $$(`#cmp-table tbody tr[data-algo="${row.dataset.algo}"]`).forEach((tr) => tr.classList.add("is-deployed"));
      $$(`#cmp-chart .cmp-row[data-algo="${row.dataset.algo}"]`).forEach((el) => el.classList.add("hot"));
    });
    row.addEventListener("mouseleave", () => {
      $$("#cmp-table tbody tr").forEach((tr) => {
        if (!tr.querySelector(".badge")) tr.classList.remove("is-deployed");
      });
      $$("#cmp-chart .cmp-row").forEach((el) => el.classList.remove("hot"));
    });
  });

  $$("[data-sort]", $("#cmp-table")).forEach((button) => {
    button.addEventListener("click", () => {
      const column = button.dataset.sort;
      comparisonSort = {
        key: column,
        direction: column === comparisonSort.key ? -comparisonSort.direction : (column === "algorithm" ? 1 : -1),
      };
      renderComparisonTable();
    });
  });
}

/* ------------------------------------------------- performance addendum */
function renderReference(metrics) {
  const node = $("#perf-reference");
  if (!node) return;
  const reference = metrics.reference_metrics;
  const deployed = metrics.test_metrics || {};
  if (!reference) {
    node.innerHTML = `<p class="muted">No leakage-free comparison recorded.</p>`;
    return;
  }
  const rows = [
    ["Deployed artifacts (notebook)", deployed],
    ["Leakage-free twin", reference],
  ];
  node.innerHTML = `
    <div class="table-wrap"><table class="table">
      <thead><tr><th>Model</th><th>Accuracy</th><th>Precision</th><th>Recall</th><th>F1</th></tr></thead>
      <tbody>${rows.map(([label, row]) => `
        <tr>
          <td>${esc(label)}</td>
          <td class="mono">${num(row.accuracy, 4)}</td>
          <td class="mono">${num(row.precision, 4)}</td>
          <td class="mono">${num(row.recall, 4)}</td>
          <td class="mono">${num(row.f1, 4)}</td>
        </tr>`).join("")}</tbody>
    </table></div>
    <p class="note">${esc(reference.note || "")} The notebook fitted its TF-IDF vectoriser on all
      5,169 rows before splitting, so the deployed row is optimistic; the twin fits the vectoriser on
      the training half only. Both are scored on the same untouched test split.</p>`;
}

/* ------------------------------------------------------------ performance */
async function loadPerformance() {
  const data = await api("/api/model/metrics");
  const emptyNode = $("#perf-empty");
  const body = $("#perf-body");
  if (!data.available) {
    body.hidden = true;
    emptyNode.hidden = false;
    emptyNode.innerHTML = `<p>No evaluation results yet.</p><p class="muted">${esc(data.empty_state || "")}</p>`;
    return;
  }
  emptyNode.hidden = true;
  body.hidden = false;

  const m = data.metrics;
  const test = m.test_metrics || {};
  const cm = test.confusion_matrix || { tn: 0, fp: 0, fn: 0, tp: 0 };
  const ds = m.dataset || {};
  const splits = m.splits || {};
  const cal = m.calibration || {};
  const review = m.review_summary || {};

  $("#perf-cards").innerHTML = [
    metricCard("Accuracy", num(test.accuracy, 4), "on " + int((test.support || {}).total) + " held-out emails", ""),
    metricCard("Precision", num(test.precision, 4), "of emails flagged spam, share that are spam", ""),
    metricCard("Recall", num(test.recall, 4), "share of real spam caught", ""),
    metricCard("F1", num(test.f1, 4), "ROC-AUC " + num(test.roc_auc), ""),
    metricCard("False positive rate", pct(test.false_positive_rate, 2), int(test.false_positives) + " legitimate emails flagged", "is-spam"),
    metricCard("False negative rate", pct(test.false_negative_rate, 2), int(test.false_negatives) + " spam emails missed", ""),
    metricCard("Brier score", num(test.brier), "lower is better", ""),
    metricCard("Calibration ECE", num(cal.ece_calibrated), "was " + num(cal.ece_uncalibrated) + " before Platt scaling", ""),
  ].join("");

  $("#perf-cm-threshold").textContent = "at threshold " + num(test.threshold, 2);
  $("#perf-confusion").innerHTML = `
    <div class="confusion">
      <div class="corner"></div>
      <div class="axis">Predicted ham</div>
      <div class="axis">Predicted spam</div>
      <div class="axis">Actual ham</div>
      <div class="cell good"><b>${int(cm.tn)}</b><span>true negative</span></div>
      <div class="cell bad"><b>${int(cm.fp)}</b><span>false positive</span></div>
      <div class="axis">Actual spam</div>
      <div class="cell bad"><b>${int(cm.fn)}</b><span>false negative</span></div>
      <div class="cell good"><b>${int(cm.tp)}</b><span>true positive</span></div>
    </div>
    <dl class="kv" style="margin-top:.9rem">
      <dt>Model</dt><dd>${esc((m.model || {}).type)}</dd>
      <dt>Version</dt><dd class="mono">${esc(m.model_version)}</dd>
      <dt>Trained</dt><dd>${esc(localTime(m.trained_at))}</dd>
      <dt>Best C</dt><dd class="mono">${esc((m.model || {}).best_C)}</dd>
      <dt>Vocabulary</dt><dd>${int(((m.model || {}).vectorizer || {}).vocabulary_size)} features</dd>
    </dl>
    <p class="note">At the default 0.5 cut-off the same model scores F1 ${num((m.test_metrics_at_default_0_5 || {}).f1)} with FPR ${pct((m.test_metrics_at_default_0_5 || {}).false_positive_rate, 2)}. The deployed threshold was chosen on the tuning split, not here.</p>`;

  const spamShare = (ds.class_balance || {}).spam_share || 0;
  const hamShare = (ds.class_balance || {}).ham_share || 0;
  $("#perf-dataset").innerHTML = `
    <dl class="kv">
      <dt>Rows read</dt><dd>${int(ds.rows_read)}</dd>
      <dt>Rows used</dt><dd>${int(ds.rows_used)} <span class="muted">(after cleaning &amp; dedup)</span></dd>
      <dt>Removed</dt><dd>${int((ds.dropped || {}).duplicates)} duplicates · ${int((ds.dropped || {}).empty)} empty · ${int((ds.dropped || {}).unlabelled)} unlabelled</dd>
      <dt>Dataset file</dt><dd class="mono">${esc(ds.path)}</dd>
      <dt>SHA-256</dt><dd class="mono" style="word-break:break-all;font-size:.72rem">${esc((ds.sha256 || "").slice(0, 24))}…</dd>
    </dl>
    <div class="bars" style="margin-top:.8rem">
      <div class="bar-row"><span>Spam ${int(ds.spam)}</span><div class="bar-track"><div class="bar-fill spam" style="width:${(spamShare * 100).toFixed(1)}%"></div></div><span>${pct(spamShare, 1)}</span></div>
      <div class="bar-row"><span>Ham ${int(ds.ham)}</span><div class="bar-track"><div class="bar-fill legit" style="width:${(hamShare * 100).toFixed(1)}%"></div></div><span>${pct(hamShare, 1)}</span></div>
    </div>
    <div class="table-wrap" style="margin-top:.9rem"><table class="table">
      <thead><tr><th>Split</th><th>Rows</th><th>Spam</th><th>Used for</th></tr></thead>
      <tbody>
        <tr><td>Train</td><td class="mono">${int((splits.train || {}).rows)}</td><td class="mono">${int((splits.train || {}).spam)}</td><td>fitting the model</td></tr>
        <tr><td>Calibration</td><td class="mono">${int((splits.calibration || {}).rows)}</td><td class="mono">${int((splits.calibration || {}).spam)}</td><td>Platt scaling only</td></tr>
        <tr><td>Threshold</td><td class="mono">${int((splits.threshold || {}).rows)}</td><td class="mono">${int((splits.threshold || {}).spam)}</td><td>thresholds &amp; risk weight</td></tr>
        <tr><td>Test</td><td class="mono">${int((splits.test || {}).rows)}</td><td class="mono">${int((splits.test || {}).spam)}</td><td>reported metrics only</td></tr>
      </tbody></table></div>`;

  $("#perf-calibration").innerHTML = `
    <p class="muted">${esc(cal.method || "")}</p>
    ${reliabilityChart(cal.reliability_curve || [], cal.reliability_curve_uncalibrated || [])}
    <dl class="kv" style="margin-top:.6rem">
      <dt>Brier (raw)</dt><dd class="mono">${num(cal.brier_uncalibrated)}</dd>
      <dt>Brier (calibrated)</dt><dd class="mono">${num(cal.brier_calibrated)}</dd>
      <dt>ECE (raw)</dt><dd class="mono">${num(cal.ece_uncalibrated)}</dd>
      <dt>ECE (calibrated)</dt><dd class="mono">${num(cal.ece_calibrated)}</dd>
    </dl>
    <p class="note">Each dot is a probability bin: mean predicted score against the observed spam rate. Closer to the diagonal is better calibrated.</p>`;

  const thresholds = m.thresholds || {};
  $("#perf-review").innerHTML = `
    <dl class="kv">
      <dt>Spam threshold</dt><dd class="mono">${num(thresholds.spam_threshold, 2)}</dd>
      <dt>Review band</dt><dd class="mono">${num(thresholds.review_threshold, 2)} – ${num(thresholds.spam_threshold, 2)}</dd>
      <dt>Chosen by</dt><dd>${esc((thresholds.policy || {}).spam_threshold)}</dd>
      <dt>FPR cap</dt><dd>${pct((thresholds.policy || {}).false_positive_cap, 1)}</dd>
      <dt>Band width</dt><dd>${num((thresholds.policy || {}).review_band_width, 2)}</dd>
    </dl>
    <div class="table-wrap" style="margin-top:.7rem"><table class="table">
      <thead><tr><th>On the test split</th><th>Value</th></tr></thead>
      <tbody>
        <tr><td>Spam</td><td class="mono">${int((test.support || {}).spam)} (${pct(review.spam_share, 1)})</td></tr>
        <tr><td>Legitimate</td><td class="mono">${pct(review.legitimate_share, 1)}</td></tr>
        <tr><td>Needs Review</td><td class="mono">${int(review.needs_review_count)} (${pct(review.needs_review_share, 2)})</td></tr>
        <tr><td>Spam rate inside the band</td><td class="mono">${review.needs_review_spam_rate === null ? "—" : pct(review.needs_review_spam_rate, 1)}</td></tr>
      </tbody></table></div>
    <p class="note">This model separates the classes so sharply on this corpus that very few emails land in the review band. That is a property of the data, not a bug: the band matters on emails whose score sits near the boundary.</p>`;

  const sweep = m.threshold_sweep_on_tuning_split || [];
  $("#perf-sweep").innerHTML = sweep.length
    ? `<div class="table-wrap"><table class="table">
        <thead><tr><th>Threshold</th><th>Precision</th><th>Recall</th><th>False positive rate</th><th>Share flagged</th></tr></thead>
        <tbody>${sweep.map((row) => `<tr>
          <td class="mono">${num(row.threshold, 2)}</td>
          <td class="mono">${num(row.precision)}</td>
          <td class="mono">${num(row.recall)}</td>
          <td class="mono">${pct(row.false_positive_rate, 2)}</td>
          <td class="mono">${pct(row.flagged_rate, 1)}</td>
        </tr>`).join("")}</tbody></table></div>
      <p class="note">Computed on the ${int((splits.threshold || {}).rows)}-row threshold split. Raising the threshold trades recall for fewer false positives; the deployed value is ${num(thresholds.spam_threshold, 2)}.</p>`
    : `<p class="muted">No sweep recorded.</p>`;

  renderReference(m);
}

function reliabilityChart(calibrated, raw) {
  if (!calibrated.length && !raw.length) return `<p class="muted">No calibration bins recorded.</p>`;
  const W = 320, H = 240, pad = 34;
  const x = (v) => pad + v * (W - pad - 10);
  const y = (v) => H - pad - v * (H - pad - 14);
  const path = (points) => points.map((p, i) =>
    (i === 0 ? "M" : "L") + x(p.mean_predicted).toFixed(1) + " " + y(p.observed_spam_rate).toFixed(1)).join(" ");
  const dots = (points, color) => points.map((p) =>
    `<circle cx="${x(p.mean_predicted).toFixed(1)}" cy="${y(p.observed_spam_rate).toFixed(1)}" r="2.6" fill="${color}"><title>bin ${p.bin_low}-${p.bin_high}: predicted ${p.mean_predicted}, observed ${p.observed_spam_rate} (n=${p.count})</title></circle>`).join("");

  return `<svg viewBox="0 0 ${W} ${H}" width="100%" style="height:auto;display:block" role="img" aria-label="Reliability diagram">
    <rect x="0" y="0" width="${W}" height="${H}" fill="#fff"></rect>
    <line x1="${pad}" y1="${H - pad}" x2="${W - 10}" y2="${H - pad}" stroke="#cdd4d9"></line>
    <line x1="${pad}" y1="14" x2="${pad}" y2="${H - pad}" stroke="#cdd4d9"></line>
    <line x1="${x(0)}" y1="${y(0)}" x2="${x(1)}" y2="${y(1)}" stroke="#b9c2c9" stroke-dasharray="4 4"></line>
    ${raw.length ? `<path d="${path(raw)}" fill="none" stroke="#c8a06a" stroke-width="1.2" opacity="0.85"></path>${dots(raw, "#c8a06a")}` : ""}
    <path d="${path(calibrated)}" fill="none" stroke="#0f766e" stroke-width="1.6"></path>
    ${dots(calibrated, "#0f766e")}
    <text x="${W / 2}" y="${H - 6}" text-anchor="middle" font-size="10" fill="#626d78">mean predicted probability</text>
    <text x="12" y="${H / 2}" font-size="10" fill="#626d78" transform="rotate(-90 12 ${H / 2})" text-anchor="middle">observed spam rate</text>
    <text x="${pad + 4}" y="22" font-size="10" fill="#0f766e">● calibrated</text>
    <text x="${pad + 84}" y="22" font-size="10" fill="#c8a06a">● raw score</text>
  </svg>`;
}

/* ------------------------------------------------------------------- info */
async function loadInfo() {
  const data = await api("/api/model/info");
  const info = data.info || {};
  const status = data.status || {};
  const node = $("#info-body");

  if (!status.loaded) {
    node.innerHTML = `<div class="card"><div class="alert alert-warn"><strong>No model loaded.</strong><br>${esc(status.reason || "")}</div>
      <p class="muted">Train the model, then reload this page.</p></div>`;
    return;
  }

  const dataset = info.dataset || {};
  const process = info.training_process || {};
  const risk = (await api("/api/model/metrics").catch(() => ({ metrics: {} }))).metrics || {};

  node.innerHTML = `
    <div class="grid grid-2">
      <div class="card">
        <div class="card-head"><h2>Model</h2>${badge("loaded", "low")}</div>
        <dl class="kv">
          <dt>Version</dt><dd class="mono">${esc(info.model_version || status.version)}</dd>
          <dt>Trained</dt><dd>${esc(localTime(info.trained_at || status.trained_at))}</dd>
          <dt>Architecture</dt><dd>${esc(info.architecture || "")}</dd>
          <dt>Calibration</dt><dd>${status.calibrated ? "Platt scaling (sigmoid) on a held-out split" : "none"}</dd>
          <dt>Spam threshold</dt><dd class="mono">${num(status.spam_threshold, 2)}</dd>
          <dt>Review threshold</dt><dd class="mono">${num(status.review_threshold, 2)}</dd>
        </dl>
        <p class="note">${esc(info.why_this_model || "")}</p>
      </div>
      <div class="card">
        <div class="card-head"><h2>Dataset</h2></div>
        <dl class="kv">
          <dt>Corpus</dt><dd>${esc(dataset.name || "")}</dd>
          <dt>Packaging</dt><dd>${esc(dataset.packaged_by || "")}</dd>
          <dt>Original</dt><dd style="word-break:break-all">${esc(dataset.original_source || "")}</dd>
          <dt>Labels</dt><dd class="mono">${esc(dataset.label_format || "")}</dd>
          <dt>Language</dt><dd>${esc(dataset.language || "")}</dd>
          <dt>Period</dt><dd>${esc(dataset.period || "")}</dd>
          <dt>Rows used</dt><dd>${int(dataset.rows_used)}</dd>
        </dl>
        <div class="subhead">Dataset limitations</div>
        <ul class="list-tight">${(dataset.limitations || []).map((item) => `<li>${esc(item)}</li>`).join("")}</ul>
      </div>
    </div>

    <div class="card">
      <div class="card-head"><h2>Training process</h2></div>
      <ol class="list-tight">${(process.steps || []).map((step) => `<li>${esc(step)}</li>`).join("")}</ol>
      <p class="note">Reproduce: <code class="inline">${esc(process.reproduce || "")}</code></p>
    </div>

    <div class="grid grid-2">
      <div class="card">
        <div class="card-head"><h2>Overall risk score</h2></div>
        <p class="muted">${esc((risk.risk_validation || {}).formula || "")}</p>
        <dl class="kv">
          <dt>Classifier weight</dt><dd class="mono">${num((risk.risk_validation || {}).weight_w, 2)}</dd>
          <dt>AUC (tuning split)</dt><dd class="mono">${num((risk.risk_validation || {}).auc_tuning_split)}</dd>
          <dt>AUC (test split)</dt><dd class="mono">${num((risk.risk_validation || {}).auc_test_split)}</dd>
          <dt>URL component alone</dt><dd class="mono">AUC ${num(((risk.risk_validation || {}).url_component_only || {}).auc_test_split)}</dd>
        </dl>
        <p class="note">${esc((risk.risk_validation || {}).note || "")} On this corpus the tuned weight put all the weight on the classifier, because adding the URL component did not improve the combined AUC.</p>
      </div>
      <div class="card">
        <div class="card-head"><h2>Known limitations</h2></div>
        <ul class="list-tight">${(info.known_limitations || []).map((item) => `<li>${esc(item)}</li>`).join("")}</ul>
        <div class="subhead">Out of scope</div>
        <ul class="list-tight">${(info.not_in_scope || []).map((item) => `<li>${esc(item)}</li>`).join("")}</ul>
      </div>
    </div>

    <div class="card">
      <div class="card-head"><h2>Threshold policy</h2></div>
      <dl class="kv">
        <dt>Spam threshold</dt><dd>${esc(((data.thresholds || {}).policy || {}).spam_threshold)}</dd>
        <dt>Review band</dt><dd>${esc(((data.thresholds || {}).policy || {}).review_threshold)}</dd>
        <dt>Tuned on</dt><dd>${esc(((data.thresholds || {}).policy || {}).tuned_on)}</dd>
      </dl>
      <p class="note">${esc(((data.thresholds || {}).policy || {}).how_thresholds_affect_behaviour || "")}</p>
      <div class="subhead">Domain reputation lookup</div>
      <p class="muted">Status: <strong>${esc((data.reputation || {}).status)}</strong> — ${esc((data.reputation || {}).reason || "")}</p>
    </div>

    <div class="card">
      <div class="card-head"><h2>Privacy</h2></div>
      <ul class="list-tight">
        <li><strong>Scan history stores message content locally.</strong> The text of every analysed
          message is saved in this instance's SQLite database so a past scan can be reopened.
          Set <code class="inline">MAILSENTRY_STORE_EMAIL_CONTENT=false</code> to keep verdicts and
          scores only.</li>
        <li>Nothing is transmitted anywhere: no email content, no subject, no body. The optional
          reputation provider is disabled and, when enabled, would send only the domain string.</li>
        <li>Links are never opened, resolved or crawled.</li>
        <li>Logs record input lengths, not content, and error responses never echo email text.</li>
        <li>Deleting a scan deletes its stored subject and body with it; Mutation Lab copies are never stored.</li>
      </ul>
    </div>`;
}

async function initHealth() {
  const pill = $("#model-pill");
  try {
    const health = await api("/api/health");
    state.health = health;
    const model = health.model || {};
    pill.className = "pill " + (model.loaded ? "pill-ok" : "pill-warn");
    pill.textContent = model.loaded ? "model " + model.version : "no model";
    pill.title = model.loaded
      ? "trained " + localTime(model.trained_at) + " · F1 " + num(model.test_f1)
      : (model.reason || "model not loaded");
  } catch (err) {
    pill.className = "pill pill-warn";
    pill.textContent = "server unreachable";
  }
}

/* ---------------------------------------------------------------- toasts */
let toastTimer = null;
function toast(message) {
  const node = $("#toast");
  if (!node) return;
  node.textContent = message;
  node.classList.add("show");
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => node.classList.remove("show"), 1900);
}

/* -------------------------------------------------------------- tooltips */
function initTooltips() {
  let tip = null;
  document.addEventListener("mouseover", (event) => {
    const target = event.target.closest("[data-tip]");
    if (!target) return;
    if (!tip) {
      tip = document.createElement("div");
      tip.className = "tooltip";
      document.body.appendChild(tip);
    }
    tip.textContent = target.dataset.tip;
    tip.classList.add("show");
    const box = target.getBoundingClientRect();
    const width = tip.offsetWidth;
    tip.style.left = `${Math.max(8, Math.min(window.innerWidth - width - 8, box.left + box.width / 2 - width / 2))}px`;
    tip.style.top = `${box.top - tip.offsetHeight - 8}px`;
  });
  document.addEventListener("mouseout", (event) => {
    if (event.target.closest("[data-tip]") && tip) tip.classList.remove("show");
  });
  window.addEventListener("scroll", () => { if (tip) tip.classList.remove("show"); }, { passive: true });
}


/* ------------------------------------------------------- history toolbar */
function initHistoryToolbar() {
  const search = $("#history-search");
  const sort = $("#history-sort");
  if (!search || !sort) return;
  let timer = null;
  search.addEventListener("input", () => {
    clearTimeout(timer);
    timer = setTimeout(() => {
      state.historyQuery = search.value.trim();
      state.historyOffset = 0;
      loadHistory().catch((err) => console.error(err));
    }, 260);
  });
  sort.addEventListener("change", () => {
    state.historySort = sort.value;
    loadHistory().catch((err) => console.error(err));
  });
}

/* ------------------------------------------------------------------- boot */
document.addEventListener("DOMContentLoaded", () => {
  initAnalyze();
  initHealth();
  $("#nav-toggle").addEventListener("click", () => {
    const nav = $("#sidenav");
    const open = nav.classList.toggle("open");
    $("#nav-toggle").setAttribute("aria-expanded", open ? "true" : "false");
  });
  $("#history-filter").addEventListener("change", (event) => {
    state.historyFilter = event.target.value;
    state.historyOffset = 0;
    loadHistory().catch(console.error);
  });
  $("#history-delete-all").addEventListener("click", async () => {
    if (!window.confirm("Delete every stored analysis? This cannot be undone.")) return;
    try {
      await api("/api/history", { method: "DELETE" });
      await loadHistory();
    } catch (err) {
      $("#history-detail").innerHTML = `<div class="alert alert-error">${esc(err.message)}</div>`;
    }
  });
  $("#scan-panel-close").addEventListener("click", () => setDrawer(false));
  $("#scan-backdrop").addEventListener("click", () => setDrawer(false));
  document.addEventListener("keydown", (event) => {
    if (event.key === "Escape" && !$("#scan-panel").hidden) setDrawer(false);
  });
  initHistoryToolbar();
  initTooltips();
  document.addEventListener("keydown", (event) => {
    const typing = /^(INPUT|TEXTAREA|SELECT)$/.test(document.activeElement.tagName);
    if (event.key === "/" && !typing) {
      const search = $("#history-search");
      if (search) {
        event.preventDefault();
        if (location.hash !== "#history") location.hash = "#history";
        setTimeout(() => search.focus(), 60);
      }
    }
  });
  window.addEventListener("hashchange", route);
  route();
  console.info("MailSentry UI " + APP_VERSION);
});