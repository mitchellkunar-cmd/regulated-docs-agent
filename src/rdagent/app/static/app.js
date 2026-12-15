"use strict";
// The demo's only script. All data is rendered with textContent (never innerHTML): passages, answers
// and labels are untrusted text.

const S = { info: null, collections: [], questions: [], loaded: {}, args: {} };

function el(tag, attrs, ...kids) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v === null || v === undefined || v === false) continue;
    if (k === "class") e.className = v;
    else if (k === "text") e.textContent = v;
    else if (k.startsWith("on")) e.addEventListener(k.slice(2), v);
    else e.setAttribute(k, v === true ? "" : v);
  }
  for (const kid of kids.flat()) {
    if (kid === null || kid === undefined || kid === false) continue;
    e.append(kid instanceof Node ? kid : document.createTextNode(String(kid)));
  }
  return e;
}

async function api(path, opts = {}) {
  const r = await fetch(path, opts);
  const ct = r.headers.get("Content-Type") || "";
  const data = ct.includes("json") ? await r.json() : await r.text();
  if (!r.ok) throw new Error((data && data.error) || r.statusText);
  return data;
}
const post = (path, obj) => api(path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(obj) });

const fmt = {
  usd: (x) => (x === null || x === undefined ? "—" : "$" + Number(x).toFixed(x < 0.01 ? 5 : 4)),
  s: (x) => (x === null || x === undefined ? "—" : x < 0.1 ? (1000 * x).toFixed(1) + " ms" : Number(x).toFixed(1) + " s"),
  ms: (x) => (x === null || x === undefined ? "" : x >= 1000 ? (x / 1000).toFixed(1) + " s" : Math.round(x) + " ms"),
  pct: (x) => (x === null || x === undefined ? "—" : (100 * x).toFixed(1) + "%"),
  num: (x, d = 3) => (x === null || x === undefined ? "—" : Number(x).toFixed(d)),
  frac: (a, b) => `${a ?? "—"}/${b ?? "—"}`,
};

function busy(target, text = "Loading…") { target.replaceChildren(el("p", { class: "muted" }, text)); }
function fail(target, err) { target.replaceChildren(el("p", { class: "err" }, String(err.message || err))); }

// ---------- shared renderers ----------

const OUTCOMES = {
  supported: ["Supported", "b-ok"], answered: ["Answered", "b-ok"],
  supported_with_limitations: ["Supported, with limits", "b-warn"],
  insufficient_evidence: ["Declined: insufficient evidence", "b-warn"],
  clarification_required: ["Clarification needed", "b-warn"],
  conflicting_evidence: ["Sources conflict", "b-warn"],
  unreliable_extraction: ["Declined: unreliable source text", "b-bad"],
  declined: ["Declined", "b-warn"],
};
function outcomeBadge(v) {
  const key = v.outcome || (v.abstained ? "declined" : "answered");
  const [label, cls] = OUTCOMES[key] || [key, "b-mute"];
  return el("span", { class: "badge " + cls }, label);
}
function configBadge(v) {
  if (v.config === "A") return el("span", { class: "badge b-def" }, "A · default");
  if (v.config === "E") return el("span", { class: "badge b-exp" }, "E · experimental");
  return el("span", { class: "badge b-mute" }, "Local · deterministic, no model");
}
function sourceBadge(v) {
  if (v.source === "recorded") return el("span", { class: "badge b-mute" }, v.replayed ? `Recorded replay · run ${v.repeat + 1}` : `Recorded ${v.mode} run · ${v.repeat + 1}`);
  if (v.source === "live") return el("span", { class: "badge b-warn" }, "Live model call");
  return el("span", { class: "badge b-mute" }, "Computed now, locally");
}

function docMeta(p) {
  const d = p.document || {};
  const items = [
    ["Document", d.title], ["Type", d.doc_type], ["Jurisdiction", d.jurisdiction], ["Version", d.version],
    ["Effective", d.effective_from], ["Section", `${p.section || ""}${p.section_title ? " · " + p.section_title : ""}`],
    ["Passage id", p.passage_id], ["Source hash", d.source_sha256 ? d.source_sha256.slice(0, 16) + "…" : null],
  ];
  const dl = el("dl", { class: "kv" });
  for (const [k, v] of items) if (v) dl.append(el("dt", {}, k), el("dd", {}, v));
  if (d.source_url) dl.append(el("dt", {}, "Source"), el("dd", {}, el("a", { href: d.source_url, target: "_blank", rel: "noopener noreferrer" }, d.source_url)));
  return dl;
}
function passageBlock(p, opts = {}) {
  if (p.missing) return el("details", {}, el("summary", {}, `${p.passage_id} (not in the corpus)`));
  const title = (p.document && p.document.title) || p.doc_id;
  const summary = el("summary", {}, opts.rank ? `${opts.rank}. ` : "", el("span", { class: "mono" }, p.passage_id), " · ", title,
    p.synthetic ? el("span", { class: "badge b-warn" }, "synthetic document") : null,
    opts.cited ? el("span", { class: "badge b-ok" }, "cited") : null);
  return el("details", { open: opts.open || null, "data-pid": p.passage_id }, summary, docMeta(p), el("div", { class: "passage" }, p.text));
}
function lazyPassage(pid) {
  const d = el("details", { "data-pid": pid }, el("summary", {}, el("span", { class: "mono" }, pid)));
  d.addEventListener("toggle", async () => {
    if (!d.open || d.dataset.loaded) return;
    d.dataset.loaded = "1";
    try {
      const p = await api("/api/passage?id=" + encodeURIComponent(pid));
      d.replaceWith(passageBlock(p, { open: true }));
    } catch (e) { d.append(el("p", { class: "err" }, e.message)); }
  });
  return d;
}

function renderValue(v) {
  if (v === null || v === undefined || v === "") return el("span", { class: "muted" }, "—");
  if (typeof v === "boolean") return v ? "yes" : "no";
  if (Array.isArray(v)) {
    if (!v.length) return el("span", { class: "muted" }, "none");
    if (v.every((x) => x === null || typeof x !== "object")) return el("span", {}, v.join(", "));
    const keys = [...new Set(v.flatMap((x) => Object.keys(x || {})))];
    return el("div", { class: "scroll" }, el("table", {}, el("thead", {}, el("tr", {}, keys.map((k) => el("th", {}, k.replaceAll("_", " "))))),
      el("tbody", {}, v.map((row) => el("tr", {}, keys.map((k) => el("td", {}, renderValue(row ? row[k] : null))))))));
  }
  if (typeof v === "object") return renderDetails(v);
  return String(v);
}
function renderDetails(obj) {
  const dl = el("dl", { class: "kv" });
  for (const [k, v] of Object.entries(obj || {})) dl.append(el("dt", {}, k.replaceAll("_", " ")), el("dd", {}, renderValue(v)));
  return dl;
}
function renderTrace(steps) {
  return el("ol", { class: "trace" }, steps.map((st) => {
    const meta = [fmt.ms(st.duration_ms), st.model_calls ? `${st.model_calls} model call${st.model_calls > 1 ? "s" : ""}` : "",
      st.cost_usd ? fmt.usd(st.cost_usd) : ""].filter(Boolean).join(" · ");
    const cls = st.kind === "final" ? (st.title === "Abstention" ? "abstain" : "final") : "";
    return el("li", { class: cls }, el("details", {}, el("summary", {}, el("b", {}, st.title), meta ? el("span", { class: "muted small" }, "  " + meta) : null),
      renderDetails(st.details)));
  }));
}

function renderAnswer(v, opts = {}) {
  const card = el("div", { class: "card " + (v.config === "E" ? "exp" : v.config === "A" ? "def" : "") });
  card.append(el("div", { class: "row" }, configBadge(v), sourceBadge(v), outcomeBadge(v),
    v.scores && "answer_correct" in v.scores ? el("span", { class: "badge b-mute", title: "Strict lexical scorer v1, development data" },
      `Scorer v1: ${v.scores.answer_correct ? "correct" : "incorrect"}`) : null));
  if (v.description) card.append(el("p", { class: "muted small" }, v.description));
  if (!opts.noQuestion && v.question) card.append(el("p", {}, el("b", {}, "Question: "), v.question));
  card.append(el("div", { class: "answer" }, v.text || "(no answer text)"));
  if (v.error) card.append(el("p", { class: "err" }, v.error));
  const cited = el("div");
  const openPassage = (pid) => {
    const d = cited.querySelector(`details[data-pid="${CSS.escape(pid)}"]`);
    if (d) { d.open = true; d.scrollIntoView({ behavior: "smooth", block: "nearest" }); }
  };
  if (v.claims && v.claims.length) {
    card.append(el("h3", {}, "Verified claims"), el("ol", { class: "claims" }, v.claims.map((c) => el("li", {},
      c.statement || c.text, " ", c.citations.map((pid) => el("span", { class: "chip", role: "button", tabindex: "0", onclick: () => openPassage(pid) }, pid)),
      c.repaired_from ? el("div", { class: "muted small" }, "Repaired from: " + c.repaired_from) : null))));
  }
  if (v.citations && v.citations.length) {
    card.append(el("h3", {}, `Cited passages (${v.citations.length})`));
    v.citations.forEach((p) => cited.append(passageBlock(p)));
    card.append(cited);
  }
  const m = v.metrics || {};
  card.append(el("div", { class: "metrics" },
    el("span", {}, "Latency ", el("b", {}, fmt.s(m.latency_s))), el("span", {}, "Model calls ", el("b", {}, m.model_calls ?? "—")),
    el("span", {}, "Cost ", el("b", {}, fmt.usd(m.cost_usd))), el("span", {}, "Tokens ", el("b", {}, `${m.input_tokens ?? "—"} in / ${m.output_tokens ?? "—"} out`))));
  if (v.replayed) card.append(el("p", { class: "muted small" }, "Replay: generation cost and latency are the recorded run's; no new generation call was made unless a follow-up search fired."));
  const citedIds = new Set((v.citations || []).map((p) => p.passage_id));
  if (v.retrieved && v.retrieved.length && !opts.compact) {
    card.append(el("details", {}, el("summary", {}, `Retrieved passages (${v.retrieved.length}), best first`),
      v.retrieved.map((p) => passageBlock(p, { rank: p.rank, cited: citedIds.has(p.passage_id) }))));
  }
  card.append(el("details", { open: opts.openTrace || null }, el("summary", {}, el("b", {}, "Execution trace")), renderTrace(v.trace || [])));
  return card;
}

// ---------- research workspace ----------

function recordedChoices() {
  return S.info.recorded_options.map((o) => ({ value: `${o.config}|${o.mode}|${o.repeat}`,
    label: o.config === "A" ? `A · default · recorded run ${o.repeat + 1}` : o.mode === "replay" ? `E · experimental · replay of A run ${o.repeat + 1}` : `E · experimental · live run ${o.repeat + 1}` }));
}
function questionSelect(domain, id) {
  const sel = el("select", { id });
  for (const split of ["dev", "adversarial"]) {
    const g = el("optgroup", { label: split === "dev" ? "Development questions" : "Adversarial questions" });
    S.questions.filter((q) => q.domain === domain && q.split === split).forEach((q) => g.append(el("option", { value: q.id }, `${q.id} · ${q.question}`)));
    sel.append(g);
  }
  return sel;
}
function collectionSelect(id, onchange) {
  return el("select", { id, onchange }, S.collections.map((c) => el("option", { value: c.id }, c.title)));
}

function renderResearch() {
  const root = document.getElementById("tab-research");
  const out = el("div");
  const docs = el("div");
  const qWrap = el("div");
  const domainSel = collectionSelect("r-domain", () => { qWrap.replaceChildren(questionSelect(domainSel.value, "r-q")); showDocs(); });
  const runSel = el("select", { id: "r-run" }, recordedChoices().map((c) => el("option", { value: c.value }, c.label)));
  const free = el("textarea", { id: "r-free", placeholder: "e.g. What must be done before salvaging drug products after a flood?", maxlength: "1000" });
  const engine = el("select", { id: "r-engine" }, el("option", { value: "local" }, "Local retrieval + deterministic quoting (no model)"),
    S.info.mode === "live" ? [el("option", { value: "A" }, "A · default (live, costs money)"), el("option", { value: "E" }, "E · experimental (live, costs money)")] : null);
  function showDocs() {
    const c = S.collections.find((x) => x.id === domainSel.value);
    docs.replaceChildren(el("details", {}, el("summary", {}, `${c.documents.length} documents · ${c.passages} citable passages`),
      el("ul", { class: "small" }, c.documents.map((d) => el("li", {}, d.title, " ", el("span", { class: "muted" }, [d.jurisdiction, d.version].filter(Boolean).join(" · ")))))));
  }
  async function showRecorded() {
    const [config, mode, repeat] = runSel.value.split("|");
    busy(out);
    try { out.replaceChildren(renderAnswer(await api(`/api/answer?id=${encodeURIComponent(document.getElementById("r-q").value)}&config=${config}&mode=${mode}&repeat=${repeat}`), { openTrace: true })); }
    catch (e) { fail(out, e); }
  }
  async function ask() {
    busy(out, engine.value === "local" ? "Searching…" : "Calling the model (live)…");
    try { out.replaceChildren(renderAnswer(await post("/api/ask", { domain: domainSel.value, question: free.value, config: engine.value }), { openTrace: true })); }
    catch (e) { fail(out, e); }
  }
  const [linkQ, linkConfig, linkMode, linkRep] = S.args.research || [];
  const linked = S.questions.find((q) => q.id === linkQ);
  if (linked) domainSel.value = linked.domain;
  qWrap.append(questionSelect(domainSel.value, "r-q"));
  if (linked) qWrap.firstChild.value = linked.id;
  if (linkConfig) runSel.value = `${linkConfig}|${linkMode || "live"}|${linkRep || 0}`;
  root.replaceChildren(el("div", { class: "grid" },
    el("div", {},
      el("div", { class: "card" }, el("h2", {}, "Ask the documents"),
        el("label", { for: "r-domain" }, "Document collection"), domainSel, docs,
        el("label", { for: "r-q" }, "Recorded question (development and adversarial sets)"), qWrap,
        el("label", { for: "r-run" }, "Configuration and recorded run"), runSel,
        el("button", { class: "primary", onclick: showRecorded }, "Show recorded answer")),
      el("div", { class: "card" }, el("h2", {}, "Or ask a new question"),
        el("label", { for: "r-free" }, "Question"), free, el("label", { for: "r-engine" }, "Answer with"), engine,
        el("button", { class: "secondary", onclick: ask }, "Ask"),
        el("p", { class: "muted small" }, S.info.mode === "live"
          ? `Live mode: A and E call Claude Haiku 5.5 within a $${S.info.live_cap_usd.toFixed(2)} local spending cap.`
          : "Demo mode: no model is called. New questions use local keyword retrieval and quote the best passages. Answers from configurations A and E exist for the 73 recorded questions."))),
    out));
  showDocs();
  if (linked) { showRecorded(); return; }
  out.append(el("div", { class: "card" }, el("p", { class: "muted" }, "Choose a recorded question and a configuration, or ask a new question. Each answer shows its verified claims, the cited passages with document identity, version and jurisdiction, and the full execution trace.")));
}

// ---------- compare ----------

function stepsOf(v, kind) { return (v.trace || []).filter((s) => s.kind === kind); }
// The last step of a kind is the one that decided the final answer (a follow-up search reruns verification).
function stepOf(v, kind) { const all = stepsOf(v, kind); return all[all.length - 1]; }
function verificationSummary(v) {
  const sv = stepOf(v, "semantic_verify");
  if (sv) {
    const cl = sv.details.claims || [];
    const kept = cl.filter((c) => c.status === "kept").length;
    return `${kept} of ${cl.length} claims kept; ${cl.filter((c) => c.repaired_from).length} repaired; ${(sv.details.sentences_dropped || []).length} sentences dropped`;
  }
  const lv = stepOf(v, "verify");
  return lv ? `lexical: ${lv.details.claims_kept} of ${lv.details.claims_in} claims kept` : "—";
}
function sufficiencySummary(v) {
  const passes = stepsOf(v, "second_pass");
  if (!passes.length) return "not run (configuration A)";
  const one = (d) => `${d.decision}${d.assessed === false ? " (NOT assessed: judge error)" : ""}`;
  const last = passes[passes.length - 1].details;
  const unmet = (last.unmet_core_requirements || []).length ? "; unmet: " + last.unmet_core_requirements.join("; ") : "";
  if (passes.length === 1) return one(last) + unmet;
  // Before and after the follow-up search; the last decision is the final one.
  return passes.map((p) => one(p.details)).join(" → follow-up search → ") + " (final)" + unmet;
}
function renderCompare() {
  const root = document.getElementById("tab-compare");
  const out = el("div");
  const qWrap = el("div");
  const domainSel = collectionSelect("c-domain", () => qWrap.replaceChildren(questionSelect(domainSel.value, "c-q")));
  const [linkQ, linkMode, linkRep] = S.args.compare || [];
  const linked = S.questions.find((q) => q.id === linkQ);
  if (linked) domainSel.value = linked.domain;
  qWrap.append(questionSelect(domainSel.value, "c-q"));
  if (linked) qWrap.firstChild.value = linked.id;
  const pairing = el("select", { id: "c-pair" },
    [0, 1, 2].map((k) => el("option", { value: `replay|${k}` }, `Paired: A run ${k + 1} and E replayed on the same generation`)),
    el("option", { value: "live|0" }, "Unpaired: A run 1 and E's own live run"));
  async function go() {
    const [mode, rep] = pairing.value.split("|");
    busy(out);
    try {
      const c = await api(`/api/compare?id=${encodeURIComponent(document.getElementById("c-q").value)}&repeat=${rep}&e_mode=${mode}`);
      const rows = [
        ["Outcome", (v) => outcomeBadge(v)],
        ["Scorer v1 (development)", (v) => (v.scores && "answer_correct" in v.scores ? (v.scores.answer_correct ? "correct" : "incorrect") : "—")],
        ["Verified claims", (v) => String((v.claims || []).length)],
        ["Cited passages", (v) => String((v.citations || []).length)],
        ["Retrieved passages", (v) => String((v.retrieved || []).length)],
        ["Claim verification", verificationSummary],
        ["Sufficiency decision", sufficiencySummary],
        ["Model calls", (v) => String(v.metrics.model_calls ?? "—")],
        ["Cost", (v) => fmt.usd(v.metrics.cost_usd)],
        ["Latency", (v) => fmt.s(v.metrics.latency_s)],
      ];
      out.replaceChildren(
        el("div", { class: "callout info" }, c.pairing),
        el("div", { class: "card" }, el("p", {}, el("b", {}, "Question: "), c.a.question),
          el("div", { class: "scroll" }, el("table", {}, el("thead", {}, el("tr", {}, el("th", {}, ""), el("th", {}, "A · default"), el("th", {}, "E · experimental"))),
            el("tbody", {}, rows.map(([name, f]) => el("tr", {}, el("th", {}, name), el("td", {}, f(c.a)), el("td", {}, f(c.e)))))))),
        el("div", { class: "two" }, renderAnswer(c.a, { compact: true, noQuestion: true }), renderAnswer(c.e, { compact: true, noQuestion: true })));
    } catch (e) { fail(out, e); }
  }
  root.replaceChildren(el("div", { class: "card" }, el("h2", {}, "Compare the default (A) and the experimental candidate (E)"),
    el("p", { class: "muted small" }, "A is the default. E adds batched semantic verification, one repair call per rejected claim, a sufficiency judge and at most one follow-up search. On development data E's gain was not statistically significant, and it cost about 1.9 times as much per question, so it is a candidate for independent validation, not the default."),
    el("div", { class: "two" }, el("div", {}, el("label", { for: "c-domain" }, "Collection"), domainSel, el("label", { for: "c-q" }, "Question"), qWrap),
      el("div", {}, el("label", { for: "c-pair" }, "Runs"), pairing, el("button", { class: "primary", onclick: go }, "Compare")))), out);
  if (linked) { if (linkMode) pairing.value = `${linkMode}|${linkRep || 0}`; go(); }
}

// ---------- evaluation ----------

function renderEvaluation() {
  const root = document.getElementById("tab-evaluation");
  busy(root);
  api("/api/evaluation").then((ev) => {
    const dev = ev.development;
    const devTable = el("table", {}, el("thead", {}, el("tr", {}, ["Run", "Config", "Correct", "Answerable correct", "False answers", "False declines", "Facts", "Cit. P", "Cit. R", "$/question", "p50", "p95", "Calls/q"]
      .map((h, i) => el("th", { class: i > 1 ? "num" : "" }, h)))),
      el("tbody", {}, dev.rows.map((r) => el("tr", {},
        el("td", {}, `${r.mode} ${r.repeat}`), el("td", {}, r.config === "A" ? el("span", { class: "badge b-def" }, "A") : r.config === "E" ? el("span", { class: "badge b-exp" }, "E") : r.config),
        el("td", { class: "num" }, fmt.frac(r.correct, r.n)), el("td", { class: "num" }, fmt.frac(r.answerable_correct, r.answerable_n)),
        el("td", { class: "num" }, fmt.frac(r.false_answers, r.unanswerable_n)), el("td", { class: "num" }, fmt.frac(r.false_declines, r.answerable_n)),
        el("td", { class: "num" }, fmt.num(r.facts_covered)), el("td", { class: "num" }, fmt.num(r.citation_precision)), el("td", { class: "num" }, fmt.num(r.citation_recall)),
        el("td", { class: "num" }, fmt.usd(r.cost_per_question)), el("td", { class: "num" }, fmt.s(r.p50_latency_s)), el("td", { class: "num" }, fmt.s(r.p95_latency_s)),
        el("td", { class: "num" }, fmt.num(r.calls_per_question, 2))))));
    const parts = [el("h2", {}, dev.title), el("div", { class: "callout" }, dev.caveat), el("div", { class: "scroll" }, devTable),
      el("p", { class: "muted small" }, "A-mq: A with guarded multi-query rewrites (not adopted). A-sonnet: Sonnet 5.5 on a fixed sample of 24 questions (routing study; not adopted). B, C, D: rejected configurations, one replay each.")];
    const p = dev.paired;
    if (p) {
      const pa = p.paired, a = p["A live"], e = p["E replay"];
      parts.push(el("h3", {}, "A and E paired on identical generations (three repeats)"), renderDetails({
        "correct question-runs": `E ${pa.total_correct["E replay"]} vs A ${pa.total_correct["A live"]} of ${p.questions * pa.repeats.length}: ${pa.difference_question_runs > 0 ? "+" : ""}${pa.difference_question_runs} in total, ${pa.difference_per_run} per run of ${p.questions}`,
        "paired difference per question (bootstrap 95%)": `${(100 * pa.bootstrap_diff.mean_diff).toFixed(1)} points [${(100 * pa.bootstrap_diff.lo).toFixed(1)}, ${(100 * pa.bootstrap_diff.hi).toFixed(1)}]`,
        "question-level sign test": `${pa.question_sign_test.better_b} questions better under E, ${pa.question_sign_test.better_a} under A, p = ${pa.question_sign_test.p_value.toFixed(2)}`,
        "McNemar pooled over repeats": `p = ${pa.mcnemar_pooled_over_repeats.p_value.toFixed(2)} (treats correlated repeats as independent; read with caution)`,
        "false answers, A": `${a.false_answers} of ${a.observations} (exact 95%: ${fmt.pct(a.interval_if_independent[0])}–${fmt.pct(a.interval_if_independent[1])})`,
        "false answers, E": `${e.false_answers} of ${e.observations} observed, not a zero rate (upper 95% bound ${fmt.pct(e.interval_if_independent[1])} if independent, ${fmt.pct(e.interval_by_question[1])} over ${e.distinct_questions} distinct questions)`,
      }));
    }
    const hist = ev.historical;
    parts.push(el("h2", {}, hist.title), el("div", { class: "callout" }, hist.caveat), el("div", { class: "scroll" }, el("table", {},
      el("thead", {}, el("tr", {}, ["Exp.", "System", "Domain", "Correct", "False answers", "False declines", "Cit. P", "Cit. R", "$/question", "p50", "p95"].map((h, i) => el("th", { class: i > 2 ? "num" : "" }, h)))),
      el("tbody", {}, hist.rows.map((r) => el("tr", {}, el("td", {}, r.experiment), el("td", { class: "mono" }, r.system), el("td", {}, r.domain),
        el("td", { class: "num" }, fmt.frac(r.correct, r.n)), el("td", { class: "num" }, fmt.frac(r.false_answers, r.unanswerable_n)), el("td", { class: "num" }, fmt.frac(r.false_declines, r.answerable_n)),
        el("td", { class: "num" }, fmt.num(r.citation_precision)), el("td", { class: "num" }, fmt.num(r.citation_recall)), el("td", { class: "num" }, fmt.usd(r.cost_per_question)),
        el("td", { class: "num" }, fmt.s(r.p50_latency_s)), el("td", { class: "num" }, fmt.s(r.p95_latency_s))))))));
    parts.push(el("h2", {}, ev.validation.title), el("div", { class: "callout info" }, el("b", {}, "Status: " + ev.validation.status + ". "), ev.validation.detail));
    parts.push(el("h2", {}, "Human labels"), el("table", {}, el("thead", {}, el("tr", {}, el("th", {}, "Dataset"), el("th", { class: "num" }, "Items labeled by at least one person"), el("th", {}, "Source"))),
      el("tbody", {}, ev.human_labels.map((d) => el("tr", {}, el("td", {}, d.title), el("td", { class: "num" }, fmt.frac(d.labeled_items, d.items)), el("td", { class: "mono" }, d.source))))),
      el("p", { class: "muted small" }, "Every semantic judgment in the development results is automated until these are labeled."));
    root.replaceChildren(el("div", { class: "card" }, ...parts));
  }).catch((e) => fail(root, e));
}

// ---------- human review ----------

const VALUES = [["yes", "Yes"], ["no", "No"], ["partial", "Partly"], ["uncertain", "Uncertain"], ["not_applicable", "N/A"]];
function renderReview() {
  const root = document.getElementById("tab-review");
  busy(root);
  api("/api/review/datasets").then((datasets) => {
    const st = { ds: datasets[0], items: [], mine: {}, i: 0 };
    const reviewer = el("input", { type: "text", id: "v-reviewer", value: localStorage.getItem("rdagent.reviewer") || "", placeholder: "your name or initials", maxlength: "80" });
    const dsSel = el("select", { id: "v-ds" }, datasets.map((d) => el("option", { value: d.id }, `${d.title} (${d.items})`)));
    const area = el("div");
    const status = el("p", { class: "small" });
    const exportLink = el("a", { href: "#", class: "small" }, "Export my dataset's labels (CSV)");
    const importInput = el("input", { type: "file", accept: ".csv,text/csv", id: "v-import" });
    importInput.addEventListener("change", async () => {
      const f = importInput.files[0]; if (!f) return;
      try { const r = await api(`/api/review/import?dataset=${st.ds.id}`, { method: "POST", headers: { "Content-Type": "text/csv" }, body: await f.text() }); status.textContent = `Imported ${r.imported} labels.`; await load(); }
      catch (e) { status.textContent = "Import refused: " + e.message; }
      importInput.value = "";
    });
    async function load() {
      st.ds = datasets.find((d) => d.id === dsSel.value);
      exportLink.href = `/api/review/export?dataset=${encodeURIComponent(st.ds.id)}`;
      localStorage.setItem("rdagent.reviewer", reviewer.value.trim());
      const r = await api(`/api/review/items?dataset=${st.ds.id}&reviewer=${encodeURIComponent(reviewer.value.trim())}`);
      st.items = r.items; st.mine = r.mine; st.i = Math.min(st.i, st.items.length - 1);
      show();
    }
    function show() {
      const it = st.items[st.i];
      const done = st.items.filter((x) => st.mine[x.item_id]).length;
      const prev = st.mine[it.item_id] || {};
      const body = el("div", { class: "card" });
      body.append(el("div", { class: "row" }, el("b", {}, `Item ${st.i + 1} of ${st.items.length}`), el("span", { class: "muted small" }, `· you have labeled ${done} · id ${it.item_id}`)));
      if (st.ds.unit === "answer") {
        body.append(el("p", {}, el("b", {}, "Question: "), it.question),
          el("p", { class: "small" }, el("b", {}, "Answerable from the documents (answer key): "), it.answerable === "True" ? "yes" : "no"),
          el("p", { class: "small" }, el("b", {}, "Answer key: "), it.gold_answer || "—"),
          el("p", { class: "small" }, el("b", {}, "Required facts: "), it.required_facts || "—"),
          el("h3", {}, "System answer"), el("div", { class: "answer" }, it.system_answer));
      } else {
        body.append(el("p", { class: "small muted" }, `From question ${it.case_id}`), el("h3", {}, "Claim"), el("div", { class: "answer" }, it.claim));
      }
      body.append(el("h3", {}, `Cited passages (${it.citations.length}) — open to read`), it.citations.map(lazyPassage));
      const form = el("div", { class: "card" }, el("h3", {}, "Your judgment"));
      const inputs = {};
      for (const d of st.ds.dimensions) {
        const name = `dim-${d.id}`;
        form.append(el("div", { class: "dim" }, el("div", {}, d.question), el("div", { class: "radios" }, VALUES.map(([v, label]) => {
          const r = el("input", { type: "radio", name, value: v, checked: prev[d.id] === v || null });
          inputs[d.id] = inputs[d.id] || []; inputs[d.id].push(r);
          return el("label", {}, r, label);
        }))));
      }
      const notes = el("textarea", { maxlength: "4000", placeholder: "Notes: what is wrong or missing, which condition was dropped, why you are uncertain…" }, prev.notes || "");
      const msg = el("span", { class: "small" });
      async function save(next) {
        const label = { dataset: st.ds.id, item_id: it.item_id, reviewer: reviewer.value.trim(), notes: notes.value };
        for (const [d, rs] of Object.entries(inputs)) label[d] = (rs.find((r) => r.checked) || {}).value || "";
        try { const rec = await post("/api/review/label", label); st.mine[it.item_id] = rec; msg.textContent = "Saved."; if (next && st.i < st.items.length - 1) { st.i++; show(); } }
        catch (e) { msg.textContent = e.message; msg.className = "err"; }
      }
      const nav = (d) => { st.i = Math.max(0, Math.min(st.items.length - 1, st.i + d)); show(); };
      const nextUnlabeled = () => { const k = st.items.findIndex((x) => !st.mine[x.item_id]); if (k >= 0) { st.i = k; show(); } };
      form.append(el("label", {}, "Notes"), notes,
        el("div", { class: "row" }, el("button", { class: "primary", disabled: S.info.review_writable ? null : true, onclick: () => save(true) }, "Save and next"),
          el("button", { class: "secondary", disabled: S.info.review_writable ? null : true, onclick: () => save(false) }, "Save"),
          el("button", { class: "secondary", onclick: () => nav(-1) }, "Previous"), el("button", { class: "secondary", onclick: () => nav(1) }, "Next"),
          el("button", { class: "secondary", onclick: nextUnlabeled }, "Next unlabeled"), msg));
      area.replaceChildren(el("div", { class: "two" }, body, form));
    }
    root.replaceChildren(
      el("div", { class: "card" }, el("h2", {}, "Blind human review"),
        el("div", { class: "callout info" }, "Automated verdicts are hidden: you will not see which system produced an item, what the scorers decided, or what any model or NLI judge said. Items are in a shuffled order. Your labels are stored separately from every model judgment (evals/human_labels/), with your name and the time."),
        S.info.review_writable ? null : el("div", { class: "callout" }, "This server is read-only (not on 127.0.0.1): labels cannot be saved here."),
        el("div", { class: "two" }, el("div", {}, el("label", { for: "v-reviewer" }, "Reviewer"), reviewer), el("div", {}, el("label", { for: "v-ds" }, "Dataset"), dsSel)),
        el("div", { class: "row" }, el("button", { class: "primary", onclick: () => { if (!reviewer.value.trim()) { status.textContent = "Enter your name first."; return; } st.i = 0; load().catch((e) => { status.textContent = e.message; }); } }, "Start or resume"),
          exportLink, el("label", { for: "v-import", class: "small" }, "Import labels (CSV):"), importInput), status),
      area);
    const [linkDs] = S.args.review || [];
    if (datasets.some((d) => d.id === linkDs)) { dsSel.value = linkDs; load().catch((e) => { status.textContent = e.message; }); }
  }).catch((e) => fail(root, e));
}

// ---------- about ----------

function renderAbout() {
  const c = S.info.candidates;
  const cand = (k, cls, title) => el("div", { class: "card " + cls }, el("h3", {}, title), c[k] ? renderDetails({ role: c[k].role, model: c[k].model, ...c[k].settings, "behavior config hash": c[k].answerer_sha256 + "…", scorer: c[k].scorer }) : "not frozen");
  document.getElementById("tab-about").replaceChildren(el("div", { class: "card" }, el("h2", {}, "What this is"),
    el("p", {}, "A research prototype that answers questions from regulated documents with a citation for every claim, or declines when the documents do not support an answer. Retrieval combines document-structure-aware keyword search with local embeddings. The model must return claims with verbatim quotes and passage ids, and code checks every claim before anything is shown."),
    el("p", {}, "Every page here reads recorded, frozen runs or computes locally, unless the server was started in live mode on the owner's machine. Prompts are identified by hash and are not displayed, and the model's draft before verification is not shown."),
    el("div", { class: "two" }, cand("A", "def", "Configuration A: default"), cand("E", "exp", "Configuration E: experimental candidate")),
    el("h3", {}, "Limits"), el("ul", {}, [
      "Development results only: 73 questions written by one author. The held-out test split is a historical regression benchmark, not independent validation.",
      "No independent validation set exists yet, and no human has labeled the review datasets yet.",
      "The insurance collection includes one synthetic commercial policy written for this project; it is labeled wherever it appears.",
      "Not approved for regulatory, quality or coverage decisions. Nothing here is production-ready.",
    ].map((t) => el("li", {}, t))),
    el("p", { class: "muted small" }, "Documentation: README.md, docs/ARCHITECTURE_DECISION.md, docs/VERIFICATION_PIPELINE.md, docs/DEMO.md, docs/VALIDATION_SPEC.md.")));
}

// ---------- boot ----------

const RENDER = { research: renderResearch, compare: renderCompare, evaluation: renderEvaluation, review: renderReview, about: renderAbout };
function selectTab(name) {
  document.querySelectorAll(".tabs button").forEach((b) => b.setAttribute("aria-selected", String(b.dataset.tab === name)));
  document.querySelectorAll(".tab").forEach((s) => { s.hidden = s.id !== "tab-" + name; });
  if (!S.loaded[name]) { S.loaded[name] = true; RENDER[name](); }
  if (!location.hash.startsWith("#" + name)) history.replaceState(null, "", "#" + name);
}
async function boot() {
  try {
    [S.info, S.collections, S.questions] = await Promise.all([api("/api/info"), api("/api/collections"), api("/api/questions")]);
  } catch (e) { fail(document.querySelector("main"), e); return; }
  document.getElementById("mode").replaceChildren(S.info.mode === "live"
    ? el("span", { class: "badge b-warn" }, `Live mode · spending cap $${S.info.live_cap_usd.toFixed(2)}`)
    : el("span", { class: "badge b-ok" }, "Demo mode · recorded answers · no model calls"));
  document.querySelectorAll(".tabs button").forEach((b) => b.addEventListener("click", () => selectTab(b.dataset.tab)));
  // Deep links: #research/<question>/<A|E>/<live|replay>/<run index>, #compare/<question>/<replay|live>/<run index>,
  // #review/<dataset>. Values are matched against known ids only.
  const [start, ...args] = decodeURIComponent(location.hash.slice(1)).split("/");
  if (RENDER[start]) S.args[start] = args;
  selectTab(RENDER[start] ? start : "research");
}
document.addEventListener("DOMContentLoaded", boot);
