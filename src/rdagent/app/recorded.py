"""Recorded answers for the demo: the frozen phase 4 runs of configurations A and E, read as data.

Every view is built from what the runs recorded: the answer, its claims and citations, the retrieved
passages, the scores, the cost and latency, and the trace spans. Nothing is generated here. Two
things are left out on purpose:

- the model's raw structured output (`generate.raw`), which is the draft before verification; only
  what verification kept is shown, as in the product;
- the prompts, which are identified by hash in evals/candidates/ and are not served.

Replayed runs reuse configuration A's recorded generation and re-run the later stages (phase 4). The
view says so, and its latency is the recorded generation time plus the replayed stages.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import Any

from rdagent.ingest import load_passages
from rdagent.metadata import load_metadata

ROOT = Path(__file__).resolve().parents[3]
LEDGER = ROOT / "results" / "bench" / "pipeline_compare" / "phase4.json"
ARCHIVE = ROOT / "results" / "frozen" / "2026-12-15-phase4"
DOMAINS = ("fda_manufacturing", "insurance")

# The recorded runs the demo serves: (configuration, mode) -> description.
SOURCES: dict[tuple[str, str], str] = {
    ("A", "live"): "Configuration A (default), recorded live run",
    ("E", "replay"): "Configuration E (experimental), replayed over the same run of A: A's recorded generation, "
                     "with E's verification, repair, sufficiency and follow-up stages run on it",
    ("E", "live"): "Configuration E (experimental), recorded live run with its own generation",
}
SCORE_KEYS = ("answer_correct", "facts_covered", "citation_precision", "citation_recall", "recall_at_5",
              "false_answer", "false_abstention", "claims", "claims_unsupported")


@dataclass(frozen=True)
class RunRef:
    config: str
    mode: str
    repeat: int
    domain: str
    split: str
    run: str


def _jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


class RecordedRuns:
    def __init__(self, ledger: Path = LEDGER, archive: Path = ARCHIVE) -> None:
        self.ledger, self.archive = ledger, archive

    # ---------- catalog ----------

    @cached_property
    def runs(self) -> list[RunRef]:
        entries = json.loads(self.ledger.read_text(encoding="utf-8"))
        return [RunRef(e["config"], e["mode"], e["repeat"], e["domain"], e["split"], e["run"])
                for e in entries if (e["config"], e["mode"]) in SOURCES and (self.archive / e["run"]).is_dir()]

    @cached_property
    def passages(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for d in DOMAINS:
            out.update(load_passages(d))
        return out

    @cached_property
    def documents(self) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        for d in DOMAINS:
            for doc_id, meta in load_metadata(d).items():
                out[doc_id] = {**meta.to_dict(), "domain": d}
        return out

    def _records(self, run: str) -> tuple[dict[str, dict], dict[str, dict]]:
        cases = {c["case_id"]: c for c in _jsonl(self.archive / run / "cases.jsonl")}
        traces = {t["case_id"]: t for t in _jsonl(self.archive / run / "traces.jsonl")}
        return cases, traces

    @cached_property
    def _loaded(self) -> dict[str, tuple[dict[str, dict], dict[str, dict]]]:
        return {r.run: self._records(r.run) for r in self.runs}

    @cached_property
    def questions(self) -> list[dict[str, Any]]:
        """Every recorded question, from configuration A's first run."""
        out = []
        for r in self.runs:
            if (r.config, r.mode, r.repeat) != ("A", "live", 0):
                continue
            for c in self._loaded[r.run][0].values():
                out.append({"id": c["case_id"], "domain": r.domain, "split": r.split, "question": c["question"],
                            "category": c.get("category"), "difficulty": c.get("difficulty"),
                            "answerable": c["answerable"]})
        return sorted(out, key=lambda q: (q["domain"], q["split"], q["id"]))

    def options(self) -> list[dict[str, Any]]:
        """The (configuration, mode, repeat) choices that exist."""
        seen = sorted({(r.config, r.mode, r.repeat) for r in self.runs})
        return [{"config": c, "mode": m, "repeat": k, "label": f"{c} {m} run {k + 1}", "description": SOURCES[(c, m)]}
                for c, m, k in seen]

    def find(self, config: str, mode: str, repeat: int, case_id: str) -> tuple[RunRef, dict, dict] | None:
        for r in self.runs:
            if (r.config, r.mode, r.repeat) == (config, mode, repeat):
                cases, traces = self._loaded[r.run]
                if case_id in cases:
                    return r, cases[case_id], traces.get(case_id, {"spans": []})
        return None

    # ---------- views ----------

    def passage_view(self, pid: str) -> dict[str, Any]:
        p = self.passages.get(pid)
        if p is None:
            return {"passage_id": pid, "missing": True}
        doc = self.documents.get(p.doc_id, {})
        return {"passage_id": pid, "doc_id": p.doc_id, "section": p.section, "section_title": p.title,
                "text": p.text, "document": {k: doc.get(k) for k in (
                    "title", "doc_type", "jurisdiction", "applies_to", "version", "effective_from",
                    "source_url", "source_sha256")},
                "synthetic": p.doc_id.startswith("synthetic") or "synthetic" in (doc.get("title") or "").lower()}

    def answer_view(self, config: str, mode: str, repeat: int, case_id: str) -> dict[str, Any] | None:
        found = self.find(config, mode, repeat, case_id)
        if found is None:
            return None
        ref, case, trace = found
        view = build_view(case, trace.get("spans", []), self.passage_view)
        view.update(source="recorded", config=config, mode=mode, repeat=repeat, run=ref.run,
                    description=SOURCES[(config, mode)], domain=ref.domain, split=ref.split,
                    replayed=mode == "replay")
        return view


# ---------- shared view construction (recorded and live answers) ----------

def build_view(case: dict[str, Any], spans: list[dict[str, Any]], passage_view) -> dict[str, Any]:
    """case: a cases.jsonl record (or the live equivalent); spans: its trace spans as dicts."""
    sufficiency = case.get("sufficiency") or {}
    claims = []
    verified = {c.get("index"): c for c in (sufficiency.get("verification") or {}).get("claims", [])
                if isinstance(c, dict)}
    for k, cl in enumerate(case.get("claims") or []):
        v = verified.get(k, {})
        claims.append({"text": cl.get("text", ""), "citations": cl.get("citations", []),
                       "statement": v.get("statement"), "quote": v.get("quote"),
                       "repaired_from": v.get("repaired_from")})
    cited = list(dict.fromkeys(case.get("citations") or []))
    retrieved = case.get("retrieved") or []
    totals = case.get("totals") or {}
    scores = case.get("scores") or {}
    return {
        "case_id": case.get("case_id"), "question": case.get("question"),
        "answerable": case.get("answerable"), "status": case.get("status"), "error": case.get("error"),
        "outcome": case.get("outcome") or ("declined" if case.get("abstained") else "answered"),
        "abstained": bool(case.get("abstained")), "support": case.get("support"),
        "text": case.get("answer", ""), "claims": claims,
        "citations": [passage_view(p) for p in cited],
        "retrieved": [{"rank": i + 1, **passage_view(p)} for i, p in enumerate(retrieved)],
        "metrics": {"latency_s": totals.get("latency_s"), "model_calls": totals.get("model_calls"),
                    "cost_usd": totals.get("cost_usd"), "input_tokens": totals.get("input_tokens"),
                    "output_tokens": totals.get("output_tokens")},
        "scores": {k: scores.get(k) for k in SCORE_KEYS if k in scores},
        "gold_citations": case.get("gold_citations"),
        "trace": trace_steps(spans, case),
    }


def _children_usage(spans: list[dict[str, Any]], parent_id: str) -> tuple[int, float]:
    calls = cost = 0
    for s in spans:
        if s.get("parent_span_id") == parent_id and s.get("name") == "model_call":
            calls += 1
            cost += float(s.get("attributes", {}).get("cost_usd") or 0)
    return calls, cost


def _ms(s: dict[str, Any]) -> float | None:
    if s.get("end_ns") is None:
        return None
    return round((s["end_ns"] - s["start_ns"]) / 1e6, 1)


def trace_steps(spans: list[dict[str, Any]], case: dict[str, Any]) -> list[dict[str, Any]]:
    """The pipeline as readable steps. Model output that verification did not keep is not shown."""
    steps: list[dict[str, Any]] = []
    retrievals = 0
    for s in spans:
        name, a = s.get("name"), s.get("attributes", {})
        if name in ("case", "model_call"):
            continue
        calls, cost = _children_usage(spans, s.get("span_id"))
        base = {"kind": name, "duration_ms": _ms(s), "status": s.get("status", "ok"),
                "model_calls": calls + (1 if a.get("model_call") else 0),
                "cost_usd": round(cost + float(a.get("cost_usd") or 0), 6)}
        if name in ("retrieve", "retrieve.oracle"):
            retrievals += 1
            title = ("Oracle retrieval (diagnostic only)" if name == "retrieve.oracle"
                     else "Retrieval" if retrievals == 1 else "Follow-up retrieval")
            steps.append({**base, "title": title, "details": {
                "strategy": a.get("strategy"), "embedding_model": a.get("embedding_model"),
                "routed_documents": a.get("routed_documents", []), "cited_sections": a.get("cited_sections", []),
                "results": a.get("results", [])[:10]}})
        elif name == "generate" and a.get("strategy") not in ("grounded", "replay"):
            steps.append({**base, "title": "Evidence selection and quoting (deterministic; no model)",
                          "details": {k: v for k, v in a.items() if k not in ("raw",) and not isinstance(v, dict)}})
        elif name == "generate":
            if a.get("evidence"):
                steps.append({"kind": "evidence", "title": "Evidence selection (passages given to the model, "
                              "marked as untrusted data)", "duration_ms": None, "status": "ok", "model_calls": 0,
                              "cost_usd": 0.0, "details": {"evidence": a.get("evidence", [])}})
            steps.append({**base, "title": "Generation (replayed from the recorded run; no new call)"
                          if a.get("replayed") or a.get("strategy") == "replay" else "Generation",
                          "details": {"model": a.get("model"), "support_claimed_by_model": a.get("support"),
                                      "model_calls": a.get("model_calls")}})
        elif name == "verify":
            steps.append({**base, "title": "Claim verification (lexical, code-side)", "details": {
                "claims_in": a.get("claims_in"), "claims_kept": a.get("claims_kept"),
                "dropped": a.get("dropped", [])}})
        elif name == "semantic_verify":
            claims = [{"statement": c.get("statement"), "status": c.get("status"), "stage": c.get("stage"),
                       "reason": c.get("reason"), "signals": c.get("signals", []),
                       "repaired_from": c.get("repaired_from")} for c in a.get("claims", [])]
            steps.append({**base, "title": "Claim verification (citations, quotes, values, modality signals, "
                                           "semantic entailment)",
                          "details": {"mode": a.get("mode"), "claims": claims,
                                      "sentences_dropped": a.get("sentences_dropped", []),
                                      "verifier_calls": a.get("verifier_calls")}})
            repaired = [c for c in claims if c["repaired_from"]]
            if repaired:
                steps.append({"kind": "repair", "title": "Repair (one restatement per rejected claim, re-verified)",
                              "duration_ms": None, "status": "ok", "model_calls": len(repaired), "cost_usd": None,
                              "details": {"repaired": [{"original": c["repaired_from"], "restated": c["statement"],
                                                        "status": c["status"]} for c in repaired]}})
        elif name == "second_pass":
            reqs = (a.get("assessment") or {}).get("requirements", [])
            steps.append({**base, "title": "Sufficiency assessment (second pass)", "details": {
                "decision": a.get("outcome"), "declines": a.get("abstain"), "reasons": a.get("reasons", []),
                "unmet_core_requirements": a.get("unmet", []),
                "requirements": [{"requirement": r.get("requirement"), "core": r.get("core"),
                                  "status": r.get("status")} for r in reqs if isinstance(r, dict)],
                "assessed": a.get("assessed", not a.get("error")), "error": a.get("error") or ""}})
    follow = ((case.get("sufficiency") or {}).get("second_pass") or {}).get("follow_up")
    if follow:
        steps.append({"kind": "follow_up", "title": "Follow-up retrieval (one, for a missing core requirement)",
                      "duration_ms": None, "status": "ok", "model_calls": None, "cost_usd": None,
                      "details": {"query": follow.get("query") or "(the second pass's search)",
                                  "added": follow.get("added", [])}})
    steps.append({"kind": "final", "title": "Abstention" if case.get("abstained") else "Final answer",
                  "duration_ms": None, "status": case.get("status", "ok"), "model_calls": None, "cost_usd": None,
                  "details": {"outcome": case.get("outcome") or ("declined" if case.get("abstained") else "answered"),
                              "citations": case.get("citations", [])}})
    return steps
