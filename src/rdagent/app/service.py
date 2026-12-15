"""What the demo pages show, as plain JSON-ready dicts. No web framework; server.py only routes.

Modes:

- **demo** (default): recorded answers of configurations A and E for the 73 recorded development and
  adversarial questions, read from the frozen phase 4 runs. A new question gets local retrieval and
  the deterministic evidence answerer (no model), labeled as such. No credentials, no cost.
- **live** (opt-in, `--live`): configurations A and E answer new questions with Claude Haiku 5.5. Only
  on a loopback address, only with a spending cap (default $0.25, kept in .cache/spend/app-live.json
  and enforced before each call), and with a per-minute request limit. It is for the owner's own
  machine. It is not a hosted service: a public deployment would need authentication, per-user
  limits and abuse protection that this module does not provide.
"""

from __future__ import annotations

import json
import threading
import time
from dataclasses import asdict
from functools import cached_property
from typing import Any

from rdagent.app.recorded import ROOT, RecordedRuns, build_view
from rdagent.app.review import ReviewStore
from rdagent.evals.trace import Tracer

REPORT = ROOT / "results" / "bench" / "pipeline_compare" / "report.json"
PAIRED = ROOT / "results" / "bench" / "validation_analysis_phase4.json"
BASELINE = ROOT / "results" / "frozen" / "2026-12-15"
CANDIDATES = ROOT / "evals" / "candidates"
LIVE_SPEND_FILE = ".cache/spend/app-live.json"
MAX_QUESTION_CHARS = 1000

DOMAIN_TITLES = {"fda_manufacturing": "FDA drug manufacturing (21 CFR 210/211, warning letters)",
                 "insurance": "Property and flood insurance (NFIP SFIP, NY and CA fire policies, one synthetic "
                              "commercial policy)"}


class RateLimit:
    def __init__(self, per_minute: int) -> None:
        self.per_minute, self.times, self.lock = per_minute, [], threading.Lock()

    def take(self) -> bool:
        now = time.monotonic()
        with self.lock:
            self.times = [t for t in self.times if now - t < 60]
            if len(self.times) >= self.per_minute:
                return False
            self.times.append(now)
            return True


class Service:
    def __init__(self, recorded: RecordedRuns | None = None, review: ReviewStore | None = None,
                 live: bool = False, live_cap_usd: float = 0.25, live_per_minute: int = 4,
                 live_factory=None) -> None:
        self.recorded = recorded or RecordedRuns()
        self.review = review or ReviewStore()
        self.live = live
        self.live_cap_usd = live_cap_usd
        self.limit = RateLimit(live_per_minute)
        self._live_factory = live_factory  # tests inject a scripted pipeline here
        self._local: dict[str, Any] = {}
        self._live_systems: dict[tuple[str, str], Any] = {}
        self._lock = threading.Lock()

    # ---------- catalog ----------

    def info(self) -> dict[str, Any]:
        cands = {}
        for name in ("A", "E"):
            p = CANDIDATES / f"{name}.json"
            if p.exists():
                c = json.loads(p.read_text(encoding="utf-8"))
                cands[name] = {"role": c["role"], "model": c["answerer"].get("model"),
                               "answerer_sha256": c["answerer_sha256"][:12], "scorer": c["scorer"],
                               "settings": {k: c["answerer"].get(k) for k in (
                                   "effort", "verification", "verify_mode", "repair", "second_pass",
                                   "second_pass_follow_up", "max_model_calls", "timeout_s") if k in c["answerer"]}}
        return {"mode": "live" if self.live else "demo", "live_cap_usd": self.live_cap_usd if self.live else None,
                "review_writable": self.review.writable, "candidates": cands,
                "recorded_options": self.recorded.options(),
                "notice": "Research prototype. Development benchmarks only; not validated for production use."}

    def collections(self) -> list[dict[str, Any]]:
        out = []
        for d, title in DOMAIN_TITLES.items():
            docs = [{k: v for k, v in meta.items() if k in (
                "doc_id", "title", "doc_type", "jurisdiction", "version", "effective_from", "source_url")}
                for meta in self.recorded.documents.values() if meta["domain"] == d]
            out.append({"id": d, "title": title, "documents": sorted(docs, key=lambda x: x["doc_id"]),
                        "passages": sum(1 for p in self.recorded.passages.values()
                                        if self.recorded.documents.get(p.doc_id, {}).get("domain") == d)})
        return out

    def questions(self, domain: str | None = None) -> list[dict[str, Any]]:
        return [q for q in self.recorded.questions if domain in (None, "", q["domain"])]

    def passage(self, pid: str) -> dict[str, Any]:
        return self.recorded.passage_view(pid)

    # ---------- answers ----------

    def recorded_answer(self, case_id: str, config: str = "A", mode: str = "live", repeat: int = 0) -> dict:
        view = self.recorded.answer_view(config, mode, repeat, case_id)
        if view is None:
            raise KeyError(f"no recorded {config} {mode} run {repeat + 1} for {case_id!r}")
        return view

    def compare(self, case_id: str, repeat: int = 0, e_mode: str = "replay") -> dict[str, Any]:
        a = self.recorded_answer(case_id, "A", "live", repeat)
        e = self.recorded_answer(case_id, "E", e_mode, 0 if e_mode == "live" else repeat)
        return {"a": a, "e": e, "paired": e_mode == "replay",
                "pairing": ("Same generation: E's stages ran on A's recorded model output, so differences come "
                            "from verification, repair, sufficiency and follow-up only.")
                if e_mode == "replay" else
                ("Independent generations: E's live run generated its own answer, so differences also include "
                 "run-to-run variation in generation.")}

    def _local_system(self, domain: str):
        with self._lock:
            if domain not in self._local:
                from rdagent.systems import build_system

                self._local[domain] = build_system("structured+evidence", domain)
            return self._local[domain]

    def ask(self, domain: str, question: str, config: str = "local") -> dict[str, Any]:
        question = (question or "").strip()
        if domain not in DOMAIN_TITLES:
            raise KeyError(f"unknown collection {domain!r}")
        if not question:
            raise ValueError("ask a question")
        if len(question) > MAX_QUESTION_CHARS:
            raise ValueError(f"questions are limited to {MAX_QUESTION_CHARS} characters")
        if config == "local":
            view = self._run(self._local_system(domain), question)
            view.update(source="local", config="local", description=(
                "Local keyword retrieval and the deterministic evidence answerer: it quotes the best passages "
                "and declines only when the question names something the collection lacks. No model is "
                "called. This is NOT configuration A or E."))
            return view
        if config not in ("A", "E"):
            raise KeyError(f"unknown configuration {config!r}")
        if not self.live:
            raise PermissionError("live answers are off: this is demo mode (recorded answers only). "
                                  "Run with --live on your own machine to call the model, within a spending cap.")
        if not self.limit.take():
            raise PermissionError("rate limit: at most a few live questions per minute")
        view = self._run(self._live_system(domain, config), question)
        view.update(source="live", config=config, description=f"Configuration {config}, live run on this machine "
                    f"(spending cap ${self.live_cap_usd:.2f}, {LIVE_SPEND_FILE})")
        return view

    def _live_system(self, domain: str, config: str):
        key = (domain, config)
        with self._lock:
            if key not in self._live_systems:
                if self._live_factory is not None:
                    self._live_systems[key] = self._live_factory(domain, config)
                else:
                    from rdagent.systems import build_system

                    frozen = json.loads((CANDIDATES / f"{config}.json").read_text(encoding="utf-8"))
                    options = json.loads(json.dumps(frozen["options"]))
                    options["provider_options"].update(spend_cap_usd=self.live_cap_usd, spend_file=LIVE_SPEND_FILE)
                    self._live_systems[key] = build_system(frozen["system"], domain, options)
            return self._live_systems[key]

    def _run(self, system, question: str) -> dict[str, Any]:
        tracer = Tracer("ask")
        with tracer.span("case", question=question):
            answer = system.answer(question, tracer)
        case = {"case_id": None, "question": question, "answerable": None, "status": "ok", "error": None,
                "answer": answer.text, "abstained": answer.abstained,
                "citations": [c.passage_id for c in answer.citations],
                "retrieved": [c.passage_id for c in answer.retrieved],
                "claims": [{"text": cl.text, "citations": [c.passage_id for c in cl.citations]} for cl in answer.claims],
                "support": answer.support, "outcome": answer.outcome, "sufficiency": answer.sufficiency,
                "totals": tracer.totals()}
        spans = [{k: v for k, v in asdict(s).items() if not k.startswith("_")} for s in tracer.spans]
        return build_view(case, spans, self.recorded.passage_view)

    # ---------- evaluation dashboard ----------

    @cached_property
    def dashboard(self) -> dict[str, Any]:
        report = json.loads(REPORT.read_text(encoding="utf-8"))
        rows = []
        for key, cfg in report["configurations"].items():
            label, mode, rep = key.rsplit(" ", 2)
            a = cfg["all"]
            rows.append({"run": key, "config": label, "mode": mode, "repeat": int(rep.removeprefix("rep")) + 1,
                         "n": a["n"], "correct": a["correct"], "answerable_correct": a["answerable_correct"],
                         "answerable_n": a["answerable_n"], "false_answers": a["false_answers"],
                         "unanswerable_n": a["unanswerable_n"], "false_declines": a["false_declines"],
                         "facts_covered": a["facts_covered"], "citation_precision": a["citation_precision"],
                         "citation_recall": a["citation_recall"], "cost_per_question": a["cost_per_question"],
                         "p50_latency_s": a["p50_latency_s"], "p95_latency_s": a["p95_latency_s"],
                         "calls_per_question": a["calls_per_question"]})
        historical = []
        manifest = json.loads((BASELINE / "MANIFEST.json").read_text(encoding="utf-8"))
        for r in manifest["runs"]:
            if r["split"] != "test":
                continue
            o = json.loads((BASELINE / r["run_id"] / "summary.json").read_text(encoding="utf-8"))["overall"]
            historical.append({"experiment": r["experiment"], "system": r["system"], "domain": r["domain"],
                               "n": o["n"], "correct": o.get("answer_correct_n"), "answerable_n": o.get("n_answerable"),
                               "unanswerable_n": o.get("n_unanswerable"), "false_answers": o.get("false_answers"),
                               "false_declines": o.get("false_abstentions"),
                               "citation_precision": o.get("citation_precision"),
                               "citation_recall": o.get("citation_recall"),
                               "cost_per_question": o.get("cost_per_query_usd"), "p50_latency_s": o.get("p50_latency_s"),
                               "p95_latency_s": o.get("p95_latency_s")})
        paired = json.loads(PAIRED.read_text(encoding="utf-8")) if PAIRED.exists() else None
        return {
            "development": {"title": "Development comparison (phase 4): 55 dev + 18 adversarial questions",
                            "caveat": "Development data, written by one author and used during development. Replay "
                                      "rows reuse A's recorded generation. Not evidence of production readiness.",
                            "rows": rows, "paired": paired},
            "historical": {"title": "Historical regression benchmark: held-out test split (E12, E15)",
                           "caveat": "Run once per configuration, but the split has been read in every release "
                                     "since v0.2.0 and shares documents with dev (docs/LEAKAGE.md). It is a "
                                     "regression benchmark, not independent validation.",
                           "rows": historical},
            "validation": {"title": "Independent validation",
                           "status": "not started",
                           "detail": "No independent validation set exists yet. It must be written by qualified people "
                                     "other than the implementation agent (docs/VALIDATION_SPEC.md). Candidates A and "
                                     "E are frozen in evals/candidates/."},
        }

    def evaluation(self) -> dict[str, Any]:
        return {**self.dashboard, "human_labels": self.review.summary()}
