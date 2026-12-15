"""Controlled comparison of the verification and sufficiency configurations (review phase 4).

    A  original grounded answerer (lexical verification, the answer text as the model wrote it)
    B  A + semantic verification (LLM entailment, deterministic checks as signals, answer rebuilt)
    C  A + second-pass sufficiency (lexical verification)
    D  B + C
    E  D + repair + one follow-up search after the second pass

    python scripts/pipeline_compare.py record --repeats 3          # A end to end, raw output recorded
    python scripts/pipeline_compare.py replay B C D --from <tag>   # same generations, new verification
    python scripts/pipeline_compare.py live E --repeats 3          # E end to end
    python scripts/pipeline_compare.py report                      # metrics, transitions, cost, latency

Only the dev split and the adversarial cases are run. The held-out test split is never run here.
Scorer v1 scores every run unchanged. Replay feeds each configuration the generation recorded in an A
run (its parsed JSON, evidence passages and call count), so a difference between A and B, C or D on a
replayed run comes from verification and sufficiency alone, not from the model answering differently.
Replay reruns retrieval (deterministic) for the follow-up search; it makes no generation call, except
E's follow-up regeneration, which is why E is run live.

Spending: every model call goes through the transactional cap (rdagent/answer/budget.py) in
.cache/spend/phase-p4.json, at most --spend-cap cumulative (default $5.00, the phase authorization).
That cap is a local estimate kept before each call, not a limit the provider enforces.
"""

from __future__ import annotations

import argparse
import json
import statistics
from collections import Counter
from pathlib import Path
from typing import Any

from rdagent.answer.providers import provider_from_name
from rdagent.evals.dataset import EVALS, load_eval_set, load_splits, subset
from rdagent.evals.runner import RUNS, run_eval
from rdagent.evals.system import Answer
from rdagent.evals.trace import Tracer
from rdagent.retrieval import Retrieval
from rdagent.systems import build_system

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "bench" / "pipeline_compare"
DOMAINS = ("fda_manufacturing", "insurance")
SPLITS = ("dev", "adversarial")
SPEND_FILE = ".cache/spend/phase-p4.json"
REWRITES = ROOT / "results" / "bench" / "query_rewrites.jsonl"
BASE = "hybrid(ctx-title)+grounded"
MODEL = "claude-haiku-5-5"

CONFIGS: dict[str, dict[str, Any]] = {
    "A": {},
    "B": {"verification": "semantic", "verify_mode": "batched"},
    "C": {"second_pass": True},
    "D": {"verification": "semantic", "verify_mode": "batched", "second_pass": True},
    "E": {"verification": "semantic", "verify_mode": "batched", "second_pass": True, "repair": True,
          "second_pass_follow_up": True},
}


def options(config: str, cap: float, extra: dict[str, Any] | None = None) -> dict[str, Any]:
    return {"retriever": {"windows": {"context": "title"}}, "model": MODEL,
            "provider_options": {"effort": "medium", "spend_cap_usd": cap, "spend_file": SPEND_FILE},
            **CONFIGS[config], **(extra or {})}


def eval_set(domain: str, split: str):
    if split == "adversarial":
        return load_eval_set(domain, root=EVALS / "adversarial")
    return subset(load_eval_set(domain), split, load_splits())


def name(config: str, replay: bool = False) -> str:
    return f"{BASE}[{config}{'-replay' if replay else ''}]" if config != "A" else f"{BASE}[A]"


# -- replay ----------------------------------------------------------------------------------------

class ReplayAnswerer:
    """Feeds a grounded answerer's finish() the generation recorded in an earlier run. The recorded
    generation's token usage is re-recorded (no call is made) so cost per question stays comparable;
    its latency is added in the report from the recorded run."""

    def __init__(self, inner, recorded_run: Path) -> None:
        self.inner, self.follow_up = inner, True
        self.recorded: dict[str, dict[str, Any]] = {}
        for t in map(json.loads, (recorded_run / "traces.jsonl").read_text(encoding="utf-8").splitlines()):
            spans = t["spans"]
            question = next(s for s in spans if s["name"] == "case")["attributes"]["question"]
            gen = next((s for s in spans if s["name"] == "generate"), None)
            calls = [s["attributes"] for s in spans if s["name"] == "model_call"]
            self.recorded[question] = {"generate": gen["attributes"] if gen else {}, "calls": calls}

    def config(self) -> dict[str, Any]:
        return {**self.inner.config(), "replay": True}

    def answer(self, question: str, r: Retrieval, tracer: Tracer, search=None) -> Answer:
        rec = self.recorded[question]
        gen = rec["generate"]
        with tracer.span("generate", strategy="replay", model=self.inner.provider.model) as span:
            for c in rec["calls"]:
                with tracer.span("model_call", replayed=True) as call:
                    tracer.record_usage(call, c.get("model", "none"), c.get("input_tokens", 0),
                                        c.get("output_tokens", 0))
            if gen.get("abstained") and "raw" not in gen:  # the reference check declined before any call
                span.set(abstained=True, reason=gen.get("reason"))
                tracer.record_usage(span, "none", 0, 0)
                return self._decline(r)
            data = gen.get("raw")
            if data is None:
                raise RuntimeError("the recorded run has no raw generation for this question (recorded before "
                                   "raw output was kept, or the call failed)")
            evidence = [self.inner.by_id[i] for i in gen.get("evidence", []) if i in self.inner.by_id]
            span.set(evidence=[p.passage_id for p in evidence], model_calls=len(rec["calls"]),
                     support=data.get("support"), raw=data, replayed=True)
        return self.inner.finish(question, r, data, evidence, tracer, search, [len(rec["calls"]) or 1])

    def _decline(self, r: Retrieval) -> Answer:
        from rdagent.answer.extractive import DECLINE, cite

        return Answer(DECLINE, [], True, [cite(p) for p in r.passages], support="unsupported")


# -- commands ----------------------------------------------------------------------------------------

def _ledger(tag: str) -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    return OUT / f"{tag}.json"


def _save(tag: str, rows: list[dict[str, Any]]) -> None:
    path = _ledger(tag)
    old = json.loads(path.read_text(encoding="utf-8")) if path.exists() else []
    path.write_text(json.dumps(old + rows, indent=2), encoding="utf-8")


def _only(es, cases: set[str] | None):
    """The eval set restricted to the named case ids (routing runs a strong model on a subset)."""
    if not cases:
        return es
    import dataclasses

    return dataclasses.replace(es, cases=[c for c in es.cases if c.id in cases])


def cmd_live(configs: list[str], repeats: int, cap: float, tag: str, extra: dict[str, Any],
             cases: set[str] | None = None, label: str = "", first: int = 0) -> None:
    for rep in range(first, first + repeats):
        for config in configs:
            for domain in DOMAINS:
                for split in SPLITS:
                    es = _only(eval_set(domain, split), cases)
                    if not es.cases:
                        continue
                    opts = options(config, cap, extra)
                    multi_query = opts.pop("multi_query", None)
                    system = build_system(BASE, domain, opts)
                    if multi_query:  # P5: original query + guarded rewrites, fused (query_expansion.py)
                        from rdagent.systems.query_expansion import MultiQueryRetrieval, Rewriter

                        rw = Rewriter(provider_from_name(MODEL, effort="low", spend_cap_usd=cap,
                                                         spend_file=SPEND_FILE), MODEL, REWRITES)
                        system.retriever = MultiQueryRetrieval(system.retriever, rw, multi_query)
                    system.name = name(config) + label
                    result = run_eval(system, es, split=split)
                    _save(tag, [{"config": config + label, "mode": "live", "repeat": rep, "domain": domain, "split": split,
                                 "run": result.run_dir.name}])
                    o = result.summary["overall"]
                    print(f"{config} rep{rep} {domain} {split}: {o['answer_correct_n']}/{o['n']} "
                          f"${o['total_cost_usd']} -> {result.run_dir.name}")


def cmd_replay(configs: list[str], source: str, cap: float, tag: str, extra: dict[str, Any],
               repeats: set[int] | None = None) -> None:
    sources = [r for r in json.loads(_ledger(source).read_text(encoding="utf-8"))
               if r["config"] == "A" and r["mode"] == "live" and (repeats is None or r["repeat"] in repeats)]
    for src in sources:
        for config in configs:
            system = build_system(BASE, src["domain"], options(config, cap, extra))
            system.answerer = ReplayAnswerer(system.answerer, RUNS / src["run"])
            system.name = name(config, replay=True)
            result = run_eval(system, eval_set(src["domain"], src["split"]), split=src["split"])
            _save(tag, [{"config": config, "mode": "replay", "repeat": src["repeat"], "domain": src["domain"],
                         "split": src["split"], "run": result.run_dir.name, "source_run": src["run"]}])
            o = result.summary["overall"]
            print(f"{config} replay of rep{src['repeat']} {src['domain']} {src['split']}: "
                  f"{o['answer_correct_n']}/{o['n']} ${o['total_cost_usd']} -> {result.run_dir.name}")


# -- report ----------------------------------------------------------------------------------------

def rows_of(run: str) -> dict[str, dict]:
    lines = (RUNS / run / "cases.jsonl").read_text(encoding="utf-8").splitlines()
    return {r["case_id"]: r for r in map(json.loads, filter(None, lines))}


def traces_of(run: str) -> dict[str, dict]:
    return {t["case_id"]: t for t in map(json.loads, (RUNS / run / "traces.jsonl").read_text(encoding="utf-8").splitlines())}


def model_calls(trace: dict) -> int:
    """Generation calls plus every verifier, second-pass and escalation call (a stage span records one
    usage line even when it made several calls, so the stage's own call count is used)."""
    n = 0
    for s in trace["spans"]:
        a = s["attributes"]
        if s["name"] == "semantic_verify":
            n += a.get("verifier_calls", 0)
        elif s["name"] == "second_pass":
            n += a.get("calls", 0)
        elif a.get("model_call"):
            n += 1
    return n


def case_metrics(row: dict, trace: dict, recorded_latency: float | None) -> dict[str, Any]:
    sc = row["scores"]
    lat = row["totals"]["latency_s"]
    if recorded_latency is not None:  # replay: the recorded generation's time plus this run's stages
        lat = recorded_latency + lat - row["totals"].get("retrieve_s", 0.0)
    return {"correct": bool(sc["answer_correct"]), "answerable": row["answerable"],
            "false_answer": bool(sc.get("false_answer")), "false_decline": bool(sc.get("false_abstention")),
            "facts": sc.get("facts_covered"), "cp": sc.get("citation_precision"), "cr": sc.get("citation_recall"),
            "claims": sc.get("claims") or 0, "claims_unsupported": sc.get("claims_unsupported") or 0,
            "category": row["category"], "cost": row["totals"]["cost_usd"], "latency": lat,
            "calls": model_calls(trace), "error": row["status"] != "ok"}


def _mean(xs: list) -> float | None:
    xs = [x for x in xs if x is not None]
    return round(sum(xs) / len(xs), 4) if xs else None


def _q(xs: list[float], q: float) -> float:
    xs = sorted(xs)
    return round(xs[min(len(xs) - 1, int(q * len(xs)))], 3) if xs else 0.0


def summarize(cases: list[dict[str, Any]]) -> dict[str, Any]:
    ans = [c for c in cases if c["answerable"]]
    una = [c for c in cases if not c["answerable"]]
    multi = [c for c in cases if c["category"] == "multi_doc"]
    claims = sum(c["claims"] for c in cases)
    return {
        "n": len(cases), "correct": sum(c["correct"] for c in cases),
        "answerable_n": len(ans), "answerable_correct": sum(c["correct"] for c in ans),
        "unanswerable_n": len(una), "false_answers": sum(c["false_answer"] for c in una),
        "false_declines": sum(c["false_decline"] for c in ans),
        "facts_covered": _mean([c["facts"] for c in ans]),
        "citation_precision": _mean([c["cp"] for c in cases]), "citation_recall": _mean([c["cr"] for c in ans]),
        "claims": claims, "claims_unsupported_scorer": sum(c["claims_unsupported"] for c in cases),
        "multi_doc_n": len(multi), "multi_doc_correct": sum(c["correct"] for c in multi),
        "cost_per_question": round(sum(c["cost"] for c in cases) / max(1, len(cases)), 6),
        "cost_total": round(sum(c["cost"] for c in cases), 6),
        "p50_latency_s": _q([c["latency"] for c in cases], 0.5), "p95_latency_s": _q([c["latency"] for c in cases], 0.95),
        "calls_per_question": round(sum(c["calls"] for c in cases) / max(1, len(cases)), 3),
        "errors": sum(c["error"] for c in cases),
    }


def cmd_report(tags: list[str]) -> None:
    entries = [e for t in tags for e in json.loads(_ledger(t).read_text(encoding="utf-8"))]
    recorded_latency: dict[tuple[str, str], float] = {}
    for e in entries:
        if e["config"] == "A" and e["mode"] == "live":
            for cid, row in rows_of(e["run"]).items():
                recorded_latency[(e["run"], cid)] = row["totals"]["latency_s"]
    groups: dict[tuple[str, str, int], list[dict]] = {}
    per_case: dict[tuple[str, str, int], dict[str, bool]] = {}
    for e in entries:
        rows, traces = rows_of(e["run"]), traces_of(e["run"])
        key = (e["config"], e["mode"], e["repeat"])
        for cid, row in rows.items():
            rl = recorded_latency.get((e.get("source_run", ""), cid)) if e["mode"] == "replay" else None
            groups.setdefault(key, []).append({**case_metrics(row, traces[cid], rl), "split": e["split"]})
            per_case.setdefault(key, {})[cid] = bool(row["scores"]["answer_correct"])
    report: dict[str, Any] = {"runs": entries, "configurations": {}, "transitions": {}}
    for key, cases in sorted(groups.items()):
        label = f"{key[0]} {key[1]} rep{key[2]}"
        report["configurations"][label] = {
            "all": summarize(cases),
            "dev": summarize([c for c in cases if c["split"] == "dev"]),
            "adversarial": summarize([c for c in cases if c["split"] == "adversarial"]),
        }
    # question-level transitions against A on the same repeat (replay: the very generation it replayed)
    for key in sorted(per_case):
        if key[0] == "A":
            continue
        base = per_case.get(("A", "live", key[2]))
        if not base:
            continue
        cur = per_case[key]
        t = Counter()
        lists: dict[str, list[str]] = {"fixed": [], "broken": []}
        for cid in sorted(set(base) & set(cur)):
            t[f"{'ok' if base[cid] else 'wrong'}->{'ok' if cur[cid] else 'wrong'}"] += 1
            if not base[cid] and cur[cid]:
                lists["fixed"].append(cid)
            if base[cid] and not cur[cid]:
                lists["broken"].append(cid)
        report["transitions"][f"{key[0]} {key[1]} rep{key[2]} vs A rep{key[2]}"] = {**t, **lists}
    # spread over repeats
    spread: dict[str, dict[str, Any]] = {}
    for (config, mode, _), cases in groups.items():
        s = summarize(cases)
        spread.setdefault(f"{config} {mode}", {"correct": [], "n": s["n"], "cost": []})
        spread[f"{config} {mode}"]["correct"].append(s["correct"])
        spread[f"{config} {mode}"]["cost"].append(s["cost_total"])
    for v in spread.values():
        v["mean"] = round(statistics.mean(v["correct"]), 2)
        v["min"], v["max"] = min(v["correct"]), max(v["correct"])
    report["repeats"] = spread
    out = OUT / "report.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"{'configuration':22s} {'all':>9s} {'answerable':>11s} {'false ans':>9s} {'false dec':>9s} "
          f"{'facts':>6s} {'CP':>6s} {'CR':>6s} {'multi':>6s} {'$/q':>9s} {'p50':>6s} {'p95':>6s} {'calls':>6s}")
    for label, r in report["configurations"].items():
        a = r["all"]
        print(f"{label:22s} {a['correct']:>4d}/{a['n']:<4d} {a['answerable_correct']:>5d}/{a['answerable_n']:<5d} "
              f"{a['false_answers']:>4d}/{a['unanswerable_n']:<4d} {a['false_declines']:>9d} {a['facts_covered']!s:>6s} "
              f"{a['citation_precision']!s:>6s} {a['citation_recall']!s:>6s} {a['multi_doc_correct']:>3d}/{a['multi_doc_n']:<2d} "
              f"{a['cost_per_question']:>9.6f} {a['p50_latency_s']:>6.2f} {a['p95_latency_s']:>6.2f} {a['calls_per_question']:>6.2f}")
    for label, t in report["transitions"].items():
        print(label, {k: v for k, v in t.items() if k not in ("fixed", "broken")},
              "fixed", t["fixed"], "broken", t["broken"])
    print(f"-> {out}")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for c in ("record", "live", "replay"):
        p = sub.add_parser(c)
        if c != "record":
            p.add_argument("configs", nargs="+", choices=list(CONFIGS))
        p.add_argument("--repeats", type=int, default=1)
        p.add_argument("--first-repeat", type=int, default=0, help="index of the first repeat (continue a series)")
        p.add_argument("--spend-cap", type=float, default=5.0,
                       help="cumulative ceiling in the phase spend file (a local estimate, not provider-enforced)")
        p.add_argument("--tag", default="phase4")
        p.add_argument("--options", default="{}", help="extra answerer options as JSON")
        p.add_argument("--cases", help="comma-separated case ids to run (default: all)")
        p.add_argument("--label", default="", help="suffix for the configuration name, e.g. -sonnet")
        if c == "replay":
            p.add_argument("--from", dest="source", default="phase4")
            p.add_argument("--source-repeats", help="comma-separated A repeats to replay (default: all)")
    r = sub.add_parser("report")
    r.add_argument("tags", nargs="*", default=["phase4"])
    args = ap.parse_args()
    if args.cmd == "report":
        return cmd_report(args.tags)
    extra = json.loads(args.options)
    cases = set(args.cases.split(",")) if args.cases else None
    if args.cmd == "record":
        return cmd_live(["A"], args.repeats, args.spend_cap, args.tag, extra, cases, args.label, args.first_repeat)
    if args.cmd == "live":
        return cmd_live(args.configs, args.repeats, args.spend_cap, args.tag, extra, cases, args.label,
                        args.first_repeat)
    reps = {int(x) for x in args.source_repeats.split(",")} if args.source_repeats else None
    return cmd_replay(args.configs, args.source, args.spend_cap, args.tag, extra, reps)


if __name__ == "__main__":
    main()
