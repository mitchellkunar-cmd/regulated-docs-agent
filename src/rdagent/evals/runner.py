"""Run a system over an eval set and record everything needed to audit the result.

Each run writes a directory under results/runs/<run_id>/:

    run.json      manifest: run id, time, git commit and whether the tree was dirty, Python version,
                  system name and full config (with its hash), eval-set hash, corpus hash, lock hash,
                  the price table used for cost, and file digests
    cases.jsonl   one line per case: question, answer, citations, retrieved passages, scores, totals
    traces.jsonl  one trace per case (spans with timings, inputs, outputs, tokens and cost)
    summary.json  overall scores, plus breakdowns by category and difficulty
    report.md     the same, as tables a person reads

Then one entry goes into the hash-chained audit ledger, carrying the digests of those files. A
case whose system call raises is recorded as an error and scored as wrong; nothing is dropped.
"""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from rdagent.evals import audit
from rdagent.evals.dataset import EvalSet, load_lock
from rdagent.evals.report import breakdown, markdown_table, summarize
from rdagent.evals.scoring import SCORER_VERSION, error_score, score_case
from rdagent.evals.system import AnswerSystem
from rdagent.evals.trace import PRICES_PER_MTOK, Tracer
from rdagent.ingest import PASSAGES, load_passages

ROOT = Path(__file__).resolve().parents[3]
RUNS = ROOT / "results" / "runs"
LEDGER = ROOT / "evals" / "audit" / "ledger.jsonl"


def _git() -> dict[str, Any]:
    def run(*args: str) -> str:
        try:
            return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            return ""

    # The ledger and baselines are written by the harness itself, so they don't make a run "dirty".
    status = run("status", "--porcelain", "--", ".", ":!evals/audit/ledger.jsonl", ":!evals/baselines")
    return {"commit": run("rev-parse", "HEAD") or None, "dirty": bool(status)}


def _hash_obj(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class RunResult:
    run_id: str
    run_dir: Path
    summary: dict[str, Any]


def run_eval(
    system: AnswerSystem,
    eval_set: EvalSet,
    *,
    runs_dir: Path = RUNS,
    ledger: Path | None = LEDGER,
    passages_dir: Path = PASSAGES,
    split: str = "all",
) -> RunResult:
    started = datetime.now(UTC)
    tag = "" if split == "all" else f"-{split}"
    run_id = f"{started:%Y%m%dT%H%M%SZ}-{system.name}-{eval_set.domain}{tag}-{uuid.uuid4().hex[:6]}"
    run_dir = runs_dir / run_id
    run_dir.mkdir(parents=True)

    rows: list[dict[str, Any]] = []
    traces: list[dict[str, Any]] = []
    passage_text: dict | None = None  # loaded on first need, to check claims against what they cite
    for case in eval_set.cases:
        tracer = Tracer(case.id)
        status, error, answer = "ok", None, None
        try:
            with tracer.span("case", case_id=case.id, question=case.question):
                answer = system.answer(case.question, tracer)
        except Exception as exc:  # noqa: BLE001 - any failure is recorded and scored as wrong, never skipped
            status, error = "error", f"{type(exc).__name__}: {exc}"
        if answer and answer.claims and passage_text is None:
            passage_text = load_passages(eval_set.domain, passages_dir)
        scores = score_case(case, answer, passage_text) if answer else error_score(case)
        rows.append({
            "case_id": case.id,
            "category": case.category.value,
            "difficulty": case.difficulty.value,
            "answerable": case.answerable,
            "question": case.question,
            "status": status,
            "error": error,
            "answer": answer.text if answer else None,
            "abstained": answer.abstained if answer else None,
            "citations": [c.passage_id for c in answer.citations] if answer else [],
            "retrieved": [c.passage_id for c in answer.retrieved] if answer else [],
            "claims": ([{"text": cl.text, "citations": [c.passage_id for c in cl.citations]} for cl in answer.claims]
                       if answer else []),
            "support": answer.support if answer else None,
            "outcome": answer.outcome if answer else None,
            "sufficiency": answer.sufficiency if answer else None,
            "gold_citations": [c.passage_id for c in case.gold_citations],
            "scores": scores.to_dict(),
            "totals": tracer.totals(),
            "trace_id": tracer.trace_id,
        })
        traces.append(tracer.to_dict())

    summary = {
        "overall": summarize(rows),
        "by_category": breakdown(rows, "category"),
        "by_difficulty": breakdown(rows, "difficulty"),
    }
    config = system.config()
    passages_file = passages_dir / f"{eval_set.domain}.jsonl"
    manifest = {
        "run_id": run_id,
        "started": started.isoformat(timespec="seconds"),
        "finished": datetime.now(UTC).isoformat(timespec="seconds"),
        "git": _git(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "system": {"name": system.name, "config": config, "config_sha256": _hash_obj(config)},
        "eval_set": {"domain": eval_set.domain, "split": split, "cases": len(eval_set.cases),
                     "sha256": eval_set.sha256},
        "corpus": {"passages_sha256": audit.file_digest(passages_file)},
        "lock_sha256": _hash_obj(load_lock(eval_set.domain)),
        "scorer": SCORER_VERSION,
        "prices_per_mtok": PRICES_PER_MTOK,
    }

    def dump_jsonl(name: str, items: list[dict[str, Any]]) -> Path:
        path = run_dir / name
        path.write_text("".join(json.dumps(i, ensure_ascii=False) + "\n" for i in items), encoding="utf-8", newline="\n")
        return path

    files = [dump_jsonl("cases.jsonl", rows), dump_jsonl("traces.jsonl", traces)]
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n")
    (run_dir / "report.md").write_text(render_report(manifest, summary, rows), encoding="utf-8", newline="\n")
    files += [run_dir / "summary.json", run_dir / "report.md"]
    manifest["files"] = {p.name: audit.file_digest(p) for p in files}
    (run_dir / "run.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n")

    if ledger is not None:
        audit.append(ledger, "eval_run", {
            "run_id": run_id,
            "system": system.name,
            "system_config_sha256": manifest["system"]["config_sha256"],
            "domain": eval_set.domain,
            "split": split,
            "eval_set_sha256": eval_set.sha256,
            "passages_sha256": manifest["corpus"]["passages_sha256"],
            "git_commit": manifest["git"]["commit"],
            "git_dirty": manifest["git"]["dirty"],
            "run_json_sha256": audit.file_digest(run_dir / "run.json"),
            "overall": summary["overall"],
        })
    return RunResult(run_id, run_dir, summary)


def render_report(manifest: dict[str, Any], summary: dict[str, Any], rows: list[dict[str, Any]]) -> str:
    git = manifest["git"]
    out = [
        f"# Eval run {manifest['run_id']}",
        "",
        f"- System: `{manifest['system']['name']}` (config {manifest['system']['config_sha256'][:12]})",
        (f"- Eval set: {manifest['eval_set']['domain']}, {manifest['eval_set']['cases']} cases "
         f"(sha256 {manifest['eval_set']['sha256'][:12]})"),
        f"- Corpus passages: sha256 {manifest['corpus']['passages_sha256'][:12]}",
        f"- Code: {git['commit'] or 'unknown'}{' (uncommitted changes)' if git['dirty'] else ''}",
        "",
        "## Overall",
        "",
        markdown_table({manifest["system"]["name"]: summary["overall"]}),
        "## By category",
        "",
        markdown_table(summary["by_category"], "Category"),
        "## By difficulty",
        "",
        markdown_table(summary["by_difficulty"], "Difficulty"),
        "## Failed cases",
        "",
    ]
    failed = [r for r in rows if not r["scores"]["answer_correct"]]
    if not failed:
        out.append("None.")
    for r in failed:
        why = r["error"] or ("abstained" if r["abstained"] else "answered" if not r["answerable"] else
                             f"facts {r['scores']['facts_covered']}, citation recall {r['scores']['citation_recall']}")
        out.append(f"- `{r['case_id']}` ({r['category']}): {why}. Gold: {', '.join(r['gold_citations']) or 'none'}. "
                   f"Retrieved: {', '.join(r['retrieved'][:5]) or 'none'}")
    return "\n".join(out) + "\n"
