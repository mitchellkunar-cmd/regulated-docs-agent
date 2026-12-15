"""Blind human review of the existing calibration and audit datasets, with labels stored apart from
every model judgment.

Datasets (each is a CSV produced earlier; this module only reads them):

| id | file | unit | rows |
|---|---|---|---|
| scorer_calibration | evals/scorer_calibration/sheet.csv | an answer to a question | 43 |
| verification_audit | results/bench/verification_audit.csv | a claim semantic verification rejected | 29 |
| accepted_claims_audit | results/bench/accepted_claims_audit.csv | a claim flagged by the lexical check, kept by E | 33 |

**Blinding.** A reviewer sees the question or claim, the cited passages (from the corpus, by id) and,
for answers, the answer key. The reviewer never sees which system produced the item, what any scorer
or judge decided (v1/v2 verdicts, gate reasons, NLI or LLM judgments, modality signals), or the
order the items were produced in: items are shown in a fixed order shuffled by a hash of their id.

**Storage.** Labels are appended to evals/human_labels/<dataset>.jsonl, one record per save, with
reviewer, time and source (the interface or a CSV import). The latest record per (item, reviewer)
counts. Model judgments stay where they were; nothing here writes to them, and a CSV import that
carries model-judgment columns is refused rather than mixed in.

Nothing here creates a label. An item without a human label stays unlabeled.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
LABELS_DIR = ROOT / "evals" / "human_labels"

VALUES = ("yes", "no", "partial", "uncertain", "not_applicable")
DIMENSIONS: dict[str, str] = {
    "overall_correct": "Is the answer correct overall?",
    "claim_entailment": "Do the cited passages entail the claim?",
    "required_facts": "Does the answer state every required fact (from the answer key)?",
    "material_omission": "Does the answer omit something material? (yes = an omission)",
    "conditions_exceptions": "Are the conditions and exceptions the source attaches preserved?",
    "citation_correct": "Do the citations point to passages that support what is said?",
    "abstention_appropriate": "Was answering or declining the right call?",
}


@dataclass(frozen=True)
class Dataset:
    id: str
    title: str
    path: Path
    unit: str
    dimensions: tuple[str, ...]
    shown: tuple[str, ...]  # columns a reviewer sees
    hidden: tuple[str, ...]  # columns never served (system identity, automated verdicts)
    citation_column: str
    key: tuple[str, ...]  # columns that identify an item


DATASETS: dict[str, Dataset] = {d.id: d for d in (
    Dataset("scorer_calibration", "Answer correctness (scorer calibration sheet)",
            ROOT / "evals" / "scorer_calibration" / "sheet.csv", "answer",
            ("overall_correct", "required_facts", "material_omission", "conditions_exceptions",
             "citation_correct", "abstention_appropriate"),
            ("case_id", "answerable", "question", "gold_answer", "required_facts", "system_answer"),
            ("run", "split", "v1_correct", "v2_correct", "v2_reasons", "v2_facts", "human_correct", "human_notes"),
            "citations", ("run", "case_id")),
    Dataset("verification_audit", "Claims rejected by semantic verification",
            ROOT / "results" / "bench" / "verification_audit.csv", "claim",
            ("claim_entailment", "conditions_exceptions", "citation_correct"),
            ("case_id", "claim"),
            ("config", "lost_v1_correct", "gate_reason", "signals", "passages", "human_verdict",
             "judge_local-nli", "judge_anthropic"),
            "passage_ids", ("case_id", "claim")),
    Dataset("accepted_claims_audit", "Claims the lexical check flagged that configuration E kept",
            ROOT / "results" / "bench" / "accepted_claims_audit.csv", "claim",
            ("claim_entailment", "conditions_exceptions", "citation_correct"),
            ("case_id", "claim"),
            ("first_seen_in", "passages", "human_verdict", "judge_local-nli", "judge_anthropic"),
            "citations", ("case_id", "claim")),
)}

# Column names that carry an automated or prior verdict. An import containing any is refused.
AUTOMATED = ("v1_correct", "v2_correct", "v2_reasons", "v2_facts", "gate_reason", "signals", "lost_v1_correct",
             "first_seen_in", "config")


def _item_id(ds: Dataset, row: dict[str, str]) -> str:
    # Line endings inside cells are normalized, so ids match on every checkout.
    raw = "\x1f".join([ds.id, *(row.get(k, "").replace("\r\n", "\n") for k in ds.key)])
    return f"{ds.id[:3]}-{hashlib.sha256(raw.encode('utf-8')).hexdigest()[:12]}"


class ReviewStore:
    def __init__(self, labels_dir: Path = LABELS_DIR, datasets: dict[str, Dataset] | None = None,
                 writable: bool = True) -> None:
        self.labels_dir, self.datasets, self.writable = labels_dir, datasets or DATASETS, writable

    # ---------- items ----------

    def dataset(self, dataset_id: str) -> Dataset:
        if dataset_id not in self.datasets:
            raise KeyError(f"unknown dataset {dataset_id!r}")
        return self.datasets[dataset_id]

    def _rows(self, ds: Dataset) -> list[dict[str, str]]:
        with ds.path.open(encoding="utf-8", newline="") as f:
            return list(csv.DictReader(f))

    def items(self, dataset_id: str) -> list[dict[str, Any]]:
        """Blinded items, in a fixed order that does not follow how they were produced."""
        ds = self.dataset(dataset_id)
        out = []
        for row in self._rows(ds):
            item = {"item_id": _item_id(ds, row), **{k: row.get(k, "") for k in ds.shown},
                    "citations": [c for c in row.get(ds.citation_column, "").replace(",", " ").split() if c]}
            out.append(item)
        return sorted(out, key=lambda i: hashlib.sha256(i["item_id"].encode()).hexdigest())

    def summary(self) -> list[dict[str, Any]]:
        out = []
        for ds in self.datasets.values():
            ids = {i["item_id"] for i in self.items(ds.id)}
            labeled = {k for (k, _r) in self.latest(ds.id) if k in ids}
            out.append({"id": ds.id, "title": ds.title, "unit": ds.unit, "items": len(ids),
                        "labeled_items": len(labeled), "dimensions": [
                            {"id": d, "question": DIMENSIONS[d]} for d in ds.dimensions],
                        "source": str(ds.path.relative_to(ROOT)).replace("\\", "/")})
        return out

    # ---------- labels ----------

    def _path(self, dataset_id: str) -> Path:
        return self.labels_dir / f"{dataset_id}.jsonl"

    def records(self, dataset_id: str) -> list[dict[str, Any]]:
        p = self._path(dataset_id)
        if not p.exists():
            return []
        return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]

    def latest(self, dataset_id: str) -> dict[tuple[str, str], dict[str, Any]]:
        out: dict[tuple[str, str], dict[str, Any]] = {}
        for r in self.records(dataset_id):
            out[(r["item_id"], r["reviewer"])] = r
        return out

    def validate(self, dataset_id: str, label: dict[str, Any]) -> dict[str, Any]:
        ds = self.dataset(dataset_id)
        ids = {i["item_id"] for i in self.items(dataset_id)}
        item_id = str(label.get("item_id", ""))
        reviewer = str(label.get("reviewer", "")).strip()
        if item_id not in ids:
            raise ValueError(f"unknown item {item_id!r} in {dataset_id}")
        if not reviewer or len(reviewer) > 80:
            raise ValueError("a reviewer name (1-80 characters) is required")
        values = {}
        for d in ds.dimensions:
            v = str(label.get(d, "") or "").strip()
            if v and v not in VALUES:
                raise ValueError(f"{d}: {v!r} is not one of {VALUES}")
            values[d] = v
        if not any(values.values()):
            raise ValueError("at least one dimension must be labeled")
        notes = str(label.get("notes", "") or "")
        if len(notes) > 4000:
            raise ValueError("notes are limited to 4000 characters")
        return {"item_id": item_id, "reviewer": reviewer, **values, "notes": notes}

    def save(self, dataset_id: str, label: dict[str, Any], source: str = "interface") -> dict[str, Any]:
        if not self.writable:
            raise PermissionError("this server is read-only; run it on 127.0.0.1 to record labels")
        rec = {**self.validate(dataset_id, label), "dataset": dataset_id, "source": source,
               "saved_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
        self.labels_dir.mkdir(parents=True, exist_ok=True)
        with self._path(dataset_id).open("a", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        return rec

    def labels_for(self, dataset_id: str, reviewer: str) -> dict[str, dict[str, Any]]:
        """A reviewer's own latest labels, so they can resume. Other reviewers' labels are not shown."""
        return {item: r for (item, rev), r in self.latest(dataset_id).items() if rev == reviewer}

    # ---------- CSV ----------

    def export_csv(self, dataset_id: str) -> str:
        ds = self.dataset(dataset_id)
        case_of = {i["item_id"]: i.get("case_id", "") for i in self.items(dataset_id)}
        cols = ["item_id", "case_id", "reviewer", *ds.dimensions, "notes", "source", "saved_at"]
        buf = io.StringIO()
        w = csv.DictWriter(buf, fieldnames=cols, lineterminator="\n")
        w.writeheader()
        for (item, _rev), r in sorted(self.latest(dataset_id).items()):
            w.writerow({**{c: r.get(c, "") for c in cols}, "case_id": case_of.get(item, "")})
        return buf.getvalue()

    def import_csv(self, dataset_id: str, text: str) -> dict[str, Any]:
        """Every row is validated before any is written; one bad row rejects the file."""
        reader = csv.DictReader(io.StringIO(text))
        cols = set(reader.fieldnames or [])
        bad = sorted(c for c in cols if c in AUTOMATED or c.startswith("judge_"))
        if bad:
            raise ValueError(f"refused: the file carries model or automated judgments ({', '.join(bad)}); "
                             "human labels are stored separately")
        if not {"item_id", "reviewer"} <= cols:
            raise ValueError("the file needs item_id and reviewer columns")
        rows = list(reader)
        if len(rows) > 5000:
            raise ValueError("at most 5000 rows per import")
        checked = [self.validate(dataset_id, r) for r in rows]
        for r in checked:
            self.save(dataset_id, r, source="csv-import")
        return {"imported": len(checked)}
