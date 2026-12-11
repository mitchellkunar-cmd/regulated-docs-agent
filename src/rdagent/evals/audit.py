"""Tamper-evident audit ledger.

Each recorded eval run, eval-set change and baseline promotion appends one entry to
evals/audit/ledger.jsonl. Every entry stores the SHA-256 of the entry before it, so editing,
reordering or deleting any past entry breaks the chain, and `verify_chain` reports exactly where.

Entries also carry digests of the files they describe (the run manifest, the per-case results,
the traces), so a results table in the README can be traced back to the exact run, eval set,
corpus and code that produced it.
"""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

GENESIS = "0" * 64


def file_digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _entry_hash(entry: dict[str, Any]) -> str:
    body = {k: v for k, v in entry.items() if k != "hash"}
    return hashlib.sha256(json.dumps(body, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def read_ledger(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def append(path: Path, event: str, data: dict[str, Any], actor: str = "eval-harness") -> dict[str, Any]:
    """Append one entry, chained to the last. Refuses to write onto a ledger that fails verification."""
    entries = read_ledger(path)
    problems = verify_chain(entries)
    if problems:
        raise RuntimeError(f"audit ledger is broken, not appending: {problems[0]}")
    entry: dict[str, Any] = {
        "seq": len(entries) + 1,
        "time": datetime.now(UTC).isoformat(timespec="seconds"),
        "event": event,
        "actor": actor,
        "data": data,
        "prev_hash": entries[-1]["hash"] if entries else GENESIS,
    }
    entry["hash"] = _entry_hash(entry)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    return entry


def verify_chain(entries: list[dict[str, Any]]) -> list[str]:
    problems = []
    prev = GENESIS
    for i, e in enumerate(entries, start=1):
        if e.get("seq") != i:
            problems.append(f"entry {i}: sequence number is {e.get('seq')}")
        if e.get("prev_hash") != prev:
            problems.append(f"entry {i}: does not chain to the entry before it")
        if _entry_hash(e) != e.get("hash"):
            problems.append(f"entry {i}: contents changed after it was written")
        prev = e.get("hash", "")
    return problems
