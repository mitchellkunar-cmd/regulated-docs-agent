"""How often the deterministic modality, coverage, negation and exception signals fire on the claim
benchmark (evals/claims/claims.jsonl), by item type and label. No model calls.

    python scripts/modality_signal_rates.py

The signals are hints passed to the semantic verifier, not rejections; a signal on a supported item
is a false flag the verifier must overrule, a signal on an unsupported item is a useful hint.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

from rdagent.answer.modality import signals
from rdagent.ingest import load_passages

ROOT = Path(__file__).resolve().parents[1]
CLAIMS = ROOT / "evals" / "claims" / "claims.jsonl"
OUT = ROOT / "results" / "bench" / "modality_signals.json"


def main() -> None:
    items = [json.loads(x) for x in CLAIMS.read_text(encoding="utf-8").splitlines() if x.strip()]
    passages = {d: load_passages(d) for d in {i["domain"] for i in items}}
    by_type: dict[str, Counter] = defaultdict(Counter)
    kinds: dict[str, Counter] = defaultdict(Counter)
    for i in items:
        p = passages[i["domain"]][i["passage_id"]]
        found = signals(i["claim"], [p.text])
        key = f"{i['type']} ({i['label']})"
        by_type[key]["n"] += 1
        by_type[key]["flagged"] += bool(found)
        for s in found:
            kinds[key][s.kind] += 1
    total = Counter()
    for k, c in by_type.items():
        label = k.rsplit("(", 1)[1].rstrip(")")
        total[f"{label}_n"] += c["n"]
        total[f"{label}_flagged"] += c["flagged"]
    report = {"items": len(items), "by_type": {k: {**by_type[k], "kinds": dict(kinds[k])} for k in sorted(by_type)},
              "totals": dict(total)}
    OUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    for k in sorted(by_type):
        print(f"{k:32s} {by_type[k]['flagged']:>3d}/{by_type[k]['n']:<3d} {dict(kinds[k])}")
    print(dict(total), f"-> {OUT}")


if __name__ == "__main__":
    main()
