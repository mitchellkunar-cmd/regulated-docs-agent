"""Provider-agnostic evaluation judges, kept separate from the production verifier.

The review's rule: the production verifier must never be the sole judge of its own outputs. Every
judge here records its family (deterministic, local-nli, anthropic, openai, human), its model and its
prompt hash, and `independence()` says whether a judge may grade outputs produced through a given
gate:

    independent      a different family, or human labels
    same-family      same provider family, different model: usable only alongside another judge
    not-independent  the same model as the gate (or the same deterministic check): never the sole judge

Judges:

    DeterministicJudge   the lexical checker (verify.py)
    NLIJudge             the local cross-encoder (semantic.NLIVerifier); no network
    AnthropicJudge       any Claude model through a (spend-capped) ModelProvider
    OpenAIJudge          an OpenAI model through an injected transport. Paid OpenAI calls are not
                         authorized in this phase: it refuses unless constructed with authorized=True,
                         and nothing in the repository constructs it that way
    HumanLabelJudge      adjudicated human labels from the blind review (scripts/review_adjudicate.py)

Scorer v1 (scoring.py) is unchanged and remains the reported score; these judges are for auditing.
"""

from __future__ import annotations

import csv
import hashlib
import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from rdagent.evals.judge import JudgeAgreement, judge_agreement

VERDICTS = ("supported", "not_supported", "contradicted", "uncertain")


@dataclass(frozen=True)
class Judgment:
    verdict: str  # one of VERDICTS
    reason: str = ""
    usd: float = 0.0
    judge: str = ""

    @property
    def supported(self) -> bool:
        return self.verdict == "supported"


@dataclass(frozen=True)
class JudgeInfo:
    family: str  # deterministic | local-nli | anthropic | openai | human
    model: str
    prompt_sha256: str = ""
    notes: dict[str, Any] = field(default_factory=dict)


class Judge(Protocol):
    info: JudgeInfo

    def judge_claim(self, claim: str, passages: list[str]) -> Judgment: ...


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _from_verdict(v, name: str) -> Judgment:
    label = v.label if v.label in VERDICTS else ("supported" if v.supported else "not_supported")
    return Judgment(label, v.reason, getattr(v, "usd", 0.0), name)


class DeterministicJudge:
    def __init__(self) -> None:
        from rdagent.answer.semantic import LexicalVerifier

        self.v = LexicalVerifier()
        self.info = JudgeInfo("deterministic", "lexical")

    def judge_claim(self, claim: str, passages: list[str]) -> Judgment:
        return _from_verdict(self.v.check(claim, passages), "deterministic")


class NLIJudge:
    def __init__(self, verifier=None) -> None:
        from rdagent.answer.semantic import NLIVerifier

        self.v = verifier or NLIVerifier()
        self.info = JudgeInfo("local-nli", "cross-encoder/nli-deberta-v3-small",
                              notes={"threshold": getattr(self.v, "threshold", None)})

    def judge_claim(self, claim: str, passages: list[str]) -> Judgment:
        return _from_verdict(self.v.check(claim, passages), "local-nli")


class AnthropicJudge:
    """The claim-verification prompt (semantic.LLM_SYSTEM) on any Claude model."""

    def __init__(self, provider) -> None:
        from rdagent.answer.semantic import LLM_SYSTEM, LLMVerifier

        self.v = LLMVerifier(provider)
        self.info = JudgeInfo("anthropic", provider.model, _sha(LLM_SYSTEM))

    def judge_claim(self, claim: str, passages: list[str]) -> Judgment:
        return _from_verdict(self.v.check(claim, passages), f"anthropic/{self.info.model}")


class OpenAIJudge:
    """Same prompt and schema on an OpenAI model. `transport(system, user, schema) -> dict` is injected
    (so tests and any future authorized run choose the client); it must return {"verdict", "reason"}."""

    def __init__(self, model: str, transport: Callable[[str, str, dict], dict], *, authorized: bool = False) -> None:
        from rdagent.answer.semantic import LLM_SYSTEM

        self.model, self.transport, self.authorized = model, transport, authorized
        self.info = JudgeInfo("openai", model, _sha(LLM_SYSTEM))

    def judge_claim(self, claim: str, passages: list[str]) -> Judgment:
        from rdagent.answer.semantic import LLM_SCHEMA, LLM_SYSTEM

        if not self.authorized:
            raise PermissionError("paid OpenAI calls are not authorized; construct with authorized=True only "
                                  "after separate approval")
        user = "\n\n".join(f"<passage>\n{t}\n</passage>" for t in passages) + f"\n\n<claim>{claim}</claim>"
        try:
            data = self.transport(LLM_SYSTEM, user, LLM_SCHEMA)
        except Exception as exc:  # noqa: BLE001 - a failed judgment is uncertain, never a pass
            return Judgment("uncertain", f"judge error: {exc}", 0.0, f"openai/{self.model}")
        verdict = data.get("verdict") if data.get("verdict") in VERDICTS else "uncertain"
        return Judgment(verdict, str(data.get("reason", ""))[:500], 0.0, f"openai/{self.model}")


class HumanLabelJudge:
    """Adjudicated human labels, keyed by (claim id) or by the exact claim text. A claim nobody
    labeled is "uncertain": human labels are never invented."""

    def __init__(self, path: Path, key: str = "claim") -> None:
        self.labels: dict[str, str] = {}
        with path.open(encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                if row.get("verdict") in VERDICTS:
                    self.labels[row[key]] = row["verdict"]
        self.info = JudgeInfo("human", "adjudicated", notes={"labels": len(self.labels), "source": str(path)})

    def judge_claim(self, claim: str, passages: list[str]) -> Judgment:
        return Judgment(self.labels.get(claim, "uncertain"), "human label" if claim in self.labels else "unlabeled",
                        0.0, "human")


def independence(gate: dict[str, Any], judge: JudgeInfo) -> str:
    """gate: {"family": ..., "model": ...} of the production verifier whose outputs are graded."""
    if judge.family == "human":
        return "independent"
    if judge.family != gate.get("family"):
        return "independent"
    if judge.model == gate.get("model"):
        return "not-independent"
    return "same-family"


def require_independent(gate: dict[str, Any], judges: Sequence[JudgeInfo]) -> None:
    """At least one judge must be independent of the gate; otherwise grading is refused."""
    if not any(independence(gate, j) == "independent" for j in judges):
        raise ValueError(f"no judge is independent of the gate {gate}: the production verifier must not "
                         "be the sole judge of its own outputs")


def agreement_with_humans(judge: Judge, items: Sequence[dict[str, Any]], human: HumanLabelJudge) -> dict[str, Any]:
    """Agreement on items a human labeled (items: {"claim", "passages"}); uncertain judgments are
    counted, not dropped, so a judge cannot improve its score by abstaining."""
    pairs, uncertain = [], 0
    for it in items:
        h = human.judge_claim(it["claim"], it["passages"])
        if h.verdict == "uncertain":
            continue
        j = judge.judge_claim(it["claim"], it["passages"])
        uncertain += j.verdict == "uncertain"
        pairs.append((h.supported, j.supported))
    out: dict[str, Any] = {"judge": json.loads(json.dumps(judge.info.__dict__)), "labeled": len(pairs),
                           "judge_uncertain": uncertain}
    if pairs and any(h for h, _ in pairs) and any(not h for h, _ in pairs):
        a: JudgeAgreement = judge_agreement([h for h, _ in pairs], [j for _, j in pairs])
        out.update(tpr=round(a.true_positive_rate, 4), tnr=round(a.true_negative_rate, 4),
                   n_positive=a.n_positive, n_negative=a.n_negative, trusted=a.trusted())
    else:
        out["note"] = "needs both human-supported and human-unsupported labels"
    return out
