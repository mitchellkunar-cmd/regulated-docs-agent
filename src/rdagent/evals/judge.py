"""LLM-as-judge validation.

A judge is only trusted after it agrees with human labels. Each judge criterion is binary
(pass/fail), and its agreement with hand labels is reported as TPR and TNR, so a judge that
passes everything cannot hide behind a high accuracy number.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class JudgeAgreement:
    true_positive_rate: float
    true_negative_rate: float
    n_positive: int
    n_negative: int

    def trusted(self, min_tpr: float = 0.9, min_tnr: float = 0.9) -> bool:
        return self.true_positive_rate >= min_tpr and self.true_negative_rate >= min_tnr


def judge_agreement(human: Sequence[bool], judge: Sequence[bool]) -> JudgeAgreement:
    """Compare judge verdicts with human labels on the same answers (True = pass)."""
    if len(human) != len(judge):
        raise ValueError("human and judge label lists differ in length")
    pos = [j for h, j in zip(human, judge, strict=True) if h]
    neg = [j for h, j in zip(human, judge, strict=True) if not h]
    if not pos or not neg:
        raise ValueError("validation needs both human-passed and human-failed examples")
    return JudgeAgreement(
        true_positive_rate=sum(pos) / len(pos),
        true_negative_rate=sum(not j for j in neg) / len(neg),
        n_positive=len(pos),
        n_negative=len(neg),
    )
