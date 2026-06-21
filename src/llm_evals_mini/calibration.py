"""Calibration: measure how well a judge agrees with human labels.

We report two numbers:

- accuracy: fraction of examples where the judge matched the human label.
- Cohen's kappa: agreement corrected for chance. Accuracy alone is misleading
  when one label dominates; kappa accounts for the agreement you would expect
  by chance. kappa = 1.0 is perfect, 0.0 is chance-level, < 0 is worse than
  chance.

A judge you have not calibrated is a judge you cannot trust.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from llm_evals_mini.dataset import LabeledExample
from llm_evals_mini.judge import Judge, Judgment

_LABELS = ("pass", "fail")


def accuracy(human: list[str], judge: list[str]) -> float:
    """Fraction of positions where the two label lists agree.

    Args:
        human: Ground-truth labels.
        judge: Judge-produced labels, same length as ``human``.

    Returns:
        Agreement fraction in [0.0, 1.0].
    """
    _check_pair(human, judge)
    matches = sum(1 for h, j in zip(human, judge, strict=True) if h == j)
    return matches / len(human)


def cohens_kappa(human: list[str], judge: list[str]) -> float:
    """Cohen's kappa for two raters over the same items.

    Args:
        human: Ground-truth labels (each "pass" or "fail").
        judge: Judge-produced labels, same length as ``human``.

    Returns:
        Kappa in [-1.0, 1.0]. Returns 1.0 when both raters are constant and
        identical, and 0.0 when observed agreement equals chance agreement.
    """
    _check_pair(human, judge)
    n = len(human)

    observed = accuracy(human, judge)

    # Expected agreement under independence: sum over labels of
    # P(human=label) * P(judge=label).
    expected = 0.0
    for label in _LABELS:
        p_human = human.count(label) / n
        p_judge = judge.count(label) / n
        expected += p_human * p_judge

    if expected >= 1.0:
        # Both raters used a single label for every item. Perfect agreement
        # if they chose the same label, else total disagreement.
        return 1.0 if observed == 1.0 else 0.0

    return (observed - expected) / (1.0 - expected)


@dataclass(frozen=True)
class CalibrationResult:
    """Outcome of calibrating a judge against human labels.

    Attributes:
        n: Number of examples graded.
        accuracy: Fraction the judge matched humans on.
        kappa: Cohen's kappa vs humans.
        confusion: Counts keyed by (human_label, judge_label).
        per_example: (example_id, human_label, judgment) for each example.
    """

    n: int
    accuracy: float
    kappa: float
    confusion: dict[tuple[str, str], int] = field(default_factory=dict)
    per_example: list[tuple[str, str, Judgment]] = field(default_factory=list)

    def summary(self) -> str:
        """One-line human-readable summary."""
        return (
            f"n={self.n}  accuracy={self.accuracy:.3f}  "
            f"kappa={self.kappa:.3f}"
        )


def calibrate(judge: Judge, examples: list[LabeledExample]) -> CalibrationResult:
    """Run ``judge`` over ``examples`` and score it against the human labels.

    The judge never sees ``human_label``, so the comparison is honest.

    Args:
        judge: Any object implementing the Judge interface.
        examples: Labeled examples to grade.

    Returns:
        A CalibrationResult with accuracy, kappa, confusion matrix, and the
        per-example judgments.
    """
    if not examples:
        raise ValueError("cannot calibrate on an empty example set")

    human_labels: list[str] = []
    judge_labels: list[str] = []
    confusion: dict[tuple[str, str], int] = {
        (h, j): 0 for h in _LABELS for j in _LABELS
    }
    per_example: list[tuple[str, str, Judgment]] = []

    for example in examples:
        judgment = judge.judge(example)
        human_labels.append(example.human_label)
        judge_labels.append(judgment.label)
        confusion[(example.human_label, judgment.label)] += 1
        per_example.append((example.id, example.human_label, judgment))

    return CalibrationResult(
        n=len(examples),
        accuracy=accuracy(human_labels, judge_labels),
        kappa=cohens_kappa(human_labels, judge_labels),
        confusion=confusion,
        per_example=per_example,
    )


def _check_pair(human: list[str], judge: list[str]) -> None:
    if len(human) != len(judge):
        raise ValueError(
            f"label lists differ in length: {len(human)} vs {len(judge)}"
        )
    if not human:
        raise ValueError("label lists are empty")
    for label in (*human, *judge):
        if label not in _LABELS:
            raise ValueError(f"unexpected label {label!r}; expected one of {_LABELS}")
