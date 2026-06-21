"""Tests that the FakeJudge satisfies the Judge interface and is deterministic."""

from __future__ import annotations

from llm_evals_mini import FakeJudge, Judge, Judgment, LabeledExample


def _example(output: str, human_label: str = "pass") -> LabeledExample:
    return LabeledExample(
        id="t",
        prompt="some prompt",
        output=output,
        human_label=human_label,
        criteria="Reply must give a concrete next step.",
    )


def test_fakejudge_is_a_judge():
    assert isinstance(FakeJudge(), Judge)


def test_fakejudge_is_deterministic():
    judge = FakeJudge()
    example = _example("Please go to Settings and click Export.")
    first = judge.judge(example)
    second = judge.judge(example)
    assert first == second


def test_fakejudge_passes_actionable_reply():
    judgment = FakeJudge().judge(
        _example("You can reset your password from the login page.")
    )
    assert judgment.label == "pass"


def test_fakejudge_fails_deflection():
    judgment = FakeJudge().judge(_example("I can't help, contact us later."))
    assert judgment.label == "fail"


def test_fakejudge_fails_empty():
    judgment = FakeJudge().judge(_example(""))
    assert judgment.label == "fail"


def test_judgment_rejects_bad_label():
    import pytest

    with pytest.raises(ValueError):
        Judgment("maybe")
