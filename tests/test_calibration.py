"""Tests for the kappa/accuracy computation and end-to-end calibration."""

from __future__ import annotations

import pytest

from llm_evals_mini import (
    FakeJudge,
    accuracy,
    calibrate,
    cohens_kappa,
    load_fixture,
)


def test_accuracy_perfect():
    labels = ["pass", "fail", "pass"]
    assert accuracy(labels, labels) == 1.0


def test_accuracy_half():
    human = ["pass", "fail", "pass", "fail"]
    judge = ["pass", "fail", "fail", "pass"]
    assert accuracy(human, judge) == 0.5


def test_kappa_perfect_agreement():
    human = ["pass", "fail", "pass", "fail"]
    assert cohens_kappa(human, human) == 1.0


def test_kappa_chance_level_is_zero():
    # Judge agrees on exactly the chance-expected number of items.
    # human: 2 pass / 2 fail; judge: 2 pass / 2 fail; observed agreement 0.5.
    # expected = 0.5*0.5 + 0.5*0.5 = 0.5, so kappa = 0.
    human = ["pass", "pass", "fail", "fail"]
    judge = ["pass", "fail", "pass", "fail"]
    assert cohens_kappa(human, judge) == pytest.approx(0.0)


def test_kappa_worse_than_chance_is_negative():
    human = ["pass", "pass", "fail", "fail"]
    judge = ["fail", "fail", "pass", "pass"]
    assert cohens_kappa(human, judge) < 0.0


def test_kappa_known_value():
    # 10 items. human: 6 pass / 4 fail. judge: 5 pass / 5 fail.
    # human = [p,p,p,p,p,p,f,f,f,f], judge = [p,p,p,p,p,f,f,f,f,f].
    # observed agreement: positions 1-5 match, position 6 differs,
    # positions 7-10 match -> 9/10 = 0.9.
    # expected = 0.6*0.5 + 0.4*0.5 = 0.5.
    # kappa = (0.9 - 0.5) / (1 - 0.5) = 0.8.
    human = ["pass"] * 6 + ["fail"] * 4
    judge = ["pass"] * 5 + ["fail"] * 5
    assert cohens_kappa(human, judge) == pytest.approx(0.8)


def test_kappa_both_constant_same_label():
    human = ["pass", "pass", "pass"]
    judge = ["pass", "pass", "pass"]
    assert cohens_kappa(human, judge) == 1.0


def test_kappa_both_constant_different_label():
    human = ["pass", "pass", "pass"]
    judge = ["fail", "fail", "fail"]
    assert cohens_kappa(human, judge) == 0.0


def test_mismatched_lengths_raise():
    with pytest.raises(ValueError):
        cohens_kappa(["pass"], ["pass", "fail"])


def test_unexpected_label_raises():
    with pytest.raises(ValueError):
        accuracy(["pass", "maybe"], ["pass", "fail"])


def test_calibrate_fakejudge_on_bundled_fixture_is_reproducible():
    examples = load_fixture()
    result = calibrate(FakeJudge(), examples)

    # The bundled fixture has 20 examples.
    assert result.n == 20
    # FakeJudge agrees with humans on every example in this fixture.
    assert result.accuracy == pytest.approx(1.0)
    assert result.kappa == pytest.approx(1.0)
    # Confusion matrix off-diagonals are zero on perfect agreement.
    assert result.confusion[("pass", "fail")] == 0
    assert result.confusion[("fail", "pass")] == 0
    # Per-example list covers every example.
    assert len(result.per_example) == 20


def test_calibrate_empty_raises():
    with pytest.raises(ValueError):
        calibrate(FakeJudge(), [])
