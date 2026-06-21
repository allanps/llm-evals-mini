"""Tests for the regression gate CLI exit codes."""

from __future__ import annotations

from llm_evals_mini.cli import main


def test_gate_passes_when_score_meets_threshold(capsys):
    # FakeJudge scores kappa 1.0 on the bundled fixture, so a 0.8 floor passes.
    exit_code = main(["gate", "--min-score", "0.8"])
    assert exit_code == 0
    out = capsys.readouterr().out
    assert "PASS" in out


def test_gate_fails_when_threshold_above_achievable(capsys):
    # No judge can exceed kappa 1.0, so a threshold above 1.0 always fails.
    exit_code = main(["gate", "--min-score", "1.5"])
    assert exit_code == 1
    err = capsys.readouterr().err
    assert "FAIL" in err


def test_gate_on_accuracy_metric(capsys):
    exit_code = main(["gate", "--min-score", "0.9", "--metric", "accuracy"])
    assert exit_code == 0


def test_calibrate_writes_report(tmp_path, capsys):
    report_path = tmp_path / "out.md"
    exit_code = main(["calibrate", "--report", str(report_path)])
    assert exit_code == 0
    assert report_path.exists()
    text = report_path.read_text(encoding="utf-8")
    assert "Cohen's kappa" in text
    assert "Confusion matrix" in text


def test_gate_writes_optional_report(tmp_path):
    report_path = tmp_path / "gate.md"
    exit_code = main(
        ["gate", "--min-score", "0.5", "--report", str(report_path)]
    )
    assert exit_code == 0
    assert report_path.exists()
