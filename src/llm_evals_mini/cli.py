"""Command-line interface for llm-evals-mini.

Two commands:

- ``evals calibrate`` runs the judge over the bundled (or a given) fixture,
  prints accuracy and kappa, and writes ``evals_report.md``.
- ``evals gate --min-score 0.8`` runs calibration and exits 1 if the chosen
  score drops below the threshold. Wire this into CI to block regressions.

By default the deterministic FakeJudge is used so the CLI runs offline with no
API key. Pass ``--judge anthropic`` to use the real Claude-backed judge.
"""

from __future__ import annotations

import argparse
import sys

from llm_evals_mini.calibration import CalibrationResult, calibrate
from llm_evals_mini.dataset import load_fixture
from llm_evals_mini.judge import AnthropicJudge, FakeJudge, Judge
from llm_evals_mini.report import write_report


def _build_judge(name: str) -> tuple[Judge, str]:
    if name == "fake":
        return FakeJudge(), "FakeJudge"
    if name == "anthropic":
        judge = AnthropicJudge()
        return judge, f"AnthropicJudge({judge.model})"
    raise SystemExit(f"unknown judge {name!r}; expected 'fake' or 'anthropic'")


def _run_calibration(args: argparse.Namespace) -> tuple[CalibrationResult, str]:
    examples = load_fixture(args.fixture)
    judge, judge_name = _build_judge(args.judge)
    return calibrate(judge, examples), judge_name


def _score(result: CalibrationResult, metric: str) -> float:
    if metric == "kappa":
        return result.kappa
    if metric == "accuracy":
        return result.accuracy
    raise SystemExit(f"unknown metric {metric!r}; expected 'kappa' or 'accuracy'")


def cmd_calibrate(args: argparse.Namespace) -> int:
    result, judge_name = _run_calibration(args)
    print(f"judge: {judge_name}")
    print(result.summary())
    path = write_report(result, judge_name, args.report)
    print(f"wrote {path}")
    return 0


def cmd_gate(args: argparse.Namespace) -> int:
    result, judge_name = _run_calibration(args)
    score = _score(result, args.metric)
    print(f"judge: {judge_name}")
    print(result.summary())
    if args.report:
        write_report(result, judge_name, args.report)
    if score < args.min_score:
        print(
            f"FAIL: {args.metric}={score:.3f} < min-score={args.min_score:.3f}",
            file=sys.stderr,
        )
        return 1
    print(f"PASS: {args.metric}={score:.3f} >= min-score={args.min_score:.3f}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="evals",
        description="Tiny LLM-eval and guardrails harness.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    def add_common(sub: argparse.ArgumentParser) -> None:
        sub.add_argument(
            "--judge",
            default="fake",
            choices=("fake", "anthropic"),
            help="Judge backend (default: fake, runs offline).",
        )
        sub.add_argument(
            "--fixture",
            default=None,
            help="Path to a JSONL fixture (default: bundled fixture).",
        )

    p_cal = subparsers.add_parser(
        "calibrate", help="Run the judge and report agreement with humans."
    )
    add_common(p_cal)
    p_cal.add_argument(
        "--report",
        default="evals_report.md",
        help="Path to write the Markdown report (default: evals_report.md).",
    )
    p_cal.set_defaults(func=cmd_calibrate)

    p_gate = subparsers.add_parser(
        "gate", help="Fail (exit 1) if the score is below a threshold."
    )
    add_common(p_gate)
    p_gate.add_argument(
        "--min-score",
        type=float,
        required=True,
        help="Minimum acceptable score; below this the gate fails.",
    )
    p_gate.add_argument(
        "--metric",
        default="kappa",
        choices=("kappa", "accuracy"),
        help="Which score to gate on (default: kappa).",
    )
    p_gate.add_argument(
        "--report",
        default=None,
        help="Optional path to also write a Markdown report.",
    )
    p_gate.set_defaults(func=cmd_gate)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
