"""Generate a Markdown evals report from a calibration result."""

from __future__ import annotations

from pathlib import Path

from llm_evals_mini.calibration import CalibrationResult
from llm_evals_mini.validation import ValidationReport


def _interpret_kappa(kappa: float) -> str:
    # Landis & Koch (1977) descriptive bands.
    if kappa < 0.0:
        return "worse than chance"
    if kappa < 0.21:
        return "slight"
    if kappa < 0.41:
        return "fair"
    if kappa < 0.61:
        return "moderate"
    if kappa < 0.81:
        return "substantial"
    return "almost perfect"


def render_report(
    calibration: CalibrationResult,
    judge_name: str,
    validation: ValidationReport | None = None,
) -> str:
    """Render the full Markdown report as a string.

    Args:
        calibration: The judge calibration result.
        judge_name: Display name of the judge used.
        validation: Optional structured-output validation report.

    Returns:
        Markdown text.
    """
    lines: list[str] = []
    lines.append("# Evals report")
    lines.append("")
    lines.append("## Judge calibration")
    lines.append("")
    lines.append(f"Judge: `{judge_name}`")
    lines.append("")
    lines.append("| metric | value |")
    lines.append("| --- | --- |")
    lines.append(f"| examples | {calibration.n} |")
    lines.append(f"| accuracy | {calibration.accuracy:.3f} |")
    lines.append(
        f"| Cohen's kappa | {calibration.kappa:.3f} "
        f"({_interpret_kappa(calibration.kappa)}) |"
    )
    lines.append("")
    lines.append("### Confusion matrix (human rows, judge columns)")
    lines.append("")
    lines.append("| human \\ judge | pass | fail |")
    lines.append("| --- | --- | --- |")
    for human in ("pass", "fail"):
        cell_pass = calibration.confusion.get((human, "pass"), 0)
        cell_fail = calibration.confusion.get((human, "fail"), 0)
        lines.append(f"| **{human}** | {cell_pass} | {cell_fail} |")
    lines.append("")

    lines.append("### Per-example judgments")
    lines.append("")
    lines.append("| id | human | judge | agree | reason |")
    lines.append("| --- | --- | --- | --- | --- |")
    for example_id, human_label, judgment in calibration.per_example:
        agree = "yes" if human_label == judgment.label else "NO"
        reason = judgment.reason.replace("|", "\\|")
        lines.append(
            f"| {example_id} | {human_label} | {judgment.label} | "
            f"{agree} | {reason} |"
        )
    lines.append("")

    if validation is not None:
        lines.append("## Structured-output validation")
        lines.append("")
        lines.append("| metric | value |")
        lines.append("| --- | --- |")
        lines.append(f"| outputs | {validation.total} |")
        lines.append(f"| valid | {validation.valid} |")
        lines.append(f"| invalid | {validation.invalid} |")
        lines.append(f"| violation rate | {validation.violation_rate:.3f} |")
        lines.append("")
        if validation.violations:
            lines.append("### Violations")
            lines.append("")
            lines.append("| index | error |")
            lines.append("| --- | --- |")
            for index, message in validation.violations:
                escaped = message.replace("|", "\\|")
                lines.append(f"| {index} | {escaped} |")
            lines.append("")

    return "\n".join(lines)


def write_report(
    calibration: CalibrationResult,
    judge_name: str,
    path: str | Path = "evals_report.md",
    validation: ValidationReport | None = None,
) -> Path:
    """Render and write the report to ``path``.

    Returns:
        The path written to.
    """
    path = Path(path)
    path.write_text(
        render_report(calibration, judge_name, validation), encoding="utf-8"
    )
    return path
