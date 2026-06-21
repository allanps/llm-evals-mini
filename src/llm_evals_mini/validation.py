"""Structured-output validation against a pydantic schema.

Many LLM features depend on the model returning JSON that fits a schema. This
module validates a batch of raw model outputs against a pydantic model and
reports the violation rate, so you can track structural reliability over time.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field

from pydantic import BaseModel, ValidationError


@dataclass(frozen=True)
class ValidationReport:
    """Result of validating a batch of outputs against a schema.

    Attributes:
        total: Number of outputs checked.
        valid: Number that parsed and validated.
        violations: (index, error_message) for each failing output.
    """

    total: int
    valid: int
    violations: list[tuple[int, str]] = field(default_factory=list)

    @property
    def invalid(self) -> int:
        """Number of outputs that failed validation."""
        return self.total - self.valid

    @property
    def violation_rate(self) -> float:
        """Fraction of outputs that failed validation, in [0.0, 1.0]."""
        if self.total == 0:
            return 0.0
        return self.invalid / self.total

    def summary(self) -> str:
        """One-line human-readable summary."""
        return (
            f"total={self.total}  valid={self.valid}  "
            f"invalid={self.invalid}  violation_rate={self.violation_rate:.3f}"
        )


def validate_outputs(
    outputs: list[str | dict], schema: type[BaseModel]
) -> ValidationReport:
    """Validate each output against a pydantic schema.

    Each output may be a JSON string or an already-parsed dict. A string that
    is not valid JSON counts as a violation. A dict (or parsed object) that
    fails schema validation counts as a violation.

    Args:
        outputs: Raw model outputs (JSON strings or dicts).
        schema: A pydantic ``BaseModel`` subclass to validate against.

    Returns:
        A ValidationReport with the per-output violation list and rate.
    """
    violations: list[tuple[int, str]] = []
    valid = 0

    for index, output in enumerate(outputs):
        if isinstance(output, str):
            try:
                payload = json.loads(output)
            except json.JSONDecodeError as exc:
                violations.append((index, f"invalid JSON: {exc.msg}"))
                continue
        else:
            payload = output

        try:
            schema.model_validate(payload)
            valid += 1
        except ValidationError as exc:
            first = exc.errors()[0] if exc.errors() else {}
            loc = ".".join(str(p) for p in first.get("loc", ())) or "<root>"
            msg = first.get("msg", "schema validation failed")
            violations.append((index, f"{loc}: {msg}"))

    return ValidationReport(
        total=len(outputs), valid=valid, violations=violations
    )
