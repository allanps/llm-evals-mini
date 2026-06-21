"""Labeled fixtures: model outputs paired with human pass/fail labels.

The bundled fixture ships with the package so the calibration metric in the
README is reproducible offline with no network and no API key.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from importlib.resources import files
from pathlib import Path

_BUNDLED_FIXTURE = "support_replies.jsonl"


@dataclass(frozen=True)
class LabeledExample:
    """One graded example.

    Attributes:
        id: Stable identifier for the example.
        prompt: The task given to the model.
        output: The model's output text under evaluation.
        human_label: The ground-truth label from a human reviewer
            ("pass" or "fail").
        criteria: Plain-language description of what a passing output must do.
    """

    id: str
    prompt: str
    output: str
    human_label: str
    criteria: str

    def __post_init__(self) -> None:
        if self.human_label not in ("pass", "fail"):
            raise ValueError(
                f"human_label must be 'pass' or 'fail', got {self.human_label!r}"
            )


def load_fixture(path: str | Path | None = None) -> list[LabeledExample]:
    """Load labeled examples from a JSONL file.

    Each line is a JSON object with keys: id, prompt, output, human_label,
    criteria.

    Args:
        path: Path to a JSONL fixture. Defaults to the bundled fixture.

    Returns:
        A list of LabeledExample.
    """
    if path is None:
        text = (
            files("llm_evals_mini.fixtures")
            .joinpath(_BUNDLED_FIXTURE)
            .read_text(encoding="utf-8")
        )
    else:
        text = Path(path).read_text(encoding="utf-8")

    examples: list[LabeledExample] = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        record = json.loads(line)
        examples.append(
            LabeledExample(
                id=record["id"],
                prompt=record["prompt"],
                output=record["output"],
                human_label=record["human_label"],
                criteria=record["criteria"],
            )
        )
    if not examples:
        raise ValueError("fixture contained no examples")
    return examples
