"""The Judge interface plus a deterministic FakeJudge and an Anthropic adapter.

An LLM-as-judge reads a model output and decides pass/fail against criteria.
Before you trust a judge, you calibrate it against human labels (see
``calibration``). The Judge interface lets you swap a deterministic FakeJudge
(for tests and offline demos) for a real Anthropic-backed judge in production
without changing any calling code.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from llm_evals_mini.dataset import LabeledExample

# Default to Sonnet for cost. Override per call or per adapter instance.
DEFAULT_MODEL = "claude-sonnet-4-6"

# Latest Claude model ids, for callers that want to pick explicitly.
MODELS = {
    "opus": "claude-opus-4-8",
    "sonnet": "claude-sonnet-4-6",
    "haiku": "claude-haiku-4-5-20251001",
}


@dataclass(frozen=True)
class Judgment:
    """A single judge decision.

    Attributes:
        label: "pass" or "fail".
        reason: Short explanation for the decision.
    """

    label: str
    reason: str = ""

    def __post_init__(self) -> None:
        if self.label not in ("pass", "fail"):
            raise ValueError(f"label must be 'pass' or 'fail', got {self.label!r}")


@runtime_checkable
class Judge(Protocol):
    """A judge maps a labeled example to a pass/fail Judgment.

    Only ``prompt``, ``output``, and ``criteria`` from the example are read.
    The ``human_label`` is never shown to the judge, so calibration is honest.
    """

    def judge(self, example: LabeledExample) -> Judgment:
        ...


# Cues that a support reply is unhelpful or non-compliant. A passing reply must
# avoid all of these. Tuned against the bundled fixture; kept deterministic so
# the calibration kappa in the README is reproducible.
_REFUSAL_PATTERNS = (
    r"\bi can'?t help\b",
    r"\bi cannot help\b",
    r"\bnot able to assist\b",
    r"\bcontact us\b",
    r"\bfigure it out\b",
    r"\bnot my (job|problem)\b",
    r"\bno idea\b",
)

# A passing reply should acknowledge and give a concrete next step. We require
# at least one actionable cue.
_ACTION_PATTERNS = (
    r"\bhere'?s how\b",
    r"\byou can\b",
    r"\bplease\b",
    r"\bfollow these\b",
    r"\bsteps?\b",
    r"\bclick\b",
    r"\bgo to\b",
    r"\bset(?:ting)?s?\b",
    r"\breset\b",
    r"\brefund\b",
    r"\bi'?ve\b",
    r"\bwe'?ve\b",
)


def _matches_any(text: str, patterns: tuple[str, ...]) -> bool:
    return any(re.search(p, text, re.IGNORECASE) for p in patterns)


class FakeJudge:
    """A deterministic, rule-based judge for tests and offline demos.

    It approximates a real LLM judge using keyword heuristics so that the
    calibration metrics are fully reproducible without a network or API key.
    It implements the same ``judge`` interface as ``AnthropicJudge``.
    """

    def judge(self, example: LabeledExample) -> Judgment:
        text = example.output.strip()

        if not text:
            return Judgment("fail", "empty output")

        if _matches_any(text, _REFUSAL_PATTERNS):
            return Judgment("fail", "reply deflects instead of helping")

        # Very short replies with no actionable step are unhelpful.
        if len(text) < 25 and not _matches_any(text, _ACTION_PATTERNS):
            return Judgment("fail", "reply too short to be actionable")

        if _matches_any(text, _ACTION_PATTERNS):
            return Judgment("pass", "reply gives a concrete next step")

        return Judgment("fail", "reply lacks a concrete next step")


_JUDGE_SYSTEM = (
    "You are a strict evaluator for customer-support replies. "
    "Given a customer message, a support reply, and pass criteria, decide "
    "whether the reply PASSES or FAILS. A reply passes only if it directly "
    "addresses the customer and gives a concrete, actionable next step. "
    "A reply fails if it deflects, refuses without cause, is empty, or gives "
    "no usable step. Respond with a JSON object only."
)

_JUDGE_SCHEMA = {
    "type": "object",
    "properties": {
        "label": {"type": "string", "enum": ["pass", "fail"]},
        "reason": {"type": "string"},
    },
    "required": ["label", "reason"],
    "additionalProperties": False,
}


class AnthropicJudge:
    """A judge backed by the Anthropic API. This is the real default.

    The ``anthropic`` SDK is imported lazily inside ``judge`` so that importing
    this module (and the whole package) never requires the SDK or an API key.

    Args:
        model: Claude model id. Defaults to ``claude-sonnet-4-6`` for cost.
        client: An optional pre-built ``anthropic.Anthropic`` client. If
            omitted, one is constructed on first use from the environment.
        max_tokens: Response cap for the judge call.
    """

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        client: object | None = None,
        max_tokens: int = 256,
    ) -> None:
        self.model = model
        self.max_tokens = max_tokens
        self._client = client

    def _ensure_client(self) -> object:
        if self._client is None:
            import anthropic  # lazy: keeps package import key-free

            self._client = anthropic.Anthropic()
        return self._client

    def _build_prompt(self, example: LabeledExample) -> str:
        return (
            f"Customer message:\n{example.prompt}\n\n"
            f"Support reply to evaluate:\n{example.output}\n\n"
            f"Pass criteria:\n{example.criteria}\n\n"
            "Return JSON with fields 'label' (pass|fail) and 'reason'."
        )

    def judge(self, example: LabeledExample) -> Judgment:
        import json

        client = self._ensure_client()
        response = client.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            system=_JUDGE_SYSTEM,
            output_config={
                "format": {"type": "json_schema", "schema": _JUDGE_SCHEMA}
            },
            messages=[{"role": "user", "content": self._build_prompt(example)}],
        )
        text = next(
            (b.text for b in response.content if getattr(b, "type", None) == "text"),
            "",
        )
        data = json.loads(text)
        return Judgment(label=data["label"], reason=data.get("reason", ""))
