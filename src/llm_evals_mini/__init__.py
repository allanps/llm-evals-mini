"""llm-evals-mini: a tiny, honest LLM-eval and guardrails harness."""

from llm_evals_mini.calibration import (
    CalibrationResult,
    accuracy,
    calibrate,
    cohens_kappa,
)
from llm_evals_mini.dataset import LabeledExample, load_fixture
from llm_evals_mini.judge import (
    AnthropicJudge,
    FakeJudge,
    Judge,
    Judgment,
)
from llm_evals_mini.validation import (
    ValidationReport,
    validate_outputs,
)

__version__ = "0.1.0"

__all__ = [
    "Judge",
    "Judgment",
    "FakeJudge",
    "AnthropicJudge",
    "CalibrationResult",
    "cohens_kappa",
    "accuracy",
    "calibrate",
    "ValidationReport",
    "validate_outputs",
    "LabeledExample",
    "load_fixture",
    "__version__",
]
