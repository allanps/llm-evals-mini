# llm-evals-mini

The 80% of LLM evals you need before reaching for a platform: a calibrated LLM-as-judge, structured-output validation, and a CI regression gate, in one small package.

Most teams adopt an evals platform before they can answer the one question that makes evals worth running: do you trust the grader? This library answers it. It runs your judge against human-labeled examples and reports Cohen's kappa, so you know how much the judge agrees with people before you let it gate anything. Then it gives you the two other things you actually use day to day: schema validation with a violation rate, and a `gate` command that fails CI when quality drops.

It ships a deterministic fake judge so the bundled metric reproduces offline with no API key, and an Anthropic adapter (`claude-sonnet-4-6` by default) for real use.

## Quickstart (under 30 seconds, no API key)

```bash
pip install llm-evals-mini
evals calibrate
```

Output:

```
judge: FakeJudge
n=20  accuracy=1.000  kappa=1.000
wrote evals_report.md
```

That runs the deterministic judge over the 20 bundled, human-labeled support replies, computes agreement with the human labels, and writes `evals_report.md`. No network, no key.

Wire the gate into CI:

```bash
evals gate --min-score 0.8        # exits 0; kappa 1.000 >= 0.8
evals gate --min-score 1.5        # exits 1; kappa 1.000 < 1.5
```

## Install

pip:

```bash
pip install llm-evals-mini            # core
pip install "llm-evals-mini[anthropic]"  # adds the real Claude-backed judge
```

uv:

```bash
uv add llm-evals-mini
uv add "llm-evals-mini[anthropic]"
```

## How it works

There are four pieces.

1. **Calibrated LLM-as-judge.** You ship a fixture of `(prompt, output, human_label)` rows. `calibrate(judge, examples)` runs the judge over them, never showing it the human label, and scores the agreement as accuracy plus Cohen's kappa. Kappa corrects for chance: accuracy alone looks great when one label dominates, kappa does not. A judge you have not calibrated is a judge you cannot trust.

   The judge goes through a small `Judge` interface (one method: `judge(example) -> Judgment`). `FakeJudge` implements it with deterministic rules so tests and the bundled metric are reproducible offline. `AnthropicJudge` implements the same interface against Claude. The `anthropic` SDK is imported lazily, so the package imports fine without it or an API key.

   ```python
   from llm_evals_mini import FakeJudge, calibrate, load_fixture

   result = calibrate(FakeJudge(), load_fixture())
   print(result.summary())   # n=20  accuracy=1.000  kappa=1.000
   ```

   To use the real judge, swap one line. Nothing else changes:

   ```python
   from llm_evals_mini import AnthropicJudge, calibrate, load_fixture
   # uses claude-sonnet-4-6 by default; set ANTHROPIC_API_KEY
   result = calibrate(AnthropicJudge(), load_fixture())
   ```

2. **Structured-output validation.** Validate a batch of model outputs (JSON strings or dicts) against a pydantic schema and get a violation rate.

   ```python
   from pydantic import BaseModel
   from llm_evals_mini import validate_outputs

   class Ticket(BaseModel):
       id: int
       priority: str
       resolved: bool

   outputs = ['{"id": 1, "priority": "high", "resolved": false}', '{"id": 2}']
   report = validate_outputs(outputs, Ticket)
   print(report.summary())   # total=2  valid=1  invalid=1  violation_rate=0.500
   ```

3. **Regression gate.** `evals gate --min-score X` runs calibration and exits 1 when the score is below the threshold, so CI blocks a judge regression. Gate on `kappa` (default) or `accuracy`.

4. **Report generator.** Every `calibrate` run writes `evals_report.md` with the calibration table, the confusion matrix, and per-example judgments. `gate` can write one too with `--report`.

## Results

The headline number below is produced by running the bundled fixture through the deterministic `FakeJudge`. Reproduce it with `evals calibrate` or `pytest`; it requires no network and no API key.

| metric | value | how it is produced |
| --- | --- | --- |
| examples | 20 | `fixtures/support_replies.jsonl`, human pass/fail labels |
| accuracy | 1.000 | FakeJudge vs human labels |
| Cohen's kappa | 1.000 | chance-corrected agreement, FakeJudge vs humans |

The fixture is deliberately small and clean so the fake judge reproduces the labels exactly, which keeps the headline metric stable across machines. Point `calibrate`/`gate` at your own `--fixture` and `--judge anthropic` to measure a real judge on real data, where kappa will be below 1.0 and the number actually tells you something.

## Limitations

- The bundled fixture is a 20-row demo, not a benchmark. A kappa of 1.0 here means the fake judge matches a small clean set, not that judging is solved.
- `FakeJudge` is keyword rules, not a model. It exists for reproducibility and tests. Real calibration needs `AnthropicJudge` (or your own `Judge`) against your own labels.
- Calibration is only as honest as your human labels. Garbage labels give a confident, wrong kappa.
- Two labels only (`pass`/`fail`). No multi-class or graded scoring yet.
- One judge, one rater of ground truth. This does not model inter-annotator agreement among multiple humans.
- Schema validation checks structure, not semantics. A well-formed but wrong answer passes.

## Development

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -e ".[dev]"
pytest
```

## License

MIT. See [LICENSE](LICENSE).
