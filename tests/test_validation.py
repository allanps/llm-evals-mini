"""Tests for structured-output validation."""

from __future__ import annotations

from pydantic import BaseModel

from llm_evals_mini import validate_outputs


class Ticket(BaseModel):
    id: int
    priority: str
    resolved: bool


def test_all_valid():
    outputs = [
        '{"id": 1, "priority": "high", "resolved": false}',
        '{"id": 2, "priority": "low", "resolved": true}',
    ]
    report = validate_outputs(outputs, Ticket)
    assert report.total == 2
    assert report.valid == 2
    assert report.invalid == 0
    assert report.violation_rate == 0.0
    assert report.violations == []


def test_invalid_json_is_a_violation():
    outputs = [
        '{"id": 1, "priority": "high"',  # truncated, not valid JSON
        '{"id": 2, "priority": "low", "resolved": true}',
    ]
    report = validate_outputs(outputs, Ticket)
    assert report.invalid == 1
    assert report.violations[0][0] == 0
    assert "invalid JSON" in report.violations[0][1]


def test_schema_mismatch_is_a_violation():
    # Missing 'resolved', and wrong type for 'id'.
    outputs = [
        '{"id": "not-an-int", "priority": "high", "resolved": false}',
        '{"id": 3, "priority": "low"}',
    ]
    report = validate_outputs(outputs, Ticket)
    assert report.valid == 0
    assert report.invalid == 2
    assert report.violation_rate == 1.0


def test_accepts_dicts_directly():
    outputs = [
        {"id": 1, "priority": "high", "resolved": True},
        {"id": 2, "priority": "low"},  # missing resolved
    ]
    report = validate_outputs(outputs, Ticket)
    assert report.valid == 1
    assert report.invalid == 1
    assert report.violation_rate == 0.5


def test_empty_batch():
    report = validate_outputs([], Ticket)
    assert report.total == 0
    assert report.violation_rate == 0.0
