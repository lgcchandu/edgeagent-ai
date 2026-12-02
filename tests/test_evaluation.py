"""Tests for evaluation metrics and context management."""

import json

import pytest

from agents.context import (
    ContextBudgetError,
    fit_optional_context,
    measure_context,
)

from evaluation.llm_judge import (
    judge_agreement,
    parse_judgment,
)

from evaluation.metrics import (
    paired_comparison,
    summarize_records,
    wilson_interval,
)

from evaluation.trajectory_analysis import (
    analyze_trajectory,
)


def sample_record(task_id, success):

    return {
        "task_id": task_id,
        "final_scoring_performed": True,
        "final_scoring": {
            "evaluation_complete": success is not None,
            "task_success": success,
            "test_pass_rate": (
                float(success)
                if success is not None else None
            ),
        },
        "budget": {
            "generated_tokens": 100,
            "model_calls": 1,
            "tool_calls": 1,
            "iterations": 1,
        },
        "end_to_end_latency_ms": 500,
        "stop_reason": "iteration_limit",
        "trajectory": {
            "events": [
                {
                    "event_type": "model_request",
                    "data": {},
                },
                {
                    "event_type": "model_response",
                    "data": {
                        "input_tokens": 50,
                        "generated_tokens": 100,
                        "latency_ms": 450,
                    },
                },
            ],
        },
    }


class MockTokenizer:

    def apply_chat_template(
        self,
        messages,
        tokenize=False,
        add_generation_prompt=True,
    ):

        return " ".join(
            message["content"]
            for message in messages
        )

    def encode(
        self,
        text,
        add_special_tokens=False,
    ):

        return text.split()


def test_wilson_interval():

    interval = wilson_interval(5, 10)

    assert interval["lower"] < 0.5
    assert interval["upper"] > 0.5


def test_empty_wilson_interval():

    assert wilson_interval(0, 0) is None


def test_complete_summary():

    records = [
        sample_record("T1", True),
        sample_record("T2", False),
    ]

    summary = summarize_records(records)

    assert summary["task_success_rate"] == 0.5

    assert summary["successful_tasks"] == 1


def test_incomplete_summary():

    records = [
        sample_record("T1", True),
        sample_record("T2", None),
    ]

    summary = summarize_records(records)

    assert summary["task_success_rate"] is None

    assert summary["missing_outcomes"] == 1


def test_paired_improvement():

    baseline = [
        sample_record("T1", False),
        sample_record("T2", True),
    ]

    treatment = [
        sample_record("T1", True),
        sample_record("T2", True),
    ]

    result = paired_comparison(
        baseline,
        treatment,
    )

    assert result["improved"] == 1

    assert result["regressed"] == 0

    assert result[
        "accuracy_difference_percentage_points"
    ] == 50


def test_mismatched_tasks():

    with pytest.raises(ValueError):

        paired_comparison(
            [sample_record("T1", True)],
            [sample_record("T2", True)],
        )


def test_trajectory_analysis():

    result = analyze_trajectory(
        sample_record("T1", True)
    )

    assert result["input_tokens"] == 50

    assert result["generated_tokens"] == 100

    assert result[
        "total_inference_latency_ms"
    ] == 450


def test_context_budget():

    usage = measure_context(
        MockTokenizer(),
        [{"role": "user", "content": "one two"}],
        max_input_tokens=10,
        requested_output_tokens=10,
        model_context_limit=8,
    )

    assert usage.input_tokens == 2

    assert usage.permitted_output_tokens == 6


def test_context_overflow():

    with pytest.raises(ContextBudgetError):

        measure_context(
            MockTokenizer(),
            [{
                "role": "user",
                "content": "one two three",
            }],
            max_input_tokens=2,
            requested_output_tokens=5,
        )


def test_optional_context_selection():

    result = fit_optional_context(
        MockTokenizer(),
        system_prompt="System",
        required_prompt="Required task",
        optional_sections=[
            ("short", "feedback"),
            ("long", "word " * 100),
        ],
        max_input_tokens=10,
        requested_output_tokens=5,
    )

    assert "Required task" in result["prompt"]

    assert "short" in result["included_sections"]

    assert "long" in result["omitted_sections"]


def test_valid_judgment():

    result = parse_judgment(
        json.dumps({
            "correctness": 4,
            "efficiency": 3,
            "readability": 5,
            "predicted_pass": True,
            "explanation": "Appears correct.",
        })
    )

    assert result.predicted_pass

    assert result.correctness == 4


@pytest.mark.parametrize(
    "response",
    [
        "",
        "{}",
        "not JSON",
        "[]",
    ],
)
def test_invalid_judgment(response):

    with pytest.raises(ValueError):

        parse_judgment(response)


def test_judge_agreement():

    records = [
        sample_record("T1", True),
        sample_record("T2", False),
    ]

    for record in records:

        record["judge"] = {
            "valid": True,
            "judgment": {
                "predicted_pass": True,
            },
        }

    result = judge_agreement(records)

    assert result["agreement"] == 0.5

    assert result["false_positive"] == 1

    assert result["precision"] == 0.5
