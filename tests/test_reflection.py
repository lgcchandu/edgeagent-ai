"""Tests for reflection and iterative agent orchestration."""

import json

from types import SimpleNamespace

import pytest

from agents.orchestrator import AgentOrchestrator
from agents.reflection import parse_reflection

from benchmarks.loader import load_tasks
from benchmarks.test_splits import split_task_tests

from configs import load_config

from tools.code_executor import ExecutionResult


class MockTokenizer:

    def encode(
        self,
        text,
        add_special_tokens=False,
    ):

        return text.split()


class SequenceEngine:

    def __init__(self, responses):

        self.responses = iter(responses)
        self.tokenizer = MockTokenizer()

    def generate(
        self,
        messages,
        max_new_tokens,
    ):

        response = next(self.responses)

        count = min(
            20,
            max_new_tokens,
        )

        return SimpleNamespace(
            text=response,
            generated_tokens=count,
            to_dict=lambda: {
                "text": response,
                "generated_tokens": count,
            },
        )


class MockExecutor:

    def execute(self, code):

        passed = "return 120" in code

        return ExecutionResult(
            status=(
                "completed"
                if passed
                else "execution_error"
            ),
            return_code=0 if passed else 1,
            stdout="",
            stderr="" if passed else "AssertionError",
            duration_ms=10.0,
            timed_out=False,
            output_truncated=False,
        )


def reflection_response():

    return json.dumps({
        "diagnosis": "The function returns an incorrect value.",
        "suggested_changes": [
            "Correct the calculation."
        ],
        "edge_cases": [
            "Zero input."
        ],
    })


def test_valid_reflection():

    result = parse_reflection(
        reflection_response()
    )

    assert result.valid
    assert not result.fallback_used


@pytest.mark.parametrize(
    "response",
    [
        "",
        "invalid JSON",
        "{}",
        "[]",
        '{"diagnosis":"test"}',
    ],
)
def test_invalid_reflection(response):

    with pytest.raises(ValueError):

        parse_reflection(response)


def test_feedback_and_scoring_disjoint():

    task = load_tasks(
        split="development",
        max_tasks=1,
    )[0]

    split = split_task_tests(task)

    feedback = set(
        split.feedback_task.tests
    )

    scoring = set(
        split.scoring_task.tests
    )

    assert not feedback.intersection(scoring)

    assert feedback.union(scoring) == set(
        task.tests
    )


def test_static_agent_pipeline():

    config = load_config()

    task = load_tasks(
        split="development",
        max_tasks=1,
    )[0]

    engine = SequenceEngine([
        "def factorial(n): return 1",
    ])

    orchestrator = AgentOrchestrator(
        engine,
        config,
    )

    result = orchestrator.solve(task)

    assert result["best_candidate"]["syntax_valid"]

    assert result["stop_reason"] == (
        "static_validation_passed"
    )

    assert result["budget"]["model_calls"] == 1

    assert not result["final_scoring_performed"]

    assert result["best_feedback"]["task_success"] is None


def test_iterative_correction_pipeline():

    config = load_config()

    config["agent"]["reflection_enabled"] = True

    config["tools"]["allowed"].append(
        "run_tests"
    )

    task = load_tasks(
        split="development",
        max_tasks=1,
    )[0]

    engine = SequenceEngine([
        "def factorial(n): return -1",
        reflection_response(),
        "def factorial(n): return 120",
    ])

    orchestrator = AgentOrchestrator(
        engine,
        config,
        executor=MockExecutor(),
    )

    result = orchestrator.solve(task)

    assert result["feedback_correction_success"]

    assert result["budget"]["model_calls"] == 3

    assert result["budget"]["tool_calls"] == 2

    assert result["budget"]["iterations"] == 2

    assert result["stop_reason"] == (
        "feedback_tests_passed"
    )

    assert not result["final_scoring_performed"]


def test_model_budget_stopping():

    config = load_config()

    config["agent"]["max_model_calls"] = 1

    config["agent"]["reflection_enabled"] = True

    task = load_tasks(
        split="development",
        max_tasks=1,
    )[0]

    engine = SequenceEngine([
        "def invalid(",
    ])

    orchestrator = AgentOrchestrator(
        engine,
        config,
    )

    result = orchestrator.solve(task)

    assert result["stop_reason"] == (
        "budget_exhausted"
    )

    assert result["budget"]["model_calls"] == 1
