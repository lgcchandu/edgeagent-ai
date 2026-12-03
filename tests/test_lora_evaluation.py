
"""Regression tests for paired LoRA evaluation."""

import hashlib
import json

from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from evaluation.compare_lora import (
    build_evaluation_tasks,
    build_messages,
    evaluate_candidate,
    evaluate_condition,
    safe_evaluate,
    mean_metric,
    sha256_file,
    write_json,
    summarize_condition,
)

from evaluation.metrics import (
    final_outcome,
    paired_comparison,
)

from training.sft_dataset import (
    DEFAULT_SFT_DATASET,
    SYSTEM_PROMPT,
    load_sft_tasks,
)


@pytest.fixture
def sample_task():
    return {
        "task_id": "MOCK001",
        "source": "development",
        "prompt": "Return the square of a number.",
        "entry_point": "square",
        "tests": [
            "assert square(2) == 4",
            "assert square(3) == 9",
        ],
    }


@pytest.fixture
def valid_candidate():
    return SimpleNamespace(
        code="def square(x):\n    return x * x",
        syntax_valid=True,
        entry_point_found=True,
        extraction_method="raw",
        error=None,
    )


@pytest.fixture
def successful_runner():

    runner = Mock()

    runner.run.return_value = SimpleNamespace(
        evaluation_complete=True,
        task_success=True,
        total_tests=2,
        passed_tests=2,
        failed_tests=0,
        test_pass_rate=1.0,
        test_results=[
            SimpleNamespace(
                status="correct",
                passed=True,
                duration_ms=10.0,
                error=None,
            ),
            SimpleNamespace(
                status="correct",
                passed=True,
                duration_ms=10.0,
                error=None,
            ),
        ],
    )

    return runner


class MockGeneration:

    text = "def square(x):\n    return x * x"
    generated_tokens = 12
    latency_ms = 100.0
    tokens_per_second = 120.0
    memory_before_mb = 2000.0
    memory_after_mb = 2001.0

    def to_dict(self):
        return {
            "text": self.text,
            "generated_tokens": self.generated_tokens,
            "latency_ms": self.latency_ms,
            "tokens_per_second": self.tokens_per_second,
            "memory_before_mb": self.memory_before_mb,
            "memory_after_mb": self.memory_after_mb,
        }


class MockAdapterModel:

    def __init__(self):
        self.adapter_enabled = True

    @contextmanager
    def disable_adapter(self):

        previous = self.adapter_enabled
        self.adapter_enabled = False

        try:
            yield

        finally:
            self.adapter_enabled = previous


class MockEngine:

    def __init__(self):
        self.model = MockAdapterModel()
        self.calls = []

    def generate(self, messages, max_new_tokens=None):

        self.calls.append({
            "adapter_enabled": self.model.adapter_enabled,
            "messages": messages,
            "max_new_tokens": max_new_tokens,
        })

        return MockGeneration()


# ---------------------------------------------------------
# Dataset integrity tests
# ---------------------------------------------------------


def test_evaluation_task_count():

    tasks = build_evaluation_tasks(
        DEFAULT_SFT_DATASET
    )

    assert len(tasks) == 7


def test_development_task_count():

    tasks = build_evaluation_tasks(
        DEFAULT_SFT_DATASET
    )

    development = [
        task for task in tasks
        if task["source"] == "development"
    ]

    assert len(development) == 5


def test_validation_task_count():

    tasks = build_evaluation_tasks(
        DEFAULT_SFT_DATASET
    )

    validation = [
        task for task in tasks
        if task["source"] == "sft_validation"
    ]

    assert len(validation) == 2


def test_reserved_test_excluded():

    tasks = build_evaluation_tasks(
        DEFAULT_SFT_DATASET
    )

    assert all(
        task["source"] != "test"
        for task in tasks
    )

    assert all(
        not task["task_id"].startswith("TEST")
        for task in tasks
    )


def test_training_tasks_excluded():

    tasks = build_evaluation_tasks(
        DEFAULT_SFT_DATASET
    )

    training = load_sft_tasks(
        DEFAULT_SFT_DATASET,
        split="train",
    )

    training_ids = {
        task["task_id"]
        for task in training
    }

    evaluation_ids = {
        task["task_id"]
        for task in tasks
    }

    assert training_ids.isdisjoint(evaluation_ids)


def test_unique_task_ids():

    tasks = build_evaluation_tasks(
        DEFAULT_SFT_DATASET
    )

    task_ids = [
        task["task_id"]
        for task in tasks
    ]

    assert len(task_ids) == len(set(task_ids))


# ---------------------------------------------------------
# Prompt consistency tests
# ---------------------------------------------------------


def test_prompt_structure(sample_task):

    messages = build_messages(sample_task)

    assert len(messages) == 2
    assert messages[0]["role"] == "system"
    assert messages[0]["content"] == SYSTEM_PROMPT
    assert messages[1]["role"] == "user"

    assert sample_task["prompt"] in messages[1]["content"]

    assert (
        "Required function: square"
        in messages[1]["content"]
    )


def test_prompt_excludes_test_assertions(sample_task):

    messages = build_messages(sample_task)

    prompt = messages[1]["content"]

    for assertion in sample_task["tests"]:
        assert assertion not in prompt


# ---------------------------------------------------------
# Candidate correctness tests
# ---------------------------------------------------------


def test_invalid_syntax(sample_task):

    candidate = SimpleNamespace(
        syntax_valid=False,
        entry_point_found=False,
    )

    runner = Mock()

    result = evaluate_candidate(
        candidate,
        sample_task,
        runner,
    )

    assert result["evaluation_complete"] is True
    assert result["task_success"] is False
    assert result["test_pass_rate"] == 0.0
    assert result["passed_tests"] == 0

    runner.run.assert_not_called()


def test_missing_entry_point(sample_task):

    candidate = SimpleNamespace(
        syntax_valid=True,
        entry_point_found=False,
    )

    runner = Mock()

    result = evaluate_candidate(
        candidate,
        sample_task,
        runner,
    )

    assert result["status"] == "invalid_candidate"
    assert result["task_success"] is False

    runner.run.assert_not_called()


def test_successful_candidate(
    sample_task,
    valid_candidate,
    successful_runner,
):

    result = evaluate_candidate(
        valid_candidate,
        sample_task,
        successful_runner,
    )

    assert result["evaluation_complete"] is True
    assert result["task_success"] is True
    assert result["test_pass_rate"] == 1.0
    assert result["passed_tests"] == 2

    successful_runner.run.assert_called_once_with(
        valid_candidate.code,
        tuple(sample_task["tests"]),
    )


def test_incomplete_execution(
    sample_task,
    valid_candidate,
):

    runner = Mock()

    runner.run.return_value = SimpleNamespace(
        evaluation_complete=False,
        task_success=None,
        total_tests=2,
        passed_tests=0,
        failed_tests=0,
        test_pass_rate=None,
        test_results=[],
    )

    result = evaluate_candidate(
        valid_candidate,
        sample_task,
        runner,
    )

    assert result["evaluation_complete"] is False
    assert result["task_success"] is None
    assert result["test_pass_rate"] is None

    assert result["status"] == "evaluation_unavailable"


# ---------------------------------------------------------
# Adapter switching and generation tests
# ---------------------------------------------------------


def test_base_disables_adapter(
    sample_task,
    successful_runner,
):

    engine = MockEngine()

    record = evaluate_condition(
        engine,
        successful_runner,
        sample_task,
        condition="base",
        seed=42,
        max_new_tokens=128,
    )

    assert engine.calls[0]["adapter_enabled"] is False
    assert engine.model.adapter_enabled is True

    assert record["condition"] == "base"
    assert record["task_success"] is True


def test_lora_enables_adapter(
    sample_task,
    successful_runner,
):

    engine = MockEngine()

    record = evaluate_condition(
        engine,
        successful_runner,
        sample_task,
        condition="lora",
        seed=42,
        max_new_tokens=128,
    )

    assert engine.calls[0]["adapter_enabled"] is True
    assert record["condition"] == "lora"
    assert record["task_success"] is True


def test_identical_generation_settings(
    sample_task,
    successful_runner,
):

    engine = MockEngine()

    for condition in ("base", "lora"):

        evaluate_condition(
            engine,
            successful_runner,
            sample_task,
            condition=condition,
            seed=42,
            max_new_tokens=128,
        )

    assert (
        engine.calls[0]["messages"]
        == engine.calls[1]["messages"]
    )

    assert (
        engine.calls[0]["max_new_tokens"]
        == engine.calls[1]["max_new_tokens"]
    )


def test_invalid_condition(
    sample_task,
    successful_runner,
):

    with pytest.raises(ValueError):

        evaluate_condition(
            MockEngine(),
            successful_runner,
            sample_task,
            condition="unknown",
            seed=42,
            max_new_tokens=128,
        )


def test_generation_failure_is_incomplete(
    sample_task,
    successful_runner,
):

    engine = MockEngine()

    engine.generate = Mock(
        side_effect=RuntimeError("Generation failed")
    )

    record = safe_evaluate(
        engine,
        successful_runner,
        sample_task,
        condition="base",
        seed=42,
        max_new_tokens=128,
    )

    assert record["evaluation_complete"] is False
    assert record["final_scoring_performed"] is False
    assert record["task_success"] is None
    assert "Generation failed" in record["error"]

    assert engine.model.adapter_enabled is True


def test_generation_metrics(
    sample_task,
    successful_runner,
):

    record = evaluate_condition(
        MockEngine(),
        successful_runner,
        sample_task,
        condition="lora",
        seed=42,
        max_new_tokens=128,
    )

    assert record["generated_tokens"] == 12
    assert record["inference_latency_ms"] == 100.0
    assert record["tokens_per_second"] == 120.0
    assert record["memory_before_mb"] == 2000.0
    assert record["memory_after_mb"] == 2001.0


# ---------------------------------------------------------
# Metric aggregation tests
# ---------------------------------------------------------


def test_mean_metric():

    records = [
        {"latency": 10.0},
        {"latency": 20.0},
        {"latency": None},
        {},
    ]

    assert mean_metric(records, "latency") == 15.0


def test_mean_metric_no_values():

    assert mean_metric([], "latency") is None

    assert mean_metric(
        [{"latency": None}],
        "latency",
    ) is None


# ---------------------------------------------------------
# File integrity and serialization tests
# ---------------------------------------------------------


def test_sha256_file(tmp_path):

    path = tmp_path / "sample.txt"

    content = b"edgeagent-ai"

    path.write_bytes(content)

    expected = hashlib.sha256(
        content
    ).hexdigest()

    assert sha256_file(path) == expected


def test_write_json(tmp_path):

    path = (
        tmp_path
        / "nested"
        / "results.json"
    )

    data = {
        "task_success": True,
        "test_pass_rate": 1.0,
    }

    write_json(path, data)

    assert path.is_file()

    actual = json.loads(
        path.read_text(encoding="utf-8")
    )

    assert actual == data


def test_write_json_rejects_nan(tmp_path):

    path = tmp_path / "invalid.json"

    with pytest.raises(ValueError):

        write_json(
            path,
            {"metric": float("nan")},
        )


# ---------------------------------------------------------
# Workflow failure regression tests
# ---------------------------------------------------------


def test_result_serialization_without_index(
    sample_task,
    valid_candidate,
    successful_runner,
):

    mock_results = (
        successful_runner.run.return_value.test_results
    )

    assert all(
        not hasattr(item, "index")
        for item in mock_results
    )

    result = evaluate_candidate(
        valid_candidate,
        sample_task,
        successful_runner,
    )

    assert len(result["test_results"]) == 2

    assert result["test_results"][0]["index"] == 0
    assert result["test_results"][1]["index"] == 1

    assert result["test_results"][0]["passed"] is True
    assert result["test_results"][1]["passed"] is True

    assert result["task_success"] is True


def test_standardized_metrics_compatibility(
    sample_task,
    successful_runner,
):

    record = evaluate_condition(
        MockEngine(),
        successful_runner,
        sample_task,
        condition="base",
        seed=42,
        max_new_tokens=128,
    )

    assert "final_scoring" in record
    assert final_outcome(record) is True

    summary = summarize_condition([record])

    assert summary["total_tasks"] == 1
    assert summary["completed_tasks"] == 1
    assert summary["missing_outcomes"] == 0
    assert summary["successful_tasks"] == 1
    assert summary["task_success_rate"] == 1.0
    assert summary["mean_test_pass_rate"] == 1.0
    assert summary["mean_generated_tokens"] == 12


def test_failed_record_metrics_compatibility(
    sample_task,
    successful_runner,
):

    engine = MockEngine()

    engine.generate = Mock(
        side_effect=RuntimeError("Simulated failure")
    )

    record = safe_evaluate(
        engine,
        successful_runner,
        sample_task,
        condition="base",
        seed=42,
        max_new_tokens=128,
    )

    assert record["end_to_end_latency_ms"] is None
    assert record["inference_latency_ms"] is None
    assert record["generated_tokens"] is None
    assert record["tokens_per_second"] is None
    assert record["memory_before_mb"] is None
    assert record["memory_after_mb"] is None

    assert record["evaluation_complete"] is False
    assert record["final_scoring_performed"] is False
    assert record["task_success"] is None
    assert final_outcome(record) is None

    summary = summarize_condition([record])

    assert summary["total_tasks"] == 1
    assert summary["completed_tasks"] == 0
    assert summary["missing_outcomes"] == 1
    assert summary["successful_tasks"] == 0
    assert summary["task_success_rate"] is None
    assert summary["mean_agent_latency_ms"] is None
    assert summary["mean_generated_tokens"] is None


def test_paired_metrics_compatibility(
    sample_task,
    successful_runner,
):

    engine = MockEngine()

    base = evaluate_condition(
        engine,
        successful_runner,
        sample_task,
        condition="base",
        seed=42,
        max_new_tokens=128,
    )

    lora = evaluate_condition(
        engine,
        successful_runner,
        sample_task,
        condition="lora",
        seed=42,
        max_new_tokens=128,
    )

    comparison = paired_comparison(
        [base],
        [lora],
    )

    assert comparison["matched_tasks"] == 1
    assert comparison["excluded_tasks"] == 0
    assert comparison["both_pass"] == 1
    assert comparison["both_fail"] == 0
    assert comparison["improved"] == 0
    assert comparison["regressed"] == 0

    assert (
        comparison[
            "accuracy_difference_percentage_points"
        ] == 0.0
    )

    assert comparison["mcnemar_exact_p_value"] == 1.0
