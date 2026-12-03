"""Regression tests for structured benchmark compatibility."""

import json

from pathlib import Path
from types import SimpleNamespace

import pytest

from benchmarks.oracle_cases import (
    parse_oracle_case,
)

from tools.structured_oracle import (
    StructuredOracle,
)


DATASET_PATH = (
    Path(__file__).resolve().parents[1]
    / "benchmarks"
    / "custom_tasks.json"
)


BENCHMARK_TASKS = json.loads(
    DATASET_PATH.read_text(
        encoding="utf-8"
    )
)


@pytest.mark.parametrize(
    "task",
    BENCHMARK_TASKS,
    ids=[
        task["task_id"]
        for task in BENCHMARK_TASKS
    ],
)
def test_benchmark_assertion_compatibility(task):

    assert task["tests"]

    for assertion in task["tests"]:

        case = parse_oracle_case(
            assertion,
            task["entry_point"],
        )

        assert isinstance(
            case.args,
            list,
        )

        assert isinstance(
            case.kwargs,
            dict,
        )

        json.dumps(
            {
                "args": case.args,
                "kwargs": case.kwargs,
                "expected": case.expected,
            },
            allow_nan=False,
        )


@pytest.mark.parametrize(
    "literal,expected",
    [
        ("True", True),
        ("False", False),
        ("None", None),
    ],
)
def test_supported_identity_assertions(
    literal,
    expected,
):

    case = parse_oracle_case(
        f"assert candidate(5) is {literal}",
        "candidate",
    )

    assert case.args == [5]

    assert case.expected is expected


@pytest.mark.parametrize(
    "literal",
    [
        "1",
        "0",
        "3.14",
        "'hello'",
        "[]",
        "{}",
    ],
)
def test_unsupported_identity_assertions(
    literal,
):

    with pytest.raises(ValueError):

        parse_oracle_case(
            f"assert candidate(5) is {literal}",
            "candidate",
        )


@pytest.mark.parametrize(
    "assertion",
    [
        "assert candidate(5) > 0",
        "assert candidate(5) != 0",
        "assert candidate(5) is not None",
        "assert candidate(5) == 1 == 1",
        "assert candidate(5)",
    ],
)
def test_unsupported_comparisons(assertion):

    with pytest.raises(ValueError):

        parse_oracle_case(
            assertion,
            "candidate",
        )


class MockExecutor:

    def __init__(self, output):

        self.output = output

    def execute(self, program):

        return SimpleNamespace(
            status="completed",
            return_code=0,
            stdout=json.dumps({
                "result": self.output,
            }),
            stderr="",
            duration_ms=10.0,
            timed_out=False,
            output_truncated=False,
        )


@pytest.mark.parametrize(
    "literal,actual,expected_pass",
    [
        ("True", True, True),
        ("True", 1, False),
        ("False", False, True),
        ("False", 0, False),
        ("None", None, True),
        ("None", "None", False),
        ("True", False, False),
        ("False", True, False),
    ],
)
def test_identity_oracle_integration(
    literal,
    actual,
    expected_pass,
):

    case = parse_oracle_case(
        f"assert candidate(5) is {literal}",
        "candidate",
    )

    oracle = StructuredOracle(
        MockExecutor(actual)
    )

    result = oracle.evaluate(
        "def candidate(x): return x",
        "candidate",
        case,
    )

    assert result.evaluation_complete

    assert result.passed is expected_pass


def test_existing_equality_assertion():

    case = parse_oracle_case(
        "assert candidate(5) == 25",
        "candidate",
    )

    oracle = StructuredOracle(
        MockExecutor(25)
    )

    result = oracle.evaluate(
        "def candidate(x): return x * x",
        "candidate",
        case,
    )

    assert result.evaluation_complete

    assert result.passed is True
