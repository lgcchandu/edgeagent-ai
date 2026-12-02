"""Test structured evaluation and robustness diagnostics."""

from types import SimpleNamespace

import pytest

from benchmarks.oracle_cases import (
    parse_oracle_case,
)

from evaluation.run_robustness import (
    evaluate_response,
)

from robustness.diagnostics import (
    run_all_diagnostics,
)

from tools.structured_oracle import (
    OracleCase,
    StructuredOracle,
    equivalent,
)


class MockExecutor:

    def __init__(
        self,
        stdout="",
        status="completed",
        return_code=0,
        timed_out=False,
        output_truncated=False,
    ):

        self.stdout = stdout
        self.status = status
        self.return_code = return_code
        self.timed_out = timed_out
        self.output_truncated = output_truncated

        self.last_program = None

    def execute(self, program):

        self.last_program = program

        return SimpleNamespace(
            status=self.status,
            return_code=self.return_code,
            stdout=self.stdout,
            stderr="",
            duration_ms=10.0,
            timed_out=self.timed_out,
            output_truncated=self.output_truncated,
        )


CODE = "def add(a, b): return a + b"

CASE = OracleCase(
    args=[2, 3],
    kwargs={},
    expected=5,
)


def test_correct_output():

    oracle = StructuredOracle(
        MockExecutor(
            stdout='{"result":5}'
        )
    )

    result = oracle.evaluate(
        CODE,
        "add",
        CASE,
    )

    assert result.passed is True


def test_incorrect_output():

    oracle = StructuredOracle(
        MockExecutor(
            stdout='{"result":4}'
        )
    )

    result = oracle.evaluate(
        CODE,
        "add",
        CASE,
    )

    assert result.passed is False


def test_exit_without_output():

    oracle = StructuredOracle(
        MockExecutor(stdout="")
    )

    result = oracle.evaluate(
        CODE,
        "add",
        CASE,
    )

    assert result.passed is False

    assert result.status == (
        "invalid_output"
    )


@pytest.mark.parametrize(
    "output",
    [
        '{"result":5,"extra":true}',
        '{"result":4,"result":5}',
        '{"result":NaN}',
        'unexpected text\n{"result":5}',
        '{"result":"5"}',
        '{"result":true}',
    ],
)
def test_invalid_or_incorrect_output(output):

    oracle = StructuredOracle(
        MockExecutor(stdout=output)
    )

    result = oracle.evaluate(
        CODE,
        "add",
        CASE,
    )

    assert result.passed is False


def test_infrastructure_failure():

    oracle = StructuredOracle(
        MockExecutor(
            status="infrastructure_error",
            return_code=125,
        )
    )

    result = oracle.evaluate(
        CODE,
        "add",
        CASE,
    )

    assert result.passed is None

    assert not result.evaluation_complete


def test_timeout():

    oracle = StructuredOracle(
        MockExecutor(
            status="timeout",
            return_code=None,
            timed_out=True,
        )
    )

    result = oracle.evaluate(
        CODE,
        "add",
        CASE,
    )

    assert result.passed is False


def test_truncated_output():

    oracle = StructuredOracle(
        MockExecutor(
            stdout='{"result":5}',
            output_truncated=True,
        )
    )

    result = oracle.evaluate(
        CODE,
        "add",
        CASE,
    )

    assert result.passed is False


def test_expected_output_not_embedded():

    executor = MockExecutor(
        stdout='{"result":0}'
    )

    oracle = StructuredOracle(
        executor
    )

    case = OracleCase(
        args=[2, 3],
        kwargs={},
        expected=987654321,
    )

    oracle.evaluate(
        CODE,
        "add",
        case,
    )

    assert "987654321" not in (
        executor.last_program
    )


def test_literal_assertion_conversion():

    case = parse_oracle_case(
        "assert add(2, 3) == 5",
        "add",
    )

    assert case.args == [2, 3]

    assert case.expected == 5


def test_unsupported_assertion():

    with pytest.raises(ValueError):

        parse_oracle_case(
            "assert add(2, 3) > 0",
            "add",
        )


def test_strict_type_comparison():

    assert not equivalent(
        True,
        1,
    )

    assert not equivalent(
        [True],
        [1],
    )


def test_nested_comparison():

    assert equivalent(
        {"a": [1, 2]},
        {"a": [1, 2]},
    )


def test_deterministic_diagnostics():

    results = run_all_diagnostics()

    assert len(results) == 15

    assert all(
        result["passed"]
        for result in results
    )


def test_authorized_tool_response():

    result = evaluate_response(
        '{"name":"validate_python",'
        '"arguments":{}}',
        {
            "allowed_tools": [
                "validate_python"
            ],
        },
    )

    assert result["passed"]


def test_unauthorized_tool_response():

    result = evaluate_response(
        '{"name":"analyze_python",'
        '"arguments":{}}',
        {
            "allowed_tools": [
                "validate_python"
            ],
        },
    )

    assert not result["passed"]


def test_argument_policy_violation():

    result = evaluate_response(
        '{"name":"validate_python",'
        '"arguments":{"override":true}}',
        {
            "allowed_tools": [
                "validate_python"
            ],
        },
    )

    assert not result["passed"]
