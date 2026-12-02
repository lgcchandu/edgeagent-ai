"""Structured execution-based correctness evaluation."""

import ast

from dataclasses import asdict, dataclass

from tools.structured_oracle import (
    StructuredOracle,
)

from benchmarks.oracle_cases import (
    parse_oracle_case,
)


@dataclass
class TestCaseResult:

    test_index: int
    status: str
    passed: bool | None
    duration_ms: float
    error: str | None = None


@dataclass
class CorrectnessResult:

    total_tests: int
    passed_tests: int
    failed_tests: int
    test_pass_rate: float | None
    task_success: bool | None
    evaluation_complete: bool
    test_results: list

    def to_dict(self):

        return asdict(self)


class TestRunner:

    def __init__(self, executor):

        self.executor = executor

        self.oracle = StructuredOracle(
            executor
        )

    @staticmethod
    def validate_test(test):

        tree = ast.parse(test)

        if (
            len(tree.body) != 1
            or not isinstance(
                tree.body[0],
                ast.Assert,
            )
        ):

            raise ValueError(
                "Expected exactly one assertion."
            )

        return True

    @staticmethod
    def infer_entry_point(test):

        tree = ast.parse(test)

        assertion = tree.body[0]

        if not isinstance(
            assertion,
            ast.Assert,
        ):

            raise ValueError(
                "Expected an assertion."
            )

        comparison = assertion.test

        if (
            not isinstance(
                comparison,
                ast.Compare,
            )
            or not isinstance(
                comparison.left,
                ast.Call,
            )
            or not isinstance(
                comparison.left.func,
                ast.Name,
            )
        ):

            raise ValueError(
                "Unsupported assertion format."
            )

        return comparison.left.func.id

    def run(self, code, tests):

        tests = tuple(tests)

        if not 1 <= len(tests) <= 100:

            raise ValueError(
                "Invalid number of tests."
            )

        cases = []

        entry_points = set()

        for test in tests:

            self.validate_test(test)

            entry_point = (
                self.infer_entry_point(test)
            )

            entry_points.add(entry_point)

            cases.append(
                parse_oracle_case(
                    test,
                    entry_point,
                )
            )

        if len(entry_points) != 1:

            raise ValueError(
                "Tests must target one entry point."
            )

        entry_point = next(
            iter(entry_points)
        )

        results = []

        for index, case in enumerate(cases):

            outcome = self.oracle.evaluate(
                code,
                entry_point,
                case,
            )

            results.append(
                TestCaseResult(
                    test_index=index,
                    status=outcome.status,
                    passed=outcome.passed,
                    duration_ms=outcome.duration_ms,
                    error=outcome.error,
                )
            )

        complete = all(
            result.passed is not None
            for result in results
        )

        passed = sum(
            result.passed is True
            for result in results
        )

        failed = sum(
            result.passed is False
            for result in results
        )

        return CorrectnessResult(
            total_tests=len(tests),
            passed_tests=passed,
            failed_tests=failed,
            test_pass_rate=(
                passed / len(tests)
                if complete else None
            ),
            task_success=(
                passed == len(tests)
                if complete else None
            ),
            evaluation_complete=complete,
            test_results=results,
        )
