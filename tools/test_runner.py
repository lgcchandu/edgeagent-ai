"""Functional correctness evaluation in restricted containers."""

import ast

from dataclasses import asdict, dataclass

from tools.code_executor import DockerExecutor


@dataclass
class TestCaseResult:

    test_index: int
    status: str
    passed: bool
    duration_ms: float
    error: str | None


@dataclass
class CorrectnessResult:

    total_tests: int
    passed_tests: int
    failed_tests: int
    test_pass_rate: float | None
    task_success: bool | None
    evaluation_complete: bool
    test_results: list[TestCaseResult]

    def to_dict(self):
        return asdict(self)


class TestRunner:

    def __init__(self, executor: DockerExecutor):

        self.executor = executor

    @staticmethod
    def validate_test(test):

        tree = ast.parse(test)

        if (
            len(tree.body) != 1
            or not isinstance(tree.body[0], ast.Assert)
        ):

            raise ValueError(
                "Each benchmark test must be one assertion."
            )

    def run(self, code, tests):

        if not isinstance(code, str):
            raise TypeError("Code must be text.")

        if not tests:
            raise ValueError("No benchmark tests supplied.")

        if len(tests) > 100:
            raise ValueError("Too many benchmark tests.")

        for test in tests:
            self.validate_test(test)

        results = []

        infrastructure_failure = False

        for index, test in enumerate(
            tests,
            start=1,
        ):

            program = (
                code
                + "\n\n"
                + test
                + "\n"
            )

            execution = self.executor.execute(program)

            if execution.status in {
                "unavailable",
                "infrastructure_error",
            }:

                infrastructure_failure = True

            passed = (
                execution.status == "completed"
                and execution.return_code == 0
            )

            error = None

            if not passed:

                error = (
                    execution.stderr[-500:]
                    or execution.status
                )

            results.append(
                TestCaseResult(
                    test_index=index,
                    status=execution.status,
                    passed=passed,
                    duration_ms=execution.duration_ms,
                    error=error,
                )
            )

        total = len(results)

        passed = sum(
            item.passed
            for item in results
        )

        complete = not infrastructure_failure

        return CorrectnessResult(
            total_tests=total,
            passed_tests=passed,
            failed_tests=total - passed,
            test_pass_rate=(
                passed / total
                if complete
                else None
            ),
            task_success=(
                passed == total
                if complete
                else None
            ),
            evaluation_complete=complete,
            test_results=results,
        )
