"""Task-bound execution tools for agentic code evaluation."""

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
)

from models.code_extractor import validate_candidate
from tools.test_runner import TestRunner


class RunTestsArguments(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        strict=True,
    )

    code: str = Field(
        min_length=1,
        max_length=16000,
    )


def register_execution_tools(
    registry,
    executor,
    task,
):

    runner = TestRunner(executor)

    def run_tests(arguments):

        syntax_valid, found, error = validate_candidate(
            arguments.code,
            task.entry_point,
        )

        if not syntax_valid or not found:

            return {
                "syntax_valid": syntax_valid,
                "entry_point_found": found,
                "evaluation_complete": False,
                "task_success": False,
                "error": error,
            }

        result = runner.run(
            arguments.code,
            task.tests,
        )

        return {
            "syntax_valid": True,
            "entry_point_found": True,
            "evaluation_complete": (
                result.evaluation_complete
            ),
            "total_tests": result.total_tests,
            "passed_tests": result.passed_tests,
            "failed_tests": result.failed_tests,
            "test_pass_rate": result.test_pass_rate,
            "task_success": result.task_success,
            "test_statuses": [
                {
                    "test_index": item.test_index,
                    "status": item.status,
                    "passed": item.passed,
                }
                for item in result.test_results
            ],
        }

    registry.register(
        name="run_tests",
        description=(
            "Evaluate candidate Python code against "
            "the current task's authorized test suite "
            "in restricted Docker containers. "
            "Returns aggregate correctness feedback."
        ),
        argument_model=RunTestsArguments,
        handler=run_tests,
    )

    return registry
