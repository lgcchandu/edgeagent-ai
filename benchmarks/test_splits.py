"""Separate agent feedback tests from final scoring tests."""

from dataclasses import dataclass, replace


@dataclass(frozen=True)
class TaskTestSplit:

    feedback_task: object
    scoring_task: object


def split_task_tests(task):

    tests = tuple(task.tests)

    if len(tests) < 2:

        raise ValueError(
            "At least two tests are required."
        )

    if len(set(tests)) != len(tests):

        raise ValueError(
            "Duplicate benchmark assertions detected."
        )

    midpoint = len(tests) // 2

    feedback_tests = tests[:midpoint]

    scoring_tests = tests[midpoint:]

    return TaskTestSplit(
        feedback_task=replace(
            task,
            tests=feedback_tests,
        ),
        scoring_task=replace(
            task,
            tests=scoring_tests,
        ),
    )
