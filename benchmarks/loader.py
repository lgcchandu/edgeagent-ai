"""Load and validate programming benchmark tasks."""

import json

from dataclasses import dataclass
from pathlib import Path


DEFAULT_DATASET = (
    Path(__file__).resolve().parent / "custom_tasks.json"
)


@dataclass(frozen=True)
class BenchmarkTask:

    task_id: str
    split: str
    difficulty: str
    category: str
    entry_point: str
    prompt: str
    tests: tuple[str, ...]

    def generation_prompt(self):
        """Return the task specification without test cases."""

        return (
            f"{self.prompt}\n\n"
            f"Required function name: {self.entry_point}\n"
            "Use Python 3 and the standard library only.\n"
            "Return only the complete Python implementation."
        )


def load_tasks(
    dataset_path=None,
    split=None,
    max_tasks=None,
):
    """Load benchmark tasks with optional split filtering."""

    path = (
        Path(dataset_path)
        if dataset_path
        else DEFAULT_DATASET
    )

    if not path.is_file():
        raise FileNotFoundError(path)

    if split not in {None, "development", "test"}:
        raise ValueError(f"Invalid split: {split}")

    if max_tasks is not None and max_tasks < 1:
        raise ValueError("max_tasks must be positive.")

    raw = json.loads(
        path.read_text(encoding="utf-8")
    )

    if not isinstance(raw, list):
        raise ValueError("Dataset must contain a list.")

    tasks = []
    seen_ids = set()

    required = {
        "task_id",
        "split",
        "difficulty",
        "category",
        "entry_point",
        "prompt",
        "tests",
    }

    for item in raw:

        if not isinstance(item, dict):
            raise ValueError("Invalid benchmark record.")

        if not required.issubset(item):
            raise ValueError("Missing benchmark fields.")

        for field in required - {"tests"}:

            if (
                not isinstance(item[field], str)
                or not item[field].strip()
            ):
                raise ValueError(
                    f"Invalid field: {field}"
                )

        task_id = item["task_id"]

        if task_id in seen_ids:
            raise ValueError(
                f"Duplicate task ID: {task_id}"
            )

        seen_ids.add(task_id)

        if item["split"] not in {
            "development",
            "test",
        }:
            raise ValueError("Invalid task split.")

        if item["difficulty"] not in {
            "easy",
            "medium",
            "hard",
        }:
            raise ValueError("Invalid difficulty.")

        if not item["entry_point"].isidentifier():
            raise ValueError("Invalid entry point.")

        if (
            not isinstance(item["tests"], list)
            or not item["tests"]
            or not all(
                isinstance(test, str) and test.strip()
                for test in item["tests"]
            )
        ):
            raise ValueError(
                f"Invalid tests for {task_id}"
            )

        task = BenchmarkTask(
            task_id=task_id,
            split=item["split"],
            difficulty=item["difficulty"],
            category=item["category"],
            entry_point=item["entry_point"],
            prompt=item["prompt"],
            tests=tuple(item["tests"]),
        )

        if split is None or task.split == split:
            tasks.append(task)

    if max_tasks is not None:
        tasks = tasks[:max_tasks]

    if not tasks:
        raise ValueError("No matching benchmark tasks.")

    return tasks
