"""Evaluate previously generated baseline candidates."""

import argparse
import hashlib
import json
import statistics

from pathlib import Path

from benchmarks.loader import DEFAULT_DATASET, load_tasks
from configs import load_config
from tools.code_executor import DockerExecutor
from tools.test_runner import TestRunner


def evaluate_records(records, tasks, executor):

    task_map = {
        task.task_id: task
        for task in tasks
    }

    runner = TestRunner(executor)

    evaluated = []
    seen_ids = set()

    for record in records:

        task_id = record["task_id"]

        if task_id in seen_ids:
            raise ValueError(
                f"Duplicate candidate: {task_id}"
            )

        seen_ids.add(task_id)

        if task_id not in task_map:
            raise ValueError(
                f"Unknown task: {task_id}"
            )

        task = task_map[task_id]

        if record.get("prompt") != task.prompt:
            raise ValueError(
                f"Task prompt mismatch: {task_id}"
            )

        extraction = record.get("extraction", {})

        output = {
            "task_id": task_id,
            "difficulty": task.difficulty,
            "configuration": record["configuration"],
            "evaluation_complete": False,
            "task_success": None,
            "test_pass_rate": None,
            "correctness": None,
        }

        if not record.get("generation_success"):

            output.update({
                "evaluation_complete": True,
                "task_success": False,
                "test_pass_rate": 0.0,
                "status": "generation_failed",
            })

        elif not (
            extraction.get("syntax_valid")
            and extraction.get("entry_point_found")
        ):

            output.update({
                "evaluation_complete": True,
                "task_success": False,
                "test_pass_rate": 0.0,
                "status": "invalid_candidate",
            })

        else:

            result = runner.run(
                extraction["code"],
                task.tests,
            )

            output.update({
                "evaluation_complete": (
                    result.evaluation_complete
                ),
                "task_success": result.task_success,
                "test_pass_rate": result.test_pass_rate,
                "correctness": result.to_dict(),
                "status": (
                    "evaluated"
                    if result.evaluation_complete
                    else "infrastructure_failure"
                ),
            })

        evaluated.append(output)

        print(
            f"{task_id}: "
            f"{output['status']} | "
            f"success={output['task_success']}"
        )

    return evaluated


def summarize_correctness(records):

    if not records:
        raise ValueError("No correctness records.")

    total = len(records)

    complete = [
        row for row in records
        if row["evaluation_complete"]
    ]

    successes = sum(
        row["task_success"] is True
        for row in complete
    )

    all_complete = len(complete) == total

    rates = [
        row["test_pass_rate"]
        for row in complete
        if row["test_pass_rate"] is not None
    ]

    return {
        "total_tasks": total,
        "completed_evaluations": len(complete),
        "incomplete_evaluations": total - len(complete),
        "successful_tasks": successes,
        "evaluation_complete": all_complete,
        "pass_at_1": (
            successes / total
            if all_complete
            else None
        ),
        "mean_task_test_pass_rate": (
            statistics.mean(rates)
            if all_complete and rates
            else None
        ),
        "completed_subset_success_rate": (
            successes / len(complete)
            if complete
            else None
        ),
        "adversarially_verified": False,
    }


def main():

    parser = argparse.ArgumentParser(
        description="Evaluate baseline code correctness"
    )

    parser.add_argument(
        "--records",
        required=True,
    )

    parser.add_argument(
        "--dataset",
        default=str(DEFAULT_DATASET),
    )

    parser.add_argument(
        "--config",
        default=None,
    )

    parser.add_argument(
        "--output-dir",
        default="results/correctness",
    )

    args = parser.parse_args()

    config = load_config(args.config)

    executor = DockerExecutor.from_config(config)

    if not executor.available():

        raise RuntimeError(
            "Docker sandbox unavailable. "
            "Build the sandbox image before evaluation."
        )

    records_path = Path(args.records)
    dataset_path = Path(args.dataset)

    records = json.loads(
        records_path.read_text(encoding="utf-8")
    )

    metadata_path = (
        records_path.parent / "baseline_metadata.json"
    )

    metadata = json.loads(
        metadata_path.read_text(encoding="utf-8")
    )

    dataset_hash = hashlib.sha256(
        dataset_path.read_bytes()
    ).hexdigest()

    if metadata["dataset_sha256"] != dataset_hash:

        raise ValueError(
            "Dataset differs from generation-time dataset."
        )

    if [
        record["task_id"]
        for record in records
    ] != metadata["task_ids"]:

        raise ValueError(
            "Candidate records do not match metadata."
        )

    tasks = load_tasks(dataset_path=dataset_path)

    evaluated = evaluate_records(
        records,
        tasks,
        executor,
    )

    summary = summarize_correctness(evaluated)

    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)

    artifacts = {
        "correctness_records.json": evaluated,
        "correctness_summary.json": summary,
        "correctness_metadata.json": {
            "dataset_sha256": dataset_hash,
            "baseline_records_sha256": hashlib.sha256(
                records_path.read_bytes()
            ).hexdigest(),
            "execution_config": config["execution"],
            "generation_metadata": metadata,
        },
    }

    for filename, content in artifacts.items():

        (output / filename).write_text(
            json.dumps(content, indent=2),
            encoding="utf-8",
        )

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
