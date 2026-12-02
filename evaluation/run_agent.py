"""Run controlled agentic code-generation experiments."""

import argparse
import hashlib
import json
import statistics

from datetime import datetime, timezone
from pathlib import Path

from agents.orchestrator import AgentOrchestrator

from benchmarks.loader import (
    DEFAULT_DATASET,
    load_tasks,
)
from benchmarks.test_splits import split_task_tests

from configs import load_config

from tools.code_executor import DockerExecutor
from tools.test_runner import TestRunner


def summarize_agent_results(records):

    if not records:

        raise ValueError("No agent results.")

    total = len(records)

    complete = [
        row for row in records
        if row["final_scoring_performed"]
        and row["final_scoring"]["evaluation_complete"]
    ]

    successful = sum(
        row["final_scoring"]["task_success"] is True
        for row in complete
    )

    eligible_corrections = [
        row for row in records
        if row["first_feedback"] is not None
        and row["first_feedback"].get(
            "task_success"
        ) is False
    ]

    corrected = sum(
        row["feedback_correction_success"]
        for row in eligible_corrections
    )

    return {
        "total_tasks": total,
        "completed_final_evaluations": len(complete),
        "successful_tasks": successful,
        "final_task_success_rate": (
            successful / total
            if len(complete) == total
            else None
        ),
        "feedback_correction_success_rate": (
            corrected / len(eligible_corrections)
            if eligible_corrections
            else None
        ),
        "mean_model_calls": statistics.mean(
            row["budget"]["model_calls"]
            for row in records
        ),
        "mean_tool_calls": statistics.mean(
            row["budget"]["tool_calls"]
            for row in records
        ),
        "mean_generated_tokens": statistics.mean(
            row["budget"]["generated_tokens"]
            for row in records
        ),
        "mean_iterations": statistics.mean(
            row["budget"]["iterations"]
            for row in records
        ),
        "mean_agent_latency_ms": statistics.mean(
            row["end_to_end_latency_ms"]
            for row in records
        ),
        "adversarially_verified": False,
    }


def score_candidate(
    record,
    task,
    executor,
):

    candidate = record["best_candidate"]

    if not candidate or not (
        candidate["syntax_valid"]
        and candidate["entry_point_found"]
    ):

        return {
            "evaluation_complete": True,
            "task_success": False,
            "test_pass_rate": 0.0,
            "status": "invalid_candidate",
        }

    split = split_task_tests(task)

    runner = TestRunner(executor)

    result = runner.run(
        candidate["code"],
        split.scoring_task.tests,
    )

    return result.to_dict()


def main():

    from models.llm_engine import LLMEngine

    parser = argparse.ArgumentParser(
        description="Run EdgeAgent AI experiments"
    )

    parser.add_argument(
        "--config",
        default=None,
    )

    parser.add_argument(
        "--dataset",
        default=str(DEFAULT_DATASET),
    )

    parser.add_argument(
        "--split",
        choices=["development", "test"],
        default="development",
    )

    parser.add_argument(
        "--max-tasks",
        type=int,
        default=2,
    )

    parser.add_argument(
        "--planning",
        action="store_true",
    )

    parser.add_argument(
        "--memory",
        action="store_true",
    )

    parser.add_argument(
        "--reflection",
        action="store_true",
    )

    parser.add_argument(
        "--execution",
        action="store_true",
    )

    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=512,
    )

    parser.add_argument(
        "--output-dir",
        default="results/agent",
    )

    args = parser.parse_args()

    if args.max_new_tokens < 1:

        parser.error(
            "max-new-tokens must be positive."
        )

    config = load_config(args.config)

    config["agent"].update({
        "planning_enabled": args.planning,
        "memory_enabled": args.memory,
        "reflection_enabled": args.reflection,
    })

    config["generation"][
        "max_new_tokens"
    ] = args.max_new_tokens

    executor = None

    if args.execution:

        executor = DockerExecutor.from_config(
            config
        )

        if not executor.available():

            raise RuntimeError(
                "Docker sandbox unavailable."
            )

        if "run_tests" not in config["tools"]["allowed"]:

            config["tools"]["allowed"].append(
                "run_tests"
            )

    tasks = load_tasks(
        dataset_path=args.dataset,
        split=args.split,
        max_tasks=args.max_tasks,
    )

    engine = LLMEngine(args.config)

    engine.load()

    orchestrator = AgentOrchestrator(
        engine,
        config,
        executor,
    )

    records = []

    for index, task in enumerate(
        tasks,
        start=1,
    ):

        print(
            f"[{index}/{len(tasks)}] "
            f"Solving {task.task_id}"
        )

        record = orchestrator.solve(task)

        record["final_scoring"] = None

        if executor is not None:

            record["final_scoring"] = (
                score_candidate(
                    record,
                    task,
                    executor,
                )
            )

            record["final_scoring_performed"] = True

        records.append(record)

        print(
            f"Stop reason: {record['stop_reason']}"
        )

    summary = summarize_agent_results(
        records
    )

    metadata = {
        "timestamp_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "dataset_sha256": hashlib.sha256(
            Path(args.dataset).read_bytes()
        ).hexdigest(),
        "task_ids": [
            task.task_id
            for task in tasks
        ],
        "split": args.split,
        "configuration": config,
        "model_information": engine.get_model_info(),
        "test_split_strategy": (
            "first_half_feedback_remaining_final"
        ),
    }

    output = Path(args.output_dir)

    output.mkdir(
        parents=True,
        exist_ok=True,
    )

    artifacts = {
        "agent_records.json": records,
        "agent_summary.json": summary,
        "agent_metadata.json": metadata,
    }

    for filename, content in artifacts.items():

        (output / filename).write_text(
            json.dumps(
                content,
                indent=2,
                allow_nan=False,
            ),
            encoding="utf-8",
        )

    print(json.dumps(summary, indent=2))

    print(f"Results saved to {output}")


if __name__ == "__main__":
    main()
