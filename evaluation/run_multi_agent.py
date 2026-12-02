"""Run controlled multi-agent code-generation experiments."""

import argparse
import hashlib
import json
import statistics

from datetime import datetime, timezone
from pathlib import Path

from agents.multi_agent import MultiAgentCoordinator

from benchmarks.loader import (
    DEFAULT_DATASET,
    load_tasks,
)

from configs import load_config

from evaluation.run_agent import (
    score_candidate,
    summarize_agent_results,
)

from tools.code_executor import DockerExecutor


def main():

    from models.llm_engine import LLMEngine

    parser = argparse.ArgumentParser(
        description="EdgeAgent AI multi-agent experiments"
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
        "--max-new-tokens",
        type=int,
        default=512,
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
        "--disable-autonomous-tools",
        action="store_true",
    )

    parser.add_argument(
        "--output-dir",
        default="results/multi_agent",
    )

    args = parser.parse_args()

    if args.max_new_tokens < 1:

        parser.error(
            "Token limit must be positive."
        )

    config = load_config(args.config)

    config["agent"].update({
        "architecture": "multi_agent",
        "multi_agent_enabled": True,
        "planning_enabled": args.planning,
        "memory_enabled": args.memory,
        "reflection_enabled": args.reflection,
        "autonomous_tools_enabled": (
            not args.disable_autonomous_tools
        ),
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

    coordinator = MultiAgentCoordinator(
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

        record = coordinator.solve(task)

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

    summary.update({
        "architecture": "multi_agent",
        "mean_agent_messages": statistics.mean(
            row["communication"]["total_messages"]
            for row in records
        ),
        "autonomous_tool_requests": sum(
            event["event_type"]
            == "autonomous_tool_request"
            for row in records
            for event in row["trajectory"]["events"]
        ),
        "invalid_tool_selections": sum(
            event["event_type"]
            == "tool_selection_error"
            for row in records
            for event in row["trajectory"]["events"]
        ),
    })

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
        "multi_agent_records.json": records,
        "multi_agent_summary.json": summary,
        "multi_agent_metadata.json": metadata,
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


if __name__ == "__main__":
    main()
