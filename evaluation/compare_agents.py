"""Run matched agent architecture comparisons."""

import argparse
import copy
import hashlib
import json
import time

from datetime import datetime, timezone
from pathlib import Path

from agents.multi_agent import MultiAgentCoordinator
from agents.orchestrator import AgentOrchestrator

from benchmarks.loader import (
    DEFAULT_DATASET,
    load_tasks,
)

from configs import load_config

from evaluation.llm_judge import (
    LLMJudge,
    judge_agreement,
)
from evaluation.metrics import (
    paired_comparison,
    summarize_records,
)
from evaluation.run_agent import score_candidate
from evaluation.trajectory_analysis import (
    summarize_trajectories,
)

from models.llm_engine import (
    LLMEngine,
    set_random_seed,
)

from tools.code_executor import DockerExecutor


VARIANTS = {
    "B0": {
        "architecture": "single_agent",
        "planning_enabled": False,
        "memory_enabled": False,
        "reflection_enabled": False,
        "autonomous_tools_enabled": False,
        "max_iterations": 1,
    },
    "B1": {
        "architecture": "single_agent",
        "planning_enabled": False,
        "memory_enabled": False,
        "reflection_enabled": False,
        "autonomous_tools_enabled": False,
    },
    "B2": {
        "architecture": "single_agent",
        "planning_enabled": False,
        "memory_enabled": False,
        "reflection_enabled": True,
        "autonomous_tools_enabled": False,
    },
    "B3": {
        "architecture": "single_agent",
        "planning_enabled": False,
        "memory_enabled": True,
        "reflection_enabled": True,
        "autonomous_tools_enabled": False,
    },
    "B4": {
        "architecture": "multi_agent",
        "planning_enabled": False,
        "memory_enabled": True,
        "reflection_enabled": True,
        "autonomous_tools_enabled": False,
    },
    "B4_A": {
        "architecture": "multi_agent",
        "planning_enabled": False,
        "memory_enabled": True,
        "reflection_enabled": True,
        "autonomous_tools_enabled": True,
    },
    "FULL": {
        "architecture": "multi_agent",
        "planning_enabled": True,
        "memory_enabled": True,
        "reflection_enabled": True,
        "autonomous_tools_enabled": True,
    },
}


def write_json(path, content):

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    path.write_text(
        json.dumps(
            content,
            indent=2,
            allow_nan=False,
        ),
        encoding="utf-8",
    )


def run_variant(
    name,
    engine,
    config,
    tasks,
    executor,
    judge=None,
):

    settings = copy.deepcopy(config)

    settings["agent"].update(
        VARIANTS[name]
    )

    if name == "B0":

        agent = AgentOrchestrator(
            engine,
            settings,
            executor=None,
        )

    elif settings["agent"]["architecture"] == "multi_agent":

        agent = MultiAgentCoordinator(
            engine,
            settings,
            executor,
        )

    else:

        agent = AgentOrchestrator(
            engine,
            settings,
            executor,
        )

    records = []

    for index, task in enumerate(tasks):

        set_random_seed(
            config["project"]["seed"] + index
        )

        print(f"{name}: {task.task_id}")

        record = agent.solve(task)

        record["variant"] = name

        scoring_start = time.perf_counter()

        try:

            record["final_scoring"] = score_candidate(
                record,
                task,
                executor,
            )

            record["final_scoring_performed"] = True

        except Exception as error:

            record["final_scoring"] = {
                "evaluation_complete": False,
                "task_success": None,
                "error": str(error)[:1000],
            }

            record["final_scoring_performed"] = True

        record["final_scoring_latency_ms"] = (
            time.perf_counter() - scoring_start
        ) * 1000

        if judge is not None:

            candidate = record.get("best_candidate")

            if candidate:

                try:

                    record["judge"] = judge.judge(
                        task,
                        candidate["code"],
                    )

                except Exception as error:

                    record["judge"] = {
                        "valid": False,
                        "error": str(error)[:1000],
                    }

        records.append(record)

    return records, settings


def main():

    parser = argparse.ArgumentParser()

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
        default=3,
    )

    parser.add_argument(
        "--variants",
        nargs="+",
        choices=list(VARIANTS),
        default=["B0", "B1", "B2", "B3", "B4", "B4_A"],
    )

    parser.add_argument(
        "--judge",
        action="store_true",
    )

    parser.add_argument(
        "--output-dir",
        default="results/comparison",
    )

    args = parser.parse_args()

    if args.max_tasks < 1:
        parser.error("max-tasks must be positive.")

    if len(set(args.variants)) != len(args.variants):
        parser.error("Duplicate variants.")

    config = load_config(args.config)

    allowed = config["tools"]["allowed"]

    for tool in [
        "validate_python",
        "analyze_python",
        "run_tests",
    ]:

        if tool not in allowed:
            allowed.append(tool)

    executor = DockerExecutor.from_config(
        config
    )

    if not executor.available():

        raise RuntimeError(
            "Docker sandbox unavailable. "
            "Host execution is not permitted."
        )

    tasks = load_tasks(
        dataset_path=args.dataset,
        split=args.split,
        max_tasks=args.max_tasks,
    )

    if not tasks:
        raise RuntimeError("No benchmark tasks loaded.")

    engine = LLMEngine(args.config)

    engine.load()

    judge = LLMJudge(engine) if args.judge else None

    output = Path(args.output_dir)

    all_records = {}
    summaries = {}
    configurations = {}

    for name in args.variants:

        records, settings = run_variant(
            name,
            engine,
            config,
            tasks,
            executor,
            judge,
        )

        all_records[name] = records
        configurations[name] = settings

        summaries[name] = summarize_records(
            records
        )

        write_json(
            output / name / "records.json",
            records,
        )

        write_json(
            output / name / "trajectory_analysis.json",
            summarize_trajectories(records),
        )

        if judge is not None:

            write_json(
                output / name / "judge_agreement.json",
                judge_agreement(records),
            )

    comparisons = {}

    if "B0" in all_records:

        for name, records in all_records.items():

            if name != "B0":

                comparisons[name] = paired_comparison(
                    all_records["B0"],
                    records,
                )

    metadata = {
        "timestamp_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "dataset_sha256": hashlib.sha256(
            Path(args.dataset).read_bytes()
        ).hexdigest(),
        "task_ids": [
            task.task_id for task in tasks
        ],
        "split": args.split,
        "variants": args.variants,
        "configurations": configurations,
        "model_information": engine.get_model_info(),
        "judge_enabled": args.judge,
        "test_split_strategy": (
            "first_half_feedback_remaining_final"
        ),
        "adversarially_verified": False,
    }

    write_json(
        output / "summary.json",
        summaries,
    )

    write_json(
        output / "paired_comparisons.json",
        comparisons,
    )

    write_json(
        output / "metadata.json",
        metadata,
    )

    print(json.dumps(summaries, indent=2))


if __name__ == "__main__":
    main()
