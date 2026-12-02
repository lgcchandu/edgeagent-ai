"""Benchmark one GGUF configuration on matched coding tasks."""

import argparse
import hashlib
import json
import platform
import statistics

from datetime import datetime, timezone
from pathlib import Path

import psutil
import yaml

from benchmarks.loader import (
    DEFAULT_DATASET,
    load_tasks,
)

from benchmarks.test_splits import (
    split_task_tests,
)

from configs import load_config

from edge.gguf_engine import GGUFEngine

from evaluation.metrics import (
    mean_or_none,
    summarize_records,
)

from models.code_extractor import (
    extract_python_code,
)

from tools.code_executor import DockerExecutor
from tools.test_runner import TestRunner

from training.sft_dataset import SYSTEM_PROMPT


def task_messages(task):

    return [
        {
            "role": "system",
            "content": SYSTEM_PROMPT,
        },
        {
            "role": "user",
            "content": task.generation_prompt(),
        },
    ]


def evaluate_task(
    engine,
    task,
    runner,
    settings,
):

    runtime = settings["runtime"]

    generations = []

    for _ in range(
        runtime["repetitions"]
    ):

        generation = engine.generate(
            messages=task_messages(task),
            max_new_tokens=runtime[
                "max_new_tokens"
            ],
            temperature=runtime[
                "temperature"
            ],
        )

        generations.append(generation)

    first = generations[0]

    candidate = extract_python_code(
        first["text"],
        task.entry_point,
    )

    if runner is None:

        scoring = None

    elif (
        candidate.syntax_valid
        and candidate.entry_point_found
    ):

        split = split_task_tests(task)

        scoring = runner.run(
            candidate.code,
            split.scoring_task.tests,
        ).to_dict()

    else:

        scoring = {
            "evaluation_complete": True,
            "task_success": False,
            "test_pass_rate": 0.0,
            "status": "invalid_candidate",
        }

    latency_values = [
        generation["latency_ms"]
        for generation in generations
    ]

    return {
        "task_id": task.task_id,
        "candidate": candidate.to_dict(),
        "generations": generations,
        "final_scoring_performed": (
            runner is not None
        ),
        "final_scoring": scoring,
        "end_to_end_latency_ms": (
            statistics.median(
                latency_values
            )
        ),
        "median_latency_ms": (
            statistics.median(
                latency_values
            )
        ),
        "mean_throughput": mean_or_none([
            generation[
                "end_to_end_tokens_per_second"
            ]
            for generation in generations
        ]),
        "peak_rss_mb": max(
            generation["memory"][
                "peak_rss_mb"
            ]
            for generation in generations
        ),
        "identical_repeated_outputs": all(
            generation["text"] == first["text"]
            for generation in generations
        ),
        "budget": {
            "generated_tokens": first[
                "generated_tokens"
            ],
            "model_calls": 1,
            "tool_calls": 0,
        },
    }


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--config",
        default=None,
    )

    parser.add_argument(
        "--edge-config",
        default="configs/edge.yaml",
    )

    parser.add_argument(
        "--dataset",
        default=str(DEFAULT_DATASET),
    )

    parser.add_argument(
        "--variant",
        required=True,
    )

    parser.add_argument(
        "--model-path",
        default=None,
    )

    parser.add_argument(
        "--skip-execution",
        action="store_true",
    )

    args = parser.parse_args()

    config = load_config(args.config)

    settings = yaml.safe_load(
        Path(args.edge_config).read_text(
            encoding="utf-8"
        )
    )

    runtime = settings["runtime"]

    if runtime["repetitions"] < 1:

        raise ValueError(
            "At least one repetition is required."
        )

    if runtime["warmup_runs"] < 0:

        raise ValueError(
            "Invalid warmup count."
        )

    variants = {
        variant["name"]: variant
        for variant in settings["variants"]
    }

    if args.variant not in variants:

        parser.error(
            "Unknown quantization variant."
        )

    variant = variants[args.variant]

    tasks = load_tasks(
        dataset_path=args.dataset,
        split=settings["evaluation"]["split"],
        max_tasks=settings[
            "evaluation"
        ]["max_tasks"],
    )

    if not tasks:

        raise RuntimeError(
            "No benchmark tasks available."
        )

    runner = None

    if (
        settings["evaluation"][
            "execution_enabled"
        ]
        and not args.skip_execution
    ):

        executor = DockerExecutor.from_config(
            config
        )

        if not executor.available():

            raise RuntimeError(
                "Docker sandbox unavailable."
            )

        runner = TestRunner(executor)

    engine = GGUFEngine(
        model_path=(
            args.model_path
            or variant["model_path"]
        ),
        context_length=runtime[
            "context_length"
        ],
        threads=runtime["threads"],
        seed=settings["experiment"]["seed"],
    )

    try:

        engine.load()

        model_info = engine.get_model_info()

        warmup_messages = [
            {
                "role": "user",
                "content": (
                    "Return a Python function "
                    "that adds two integers."
                ),
            },
        ]

        for _ in range(
            runtime["warmup_runs"]
        ):

            engine.generate(
                warmup_messages,
                max_new_tokens=32,
                temperature=0.0,
            )

        records = []

        for task in tasks:

            print(
                f"{args.variant}: {task.task_id}"
            )

            records.append(
                evaluate_task(
                    engine,
                    task,
                    runner,
                    settings,
                )
            )

        summary = summarize_records(
            records
        )

        summary.update({
            "model_file_mb": model_info[
                "model_file_mb"
            ],
            "median_task_latency_ms": (
                statistics.median([
                    record["median_latency_ms"]
                    for record in records
                ])
            ),
            "mean_throughput": mean_or_none([
                record["mean_throughput"]
                for record in records
            ]),
            "maximum_observed_rss_mb": max(
                record["peak_rss_mb"]
                for record in records
            ),
            "measured_generation_runs": (
                len(records)
                * runtime["repetitions"]
            ),
            "consistent_output_tasks": sum(
                record[
                    "identical_repeated_outputs"
                ]
                for record in records
            ),
        })

        result = {
            "timestamp_utc": datetime.now(
                timezone.utc
            ).isoformat(),
            "variant": args.variant,
            "declared_precision": variant[
                "precision"
            ],
            "model_information": model_info,
            "dataset_sha256": hashlib.sha256(
                Path(args.dataset).read_bytes()
            ).hexdigest(),
            "task_ids": [
                task.task_id
                for task in tasks
            ],
            "hardware": {
                "platform": platform.platform(),
                "processor": platform.processor(),
                "logical_cpu_count": (
                    psutil.cpu_count()
                ),
                "physical_cpu_count": (
                    psutil.cpu_count(
                        logical=False
                    )
                ),
                "system_memory_mb": (
                    psutil.virtual_memory().total
                    / (1024 ** 2)
                ),
            },
            "configuration": settings,
            "summary": summary,
            "records": records,
            "adversarially_verified": False,
        }

        output = (
            Path(
                settings["output"]["directory"]
            )
            / args.variant
        )

        output.mkdir(
            parents=True,
            exist_ok=True,
        )

        (output / "benchmark.json").write_text(
            json.dumps(
                result,
                indent=2,
                allow_nan=False,
            ),
            encoding="utf-8",
        )

        print(json.dumps(summary, indent=2))

    finally:

        engine.close()


if __name__ == "__main__":
    main()
