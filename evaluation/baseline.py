"""Single-pass LLM code-generation baseline."""

import argparse
import hashlib
import json
import statistics
import time

from datetime import datetime, timezone
from pathlib import Path

from benchmarks.loader import DEFAULT_DATASET, load_tasks
from configs import load_config
from models.code_extractor import extract_python_code


SYSTEM_PROMPT = (
    "You are a Python programming assistant. "
    "Implement the requested function correctly. "
    "Use Python 3 and the standard library only. "
    "Return the complete implementation without "
    "explanatory prose."
)


def evaluate_task(engine, task, max_new_tokens):

    start = time.perf_counter()

    messages = [
        {
            "role": "system",
            "content": SYSTEM_PROMPT,
        },
        {
            "role": "user",
            "content": task.generation_prompt(),
        },
    ]

    record = {
        "task_id": task.task_id,
        "split": task.split,
        "difficulty": task.difficulty,
        "category": task.category,
        "entry_point": task.entry_point,
        "configuration": "B0_single_pass",
        "prompt": task.prompt,
        "model_calls": 1,
        "tool_calls": 0,
        "correctness_verified": False,
        "tests_passed": None,
        "task_success": None,
        "generation_success": False,
        "error": None,
    }

    try:

        generation = engine.generate(
            messages,
            max_new_tokens=max_new_tokens,
        )

        extraction = extract_python_code(
            generation.text,
            task.entry_point,
        )

        record.update({
            "generation_success": True,
            "generation": generation.to_dict(),
            "extraction": extraction.to_dict(),
            "syntax_valid": extraction.syntax_valid,
            "entry_point_found": (
                extraction.entry_point_found
            ),
        })

    except Exception as error:

        record.update({
            "syntax_valid": False,
            "entry_point_found": False,
            "error": (
                f"{type(error).__name__}: {error}"
            ),
        })

    record["end_to_end_latency_ms"] = (
        time.perf_counter() - start
    ) * 1000

    return record


def summarize(records):

    total = len(records)

    if total == 0:
        raise ValueError("No evaluation records.")

    generated = [
        row for row in records
        if row["generation_success"]
    ]

    valid_syntax = sum(
        bool(row["syntax_valid"])
        for row in records
    )

    valid_candidates = sum(
        bool(
            row["syntax_valid"]
            and row["entry_point_found"]
        )
        for row in records
    )

    def mean_metric(name):

        values = [
            row["generation"][name]
            for row in generated
        ]

        return (
            statistics.mean(values)
            if values
            else None
        )

    return {
        "configuration": "B0_single_pass",
        "total_tasks": total,
        "successful_generations": len(generated),
        "failed_generations": total - len(generated),
        "generation_success_rate": len(generated) / total,
        "syntax_valid_count": valid_syntax,
        "syntax_valid_rate": valid_syntax / total,
        "valid_candidate_count": valid_candidates,
        "valid_candidate_rate": valid_candidates / total,
        "mean_input_tokens": mean_metric("input_tokens"),
        "mean_generated_tokens": mean_metric(
            "generated_tokens"
        ),
        "mean_inference_latency_ms": mean_metric(
            "latency_ms"
        ),
        "mean_tokens_per_second": mean_metric(
            "tokens_per_second"
        ),
        "mean_memory_before_mb": mean_metric(
            "memory_before_mb"
        ),
        "mean_memory_after_mb": mean_metric(
            "memory_after_mb"
        ),
        "mean_end_to_end_latency_ms": statistics.mean(
            row["end_to_end_latency_ms"]
            for row in records
        ),
        "correctness_verified": False,
        "pass_at_1": None,
        "task_completion_rate": None,
    }


def run_baseline(
    config_path=None,
    dataset_path=None,
    split="development",
    max_tasks=None,
    max_new_tokens=None,
    output_dir="results/baseline",
):

    from models.llm_engine import LLMEngine

    config = load_config(config_path)

    dataset = (
        Path(dataset_path)
        if dataset_path
        else DEFAULT_DATASET
    )

    tasks = load_tasks(
        dataset_path=dataset,
        split=split,
        max_tasks=max_tasks,
    )

    token_limit = (
        max_new_tokens
        if max_new_tokens is not None
        else config["generation"]["max_new_tokens"]
    )

    if token_limit < 1:
        raise ValueError("Invalid generation token limit.")

    engine = LLMEngine(config_path)
    engine.load()

    records = []

    for index, task in enumerate(tasks, start=1):

        print(
            f"[{index}/{len(tasks)}] "
            f"Generating {task.task_id}"
        )

        record = evaluate_task(
            engine,
            task,
            token_limit,
        )

        records.append(record)

        print(
            f"Syntax valid: {record['syntax_valid']} | "
            f"Entry point: {record['entry_point_found']}"
        )

    summary = summarize(records)

    metadata = {
        "timestamp_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "configuration": "B0_single_pass",
        "dataset": str(dataset),
        "dataset_sha256": hashlib.sha256(
            dataset.read_bytes()
        ).hexdigest(),
        "split": split,
        "task_ids": [
            task.task_id for task in tasks
        ],
        "seed": config["project"]["seed"],
        "max_new_tokens": token_limit,
        "generation_config": config["generation"],
        "system_prompt": SYSTEM_PROMPT,
        "model_information": engine.get_model_info(),
        "generated_code_executed": False,
    }

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)

    artifacts = {
        "baseline_records.json": records,
        "baseline_summary.json": summary,
        "baseline_metadata.json": metadata,
    }

    for filename, content in artifacts.items():

        path = output / filename

        path.write_text(
            json.dumps(content, indent=2),
            encoding="utf-8",
        )

    print("\nBaseline summary:")

    print(json.dumps(summary, indent=2))

    print(f"\nResults saved to {output}")

    return records, summary


def main():

    parser = argparse.ArgumentParser(
        description="EdgeAgent AI single-pass baseline"
    )

    parser.add_argument("--config", default=None)

    parser.add_argument("--dataset", default=None)

    parser.add_argument(
        "--split",
        choices=["development", "test"],
        default="development",
    )

    parser.add_argument(
        "--max-tasks",
        type=int,
        default=None,
    )

    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=None,
    )

    parser.add_argument(
        "--output-dir",
        default="results/baseline",
    )

    args = parser.parse_args()

    run_baseline(
        config_path=args.config,
        dataset_path=args.dataset,
        split=args.split,
        max_tasks=args.max_tasks,
        max_new_tokens=args.max_new_tokens,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()
