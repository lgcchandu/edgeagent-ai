
"""Paired functional evaluation of base and LoRA-adapted models."""

import argparse
import hashlib
import json
import time

from contextlib import nullcontext
from datetime import datetime, timezone
from pathlib import Path

from peft import PeftModel

from benchmarks.loader import load_tasks
from configs import load_config
from evaluation.metrics import (
    summarize_records,
    paired_comparison,
)
from models.code_extractor import extract_python_code
from models.llm_engine import LLMEngine, set_random_seed
from tools.code_executor import DockerExecutor
from tools.test_runner import TestRunner
from training.sft_dataset import (
    DEFAULT_SFT_DATASET,
    SYSTEM_PROMPT,
    load_sft_tasks,
)


def write_json(path, data):
    """Save structured experiment results."""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    path.write_text(
        json.dumps(data, indent=2, allow_nan=False),
        encoding="utf-8",
    )


def sha256_file(path):
    """Calculate a reproducible file fingerprint."""

    digest = hashlib.sha256()

    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(65536), b""):
            digest.update(block)

    return digest.hexdigest()


def build_evaluation_tasks(sft_dataset):
    """Load development and SFT validation tasks only."""

    tasks = []

    for task in load_tasks(split="development"):
        tasks.append({
            "task_id": task.task_id,
            "source": "development",
            "prompt": task.prompt,
            "entry_point": task.entry_point,
            "tests": list(task.tests),
        })

    validation = load_sft_tasks(
        sft_dataset,
        split="validation",
    )

    for task in validation:
        tasks.append({
            "task_id": task["task_id"],
            "source": "sft_validation",
            "prompt": task["prompt"],
            "entry_point": task["entry_point"],
            "tests": task["tests"],
        })

    task_ids = [task["task_id"] for task in tasks]

    if len(task_ids) != len(set(task_ids)):
        raise ValueError("Duplicate evaluation task IDs.")

    if not tasks:
        raise ValueError("No evaluation tasks available.")

    return tasks


def build_messages(task):
    """Use identical prompts for both model conditions."""

    return [
        {
            "role": "system",
            "content": SYSTEM_PROMPT,
        },
        {
            "role": "user",
            "content": (
                task["prompt"]
                + "\nRequired function: "
                + task["entry_point"]
            ),
        },
    ]


def evaluate_candidate(candidate, task, runner):
    """Evaluate extracted code using the existing test runner."""

    total_tests = len(task["tests"])

    if not candidate.syntax_valid or not candidate.entry_point_found:
        return {
            "status": "invalid_candidate",
            "evaluation_complete": True,
            "task_success": False,
            "total_tests": total_tests,
            "passed_tests": 0,
            "failed_tests": total_tests,
            "test_pass_rate": 0.0,
            "test_results": [],
        }

    result = runner.run(
        candidate.code,
        tuple(task["tests"]),
    )

    return {
        "status": (
            "completed"
            if result.evaluation_complete
            else "evaluation_unavailable"
        ),
        "evaluation_complete": result.evaluation_complete,
        "task_success": result.task_success,
        "total_tests": result.total_tests,
        "passed_tests": result.passed_tests,
        "failed_tests": result.failed_tests,
        "test_pass_rate": result.test_pass_rate,
        "test_results": [
            {
                "index": index,
                "status": item.status,
                "passed": item.passed,
                "duration_ms": item.duration_ms,
                "error": item.error,
            }
            for index, item in enumerate(result.test_results)
        ],
    }


def evaluate_condition(
    engine,
    runner,
    task,
    condition,
    seed,
    max_new_tokens,
):
    """Generate and evaluate one model-task pair."""

    if condition not in {"base", "lora"}:
        raise ValueError("Unknown model condition.")

    set_random_seed(seed)

    messages = build_messages(task)

    context = (
        engine.model.disable_adapter()
        if condition == "base"
        else nullcontext()
    )

    started = time.perf_counter()

    with context:
        generation = engine.generate(
            messages,
            max_new_tokens=max_new_tokens,
        )

    candidate = extract_python_code(
        generation.text,
        task["entry_point"],
    )

    correctness = evaluate_candidate(
        candidate,
        task,
        runner,
    )

    elapsed_ms = (
        time.perf_counter() - started
    ) * 1000

    return {
        "task_id": task["task_id"],
        "source": task["source"],
        "condition": condition,
        "seed": seed,
        "messages": messages,
        "generation": generation.to_dict(),
        "candidate": {
            "code": candidate.code,
            "syntax_valid": candidate.syntax_valid,
            "entry_point_found": candidate.entry_point_found,
            "extraction_method": candidate.extraction_method,
            "error": candidate.error,
        },
        "final_scoring_performed": True,
        "evaluation_complete": correctness["evaluation_complete"],
        "task_success": correctness["task_success"],
        "test_pass_rate": correctness["test_pass_rate"],
        "final_correctness": correctness,
        "budget": {
            "model_calls": 1,
            "tool_calls": 0,
            "generated_tokens": generation.generated_tokens,
        },
        "generated_tokens": generation.generated_tokens,
        "end_to_end_latency_ms": elapsed_ms,
        "inference_latency_ms": generation.latency_ms,
        "tokens_per_second": generation.tokens_per_second,
        "memory_before_mb": generation.memory_before_mb,
        "memory_after_mb": generation.memory_after_mb,
    }


def safe_evaluate(
    engine,
    runner,
    task,
    condition,
    seed,
    max_new_tokens,
):
    """Record failures without treating them as incorrect answers."""

    try:
        return evaluate_condition(
            engine,
            runner,
            task,
            condition,
            seed,
            max_new_tokens,
        )

        except Exception as exc:
            print(
                f"Evaluation error: {task['task_id']} "
                f"({condition}): {type(exc).__name__}: {exc}",
                flush=True,
            )

            return {
                "task_id": task["task_id"],
                "source": task["source"],
                "condition": condition,
                "seed": seed,
                "final_scoring_performed": False,
                "evaluation_complete": False,
                "task_success": None,
                "test_pass_rate": None,
                "error": f"{type(exc).__name__}: {exc}",
                "end_to_end_latency_ms": None,
                "inference_latency_ms": None,
                "generated_tokens": None,
                "tokens_per_second": None,
                "memory_before_mb": None,
                "memory_after_mb": None,
                "budget": {
                "model_calls": 0,
                "tool_calls": 0,
                "generated_tokens": 0,
            },
            "final_correctness": {
                "evaluation_complete": False,
                "task_success": None,
                "test_pass_rate": None,
            },
        }


def mean_metric(records, key):
    """Calculate a mean over available measurements."""

    values = [
        record[key]
        for record in records
        if record.get(key) is not None
    ]

    return (
        sum(values) / len(values)
        if values
        else None
    )


def summarize_condition(records):
    """Combine correctness and resource measurements."""

    normalized_records = [
        {
            **record,
            "end_to_end_latency_ms": record.get(
                "end_to_end_latency_ms"
            ),
        }
        for record in records
    ]

    summary = summarize_records(normalized_records)

    summary.update({
        "mean_inference_latency_ms": mean_metric(
            records,
            "inference_latency_ms",
        ),
        "mean_tokens_per_second": mean_metric(
            records,
            "tokens_per_second",
        ),
        "mean_memory_before_mb": mean_metric(
            records,
            "memory_before_mb",
        ),
        "mean_memory_after_mb": mean_metric(
            records,
            "memory_after_mb",
        ),
        "mean_generated_tokens": mean_metric(
            records,
            "generated_tokens",
        ),
    })

    return summary


def main():
    """Run the paired LoRA functional evaluation."""

    parser = argparse.ArgumentParser(
        description="Compare base and LoRA model correctness."
    )

    parser.add_argument("--config", required=True)
    parser.add_argument("--adapter", required=True)
    parser.add_argument("--training-metadata", required=True)

    parser.add_argument(
        "--sft-dataset",
        default=str(DEFAULT_SFT_DATASET),
    )

    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=512,
    )

    parser.add_argument(
        "--output-dir",
        default="results/lora_evaluation",
    )

    args = parser.parse_args()

    if args.max_new_tokens < 1:
        raise ValueError("Generation limit must be positive.")

    adapter_path = Path(args.adapter)
    output_dir = Path(args.output_dir)

    weights_path = (
        adapter_path / "adapter_model.safetensors"
    )

    if not weights_path.is_file():
        raise FileNotFoundError(weights_path)

    training_metadata = json.loads(
        Path(args.training_metadata).read_text(
            encoding="utf-8"
        )
    )

    config = load_config(args.config)

    if config["model"]["device"] != "cpu":
        raise ValueError("This experiment requires CPU.")

    if config["model"]["dtype"] != "float32":
        raise ValueError("This experiment requires FP32.")

    if config["generation"].get("do_sample", False):
        raise ValueError("Use deterministic greedy decoding.")

    if config["model"]["name"] != training_metadata["base_model"]:
        raise ValueError("Base model mismatch.")

    if config["model"]["revision"] != training_metadata["model_revision"]:
        raise ValueError("Model revision mismatch.")

    dataset_hash = sha256_file(args.sft_dataset)

    if dataset_hash != training_metadata["dataset_sha256"]:
        raise ValueError("SFT dataset differs from training.")

    tasks = build_evaluation_tasks(args.sft_dataset)

    training_ids = set(
        training_metadata["training_task_ids"]
    )

    validation_ids = set(
        training_metadata["validation_task_ids"]
    )

    evaluation_ids = {
        task["task_id"] for task in tasks
    }

    if training_ids & evaluation_ids:
        raise ValueError("Training task leakage detected.")

    actual_validation_ids = {
        task["task_id"]
        for task in tasks
        if task["source"] == "sft_validation"
    }

    if actual_validation_ids != validation_ids:
        raise ValueError("Validation task mismatch.")

    executor = DockerExecutor.from_config(config)

    if not executor.available():
        raise RuntimeError("Docker sandbox unavailable.")

    runner = TestRunner(executor)

    engine = LLMEngine(args.config)
    engine.load()

    if engine.model_revision != training_metadata["model_revision"]:
        raise ValueError("Resolved model revision mismatch.")

    base_information = engine.get_model_info()

    engine.model = PeftModel.from_pretrained(
        engine.model,
        str(adapter_path),
        is_trainable=False,
    )

    engine.model.to(engine.device)
    engine.model.eval()

    adapter_information = engine.get_model_info()

    seed = int(config["project"]["seed"])

    records = {
        "base": [],
        "lora": [],
    }

    execution_order = []

    # Alternate the order to reduce systematic timing bias.
    for index, task in enumerate(tasks):

        conditions = (
            ("base", "lora")
            if index % 2 == 0
            else ("lora", "base")
        )

        for condition in conditions:

            print(
                f"Evaluating {task['task_id']} "
                f"with {condition}",
                flush=True,
            )

            record = safe_evaluate(
                engine,
                runner,
                task,
                condition,
                seed + index,
                args.max_new_tokens,
            )

            records[condition].append(record)

            execution_order.append({
                "task_id": task["task_id"],
                "condition": condition,
            })

            write_json(
                output_dir / condition / "records.json",
                records[condition],
            )

            print(
                f"Complete: {record['evaluation_complete']} | "
                f"Success: {record['task_success']}",
                flush=True,
            )

    summaries = {}

    for condition, condition_records in records.items():

        summaries[condition] = {
            "overall": summarize_condition(
                condition_records
            ),
            "development": summarize_condition([
                record
                for record in condition_records
                if record["source"] == "development"
            ]),
            "sft_validation": summarize_condition([
                record
                for record in condition_records
                if record["source"] == "sft_validation"
            ]),
        }

    comparisons = {
        "overall": paired_comparison(
            records["base"],
            records["lora"],
        )
    }

    for source in ("development", "sft_validation"):

        comparisons[source] = paired_comparison(
            [
                record for record in records["base"]
                if record["source"] == source
            ],
            [
                record for record in records["lora"]
                if record["source"] == source
            ],
        )

    metadata = {
        "timestamp_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "experiment_type": "exploratory_lora_comparison",
        "training_run_id": "47014721431",
        "base_model_information": base_information,
        "adapter_model_information": adapter_information,
        "adapter_sha256": sha256_file(weights_path),
        "sft_dataset_sha256": dataset_hash,
        "evaluation_tasks_sha256": hashlib.sha256(
            json.dumps(
                tasks,
                sort_keys=True,
            ).encode("utf-8")
        ).hexdigest(),
        "training_task_ids": sorted(training_ids),
        "evaluation_task_ids": sorted(evaluation_ids),
        "execution_order": execution_order,
        "configuration": config,
        "max_new_tokens": args.max_new_tokens,
        "reserved_test_used": False,
        "exact_training_id_overlap": False,
        "semantic_overlap_verified": False,
        "shared_model_memory": True,
        "peak_cpu_memory_measured": False,
        "warmup_performed": False,
        "adversarially_verified": False,
    }

    write_json(
        output_dir / "summary.json",
        summaries,
    )

    write_json(
        output_dir / "paired_comparisons.json",
        comparisons,
    )

    write_json(
        output_dir / "metadata.json",
        metadata,
    )

    print(json.dumps(summaries, indent=2))
    print(json.dumps(comparisons, indent=2))

    incomplete = [
        record
        for condition_records in records.values()
        for record in condition_records
        if not record["evaluation_complete"]
    ]

    if incomplete:
        raise RuntimeError(
            f"{len(incomplete)} evaluations were incomplete. "
            "Inspect the saved records."
        )


if __name__ == "__main__":
    main()
