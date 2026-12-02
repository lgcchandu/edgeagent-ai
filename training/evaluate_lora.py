"""Compare base and LoRA-adapted model correctness."""

import argparse
import hashlib
import json
import time

from pathlib import Path

from peft import PeftModel

from benchmarks.loader import (
    DEFAULT_DATASET,
    load_tasks,
)

from benchmarks.test_splits import split_task_tests

from configs import load_config

from evaluation.metrics import (
    paired_comparison,
    summarize_records,
)

from models.llm_engine import (
    LLMEngine,
    set_random_seed,
)

from models.code_extractor import extract_python_code

from tools.code_executor import DockerExecutor
from tools.test_runner import TestRunner

from training.sft_dataset import SYSTEM_PROMPT


def evaluate_model(
    engine,
    tasks,
    executor,
    seed,
):

    records = []

    runner = TestRunner(executor)

    for index, task in enumerate(tasks):

        set_random_seed(seed + index)

        start = time.perf_counter()

        generation = engine.generate(
            messages=[
                {
                    "role": "system",
                    "content": SYSTEM_PROMPT,
                },
                {
                    "role": "user",
                    "content": task.generation_prompt(),
                },
            ],
            max_new_tokens=512,
        )

        candidate = extract_python_code(
            generation.text,
            task.entry_point,
        )

        generation_latency = (
            time.perf_counter() - start
        ) * 1000

        if (
            candidate.syntax_valid
            and candidate.entry_point_found
        ):

            split = split_task_tests(task)

            correctness = runner.run(
                candidate.code,
                split.scoring_task.tests,
            ).to_dict()

        else:

            correctness = {
                "evaluation_complete": True,
                "task_success": False,
                "test_pass_rate": 0.0,
                "status": "invalid_candidate",
            }

        records.append({
            "task_id": task.task_id,
            "candidate": candidate.to_dict(),
            "generation": generation.to_dict(),
            "final_scoring_performed": True,
            "final_scoring": correctness,
            "end_to_end_latency_ms": generation_latency,
            "budget": {
                "generated_tokens": (
                    generation.generated_tokens
                ),
                "model_calls": 1,
                "tool_calls": 0,
            },
        })

    return records


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--adapter",
        required=True,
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
        default=5,
    )

    parser.add_argument(
        "--output-dir",
        default="results/lora_comparison",
    )

    args = parser.parse_args()

    config = load_config(args.config)

    executor = DockerExecutor.from_config(
        config
    )

    if not executor.available():

        raise RuntimeError(
            "Docker sandbox unavailable."
        )

    tasks = load_tasks(
        dataset_path=args.dataset,
        split=args.split,
        max_tasks=args.max_tasks,
    )

    engine = LLMEngine(args.config)

    engine.load()

    adapter_config = json.loads(
        (
            Path(args.adapter)
            / "adapter_config.json"
        ).read_text(encoding="utf-8")
    )

    if (
        adapter_config["base_model_name_or_path"]
        != engine.model_name
    ):

        raise ValueError(
            "Adapter and base model mismatch."
        )

    seed = config["project"]["seed"]

    baseline = evaluate_model(
        engine,
        tasks,
        executor,
        seed,
    )

    engine.model = PeftModel.from_pretrained(
        engine.model,
        args.adapter,
        is_trainable=False,
    )

    engine.model.eval()

    engine.model.config.use_cache = True

    adapted = evaluate_model(
        engine,
        tasks,
        executor,
        seed,
    )

    result = {
        "base_model": engine.model_name,
        "model_revision": engine.model_revision,
        "adapter": args.adapter,
        "split": args.split,
        "dataset_sha256": hashlib.sha256(
            Path(args.dataset).read_bytes()
        ).hexdigest(),
        "task_ids": [
            task.task_id
            for task in tasks
        ],
        "baseline": summarize_records(baseline),
        "adapted": summarize_records(adapted),
        "paired_comparison": paired_comparison(
            baseline,
            adapted,
        ),
        "baseline_records": baseline,
        "adapted_records": adapted,
        "adversarially_verified": False,
    }

    output = Path(args.output_dir)

    output.mkdir(
        parents=True,
        exist_ok=True,
    )

    (output / "lora_comparison.json").write_text(
        json.dumps(
            result,
            indent=2,
            allow_nan=False,
        ),
        encoding="utf-8",
    )

    print(json.dumps({
        "baseline": result["baseline"],
        "adapted": result["adapted"],
        "paired_comparison": result[
            "paired_comparison"
        ],
    }, indent=2))


if __name__ == "__main__":
    main()
