"""Generate diagnostic rollouts without updating model weights."""

import argparse
import hashlib
import json
import time

from datetime import datetime, timezone
from pathlib import Path

import yaml

from configs import load_config

from models.llm_engine import (
    LLMEngine,
    set_random_seed,
)

from models.code_extractor import (
    extract_python_code,
)

from tools.code_executor import DockerExecutor
from tools.test_runner import TestRunner

from training.reward_integrity import (
    screen_candidate,
)

from training.rollout_analysis import (
    analyze_rollout_group,
    summarize_groups,
)

from training.sft_dataset import (
    DEFAULT_SFT_DATASET,
    SYSTEM_PROMPT,
    load_sft_tasks,
)


def load_post_training_config(path):

    settings = yaml.safe_load(
        Path(path).read_text(encoding="utf-8")
    )

    if settings["experiment"]["mode"] != "diagnostic_only":
        raise ValueError(
            "Only diagnostic mode is supported."
        )

    if settings["grpo"]["enabled"]:
        raise ValueError(
            "GRPO optimization is not enabled."
        )

    if settings["dpo"]["enabled"]:
        raise ValueError(
            "DPO optimization is not enabled."
        )

    if not settings["safety"][
        "require_verified_evaluator"
    ]:
        raise ValueError(
            "Evaluator verification is mandatory."
        )

    if any(
        settings["safety"][key]
        for key in [
            "allow_host_execution",
            "allow_final_test_training",
            "allow_unverified_reward_training",
        ]
    ):
        raise ValueError(
            "Unsafe post-training configuration."
        )

    rollout = settings["rollout"]

    if not 2 <= rollout["num_generations"] <= 8:
        raise ValueError(
            "Group size must be between 2 and 8."
        )

    if not 1 <= rollout["max_new_tokens"] <= 512:
        raise ValueError(
            "Invalid generation token limit."
        )

    if not 1 <= rollout["max_training_tasks"] <= 8:
        raise ValueError(
            "Invalid training task limit."
        )

    if not rollout["do_sample"]:
        raise ValueError(
            "Rollout sampling must be enabled."
        )

    return settings


def evaluate_candidate(
    candidate,
    task,
    runner,
):

    if not (
        candidate.syntax_valid
        and candidate.entry_point_found
    ):

        return {
            "status": "invalid_candidate",
            "diagnostic_reward": -0.2,
            "correctness": None,
        }

    screening = screen_candidate(
        candidate.code
    )

    if not screening.passed_screen:

        return {
            "status": "screening_rejected",
            "diagnostic_reward": None,
            "screening": screening.to_dict(),
            "correctness": None,
        }

    correctness = runner.run(
        candidate.code,
        tuple(task["tests"]),
    )

    if not correctness.evaluation_complete:

        return {
            "status": "evaluation_incomplete",
            "diagnostic_reward": None,
            "correctness": correctness.to_dict(),
        }

    return {
        "status": "evaluated",
        "diagnostic_reward": (
            correctness.test_pass_rate
        ),
        "correctness": correctness.to_dict(),
        "screening": screening.to_dict(),
    }


def generate_group(
    engine,
    task,
    runner,
    settings,
    seed,
):

    if task["split"] != "train":
        raise ValueError(
            "Only training tasks are permitted."
        )

    rollout = settings["rollout"]

    prompt = (
        task["prompt"]
        + "\nRequired function: "
        + task["entry_point"]
    )

    candidates = []

    for index in range(
        rollout["num_generations"]
    ):

        candidate_seed = seed + index

        set_random_seed(candidate_seed)

        generation = engine.generate(
            messages=[
                {
                    "role": "system",
                    "content": SYSTEM_PROMPT,
                },
                {
                    "role": "user",
                    "content": prompt,
                },
            ],
            max_new_tokens=rollout[
                "max_new_tokens"
            ],
        )

        candidate = extract_python_code(
            generation.text,
            task["entry_point"],
        )

        evaluation = evaluate_candidate(
            candidate,
            task,
            runner,
        )

        candidates.append({
            "task_id": task["task_id"],
            "split": task["split"],
            "prompt": prompt,
            "candidate_index": index,
            "seed": candidate_seed,
            "candidate_code": candidate.code or "",
            "generation": generation.to_dict(),
            "extraction": candidate.to_dict(),
            "evaluation": evaluation,
            "diagnostic_reward": evaluation[
                "diagnostic_reward"
            ],
            "reward": None,
            "eligible_for_training": False,
            "integrity_verified": False,
        })

    return {
        "task_id": task["task_id"],
        "candidates": candidates,
        "analysis": analyze_rollout_group(
            candidates
        ),
    }


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--config",
        default=None,
    )

    parser.add_argument(
        "--post-training-config",
        default="configs/post_training.yaml",
    )

    parser.add_argument(
        "--dataset",
        default=str(DEFAULT_SFT_DATASET),
    )

    parser.add_argument(
        "--output-dir",
        default="results/post_training",
    )

    args = parser.parse_args()

    config = load_config(args.config)

    settings = load_post_training_config(
        args.post_training_config
    )

    executor = DockerExecutor.from_config(
        config
    )

    if not executor.available():

        raise RuntimeError(
            "Docker sandbox unavailable."
        )

    runner = TestRunner(executor)

    tasks = load_sft_tasks(
        args.dataset,
        split="train",
    )

    tasks = tasks[
        :settings["rollout"][
            "max_training_tasks"
        ]
    ]

    engine = LLMEngine(args.config)

    engine.generation_config.update({
        "do_sample": True,
        "temperature": settings["rollout"][
            "temperature"
        ],
        "top_p": settings["rollout"][
            "top_p"
        ],
    })

    engine.load()

    start = time.perf_counter()

    groups = []

    for index, task in enumerate(tasks):

        print(
            f"Generating rollouts: {task['task_id']}"
        )

        group = generate_group(
            engine,
            task,
            runner,
            settings,
            seed=(
                settings["experiment"]["seed"]
                + index * 100
            ),
        )

        groups.append(group)

    summary = summarize_groups([
        group["analysis"]
        for group in groups
    ])

    result = {
        "timestamp_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "experiment_type": "grpo_rollout_diagnostic",
        "dataset_sha256": hashlib.sha256(
            Path(args.dataset).read_bytes()
        ).hexdigest(),
        "model_information": engine.get_model_info(),
        "configuration": settings,
        "summary": summary,
        "groups": groups,
        "elapsed_seconds": (
            time.perf_counter() - start
        ),
        "model_weights_updated": False,
        "optimizer_steps": 0,
        "reward_integrity_verified": False,
    }

    output = Path(args.output_dir)

    output.mkdir(
        parents=True,
        exist_ok=True,
    )

    (output / "grpo_feasibility.json").write_text(
        json.dumps(
            result,
            indent=2,
            allow_nan=False,
        ),
        encoding="utf-8",
    )

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
