"""Prepare assistant-only supervised fine-tuning examples."""

import ast
import json

from pathlib import Path

from benchmarks.loader import load_tasks


DEFAULT_SFT_DATASET = (
    Path(__file__).resolve().parents[1]
    / "benchmarks"
    / "sft_tasks.json"
)

SYSTEM_PROMPT = (
    "You are a precise Python software engineering agent. "
    "Use Python 3 and the standard library. "
    "Return only the complete implementation."
)


def load_sft_tasks(
    dataset_path=DEFAULT_SFT_DATASET,
    split=None,
):

    records = json.loads(
        Path(dataset_path).read_text(
            encoding="utf-8"
        )
    )

    if not isinstance(records, list):
        raise ValueError("Expected a list of tasks.")

    benchmark_tasks = load_tasks()

    forbidden_ids = {
        task.task_id
        for task in benchmark_tasks
    }

    forbidden_prompts = {
        " ".join(task.prompt.lower().split())
        for task in benchmark_tasks
    }

    seen_ids = set()
    seen_prompts = set()
    selected = []

    for record in records:

        required = {
            "task_id",
            "split",
            "prompt",
            "entry_point",
            "solution",
            "tests",
        }

        if not required.issubset(record):
            raise ValueError("Missing SFT task fields.")

        if record["split"] not in {
            "train",
            "validation",
        }:
            raise ValueError("Forbidden training split.")

        task_id = record["task_id"]

        prompt_key = " ".join(
            record["prompt"].lower().split()
        )

        if (
            task_id in forbidden_ids
            or prompt_key in forbidden_prompts
        ):
            raise ValueError(
                "Existing benchmark task detected."
            )

        if (
            task_id in seen_ids
            or prompt_key in seen_prompts
        ):
            raise ValueError("Duplicate SFT task.")

        seen_ids.add(task_id)
        seen_prompts.add(prompt_key)

        tree = ast.parse(record["solution"])

        if not any(
            isinstance(node, ast.FunctionDef)
            and node.name == record["entry_point"]
            for node in tree.body
        ):
            raise ValueError(
                "Reference function is missing."
            )

        if split is None or record["split"] == split:
            selected.append(record)

    if not selected:
        raise ValueError("No SFT tasks selected.")

    return selected


def build_messages(record):

    prompt = (
        record["prompt"]
        + "\nRequired function: "
        + record["entry_point"]
    )

    return [
        {
            "role": "system",
            "content": SYSTEM_PROMPT,
        },
        {
            "role": "user",
            "content": prompt,
        },
        {
            "role": "assistant",
            "content": record["solution"],
        },
    ]


def tokenize_example(
    record,
    tokenizer,
    max_length=1024,
):

    messages = build_messages(record)

    prompt_text = tokenizer.apply_chat_template(
        messages[:-1],
        tokenize=False,
        add_generation_prompt=True,
    )

    full_text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=False,
    )

    prompt_ids = tokenizer.encode(
        prompt_text,
        add_special_tokens=False,
    )

    full_ids = tokenizer.encode(
        full_text,
        add_special_tokens=False,
    )

    if full_ids[:len(prompt_ids)] != prompt_ids:

        raise ValueError(
            "Prompt and completion token boundary mismatch."
        )

    if len(full_ids) > max_length:

        raise ValueError(
            "Training example exceeds sequence limit."
        )

    if len(full_ids) <= len(prompt_ids):

        raise ValueError(
            "Missing assistant completion."
        )

    labels = (
        [-100] * len(prompt_ids)
        + full_ids[len(prompt_ids):]
    )

    return {
        "input_ids": full_ids,
        "attention_mask": [1] * len(full_ids),
        "labels": labels,
    }
