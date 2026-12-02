"""Run a small supervised LoRA fine-tuning experiment."""

import argparse
import hashlib
import json
import time

from datetime import datetime, timezone
from pathlib import Path

import torch

from datasets import Dataset

from transformers import (
    DataCollatorForSeq2Seq,
    Trainer,
    TrainingArguments,
    set_seed,
)

from configs import load_config

from tools.code_executor import DockerExecutor
from tools.test_runner import TestRunner

from training.lora_model import (
    load_lora_model,
    parameter_statistics,
)

from training.sft_dataset import (
    DEFAULT_SFT_DATASET,
    load_sft_tasks,
    tokenize_example,
)


def validate_reference_solutions(
    records,
    config,
):

    executor = DockerExecutor.from_config(
        config
    )

    if not executor.available():

        raise RuntimeError(
            "Reference validation requires Docker."
        )

    runner = TestRunner(executor)

    results = []

    for record in records:

        result = runner.run(
            record["solution"],
            tuple(record["tests"]),
        )

        if not (
            result.evaluation_complete
            and result.task_success
        ):

            raise RuntimeError(
                "Reference validation failed for "
                + record["task_id"]
            )

        results.append({
            "task_id": record["task_id"],
            "correctness": result.to_dict(),
        })

    return results


def main():

    parser = argparse.ArgumentParser(
        description="EdgeAgent AI LoRA fine-tuning"
    )

    parser.add_argument(
        "--config",
        default=None,
    )

    parser.add_argument(
        "--dataset",
        default=str(DEFAULT_SFT_DATASET),
    )

    parser.add_argument(
        "--output-dir",
        default="checkpoints/lora_pilot",
    )

    parser.add_argument(
        "--max-steps",
        type=int,
        default=-1,
    )

    parser.add_argument(
        "--enable-training",
        action="store_true",
    )

    args = parser.parse_args()

    if not args.enable_training:

        parser.error(
            "Training requires --enable-training."
        )

    if args.max_steps == 0 or args.max_steps < -1:

        parser.error("Invalid maximum step count.")

    config = load_config(args.config)

    settings = config["training"]

    seed = config["project"]["seed"]

    set_seed(seed)

    output = Path(args.output_dir)

    if output.exists() and any(output.iterdir()):

        raise RuntimeError(
            "Training output directory is not empty."
        )

    train_records = load_sft_tasks(
        args.dataset,
        split="train",
    )

    validation_records = load_sft_tasks(
        args.dataset,
        split="validation",
    )

    reference_results = validate_reference_solutions(
        train_records + validation_records,
        config,
    )

    model, tokenizer, revision = load_lora_model(
        config
    )

    statistics = parameter_statistics(model)

    max_length = settings[
        "max_sequence_length"
    ]

    train_dataset = Dataset.from_list([
        tokenize_example(
            record,
            tokenizer,
            max_length,
        )
        for record in train_records
    ])

    validation_dataset = Dataset.from_list([
        tokenize_example(
            record,
            tokenizer,
            max_length,
        )
        for record in validation_records
    ])

    collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer,
        padding=True,
        label_pad_token_id=-100,
        return_tensors="pt",
    )

    training_args = TrainingArguments(
        output_dir=str(output),
        num_train_epochs=settings["epochs"],
        max_steps=args.max_steps,
        per_device_train_batch_size=settings[
            "batch_size"
        ],
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=settings[
            "gradient_accumulation_steps"
        ],
        learning_rate=settings["learning_rate"],
        logging_steps=1,
        save_strategy="no",
        eval_strategy="no",
        report_to="none",
        seed=seed,
        data_seed=seed,
        dataloader_num_workers=0,
        fp16=False,
        bf16=False,
        use_cpu=not torch.cuda.is_available(),
        optim="adamw_torch",
        remove_unused_columns=True,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=validation_dataset,
        data_collator=collator,
    )

    before = trainer.evaluate()

    start = time.perf_counter()

    train_result = trainer.train()

    training_seconds = (
        time.perf_counter() - start
    )

    after = trainer.evaluate()

    adapter_path = output / "adapter"

    model.save_pretrained(adapter_path)

    tokenizer.save_pretrained(adapter_path)

    metadata = {
        "timestamp_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "base_model": config["model"]["name"],
        "model_revision": revision,
        "dataset_sha256": hashlib.sha256(
            Path(args.dataset).read_bytes()
        ).hexdigest(),
        "training_task_ids": [
            record["task_id"]
            for record in train_records
        ],
        "validation_task_ids": [
            record["task_id"]
            for record in validation_records
        ],
        "parameter_statistics": statistics,
        "reference_validation": reference_results,
        "validation_before": before,
        "validation_after": after,
        "training_metrics": train_result.metrics,
        "optimizer_steps": trainer.state.global_step,
        "training_seconds": training_seconds,
        "configuration": config,
        "device": str(trainer.args.device),
        "torch_version": torch.__version__,
        "seed": seed,
        "experiment_type": "small_sft_pilot",
    }

    output.mkdir(
        parents=True,
        exist_ok=True,
    )

    (output / "training_metadata.json").write_text(
        json.dumps(
            metadata,
            indent=2,
            allow_nan=False,
        ),
        encoding="utf-8",
    )

    (output / "training_history.json").write_text(
        json.dumps(
            trainer.state.log_history,
            indent=2,
            allow_nan=False,
        ),
        encoding="utf-8",
    )

    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
