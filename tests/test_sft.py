"""Tests for supervised fine-tuning dataset preparation."""

import json

import pytest

from training.sft_dataset import (
    build_messages,
    load_sft_tasks,
    tokenize_example,
)


class MockTokenizer:

    def apply_chat_template(
        self,
        messages,
        tokenize=False,
        add_generation_prompt=False,
    ):

        text = ""

        for message in messages:

            text += (
                message["role"]
                + ": "
                + message["content"]
                + "\n"
            )

        if add_generation_prompt:
            text += "assistant: "

        return text

    def encode(
        self,
        text,
        add_special_tokens=False,
    ):

        return [
            ord(character)
            for character in text
        ]


def test_training_split():

    records = load_sft_tasks(
        split="train"
    )

    assert len(records) == 8

    assert all(
        record["split"] == "train"
        for record in records
    )


def test_validation_split():

    records = load_sft_tasks(
        split="validation"
    )

    assert len(records) == 2


def test_split_disjointness():

    train = load_sft_tasks(
        split="train"
    )

    validation = load_sft_tasks(
        split="validation"
    )

    train_ids = {
        record["task_id"]
        for record in train
    }

    validation_ids = {
        record["task_id"]
        for record in validation
    }

    assert not train_ids.intersection(
        validation_ids
    )


def test_message_format():

    record = load_sft_tasks(
        split="train"
    )[0]

    messages = build_messages(record)

    assert [
        message["role"]
        for message in messages
    ] == [
        "system",
        "user",
        "assistant",
    ]

    assert messages[-1]["content"] == (
        record["solution"]
    )


def test_assistant_loss_mask():

    record = load_sft_tasks(
        split="train"
    )[0]

    example = tokenize_example(
        record,
        MockTokenizer(),
        max_length=2048,
    )

    labels = example["labels"]

    assert -100 in labels

    assert any(
        label != -100
        for label in labels
    )

    assert len(labels) == len(
        example["input_ids"]
    )

    assert len(labels) == len(
        example["attention_mask"]
    )

    for label, token in zip(
        labels,
        example["input_ids"],
    ):

        assert label == -100 or label == token


def test_sequence_overflow():

    record = load_sft_tasks(
        split="train"
    )[0]

    with pytest.raises(ValueError):

        tokenize_example(
            record,
            MockTokenizer(),
            max_length=5,
        )


def test_forbidden_split(tmp_path):

    record = dict(
        load_sft_tasks()[0]
    )

    record["split"] = "test"

    path = tmp_path / "invalid.json"

    path.write_text(
        json.dumps([record]),
        encoding="utf-8",
    )

    with pytest.raises(ValueError):

        load_sft_tasks(path)


def test_duplicate_task(tmp_path):

    record = load_sft_tasks()[0]

    path = tmp_path / "duplicate.json"

    path.write_text(
        json.dumps([record, record]),
        encoding="utf-8",
    )

    with pytest.raises(ValueError):

        load_sft_tasks(path)


def test_existing_benchmark_id(tmp_path):

    record = dict(
        load_sft_tasks()[0]
    )

    record["task_id"] = "TEST001"

    path = tmp_path / "overlap.json"

    path.write_text(
        json.dumps([record]),
        encoding="utf-8",
    )

    with pytest.raises(ValueError):

        load_sft_tasks(path)
