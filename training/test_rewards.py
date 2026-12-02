"""Tests for reward computation and training data integrity."""

import pytest

from training.group_advantage import (
    compute_group_advantages,
)

from training.reward_dataset import (
    build_reward_record,
    write_reward_dataset,
    load_training_eligible_records,
)

from training.reward_function import (
    RewardConfig,
    VerifiableReward,
)

from training.reward_integrity import (
    screen_candidate,
)


def test_full_correctness_reward():

    result = VerifiableReward().compute(
        passed_tests=10,
        total_tests=10,
        integrity_verified=True,
    )

    assert result.reward == 1.0
    assert result.eligible_for_training


def test_partial_correctness_reward():

    result = VerifiableReward().compute(
        passed_tests=7,
        total_tests=10,
        integrity_verified=True,
    )

    assert result.reward == pytest.approx(0.7)


def test_timeout_penalty():

    result = VerifiableReward().compute(
        passed_tests=0,
        total_tests=10,
        status="timeout",
        integrity_verified=True,
    )

    assert result.reward == pytest.approx(-0.2)


def test_invalid_candidate_penalty():

    result = VerifiableReward().compute(
        passed_tests=0,
        total_tests=10,
        status="invalid_candidate",
        integrity_verified=True,
    )

    assert result.reward == pytest.approx(-0.2)


def test_efficiency_requires_correctness():

    engine = VerifiableReward(
        RewardConfig(
            efficiency_weight=0.2
        )
    )

    result = engine.compute(
        passed_tests=5,
        total_tests=10,
        efficiency_score=1.0,
        integrity_verified=True,
    )

    assert result.reward == pytest.approx(0.5)
    assert result.efficiency_score == 0.0


def test_correct_candidate_efficiency_bonus():

    engine = VerifiableReward(
        RewardConfig(
            efficiency_weight=0.2
        )
    )

    result = engine.compute(
        passed_tests=10,
        total_tests=10,
        efficiency_score=0.5,
        integrity_verified=True,
    )

    assert result.reward == pytest.approx(1.1)


def test_unverified_evaluation_excluded():

    result = VerifiableReward().compute(
        passed_tests=10,
        total_tests=10,
    )

    assert result.reward is None
    assert not result.eligible_for_training


def test_infrastructure_failure_excluded():

    result = VerifiableReward().compute(
        passed_tests=0,
        total_tests=10,
        status="infrastructure_error",
        integrity_verified=True,
    )

    assert result.reward is None
    assert not result.eligible_for_training


def test_invalid_test_counts():

    with pytest.raises(ValueError):

        VerifiableReward().compute(
            passed_tests=11,
            total_tests=10,
            integrity_verified=True,
        )


def test_normal_candidate_screen():

    result = screen_candidate(
        "def add(a, b): return a + b"
    )

    assert result.passed_screen


@pytest.mark.parametrize(
    "code",
    [
        "import os",
        "import subprocess",
        "from sys import exit",
        "eval('1 + 1')",
        "open('file.txt')",
        "x.__class__",
    ],
)
def test_restricted_candidate_screen(code):

    result = screen_candidate(code)

    assert not result.passed_screen


def test_invalid_syntax_screen():

    result = screen_candidate(
        "def invalid("
    )

    assert not result.syntax_valid


def test_group_relative_advantages():

    result = compute_group_advantages(
        [0.0, 0.5, 1.0]
    )

    advantages = result["advantages"]

    assert advantages[0] < 0
    assert advantages[1] == pytest.approx(0)
    assert advantages[2] > 0

    assert sum(advantages) == pytest.approx(0)


def test_identical_rewards():

    result = compute_group_advantages(
        [1.0, 1.0, 1.0]
    )

    assert result["advantages"] == [
        0.0, 0.0, 0.0
    ]

    assert not result["informative_group"]


def test_insufficient_group_size():

    with pytest.raises(ValueError):

        compute_group_advantages([1.0])


def test_final_test_split_excluded():

    with pytest.raises(ValueError):

        build_reward_record(
            task_id="TEST001",
            split="test",
            prompt="Implement addition.",
            code="def add(a, b): return a + b",
            evaluation={},
        )


def test_reward_dataset_roundtrip(tmp_path):

    record = build_reward_record(
        task_id="DEV001",
        split="development",
        prompt="Implement addition.",
        code="def add(a, b): return a + b",
        evaluation={
            "evaluation_complete": True,
            "passed_tests": 3,
            "total_tests": 3,
            "status": "completed",
        },
        integrity_verified=True,
    )

    output = tmp_path / "rewards.jsonl"

    count = write_reward_dataset(
        [record, record],
        output,
    )

    assert count == 1

    records = load_training_eligible_records(
        output
    )

    assert len(records) == 1

    assert records[0]["reward"] == 1.0
