"""Tests for post-training diagnostics and preference data."""

import pytest

from training.rollout_analysis import (
    analyze_rollout_group,
    summarize_groups,
)

from training.preference_dataset import (
    build_preference_pairs,
)


def candidate(
    code,
    reward,
    verified=False,
    task_id="SFT001",
):

    return {
        "task_id": task_id,
        "split": "train",
        "prompt": "Implement addition.",
        "candidate_code": code,
        "diagnostic_reward": reward,
        "reward": reward if verified else None,
        "eligible_for_training": verified,
        "integrity_verified": verified,
    }


def test_rollout_diversity():

    candidates = [
        candidate("solution_a", 0.0),
        candidate("solution_b", 1.0),
        candidate("solution_a", 0.0),
    ]

    result = analyze_rollout_group(
        candidates
    )

    assert result["group_size"] == 3

    assert result["unique_candidates"] == 2

    assert result[
        "diversity_ratio"
    ] == pytest.approx(2 / 3)


def test_informative_diagnostic_group():

    result = analyze_rollout_group([
        candidate("a", 0.0),
        candidate("b", 1.0),
    ])

    assert result[
        "diagnostic_advantages"
    ]["informative_group"]

    assert not result[
        "eligible_for_policy_update"
    ]


def test_verified_group():

    result = analyze_rollout_group([
        candidate("a", 0.0, verified=True),
        candidate("b", 1.0, verified=True),
    ])

    assert result[
        "eligible_for_policy_update"
    ]


def test_identical_rewards():

    result = analyze_rollout_group([
        candidate("a", 1.0, verified=True),
        candidate("b", 1.0, verified=True),
    ])

    assert not result[
        "eligible_for_policy_update"
    ]


def test_missing_diagnostic_reward():

    result = analyze_rollout_group([
        candidate("a", None),
        candidate("b", 1.0),
    ])

    assert result[
        "diagnostic_advantages"
    ] is None


def test_mixed_task_group_rejected():

    with pytest.raises(ValueError):

        analyze_rollout_group([
            candidate("a", 0.0),
            candidate(
                "b",
                1.0,
                task_id="SFT002",
            ),
        ])


def test_group_summary():

    group = analyze_rollout_group([
        candidate("a", 0.0),
        candidate("b", 1.0),
    ])

    summary = summarize_groups(
        [group]
    )

    assert summary["total_groups"] == 1

    assert summary["total_candidates"] == 2

    assert summary[
        "diagnostic_signal_rate"
    ] == 1.0

    assert summary[
        "eligible_policy_update_groups"
    ] == 0


def test_unverified_preferences_excluded():

    pairs = build_preference_pairs([
        candidate("a", 0.0),
        candidate("b", 1.0),
    ])

    assert pairs == []


def test_verified_preference_pair():

    pairs = build_preference_pairs([
        candidate("wrong", 0.0, verified=True),
        candidate("correct", 1.0, verified=True),
    ])

    assert len(pairs) == 1

    assert pairs[0]["chosen"] == "correct"

    assert pairs[0]["rejected"] == "wrong"

    assert pairs[0]["reward_margin"] == 1.0


def test_insufficient_reward_margin():

    pairs = build_preference_pairs([
        candidate("a", 0.8, verified=True),
        candidate("b", 0.9, verified=True),
    ])

    assert pairs == []


def test_identical_preference_candidates():

    pairs = build_preference_pairs([
        candidate("same", 0.0, verified=True),
        candidate("same", 1.0, verified=True),
    ])

    assert pairs == []


def test_final_split_rejected():

    record = candidate(
        "solution",
        1.0,
        verified=True,
    )

    record["split"] = "test"

    with pytest.raises(ValueError):

        build_preference_pairs([record])


def test_invalid_reward_margin():

    with pytest.raises(ValueError):

        build_preference_pairs(
            [],
            minimum_reward_margin=-1,
        )
