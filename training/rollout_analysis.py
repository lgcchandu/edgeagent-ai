"""Analyze candidate groups for reward-driven post-training."""

import hashlib
import math
import statistics

from training.group_advantage import (
    compute_group_advantages,
)


def analyze_rollout_group(candidates):

    if len(candidates) < 2:
        raise ValueError(
            "At least two candidates are required."
        )

    task_ids = {
        candidate["task_id"]
        for candidate in candidates
    }

    if len(task_ids) != 1:
        raise ValueError(
            "Candidates must belong to the same task."
        )

    hashes = {
        hashlib.sha256(
            candidate["candidate_code"].encode("utf-8")
        ).hexdigest()
        for candidate in candidates
    }

    diagnostic_rewards = []

    verified_rewards = []

    for candidate in candidates:

        diagnostic = candidate.get(
            "diagnostic_reward"
        )

        if diagnostic is not None:

            if not math.isfinite(diagnostic):
                raise ValueError(
                    "Non-finite diagnostic reward."
                )

            diagnostic_rewards.append(diagnostic)

        if candidate.get("eligible_for_training"):

            reward = candidate.get("reward")

            if reward is None or not math.isfinite(reward):
                raise ValueError(
                    "Invalid verified reward."
                )

            verified_rewards.append(reward)

    complete_diagnostics = (
        len(diagnostic_rewards) == len(candidates)
    )

    complete_verified = (
        len(verified_rewards) == len(candidates)
    )

    diagnostic_advantages = (
        compute_group_advantages(
            diagnostic_rewards
        )
        if complete_diagnostics else None
    )

    verified_advantages = (
        compute_group_advantages(
            verified_rewards
        )
        if complete_verified else None
    )

    return {
        "task_id": next(iter(task_ids)),
        "group_size": len(candidates),
        "unique_candidates": len(hashes),
        "diversity_ratio": (
            len(hashes) / len(candidates)
        ),
        "diagnostic_reward_count": len(
            diagnostic_rewards
        ),
        "verified_reward_count": len(
            verified_rewards
        ),
        "diagnostic_advantages": (
            diagnostic_advantages
        ),
        "verified_advantages": (
            verified_advantages
        ),
        "eligible_for_policy_update": bool(
            complete_verified
            and verified_advantages
            and verified_advantages[
                "informative_group"
            ]
        ),
    }


def summarize_groups(groups):

    if not groups:
        raise ValueError("No rollout groups.")

    informative = sum(
        bool(
            group.get("diagnostic_advantages")
            and group["diagnostic_advantages"][
                "informative_group"
            ]
        )
        for group in groups
    )

    eligible = sum(
        group["eligible_for_policy_update"]
        for group in groups
    )

    return {
        "total_groups": len(groups),
        "total_candidates": sum(
            group["group_size"]
            for group in groups
        ),
        "mean_diversity_ratio": statistics.mean(
            group["diversity_ratio"]
            for group in groups
        ),
        "informative_diagnostic_groups": informative,
        "eligible_policy_update_groups": eligible,
        "diagnostic_signal_rate": (
            informative / len(groups)
        ),
    }
