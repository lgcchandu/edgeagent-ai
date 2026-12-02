"""Construct preference pairs from eligible verified rewards."""

import math


def build_preference_pairs(
    candidates,
    minimum_reward_margin=0.25,
):

    if (
        not math.isfinite(minimum_reward_margin)
        or minimum_reward_margin <= 0
    ):
        raise ValueError(
            "Reward margin must be positive and finite."
        )

    grouped = {}

    for candidate in candidates:

        if candidate["split"] != "train":
            raise ValueError(
                "Only training records are permitted."
            )

        if not (
            candidate.get("eligible_for_training")
            and candidate.get("integrity_verified")
        ):
            continue

        reward = candidate.get("reward")

        if reward is None:
            continue

        if not math.isfinite(reward):
            raise ValueError(
                "Invalid candidate reward."
            )

        grouped.setdefault(
            candidate["task_id"],
            [],
        ).append(candidate)

    pairs = []

    for task_id, group in grouped.items():

        prompts = {
            candidate["prompt"]
            for candidate in group
        }

        if len(prompts) != 1:
            raise ValueError(
                "Inconsistent prompts within task."
            )

        ranked = sorted(
            group,
            key=lambda item: item["reward"],
            reverse=True,
        )

        if len(ranked) < 2:
            continue

        chosen = ranked[0]

        rejected = ranked[-1]

        margin = (
            chosen["reward"]
            - rejected["reward"]
        )

        if margin < minimum_reward_margin:
            continue

        if (
            chosen["candidate_code"].strip()
            == rejected["candidate_code"].strip()
        ):
            continue

        pairs.append({
            "task_id": task_id,
            "split": "train",
            "prompt": chosen["prompt"],
            "chosen": chosen["candidate_code"],
            "rejected": rejected["candidate_code"],
            "chosen_reward": chosen["reward"],
            "rejected_reward": rejected["reward"],
            "reward_margin": margin,
        })

    return pairs
