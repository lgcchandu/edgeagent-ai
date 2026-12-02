"""Group-relative reward normalization for GRPO research."""

import math
import statistics


def compute_group_advantages(
    rewards,
    epsilon=1e-8,
):

    values = [
        float(value)
        for value in rewards
    ]

    if len(values) < 2:

        raise ValueError(
            "At least two candidate rewards are required."
        )

    if not all(
        math.isfinite(value)
        for value in values
    ):

        raise ValueError(
            "Rewards must be finite."
        )

    if (
        not math.isfinite(epsilon)
        or epsilon <= 0
    ):

        raise ValueError(
            "epsilon must be positive and finite."
        )

    mean_reward = statistics.mean(values)

    standard_deviation = (
        statistics.pstdev(values)
    )

    advantages = [
        (value - mean_reward)
        / (standard_deviation + epsilon)
        for value in values
    ]

    return {
        "rewards": values,
        "mean_reward": mean_reward,
        "standard_deviation": standard_deviation,
        "advantages": advantages,
        "informative_group": (
            standard_deviation > epsilon
        ),
    }
