"""Deterministic correctness-based reward computation."""

import math

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class RewardConfig:

    correctness_weight: float = 1.0
    efficiency_weight: float = 0.0
    invalid_execution_penalty: float = 0.2
    timeout_penalty: float = 0.2

    def __post_init__(self):

        for name, value in asdict(self).items():

            if not math.isfinite(value) or value < 0:

                raise ValueError(
                    f"Invalid reward parameter: {name}"
                )

    @classmethod
    def from_config(cls, config):

        settings = config.get("reward", {})

        return cls(
            correctness_weight=settings.get(
                "correctness_weight", 1.0
            ),
            efficiency_weight=settings.get(
                "efficiency_weight", 0.0
            ),
            invalid_execution_penalty=settings.get(
                "invalid_execution_penalty", 0.2
            ),
            timeout_penalty=settings.get(
                "timeout_penalty", 0.2
            ),
        )


@dataclass(frozen=True)
class RewardResult:

    reward: float | None
    correctness_score: float | None
    efficiency_score: float
    penalty: float
    eligible_for_training: bool
    reason: str

    def to_dict(self):

        return asdict(self)


class VerifiableReward:

    def __init__(self, config=None):

        self.config = config or RewardConfig()

    def compute(
        self,
        passed_tests,
        total_tests,
        status="completed",
        efficiency_score=0.0,
        integrity_verified=False,
    ):

        if not integrity_verified:

            return RewardResult(
                reward=None,
                correctness_score=None,
                efficiency_score=0.0,
                penalty=0.0,
                eligible_for_training=False,
                reason="evaluation_integrity_unverified",
            )

        if status in {
            "infrastructure_error",
            "sandbox_unavailable",
            "evaluation_unavailable",
        }:

            return RewardResult(
                reward=None,
                correctness_score=None,
                efficiency_score=0.0,
                penalty=0.0,
                eligible_for_training=False,
                reason=status,
            )

        if type(total_tests) is not int or total_tests < 1:

            raise ValueError(
                "total_tests must be a positive integer."
            )

        if (
            type(passed_tests) is not int
            or not 0 <= passed_tests <= total_tests
        ):

            raise ValueError(
                "Invalid passed test count."
            )

        if (
            not math.isfinite(efficiency_score)
            or not 0 <= efficiency_score <= 1
        ):

            raise ValueError(
                "Efficiency score must be between 0 and 1."
            )

        penalty = 0.0

        if status == "timeout":

            correctness = 0.0
            penalty = self.config.timeout_penalty

        elif status == "invalid_candidate":

            correctness = 0.0

            penalty = (
                self.config.invalid_execution_penalty
            )

        elif status in {
            "completed",
            "test_failure",
        }:

            correctness = (
                passed_tests / total_tests
            )

        else:

            raise ValueError(
                f"Unknown evaluation status: {status}"
            )

        efficiency = (
            efficiency_score
            if correctness == 1.0
            and status == "completed"
            else 0.0
        )

        reward = (
            self.config.correctness_weight
            * correctness
            + self.config.efficiency_weight
            * efficiency
            - penalty
        )

        return RewardResult(
            reward=float(reward),
            correctness_score=correctness,
            efficiency_score=efficiency,
            penalty=penalty,
            eligible_for_training=True,
            reason=status,
        )
