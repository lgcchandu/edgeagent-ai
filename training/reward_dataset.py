"""Build auditable reward records from development evaluations."""

import hashlib
import json

from pathlib import Path

from training.reward_function import (
    VerifiableReward,
)
from training.reward_integrity import (
    screen_candidate,
)


def candidate_hash(code):

    return hashlib.sha256(
        code.encode("utf-8")
    ).hexdigest()


def build_reward_record(
    task_id,
    split,
    prompt,
    code,
    evaluation,
    reward_engine=None,
    integrity_verified=False,
):

    if split not in {
        "development",
        "train",
    }:

        raise ValueError(
            "Final test tasks cannot enter reward training."
        )

    reward_engine = (
        reward_engine or VerifiableReward()
    )

    screening = screen_candidate(code)

    if not screening.passed_screen:

        return {
            "task_id": task_id,
            "split": split,
            "prompt": prompt,
            "candidate_code": code,
            "candidate_sha256": candidate_hash(code),
            "screening": screening.to_dict(),
            "reward": None,
            "eligible_for_training": False,
            "reason": "candidate_screening_failed",
        }

    if not evaluation.get(
        "evaluation_complete", False
    ):

        return {
            "task_id": task_id,
            "split": split,
            "prompt": prompt,
            "candidate_code": code,
            "candidate_sha256": candidate_hash(code),
            "screening": screening.to_dict(),
            "reward": None,
            "eligible_for_training": False,
            "reason": "evaluation_incomplete",
        }

    reward = reward_engine.compute(
        passed_tests=evaluation["passed_tests"],
        total_tests=evaluation["total_tests"],
        status=evaluation["status"],
        efficiency_score=evaluation.get(
            "efficiency_score", 0.0
        ),
        integrity_verified=integrity_verified,
    )

    return {
        "task_id": task_id,
        "split": split,
        "prompt": prompt,
        "candidate_code": code,
        "candidate_sha256": candidate_hash(code),
        "screening": screening.to_dict(),
        "evaluation": evaluation,
        "reward": reward.reward,
        "reward_details": reward.to_dict(),
        "eligible_for_training": (
            reward.eligible_for_training
        ),
        "reason": reward.reason,
    }


def write_reward_dataset(records, output_path):

    output = Path(output_path)

    output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    seen = set()

    lines = []

    for record in records:

        if record["split"] not in {
            "development",
            "train",
        }:

            raise ValueError(
                "Unexpected dataset split."
            )

        key = (
            record["task_id"],
            record["candidate_sha256"],
        )

        if key in seen:

            continue

        seen.add(key)

        lines.append(
            json.dumps(
                record,
                ensure_ascii=False,
                allow_nan=False,
            )
        )

    output.write_text(
        "\n".join(lines)
        + ("\n" if lines else ""),
        encoding="utf-8",
    )

    return len(lines)


def load_training_eligible_records(path):

    records = []

    with Path(path).open(
        encoding="utf-8"
    ) as source:

        for line in source:

            if not line.strip():

                continue

            record = json.loads(line)

            if record["split"] not in {
                "development",
                "train",
            }:

                raise ValueError(
                    "Forbidden training split."
                )

            if (
                record.get("eligible_for_training")
                and record.get("reward") is not None
            ):

                records.append(record)

    return records
