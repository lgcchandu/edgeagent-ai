"""Standardized correctness and efficiency metrics."""

import math
import statistics

from scipy.stats import binomtest


def mean_or_none(values):

    values = [
        value for value in values
        if value is not None
    ]

    return statistics.mean(values) if values else None


def wilson_interval(successes, total, z=1.96):

    if total < 1:
        return None

    if not 0 <= successes <= total:
        raise ValueError("Invalid success count.")

    proportion = successes / total

    denominator = 1 + z**2 / total

    center = (
        proportion + z**2 / (2 * total)
    ) / denominator

    margin = (
        z * math.sqrt(
            proportion * (1 - proportion) / total
            + z**2 / (4 * total**2)
        )
    ) / denominator

    return {
        "lower": max(0.0, center - margin),
        "upper": min(1.0, center + margin),
    }


def final_outcome(record):

    if not record.get("final_scoring_performed"):
        return None

    scoring = record.get("final_scoring") or {}

    if not scoring.get("evaluation_complete"):
        return None

    success = scoring.get("task_success")

    return success if isinstance(success, bool) else None


def summarize_records(records):

    if not records:
        raise ValueError("No evaluation records.")

    outcomes = [
        final_outcome(record)
        for record in records
    ]

    completed = [
        value for value in outcomes
        if value is not None
    ]

    successes = sum(
        value is True for value in completed
    )

    total = len(records)

    complete = len(completed) == total

    return {
        "total_tasks": total,
        "completed_tasks": len(completed),
        "missing_outcomes": total - len(completed),
        "successful_tasks": successes,
        "task_success_rate": (
            successes / total if complete else None
        ),
        "observed_success_rate": (
            successes / len(completed)
            if completed else None
        ),
        "confidence_interval_95": (
            wilson_interval(successes, total)
            if complete else None
        ),
        "mean_test_pass_rate": mean_or_none([
            (record.get("final_scoring") or {}).get(
                "test_pass_rate"
            )
            for record in records
            if final_outcome(record) is not None
        ]),
        "mean_generated_tokens": mean_or_none([
            record["budget"]["generated_tokens"]
            for record in records
        ]),
        "mean_model_calls": mean_or_none([
            record["budget"]["model_calls"]
            for record in records
        ]),
        "mean_tool_calls": mean_or_none([
            record["budget"]["tool_calls"]
            for record in records
        ]),
        "mean_agent_latency_ms": mean_or_none([
            record["end_to_end_latency_ms"]
            for record in records
        ]),
    }


def paired_comparison(baseline, treatment):

    def index_records(records):

        indexed = {}

        for record in records:

            task_id = record["task_id"]

            if task_id in indexed:
                raise ValueError("Duplicate task ID.")

            indexed[task_id] = record

        return indexed

    left = index_records(baseline)
    right = index_records(treatment)

    if set(left) != set(right):
        raise ValueError(
            "Experiments must use identical task IDs."
        )

    both_pass = 0
    both_fail = 0
    improved = 0
    regressed = 0
    excluded = 0

    for task_id in sorted(left):

        a = final_outcome(left[task_id])
        b = final_outcome(right[task_id])

        if a is None or b is None:
            excluded += 1
        elif a and b:
            both_pass += 1
        elif not a and not b:
            both_fail += 1
        elif not a and b:
            improved += 1
        else:
            regressed += 1

    matched = (
        both_pass + both_fail
        + improved + regressed
    )

    discordant = improved + regressed

    p_value = (
        binomtest(
            improved,
            discordant,
            p=0.5,
            alternative="two-sided",
        ).pvalue
        if discordant else 1.0
    )

    return {
        "matched_tasks": matched,
        "excluded_tasks": excluded,
        "both_pass": both_pass,
        "both_fail": both_fail,
        "improved": improved,
        "regressed": regressed,
        "accuracy_difference_percentage_points": (
            100 * (improved - regressed) / matched
            if matched else None
        ),
        "mcnemar_exact_p_value": (
            p_value if matched else None
        ),
    }
