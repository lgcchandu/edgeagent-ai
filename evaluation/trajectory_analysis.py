"""Analyze observable agent actions and resource usage."""

from collections import Counter

from evaluation.metrics import mean_or_none


def analyze_trajectory(record):

    events = record["trajectory"]["events"]

    counts = Counter(
        event["event_type"]
        for event in events
    )

    responses = [
        event["data"]
        for event in events
        if event["event_type"] == "model_response"
    ]

    input_tokens = [
        response.get("input_tokens")
        for response in responses
    ]

    output_tokens = [
        response.get("generated_tokens")
        for response in responses
    ]

    inference_latencies = [
        response.get("latency_ms")
        for response in responses
    ]

    def complete_sum(values):

        if any(value is None for value in values):
            return None

        return sum(values)

    tool_responses = [
        event["data"]
        for event in events
        if event["event_type"] in {
            "tool_response",
            "autonomous_tool_response",
        }
    ]

    successful_tools = sum(
        response.get("status") == "success"
        for response in tool_responses
    )

    invalid_selections = counts[
        "tool_selection_error"
    ]

    return {
        "task_id": record["task_id"],
        "total_events": len(events),
        "event_counts": dict(counts),
        "model_requests": counts["model_request"],
        "model_responses": counts["model_response"],
        "model_errors": counts["model_error"],
        "input_tokens": complete_sum(input_tokens),
        "generated_tokens": complete_sum(output_tokens),
        "total_inference_latency_ms": complete_sum(
            inference_latencies
        ),
        "mean_inference_latency_ms": mean_or_none(
            inference_latencies
        ),
        "tool_responses": len(tool_responses),
        "successful_tool_responses": successful_tools,
        "tool_success_rate": (
            successful_tools / len(tool_responses)
            if tool_responses else None
        ),
        "invalid_tool_selections": invalid_selections,
        "autonomous_tool_requests": counts[
            "autonomous_tool_request"
        ],
        "planning_events": counts["planning_result"],
        "reflection_events": counts["reflection_result"],
        "review_events": counts["review_result"],
        "communication_events": counts["agent_message"],
        "iterations": record["budget"]["iterations"],
        "stop_reason": record["stop_reason"],
        "feedback_correction_success": record.get(
            "feedback_correction_success",
            False,
        ),
    }


def summarize_trajectories(records):

    analyses = [
        analyze_trajectory(record)
        for record in records
    ]

    stop_reasons = Counter(
        item["stop_reason"]
        for item in analyses
    )

    return {
        "total_tasks": len(analyses),
        "stop_reasons": dict(stop_reasons),
        "mean_input_tokens": mean_or_none([
            item["input_tokens"]
            for item in analyses
        ]),
        "mean_generated_tokens": mean_or_none([
            item["generated_tokens"]
            for item in analyses
        ]),
        "mean_inference_latency_ms": mean_or_none([
            item["total_inference_latency_ms"]
            for item in analyses
        ]),
        "mean_iterations": mean_or_none([
            item["iterations"]
            for item in analyses
        ]),
        "total_model_errors": sum(
            item["model_errors"]
            for item in analyses
        ),
        "total_invalid_tool_selections": sum(
            item["invalid_tool_selections"]
            for item in analyses
        ),
        "total_autonomous_tool_requests": sum(
            item["autonomous_tool_requests"]
            for item in analyses
        ),
        "total_communication_events": sum(
            item["communication_events"]
            for item in analyses
        ),
        "per_task": analyses,
    }
