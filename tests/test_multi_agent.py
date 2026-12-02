"""Tests for collaborative agents and autonomous tool selection."""

import json

from types import SimpleNamespace

import pytest

from agents.budget import AgentBudget
from agents.communication import MessageBus
from agents.multi_agent import MultiAgentCoordinator
from agents.reviewer import parse_review
from agents.tool_agent import ToolSelectionAgent
from agents.trajectory import AgentTrajectory

from benchmarks.loader import load_tasks
from configs import load_config

from models.code_extractor import extract_python_code

from tools.registry import ToolRegistry
from tools.static_tools import register_static_tools


class MockTokenizer:

    def encode(
        self,
        text,
        add_special_tokens=False,
    ):

        return text.split()


class SequenceEngine:

    def __init__(self, responses):

        self.responses = iter(responses)
        self.tokenizer = MockTokenizer()

    def generate(
        self,
        messages,
        max_new_tokens,
    ):

        text = next(self.responses)

        count = min(
            20,
            max_new_tokens,
        )

        return SimpleNamespace(
            text=text,
            generated_tokens=count,
            to_dict=lambda: {
                "text": text,
                "generated_tokens": count,
            },
        )


def sample_review(verdict="accept"):

    return json.dumps({
        "verdict": verdict,
        "issues": [],
        "efficiency_notes": [],
        "recommendations": [],
    })


def sample_task():

    return load_tasks(
        split="development",
        max_tasks=1,
    )[0]


def sample_candidate():

    return extract_python_code(
        "def factorial(n): return 1",
        "factorial",
    )


def create_registry():

    registry = ToolRegistry(
        allowed_tools=[
            "validate_python",
            "analyze_python",
        ]
    )

    return register_static_tools(registry)


def test_message_bus():

    bus = MessageBus()

    message = bus.publish(
        "planner",
        "coder",
        "plan",
        {"steps": ["Implement function"]},
    )

    assert message.sequence == 1

    assert len(bus.inbox("coder")) == 1

    assert bus.to_dict()["total_messages"] == 1


def test_message_payload_isolation():

    bus = MessageBus()

    payload = {
        "steps": ["Original"]
    }

    bus.publish(
        "planner",
        "coder",
        "plan",
        payload,
    )

    payload["steps"].append("Modified")

    assert bus.inbox("coder")[0].payload == {
        "steps": ["Original"]
    }


def test_message_budget():

    bus = MessageBus(
        max_messages=1
    )

    bus.publish(
        "planner",
        "coder",
        "plan",
        {},
    )

    with pytest.raises(RuntimeError):

        bus.publish(
            "coder",
            "reviewer",
            "candidate",
            {},
        )


def test_valid_review():

    review = parse_review(
        sample_review()
    )

    assert review.valid
    assert review.verdict == "accept"


@pytest.mark.parametrize(
    "response",
    [
        "",
        "{}",
        "[]",
        "not JSON",
        '{"verdict":"unknown"}',
    ],
)
def test_invalid_review(response):

    with pytest.raises(ValueError):

        parse_review(response)


def test_autonomous_tool_selection():

    budget = AgentBudget()

    trajectory = AgentTrajectory(
        "DEV001"
    )

    selector = ToolSelectionAgent(
        SequenceEngine([
            '{"name":"analyze_python","arguments":{}}'
        ]),
        budget,
        trajectory,
        create_registry(),
    )

    result = selector.select_and_execute(
        sample_task(),
        sample_candidate(),
    )

    assert result["status"] == "success"

    assert result["output"]["function_count"] == 1

    assert budget.model_calls == 1
    assert budget.tool_calls == 1

    assert trajectory.count(
        "autonomous_tool_request"
    ) == 1


def test_unknown_autonomous_tool():

    selector = ToolSelectionAgent(
        SequenceEngine([
            '{"name":"unknown_tool","arguments":{}}'
        ]),
        AgentBudget(),
        AgentTrajectory("DEV001"),
        create_registry(),
    )

    result = selector.select_and_execute(
        sample_task(),
        sample_candidate(),
    )

    assert result["status"] == (
        "invalid_tool_request"
    )


def test_model_supplied_arguments_rejected():

    selector = ToolSelectionAgent(
        SequenceEngine([
            '{"name":"analyze_python",'
            '"arguments":{"code":"x = 1"}}'
        ]),
        AgentBudget(),
        AgentTrajectory("DEV001"),
        create_registry(),
    )

    result = selector.select_and_execute(
        sample_task(),
        sample_candidate(),
    )

    assert result["status"] == (
        "invalid_tool_request"
    )


def test_multi_agent_static_pipeline():

    config = load_config()

    config["agent"].update({
        "planning_enabled": False,
        "memory_enabled": False,
        "reflection_enabled": False,
        "autonomous_tools_enabled": False,
    })

    engine = SequenceEngine([
        "def factorial(n): return 1",
        sample_review("accept"),
    ])

    coordinator = MultiAgentCoordinator(
        engine,
        config,
    )

    result = coordinator.solve(
        sample_task()
    )

    assert result["stop_reason"] == (
        "review_accepted"
    )

    assert result["budget"]["model_calls"] == 2

    assert result["communication"][
        "total_messages"
    ] >= 3

    assert not result[
        "final_scoring_performed"
    ]


def test_multi_agent_shared_budget():

    config = load_config()

    config["agent"]["max_model_calls"] = 1

    engine = SequenceEngine([
        "def factorial(n): return 1",
    ])

    coordinator = MultiAgentCoordinator(
        engine,
        config,
    )

    result = coordinator.solve(
        sample_task()
    )

    assert result["stop_reason"] == (
        "budget_exhausted"
    )

    assert result["budget"]["model_calls"] == 1
