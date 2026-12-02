"""Unit tests for agent planning and resource management."""

import json

from types import SimpleNamespace

import pytest

from agents.budget import (
    AgentBudget,
    BudgetExceededError,
)
from agents.memory import AgentMemory
from agents.planner import PlannerAgent, parse_plan
from agents.trajectory import AgentTrajectory
from benchmarks.loader import load_tasks


class MockTokenizer:

    def encode(
        self,
        text,
        add_special_tokens=False,
    ):

        return text.split()


class MockEngine:

    def __init__(self, response):

        self.response = response

    def generate(
        self,
        messages,
        max_new_tokens,
    ):

        count = min(
            20,
            max_new_tokens,
        )

        return SimpleNamespace(
            text=self.response,
            generated_tokens=count,
            to_dict=lambda: {
                "text": self.response,
                "generated_tokens": count,
            },
        )


def valid_plan():

    return {
        "objective": "Implement factorial.",
        "steps": [
            "Initialize the result.",
            "Multiply integers from 1 to n.",
            "Return the result.",
        ],
        "edge_cases": [
            "n equals zero.",
        ],
        "complexity_target": "O(n) time",
    }


def test_model_call_budget():

    budget = AgentBudget(
        max_model_calls=1
    )

    assert budget.reserve_model_call(100) == 100

    with pytest.raises(BudgetExceededError):

        budget.reserve_model_call(100)


def test_token_budget():

    budget = AgentBudget(
        max_generated_tokens=100
    )

    budget.reserve_model_call(80)
    budget.record_generation(80)

    assert budget.remaining_tokens == 20

    assert budget.reserve_model_call(100) == 20

    budget.record_generation(20)

    assert budget.remaining_tokens == 0

    with pytest.raises(BudgetExceededError):

        budget.reserve_model_call(1)


def test_tool_budget():

    budget = AgentBudget(
        max_tool_calls=1
    )

    budget.consume_tool_call()

    with pytest.raises(BudgetExceededError):

        budget.consume_tool_call()


def test_iteration_budget():

    budget = AgentBudget(
        max_iterations=1
    )

    budget.consume_iteration()

    with pytest.raises(BudgetExceededError):

        budget.consume_iteration()


def test_invalid_budget():

    with pytest.raises(ValueError):

        AgentBudget(max_model_calls=0)


def test_disabled_memory():

    memory = AgentMemory(
        enabled=False
    )

    assert not memory.add(
        "plan",
        "Implement factorial.",
    )

    assert len(memory) == 0

    assert memory.retrieve(
        MockTokenizer()
    ) == ""


def test_memory_capacity():

    memory = AgentMemory(
        enabled=True,
        max_entries=2,
    )

    memory.add("plan", "First")
    memory.add("feedback", "Second")
    memory.add("feedback", "Third")

    assert len(memory) == 2

    context = memory.retrieve(
        MockTokenizer()
    )

    assert "First" not in context
    assert "Second" in context
    assert "Third" in context


def test_memory_token_limit():

    memory = AgentMemory(
        enabled=True,
        max_context_tokens=3,
    )

    memory.add("plan", "one two")
    memory.add("feedback", "three four")

    context = memory.retrieve(
        MockTokenizer()
    )

    assert len(context.split()) <= 3
    assert "three four" in context


def test_memory_clear():

    memory = AgentMemory(
        enabled=True
    )

    memory.add("plan", "Example")
    memory.clear()

    assert len(memory) == 0


def test_trajectory_recording():

    trajectory = AgentTrajectory("DEV001")

    trajectory.record(
        "model_request",
        "planner",
        {"max_new_tokens": 100},
    )

    trajectory.record(
        "model_response",
        "planner",
        {"generated_tokens": 20},
    )

    assert len(trajectory.events) == 2
    assert trajectory.count("model_request") == 1
    assert trajectory.events[0].step == 1
    assert trajectory.events[1].step == 2


def test_trajectory_serialization(tmp_path):

    trajectory = AgentTrajectory("DEV001")

    trajectory.record(
        "planning_result",
        "planner",
        {"valid": True},
    )

    output = tmp_path / "trajectory.json"

    trajectory.save(output)

    data = json.loads(
        output.read_text()
    )

    assert data["task_id"] == "DEV001"
    assert data["total_events"] == 1


def test_valid_plan_parsing():

    result = parse_plan(
        json.dumps(valid_plan())
    )

    assert result.valid
    assert not result.fallback_used
    assert len(result.steps) == 3


def test_fenced_plan_parsing():

    response = (
        "```json\n"
        + json.dumps(valid_plan())
        + "\n```"
    )

    assert parse_plan(response).valid


@pytest.mark.parametrize(
    "response",
    [
        "",
        "not JSON",
        "[]",
        "{}",
        '{"objective": "test"}',
    ],
)
def test_invalid_plan(response):

    with pytest.raises(ValueError):

        parse_plan(response)


def test_planner_integration():

    task = load_tasks(
        split="development",
        max_tasks=1,
    )[0]

    budget = AgentBudget()

    trajectory = AgentTrajectory(
        task.task_id
    )

    engine = MockEngine(
        json.dumps(valid_plan())
    )

    planner = PlannerAgent(
        engine,
        budget,
        trajectory,
    )

    result = planner.plan(task)

    assert result.valid
    assert budget.model_calls == 1
    assert budget.generated_tokens == 20

    assert trajectory.count(
        "planning_result"
    ) == 1


def test_planner_fallback():

    task = load_tasks(
        split="development",
        max_tasks=1,
    )[0]

    planner = PlannerAgent(
        MockEngine("Invalid response"),
        AgentBudget(),
        AgentTrajectory(task.task_id),
    )

    result = planner.plan(task)

    assert not result.valid
    assert result.fallback_used
    assert len(result.steps) > 0
