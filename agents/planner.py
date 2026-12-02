"""LLM-based structured programming task planning."""

import json
import re

from dataclasses import asdict, dataclass

from agents.base import BaseAgent
from agents.budget import BudgetExceededError


@dataclass
class PlanningResult:

    objective: str
    steps: list[str]
    edge_cases: list[str]
    complexity_target: str
    valid: bool
    fallback_used: bool
    error: str | None = None

    def to_dict(self):

        return asdict(self)


def parse_plan(response):

    text = response.strip()

    if len(text.encode("utf-8")) > 16384:
        raise ValueError(
            "Planning response exceeds size limit."
        )

    fenced = re.fullmatch(
        r"```(?:json)?[ \t]*\r?\n(.*?)\r?\n?```",
        text,
        flags=re.DOTALL | re.IGNORECASE,
    )

    if fenced:

        text = fenced.group(1).strip()

    data = json.loads(text)

    if not isinstance(data, dict):
        raise ValueError("Plan must be a JSON object.")

    required = {
        "objective",
        "steps",
        "edge_cases",
        "complexity_target",
    }

    if set(data) != required:
        raise ValueError("Invalid planning fields.")

    for field in [
        "objective",
        "complexity_target",
    ]:

        if (
            not isinstance(data[field], str)
            or not data[field].strip()
            or len(data[field]) > 1000
        ):

            raise ValueError(
                f"Invalid plan field: {field}"
            )

    for field in ["steps", "edge_cases"]:

        values = data[field]

        if not isinstance(values, list):
            raise ValueError(
                f"{field} must be a list."
            )

        if len(values) > 8:
            raise ValueError(
                f"Too many items in {field}."
            )

        if not all(
            isinstance(value, str)
            and value.strip()
            and len(value) <= 500
            for value in values
        ):

            raise ValueError(
                f"Invalid items in {field}."
            )

    if not data["steps"]:
        raise ValueError(
            "Plan must contain at least one step."
        )

    return PlanningResult(
        objective=data["objective"],
        steps=data["steps"],
        edge_cases=data["edge_cases"],
        complexity_target=data["complexity_target"],
        valid=True,
        fallback_used=False,
    )


class PlannerAgent(BaseAgent):

    SYSTEM_PROMPT = (
        "You are a software engineering planning agent. "
        "Produce a concise implementation plan for the "
        "given Python programming task. "
        "Do not generate implementation code. "
        "Return exactly one JSON object with fields: "
        "objective (string), "
        "steps (list of strings), "
        "edge_cases (list of strings), "
        "complexity_target (string). "
        "Use no more than five implementation steps. "
        "Do not invent requirements or test results."
    )

    def __init__(
        self,
        engine,
        budget,
        trajectory,
    ):

        super().__init__(
            name="planner",
            engine=engine,
            budget=budget,
            trajectory=trajectory,
        )

    def plan(self, task, max_new_tokens=384):

        prompt = (
            f"Task: {task.prompt}\n"
            f"Required function: {task.entry_point}\n"
            "Use Python 3 and the standard library."
        )

        try:

            generation = self.generate(
                system_prompt=self.SYSTEM_PROMPT,
                user_prompt=prompt,
                max_new_tokens=max_new_tokens,
            )

            result = parse_plan(generation.text)

        except BudgetExceededError:

            raise

        except (
            ValueError,
            TypeError,
            RecursionError,
        ) as error:

            result = PlanningResult(
                objective=task.prompt,
                steps=[
                    "Identify the input and output requirements.",
                    "Choose an appropriate algorithm.",
                    "Implement the required function.",
                    "Consider boundary cases.",
                ],
                edge_cases=[],
                complexity_target="Not determined",
                valid=False,
                fallback_used=True,
                error=str(error)[:500],
            )

        self.trajectory.record(
            event_type="planning_result",
            agent_name=self.name,
            data=result.to_dict(),
        )

        return result
