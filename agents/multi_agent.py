"""Collaborative multi-agent code-generation architecture."""

import json
import time

from agents.budget import (
    AgentBudget,
    BudgetExceededError,
)
from agents.coder import CoderAgent
from agents.communication import MessageBus
from agents.evaluator import EvaluatorAgent
from agents.memory import AgentMemory
from agents.planner import PlannerAgent
from agents.reflection import ReflectionAgent
from agents.reviewer import ReviewerAgent
from agents.tool_agent import ToolSelectionAgent
from agents.trajectory import AgentTrajectory

from benchmarks.test_splits import split_task_tests

from tools.registry import ToolRegistry
from tools.static_tools import register_static_tools
from tools.execution_tools import register_execution_tools


class MultiAgentCoordinator:

    def __init__(
        self,
        engine,
        config,
        executor=None,
    ):

        self.engine = engine
        self.config = config
        self.executor = executor

    def solve(self, task):

        start = time.perf_counter()

        budget = AgentBudget.from_config(
            self.config
        )

        trajectory = AgentTrajectory(
            task.task_id
        )

        memory = AgentMemory.from_config(
            self.config
        )

        bus = MessageBus()

        settings = self.config["agent"]

        split = split_task_tests(task)

        allowed = self.config["tools"]["allowed"]

        execution_enabled = (
            self.executor is not None
            and "run_tests" in allowed
        )

        registry = ToolRegistry(
            allowed_tools=allowed,
            max_tool_calls=budget.max_tool_calls,
            max_output_bytes=self.config[
                "execution"
            ]["max_output_bytes"],
        )

        register_static_tools(registry)

        if execution_enabled:

            register_execution_tools(
                registry,
                self.executor,
                split.feedback_task,
            )

        planner = PlannerAgent(
            self.engine,
            budget,
            trajectory,
        )

        coder = CoderAgent(
            self.engine,
            budget,
            trajectory,
        )

        reviewer = ReviewerAgent(
            self.engine,
            budget,
            trajectory,
        )

        reflector = ReflectionAgent(
            self.engine,
            budget,
            trajectory,
        )

        selector = ToolSelectionAgent(
            self.engine,
            budget,
            trajectory,
            registry,
        )

        evaluator = EvaluatorAgent(
            registry,
            budget,
            trajectory,
        )

        plan = None
        candidate = None
        feedback = None
        reflection = None
        review = None

        first_candidate = None
        first_feedback = None

        best_candidate = None
        best_feedback = None
        best_score = float("-inf")

        iterations = []

        stop_reason = "iteration_limit"

        token_limit = self.config[
            "generation"
        ]["max_new_tokens"]

        planning_enabled = settings.get(
            "planning_enabled",
            False,
        )

        reflection_enabled = settings.get(
            "reflection_enabled",
            False,
        )

        autonomous_tools = settings.get(
            "autonomous_tools_enabled",
            True,
        )

        def publish(
            sender,
            recipient,
            message_type,
            payload,
        ):

            message = bus.publish(
                sender,
                recipient,
                message_type,
                payload,
            )

            trajectory.record(
                "agent_message",
                sender,
                {
                    "sequence": message.sequence,
                    "recipient": recipient,
                    "message_type": message_type,
                },
            )

        try:

            if planning_enabled:

                plan = planner.plan(task)

                publish(
                    "planner",
                    "coder",
                    "implementation_plan",
                    plan.to_dict(),
                )

            for index in range(
                budget.max_iterations
            ):

                budget.consume_iteration()

                context = ""

                if memory.enabled:

                    context = memory.retrieve(
                        self.engine.tokenizer
                    )

                candidate = coder.generate_candidate(
                    task=task,
                    plan=plan,
                    memory_context=context,
                    previous_code=(
                        candidate.code
                        if candidate is not None
                        else None
                    ),
                    feedback=feedback,
                    reflection=reflection,
                    max_new_tokens=token_limit,
                )

                publish(
                    "coder",
                    "reviewer",
                    "candidate",
                    candidate.to_dict(),
                )

                feedback = evaluator.evaluate(
                    split.feedback_task,
                    candidate,
                    execution_enabled=execution_enabled,
                )

                if first_candidate is None:

                    first_candidate = (
                        candidate.to_dict()
                    )

                    first_feedback = dict(feedback)

                valid_candidate = (
                    candidate.syntax_valid
                    and candidate.entry_point_found
                )

                rate = feedback.get(
                    "test_pass_rate"
                )

                score = (
                    float(rate)
                    if rate is not None
                    else 0.0
                )

                if not valid_candidate:

                    score = -1.0

                if score > best_score:

                    best_score = score

                    best_candidate = (
                        candidate.to_dict()
                    )

                    best_feedback = dict(feedback)

                publish(
                    "evaluator",
                    "coder",
                    "evaluation_feedback",
                    feedback,
                )

                iteration = {
                    "iteration": index + 1,
                    "candidate": candidate.to_dict(),
                    "feedback": dict(feedback),
                    "score": score,
                    "review": None,
                    "autonomous_tool_result": None,
                }

                iterations.append(iteration)

                if feedback.get(
                    "task_success"
                ) is True:

                    stop_reason = (
                        "feedback_tests_passed"
                    )

                    break

                if (
                    feedback.get("feedback_type")
                    == "tool_failure"
                    or (
                        execution_enabled
                        and not feedback.get(
                            "evaluation_complete"
                        )
                    )
                ):

                    stop_reason = (
                        "evaluation_unavailable"
                    )

                    break

                if index + 1 >= budget.max_iterations:

                    stop_reason = "iteration_limit"

                    break

                if (
                    budget.model_calls
                    >= budget.max_model_calls
                    or budget.remaining_tokens == 0
                ):

                    stop_reason = "budget_exhausted"

                    break

                review = reviewer.review(
                    task,
                    candidate,
                )

                iteration["review"] = (
                    review.to_dict()
                )

                publish(
                    "reviewer",
                    "coder",
                    "code_review",
                    review.to_dict(),
                )

                if (
                    not execution_enabled
                    and valid_candidate
                    and review.valid
                    and review.verdict == "accept"
                ):

                    stop_reason = "review_accepted"

                    break

                feedback = {
                    **feedback,
                    "independent_review": (
                        review.to_dict()
                    ),
                }

                if (
                    autonomous_tools
                    and valid_candidate
                    and budget.tool_calls
                    < budget.max_tool_calls
                    and budget.model_calls + 1
                    < budget.max_model_calls
                    and budget.remaining_tokens > 128
                ):

                    tool_result = (
                        selector.select_and_execute(
                            task,
                            candidate,
                        )
                    )

                    iteration[
                        "autonomous_tool_result"
                    ] = tool_result

                    feedback[
                        "autonomous_tool_feedback"
                    ] = tool_result

                    publish(
                        "tool_selector",
                        "coder",
                        "tool_feedback",
                        tool_result,
                    )

                if (
                    reflection_enabled
                    and budget.model_calls + 1
                    < budget.max_model_calls
                    and budget.remaining_tokens > 384
                ):

                    reflection = reflector.reflect(
                        task,
                        candidate,
                        feedback,
                    )

                    publish(
                        "reflection",
                        "coder",
                        "revision_guidance",
                        reflection.to_dict(),
                    )

                memory.add(
                    "collaborative_feedback",
                    json.dumps(
                        feedback,
                        ensure_ascii=False,
                    ),
                )

        except BudgetExceededError:

            stop_reason = "budget_exhausted"

        except Exception as error:

            stop_reason = "agent_error"

            trajectory.record(
                "agent_error",
                "coordinator",
                {
                    "error_type": type(error).__name__,
                    "error": str(error)[:1000],
                },
            )

        trajectory.record(
            "task_finished",
            "coordinator",
            {
                "stop_reason": stop_reason,
                "budget": budget.to_dict(),
            },
        )

        first_success = (
            first_feedback.get("task_success")
            if first_feedback is not None
            else None
        )

        best_success = (
            best_feedback.get("task_success")
            if best_feedback is not None
            else None
        )

        return {
            "task_id": task.task_id,
            "split": task.split,
            "difficulty": task.difficulty,
            "configuration": {
                "architecture": "multi_agent",
                "planning_enabled": planning_enabled,
                "memory_enabled": memory.enabled,
                "reflection_enabled": reflection_enabled,
                "execution_enabled": execution_enabled,
                "autonomous_tools_enabled": (
                    autonomous_tools
                ),
            },
            "first_candidate": first_candidate,
            "best_candidate": best_candidate,
            "first_feedback": first_feedback,
            "best_feedback": best_feedback,
            "feedback_correction_success": (
                first_success is False
                and best_success is True
            ),
            "iterations": iterations,
            "stop_reason": stop_reason,
            "budget": budget.to_dict(),
            "memory": memory.to_dict(),
            "communication": bus.to_dict(),
            "trajectory": trajectory.to_dict(),
            "end_to_end_latency_ms": (
                time.perf_counter() - start
            ) * 1000,
            "final_scoring_performed": False,
        }
