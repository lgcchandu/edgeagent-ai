"""Budget-constrained iterative agentic code generation."""

import json
import time

from agents.budget import (
    AgentBudget,
    BudgetExceededError,
)
from agents.coder import CoderAgent
from agents.evaluator import EvaluatorAgent
from agents.memory import AgentMemory
from agents.planner import PlannerAgent
from agents.reflection import ReflectionAgent
from agents.trajectory import AgentTrajectory

from benchmarks.test_splits import split_task_tests

from tools.registry import ToolRegistry
from tools.static_tools import register_static_tools
from tools.execution_tools import register_execution_tools


class AgentOrchestrator:

    def __init__(
        self,
        engine,
        config,
        executor=None,
    ):

        self.engine = engine
        self.config = config
        self.executor = executor

    @staticmethod
    def candidate_score(candidate, feedback):

        if not (
            candidate.syntax_valid
            and candidate.entry_point_found
        ):

            return -1.0

        rate = feedback.get("test_pass_rate")

        if rate is None:

            return 0.0

        return float(rate)

    def solve(self, task):

        start = time.perf_counter()

        settings = self.config["agent"]

        budget = AgentBudget.from_config(
            self.config
        )

        trajectory = AgentTrajectory(
            task.task_id
        )

        memory = AgentMemory.from_config(
            self.config
        )

        test_split = split_task_tests(task)

        allowed = list(
            self.config["tools"]["allowed"]
        )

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
                test_split.feedback_task,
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

        reviewer = ReflectionAgent(
            self.engine,
            budget,
            trajectory,
        )

        evaluator = EvaluatorAgent(
            registry,
            budget,
            trajectory,
        )

        planning_enabled = settings.get(
            "planning_enabled",
            False,
        )

        reflection_enabled = settings.get(
            "reflection_enabled",
            False,
        )

        plan = None
        reflection = None
        candidate = None
        feedback = None

        best_candidate = None
        best_feedback = None
        best_score = float("-inf")

        first_feedback = None
        first_candidate = None

        iterations = []

        stop_reason = "iteration_limit"

        token_limit = self.config[
            "generation"
        ]["max_new_tokens"]

        trajectory.record(
            "task_started",
            "orchestrator",
            {
                "task_id": task.task_id,
                "planning_enabled": planning_enabled,
                "reflection_enabled": reflection_enabled,
                "memory_enabled": memory.enabled,
                "execution_enabled": execution_enabled,
            },
        )

        try:

            if planning_enabled:

                plan = planner.plan(task)

                memory.add(
                    "implementation_plan",
                    json.dumps(plan.to_dict()),
                )

            for index in range(
                budget.max_iterations
            ):

                budget.consume_iteration()

                memory_context = ""

                if memory.enabled:

                    memory_context = memory.retrieve(
                        self.engine.tokenizer
                    )

                candidate = coder.generate_candidate(
                    task=task,
                    plan=plan,
                    memory_context=memory_context,
                    previous_code=(
                        candidate.code
                        if candidate is not None
                        else None
                    ),
                    feedback=feedback,
                    reflection=reflection,
                    max_new_tokens=token_limit,
                )

                feedback = evaluator.evaluate(
                    test_split.feedback_task,
                    candidate,
                    execution_enabled=execution_enabled,
                )

                if first_feedback is None:

                    first_feedback = dict(feedback)

                    first_candidate = (
                        candidate.to_dict()
                    )

                score = self.candidate_score(
                    candidate,
                    feedback,
                )

                if score > best_score:

                    best_score = score

                    best_candidate = candidate

                    best_feedback = dict(feedback)

                iterations.append({
                    "iteration": index + 1,
                    "candidate": candidate.to_dict(),
                    "feedback": dict(feedback),
                    "score": score,
                })

                memory.add(
                    "evaluation_feedback",
                    json.dumps(feedback),
                )

                trajectory.record(
                    "iteration_completed",
                    "orchestrator",
                    {
                        "iteration": index + 1,
                        "score": score,
                        "feedback": feedback,
                    },
                )

                if feedback.get(
                    "task_success"
                ) is True:

                    stop_reason = "feedback_tests_passed"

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

                    stop_reason = "evaluation_unavailable"

                    break

                if (
                    not execution_enabled
                    and candidate.syntax_valid
                    and candidate.entry_point_found
                ):

                    stop_reason = "static_validation_passed"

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

                if reflection_enabled:

                    reflection = reviewer.reflect(
                        task,
                        candidate,
                        feedback,
                    )

                    memory.add(
                        "reflection",
                        json.dumps(
                            reflection.to_dict()
                        ),
                    )

        except BudgetExceededError:

            stop_reason = "budget_exhausted"

        except Exception as error:

            stop_reason = "agent_error"

            trajectory.record(
                "agent_error",
                "orchestrator",
                {
                    "error_type": type(error).__name__,
                    "error": str(error)[:1000],
                },
            )

        trajectory.record(
            "task_finished",
            "orchestrator",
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

        final_success = (
            best_feedback.get("task_success")
            if best_feedback is not None
            else None
        )

        return {
            "task_id": task.task_id,
            "split": task.split,
            "difficulty": task.difficulty,
            "configuration": {
                "planning_enabled": planning_enabled,
                "reflection_enabled": reflection_enabled,
                "memory_enabled": memory.enabled,
                "execution_enabled": execution_enabled,
            },
            "first_candidate": first_candidate,
            "best_candidate": (
                best_candidate.to_dict()
                if best_candidate is not None
                else None
            ),
            "first_feedback": first_feedback,
            "best_feedback": best_feedback,
            "feedback_correction_success": (
                first_success is False
                and final_success is True
            ),
            "iterations": iterations,
            "stop_reason": stop_reason,
            "budget": budget.to_dict(),
            "memory": memory.to_dict(),
            "trajectory": trajectory.to_dict(),
            "end_to_end_latency_ms": (
                time.perf_counter() - start
            ) * 1000,
            "final_scoring_performed": False,
        }
