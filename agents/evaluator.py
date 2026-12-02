"""Structured evaluation feedback for coding agents."""

from tools.schemas import ToolCall


class EvaluatorAgent:

    def __init__(
        self,
        registry,
        budget,
        trajectory,
    ):

        self.registry = registry
        self.budget = budget
        self.trajectory = trajectory

    def call_tool(
        self,
        name,
        arguments,
    ):

        self.budget.consume_tool_call()

        call = ToolCall(
            name=name,
            arguments=arguments,
        )

        self.trajectory.record(
            event_type="tool_request",
            agent_name="evaluator",
            data=call.model_dump(),
        )

        result = self.registry.execute(call)

        self.trajectory.record(
            event_type="tool_response",
            agent_name="evaluator",
            data=result.model_dump(),
        )

        return result

    def evaluate(
        self,
        task,
        candidate,
        execution_enabled=False,
    ):

        if not (
            candidate.syntax_valid
            and candidate.entry_point_found
        ):

            return {
                "syntax_valid": (
                    candidate.syntax_valid
                ),
                "entry_point_found": (
                    candidate.entry_point_found
                ),
                "task_success": False,
                "test_pass_rate": 0.0,
                "evaluation_complete": True,
                "error": candidate.error,
                "feedback_type": "static_failure",
            }

        if execution_enabled:

            name = "run_tests"

            arguments = {
                "code": candidate.code,
            }

        else:

            name = "validate_python"

            arguments = {
                "code": candidate.code,
                "entry_point": task.entry_point,
            }

        result = self.call_tool(
            name,
            arguments,
        )

        if not result.successful:

            return {
                "evaluation_complete": False,
                "task_success": None,
                "test_pass_rate": None,
                "error": result.error,
                "tool_status": result.status,
                "feedback_type": "tool_failure",
            }

        feedback = dict(result.output or {})

        feedback["feedback_type"] = (
            "execution"
            if execution_enabled
            else "static"
        )

        if not execution_enabled:

            feedback["task_success"] = None
            feedback["test_pass_rate"] = None
            feedback["evaluation_complete"] = False

        return feedback
