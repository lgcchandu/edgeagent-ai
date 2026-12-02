"""Shared inference interface for EdgeAgent AI agents."""

from agents.budget import AgentBudget
from agents.trajectory import AgentTrajectory


class BaseAgent:

    def __init__(
        self,
        name,
        engine,
        budget: AgentBudget,
        trajectory: AgentTrajectory,
    ):

        self.name = name
        self.engine = engine
        self.budget = budget
        self.trajectory = trajectory

    def generate(
        self,
        system_prompt,
        user_prompt,
        max_new_tokens=512,
    ):

        token_limit = (
            self.budget.reserve_model_call(
                max_new_tokens
            )
        )

        self.trajectory.record(
            event_type="model_request",
            agent_name=self.name,
            data={
                "system_prompt": system_prompt,
                "user_prompt": user_prompt,
                "max_new_tokens": token_limit,
            },
        )

        try:

            result = self.engine.generate(
                messages=[
                    {
                        "role": "system",
                        "content": system_prompt,
                    },
                    {
                        "role": "user",
                        "content": user_prompt,
                    },
                ],
                max_new_tokens=token_limit,
            )

            self.budget.record_generation(
                result.generated_tokens
            )

        except Exception as error:

            self.trajectory.record(
                event_type="model_error",
                agent_name=self.name,
                data={
                    "error_type": type(error).__name__,
                    "error": str(error)[:1000],
                },
            )

            raise

        self.trajectory.record(
            event_type="model_response",
            agent_name=self.name,
            data=result.to_dict(),
        )

        return result
