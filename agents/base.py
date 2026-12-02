"""Shared budget-aware agent inference interface."""

from agents.budget import AgentBudget
from agents.context import measure_context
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

        messages = [
            {
                "role": "system",
                "content": system_prompt,
            },
            {
                "role": "user",
                "content": user_prompt,
            },
        ]

        token_limit = self.budget.reserve_model_call(
            max_new_tokens
        )

        try:

            tokenizer = getattr(
                self.engine,
                "tokenizer",
                None,
            )

            max_input = getattr(
                self.engine,
                "max_input_tokens",
                None,
            )

            if tokenizer is not None and max_input:

                model = getattr(
                    self.engine,
                    "model",
                    None,
                )

                model_config = getattr(
                    model,
                    "config",
                    None,
                )

                context_limit = getattr(
                    model_config,
                    "max_position_embeddings",
                    None,
                )

                usage = measure_context(
                    tokenizer,
                    messages,
                    max_input,
                    token_limit,
                    context_limit,
                )

                token_limit = (
                    usage.permitted_output_tokens
                )

                self.trajectory.record(
                    "context_usage",
                    self.name,
                    usage.to_dict(),
                )

            self.trajectory.record(
                "model_request",
                self.name,
                {
                    "system_prompt": system_prompt,
                    "user_prompt": user_prompt,
                    "max_new_tokens": token_limit,
                },
            )

            result = self.engine.generate(
                messages=messages,
                max_new_tokens=token_limit,
            )

            self.budget.record_generation(
                result.generated_tokens
            )

        except Exception as error:

            self.trajectory.record(
                "model_error",
                self.name,
                {
                    "error_type": type(error).__name__,
                    "error": str(error)[:1000],
                },
            )

            raise

        self.trajectory.record(
            "model_response",
            self.name,
            result.to_dict(),
        )

        return result
