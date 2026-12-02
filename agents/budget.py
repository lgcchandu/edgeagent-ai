"""Resource budget management for agentic inference."""

from dataclasses import asdict, dataclass


class BudgetExceededError(RuntimeError):
    """Raised when an agent exceeds its resource budget."""


@dataclass
class AgentBudget:

    max_model_calls: int = 8
    max_tool_calls: int = 6
    max_generated_tokens: int = 4096
    max_iterations: int = 3

    model_calls: int = 0
    tool_calls: int = 0
    generated_tokens: int = 0
    iterations: int = 0

    def __post_init__(self):

        limits = [
            self.max_model_calls,
            self.max_tool_calls,
            self.max_generated_tokens,
            self.max_iterations,
        ]

        if any(limit < 1 for limit in limits):
            raise ValueError(
                "All budget limits must be positive."
            )

    @classmethod
    def from_config(cls, config):

        settings = config["agent"]

        return cls(
            max_model_calls=settings["max_model_calls"],
            max_tool_calls=settings["max_tool_calls"],
            max_generated_tokens=settings[
                "max_generated_tokens"
            ],
            max_iterations=settings["max_iterations"],
        )

    @property
    def remaining_tokens(self):

        return max(
            0,
            self.max_generated_tokens
            - self.generated_tokens,
        )

    def reserve_model_call(self, requested_tokens):

        if requested_tokens < 1:
            raise ValueError(
                "Requested tokens must be positive."
            )

        if self.model_calls >= self.max_model_calls:
            raise BudgetExceededError(
                "Model-call budget exhausted."
            )

        if self.remaining_tokens == 0:
            raise BudgetExceededError(
                "Generation token budget exhausted."
            )

        self.model_calls += 1

        return min(
            requested_tokens,
            self.remaining_tokens,
        )

    def record_generation(self, generated_tokens):

        if generated_tokens < 0:
            raise ValueError(
                "Token count cannot be negative."
            )

        self.generated_tokens += generated_tokens

        if self.generated_tokens > self.max_generated_tokens:
            raise BudgetExceededError(
                "Generation exceeded token budget."
            )

    def consume_tool_call(self):

        if self.tool_calls >= self.max_tool_calls:
            raise BudgetExceededError(
                "Tool-call budget exhausted."
            )

        self.tool_calls += 1

    def consume_iteration(self):

        if self.iterations >= self.max_iterations:
            raise BudgetExceededError(
                "Iteration budget exhausted."
            )

        self.iterations += 1

    def to_dict(self):

        data = asdict(self)

        data["remaining_tokens"] = (
            self.remaining_tokens
        )

        return data
