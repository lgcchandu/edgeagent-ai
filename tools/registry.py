"""Permission-controlled tool registration and dispatch."""

import json
import time

from dataclasses import dataclass
from typing import Callable

from pydantic import BaseModel, ValidationError

from tools.schemas import (
    ToolCall,
    ToolDescription,
    ToolResult,
)


@dataclass(frozen=True)
class RegisteredTool:

    name: str
    description: str
    argument_model: type[BaseModel]
    handler: Callable


class ToolRegistry:
    """Registry of explicitly permitted agent tools."""

    def __init__(
        self,
        allowed_tools=None,
        max_tool_calls=6,
        max_output_bytes=16384,
    ):

        if max_tool_calls < 1:
            raise ValueError(
                "Tool-call budget must be positive."
            )

        if max_output_bytes < 1:
            raise ValueError(
                "Output limit must be positive."
            )

        self.allowed_tools = (
            frozenset(allowed_tools)
            if allowed_tools is not None
            else frozenset()
        )

        self.max_tool_calls = max_tool_calls
        self.max_output_bytes = max_output_bytes

        self._tools = {}
        self._history = []
        self._attempts = 0

    @property
    def attempts(self):

        return self._attempts

    @property
    def remaining_calls(self):

        return max(
            0,
            self.max_tool_calls - self._attempts,
        )

    @property
    def history(self):

        return [
            item.model_copy(deep=True)
            for item in self._history
        ]

    def register(
        self,
        name,
        description,
        argument_model,
        handler,
    ):

        ToolCall(
            name=name,
            arguments={},
        )

        if name in self._tools:
            raise ValueError(
                f"Tool already registered: {name}"
            )

        if not issubclass(
            argument_model,
            BaseModel,
        ):
            raise TypeError(
                "Argument schema must use Pydantic."
            )

        if not callable(handler):
            raise TypeError(
                "Tool handler must be callable."
            )

        self._tools[name] = RegisteredTool(
            name=name,
            description=description,
            argument_model=argument_model,
            handler=handler,
        )

    def describe_tools(self):
        """Expose only registered and permitted tools."""

        descriptions = []

        for name, tool in sorted(
            self._tools.items()
        ):

            if name not in self.allowed_tools:
                continue

            descriptions.append(
                ToolDescription(
                    name=name,
                    description=tool.description,
                    parameters=(
                        tool.argument_model
                        .model_json_schema()
                    ),
                ).model_dump()
            )

        return descriptions

    def _record(self, result):

        self._history.append(
            result.model_copy(deep=True)
        )

        return result

    def execute(self, call):
        """Validate permissions and dispatch one tool call."""

        if not isinstance(call, ToolCall):
            raise TypeError(
                "Expected a validated ToolCall."
            )

        start = time.perf_counter()

        def finish(
            status,
            output=None,
            error=None,
        ):

            result = ToolResult(
                call_id=call.call_id,
                name=call.name,
                status=status,
                output=output,
                error=error,
                duration_ms=(
                    time.perf_counter() - start
                ) * 1000,
            )

            return self._record(result)

        if self.remaining_calls == 0:

            return finish(
                "budget_exceeded",
                error="Tool-call budget exhausted.",
            )

        self._attempts += 1

        if call.name not in self._tools:

            return finish(
                "unknown_tool",
                error="Requested tool is not registered.",
            )

        if call.name not in self.allowed_tools:

            return finish(
                "permission_denied",
                error="Tool is not permitted.",
            )

        tool = self._tools[call.name]

        try:

            arguments = (
                tool.argument_model.model_validate(
                    call.arguments,
                    strict=True,
                )
            )

        except ValidationError as error:

            return finish(
                "invalid_arguments",
                error=str(error)[:1000],
            )

        try:

            output = tool.handler(arguments)

            if not isinstance(output, dict):
                raise TypeError(
                    "Tool output must be a dictionary."
                )

            encoded = json.dumps(
                output,
                ensure_ascii=False,
                allow_nan=False,
            ).encode("utf-8")

            if len(encoded) > self.max_output_bytes:

                return finish(
                    "execution_error",
                    error="Tool output exceeds size limit.",
                )

            return finish(
                "success",
                output=output,
            )

        except Exception as error:

            return finish(
                "execution_error",
                error=(
                    f"{type(error).__name__}: "
                    f"{str(error)[:500]}"
                ),
            )

    def reset(self):
        """Reset the budget and history for a new task."""

        self._attempts = 0
        self._history.clear()
