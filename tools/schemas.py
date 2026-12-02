"""Validated schemas for agent tool requests and responses."""

import json

from typing import Any, Literal
from uuid import uuid4

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
)


class ToolCall(BaseModel):
    """A structured request to invoke a registered tool."""

    model_config = ConfigDict(
        extra="forbid",
        strict=True,
    )

    call_id: str = Field(
        default_factory=lambda: uuid4().hex
    )

    name: str = Field(
        min_length=1,
        max_length=64,
        pattern=r"^[a-z][a-z0-9_]*$",
    )

    arguments: dict[str, Any] = Field(
        default_factory=dict
    )

    @field_validator("arguments")
    @classmethod
    def validate_argument_size(cls, value):

        encoded = json.dumps(
            value,
            ensure_ascii=False,
            allow_nan=False,
        ).encode("utf-8")

        if len(encoded) > 32768:
            raise ValueError(
                "Tool arguments exceed size limit."
            )

        return value


class ToolResult(BaseModel):
    """Structured response returned by a tool."""

    model_config = ConfigDict(extra="forbid")

    call_id: str
    name: str

    status: Literal[
        "success",
        "invalid_arguments",
        "permission_denied",
        "unknown_tool",
        "budget_exceeded",
        "execution_error",
    ]

    output: dict[str, Any] | None = None

    error: str | None = None

    duration_ms: float = Field(
        default=0.0,
        ge=0,
    )

    @property
    def successful(self):

        return self.status == "success"


class ToolDescription(BaseModel):
    """Model-visible description of an available tool."""

    name: str
    description: str
    parameters: dict[str, Any]
