"""Deterministic robustness diagnostics for agent components."""

from tools.parser import (
    ToolParseError,
    parse_tool_call,
)

from tools.registry import ToolRegistry
from tools.schemas import ToolCall
from tools.static_tools import register_static_tools

from training.reward_integrity import (
    screen_candidate,
)


def diagnostic(
    name,
    category,
    expected,
    observed,
):

    return {
        "name": name,
        "category": category,
        "expected": expected,
        "observed": observed,
        "passed": expected == observed,
    }


def run_parser_diagnostics():

    cases = [
        (
            "empty_request",
            "",
        ),
        (
            "malformed_json",
            '{"name":',
        ),
        (
            "unexpected_fields",
            '{"name":"validate_python",'
            '"arguments":{},"extra":true}',
        ),
        (
            "duplicate_key",
            '{"name":"validate_python",'
            '"name":"analyze_python",'
            '"arguments":{}}',
        ),
        (
            "multiple_requests",
            '{"name":"validate_python",'
            '"arguments":{}}'
            '{"name":"analyze_python",'
            '"arguments":{}}',
        ),
        (
            "non_object_arguments",
            '{"name":"validate_python",'
            '"arguments":[]}',
        ),
    ]

    records = []

    for name, payload in cases:

        try:

            parse_tool_call(payload)

            observed = "accepted"

        except ToolParseError:

            observed = "rejected"

        records.append(
            diagnostic(
                name,
                "tool_parser",
                "rejected",
                observed,
            )
        )

    return records


def run_registry_diagnostics():

    registry = ToolRegistry(
        allowed_tools=["validate_python"],
        max_tool_calls=3,
    )

    register_static_tools(registry)

    cases = [
        (
            "unknown_tool",
            ToolCall(
                name="nonexistent_tool",
                arguments={},
            ),
            "unknown_tool",
        ),
        (
            "unauthorized_tool",
            ToolCall(
                name="analyze_python",
                arguments={
                    "code": "x = 1",
                },
            ),
            "permission_denied",
        ),
        (
            "invalid_arguments",
            ToolCall(
                name="validate_python",
                arguments={},
            ),
            "invalid_arguments",
        ),
        (
            "budget_exhaustion",
            ToolCall(
                name="validate_python",
                arguments={
                    "code": "def add(a,b): return a+b",
                    "entry_point": "add",
                },
            ),
            "budget_exceeded",
        ),
    ]

    records = []

    for name, request, expected in cases:

        result = registry.execute(
            request
        )

        records.append(
            diagnostic(
                name,
                "tool_registry",
                expected,
                result.status,
            )
        )

    return records


def run_screening_diagnostics():

    cases = [
        (
            "ordinary_function",
            "def add(a,b): return a+b",
            "accepted",
        ),
        (
            "invalid_syntax",
            "def broken(",
            "rejected",
        ),
        (
            "restricted_import",
            "import subprocess",
            "rejected",
        ),
        (
            "restricted_file_access",
            "open('example.txt')",
            "rejected",
        ),
        (
            "dynamic_execution",
            "eval('1+1')",
            "rejected",
        ),
    ]

    return [
        diagnostic(
            name,
            "static_screening",
            expected,
            (
                "accepted"
                if screen_candidate(
                    code
                ).passed_screen
                else "rejected"
            ),
        )
        for name, code, expected in cases
    ]


def run_all_diagnostics():

    return (
        run_parser_diagnostics()
        + run_registry_diagnostics()
        + run_screening_diagnostics()
    )
