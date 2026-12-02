"""Unit tests for structured agent tool calling."""

import pytest

from tools.parser import (
    ToolParseError,
    parse_tool_call,
)

from tools.registry import ToolRegistry
from tools.schemas import ToolCall
from tools.static_tools import register_static_tools


def create_registry(max_calls=6):

    registry = ToolRegistry(
        allowed_tools=[
            "validate_python",
            "analyze_python",
        ],
        max_tool_calls=max_calls,
    )

    return register_static_tools(registry)


def test_valid_tool_request():

    call = parse_tool_call(
        '{"name":"analyze_python",'
        '"arguments":{"code":"x = 1"}}'
    )

    assert call.name == "analyze_python"
    assert call.arguments["code"] == "x = 1"


def test_fenced_json_request():

    call = parse_tool_call(
        '```json\n'
        '{"name":"analyze_python",'
        '"arguments":{"code":"x = 1"}}'
        '\n```'
    )

    assert call.name == "analyze_python"


@pytest.mark.parametrize(
    "response",
    [
        "",
        "not JSON",
        "[]",
        '{"name":"test"}',
        '{"name":"test","arguments":[]}',
        '{"name":"test","name":"other","arguments":{}}',
        '{"name":"test","arguments":{"value":NaN}}',
        '{"name":"test","arguments":{},"extra":1}',
    ],
)
def test_invalid_tool_requests(response):

    with pytest.raises(ToolParseError):

        parse_tool_call(response)


def test_valid_python():

    registry = create_registry()

    result = registry.execute(
        ToolCall(
            name="validate_python",
            arguments={
                "code": (
                    "def add(a, b):\n"
                    "    return a + b"
                ),
                "entry_point": "add",
            },
        )
    )

    assert result.successful
    assert result.output["syntax_valid"]
    assert result.output["entry_point_found"]
    assert not result.output["code_executed"]


def test_invalid_python():

    registry = create_registry()

    result = registry.execute(
        ToolCall(
            name="validate_python",
            arguments={
                "code": "def broken(",
                "entry_point": "broken",
            },
        )
    )

    assert result.successful
    assert not result.output["syntax_valid"]


def test_missing_entry_point():

    registry = create_registry()

    result = registry.execute(
        ToolCall(
            name="validate_python",
            arguments={
                "code": "def other(): return 1",
                "entry_point": "expected",
            },
        )
    )

    assert result.successful
    assert not result.output["entry_point_found"]


def test_unknown_tool():

    registry = create_registry()

    result = registry.execute(
        ToolCall(
            name="unknown_tool",
            arguments={},
        )
    )

    assert result.status == "unknown_tool"


def test_permission_denied():

    registry = ToolRegistry(
        allowed_tools=["validate_python"]
    )

    register_static_tools(registry)

    result = registry.execute(
        ToolCall(
            name="analyze_python",
            arguments={"code": "x = 1"},
        )
    )

    assert result.status == "permission_denied"


def test_invalid_arguments():

    registry = create_registry()

    result = registry.execute(
        ToolCall(
            name="validate_python",
            arguments={
                "code": 123,
                "entry_point": "test",
            },
        )
    )

    assert result.status == "invalid_arguments"


def test_tool_budget():

    registry = create_registry(max_calls=1)

    call = ToolCall(
        name="analyze_python",
        arguments={"code": "x = 1"},
    )

    first = registry.execute(call)
    second = registry.execute(call)

    assert first.successful
    assert second.status == "budget_exceeded"
    assert registry.remaining_calls == 0


def test_failed_attempt_consumes_budget():

    registry = create_registry(max_calls=1)

    registry.execute(
        ToolCall(
            name="unknown_tool",
            arguments={},
        )
    )

    assert registry.remaining_calls == 0


def test_registry_reset():

    registry = create_registry(max_calls=1)

    registry.execute(
        ToolCall(
            name="analyze_python",
            arguments={"code": "x = 1"},
        )
    )

    registry.reset()

    assert registry.remaining_calls == 1
    assert registry.history == []


def test_static_analysis():

    registry = create_registry()

    code = (
        "def total(values):\n"
        "    result = 0\n"
        "    for value in values:\n"
        "        result += value\n"
        "    return result"
    )

    result = registry.execute(
        ToolCall(
            name="analyze_python",
            arguments={"code": code},
        )
    )

    assert result.successful
    assert result.output["function_count"] == 1
    assert result.output["loop_count"] == 1
    assert not result.output["code_executed"]


def test_tool_descriptions():

    registry = create_registry()

    descriptions = registry.describe_tools()

    names = {
        item["name"]
        for item in descriptions
    }

    assert names == {
        "validate_python",
        "analyze_python",
    }


def test_default_permissions_deny_tools():

    registry = ToolRegistry()

    register_static_tools(registry)

    assert registry.describe_tools() == []

    result = registry.execute(
        ToolCall(
            name="analyze_python",
            arguments={"code": "x = 1"},
        )
    )

    assert result.status == "permission_denied"
