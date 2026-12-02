"""Non-executing static Python analysis tools."""

import ast
import keyword

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
)

from models.code_extractor import validate_candidate


class ValidatePythonArguments(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        strict=True,
    )

    code: str = Field(
        min_length=1,
        max_length=16000,
    )

    entry_point: str = Field(
        min_length=1,
        max_length=128,
    )

    @field_validator("entry_point")
    @classmethod
    def validate_entry_point(cls, value):

        if (
            not value.isidentifier()
            or keyword.iskeyword(value)
        ):

            raise ValueError(
                "Invalid Python function name."
            )

        return value


class AnalyzePythonArguments(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        strict=True,
    )

    code: str = Field(
        min_length=1,
        max_length=16000,
    )


def validate_python(arguments):

    valid, found, error = validate_candidate(
        arguments.code,
        arguments.entry_point,
    )

    return {
        "syntax_valid": valid,
        "entry_point_found": found,
        "error": error,
        "code_executed": False,
        "correctness_verified": False,
    }


def analyze_python(arguments):

    try:

        tree = ast.parse(arguments.code)

    except SyntaxError as error:

        return {
            "syntax_valid": False,
            "error": str(error),
            "code_executed": False,
        }

    nodes = list(ast.walk(tree))

    functions = [
        node.name
        for node in nodes
        if isinstance(
            node,
            (
                ast.FunctionDef,
                ast.AsyncFunctionDef,
            ),
        )
    ]

    imports = []

    for node in nodes:

        if isinstance(node, ast.Import):

            imports.extend(
                alias.name
                for alias in node.names
            )

        elif isinstance(node, ast.ImportFrom):

            imports.append(
                node.module or ""
            )

    loops = sum(
        isinstance(
            node,
            (
                ast.For,
                ast.AsyncFor,
                ast.While,
            ),
        )
        for node in nodes
    )

    branches = sum(
        isinstance(
            node,
            (
                ast.If,
                ast.IfExp,
            ),
        )
        for node in nodes
    )

    function_calls = sum(
        isinstance(node, ast.Call)
        for node in nodes
    )

    return {
        "syntax_valid": True,
        "lines_of_code": sum(
            bool(line.strip())
            for line in arguments.code.splitlines()
        ),
        "ast_node_count": len(nodes),
        "function_count": len(functions),
        "function_names": functions,
        "imports": sorted(set(imports)),
        "loop_count": loops,
        "branch_count": branches,
        "function_call_count": function_calls,
        "code_executed": False,
        "correctness_verified": False,
    }


def register_static_tools(registry):

    registry.register(
        name="validate_python",
        description=(
            "Validate Python syntax and check for "
            "the required top-level function. "
            "Does not execute code."
        ),
        argument_model=ValidatePythonArguments,
        handler=validate_python,
    )

    registry.register(
        name="analyze_python",
        description=(
            "Extract structural Python code statistics "
            "using abstract syntax tree analysis. "
            "Does not execute code."
        ),
        argument_model=AnalyzePythonArguments,
        handler=analyze_python,
    )

    return registry
