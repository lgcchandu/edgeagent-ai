"""Extract and statically validate generated Python code."""

import ast
import re

from dataclasses import asdict, dataclass


@dataclass
class CodeExtractionResult:

    code: str
    syntax_valid: bool
    entry_point_found: bool
    extraction_method: str
    error: str | None

    def to_dict(self):
        return asdict(self)


def validate_candidate(code, entry_point):

    try:

        tree = ast.parse(code)

    except SyntaxError as error:

        return False, False, str(error)

    entry_point_found = any(
        isinstance(node, ast.FunctionDef)
        and node.name == entry_point
        for node in tree.body
    )

    return (
        True,
        entry_point_found,
        None if entry_point_found else
        f"Missing function: {entry_point}",
    )


def extract_python_code(response, entry_point):
    """Extract a candidate without running generated code."""

    if not isinstance(response, str):
        raise TypeError("Response must be text.")

    if not entry_point.isidentifier():
        raise ValueError("Invalid function name.")

    response = response.strip()

    if not response:

        return CodeExtractionResult(
            code="",
            syntax_valid=False,
            entry_point_found=False,
            extraction_method="empty",
            error="Empty model response.",
        )

    candidates = []

    pattern = (
        r"```(?:python|py)?[ \t]*\r?\n"
        r"(.*?)```"
    )

    blocks = re.findall(
        pattern,
        response,
        flags=re.DOTALL | re.IGNORECASE,
    )

    for block in blocks:

        candidates.append(
            ("markdown_block", block.strip())
        )

    candidates.append(
        ("raw_response", response)
    )

    first_result = None

    for method, code in candidates:

        if not code:
            continue

        syntax_valid, found, error = (
            validate_candidate(code, entry_point)
        )

        result = CodeExtractionResult(
            code=code,
            syntax_valid=syntax_valid,
            entry_point_found=found,
            extraction_method=method,
            error=error,
        )

        if first_result is None:
            first_result = result

        if syntax_valid and found:
            return result

    return first_result or CodeExtractionResult(
        code="",
        syntax_valid=False,
        entry_point_found=False,
        extraction_method="failed",
        error="No valid candidate extracted.",
    )
