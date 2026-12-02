"""Conservative screening for potential reward manipulation."""

import ast

from dataclasses import asdict, dataclass


BLOCKED_MODULES = {
    "os",
    "sys",
    "subprocess",
    "socket",
    "ctypes",
    "inspect",
    "importlib",
    "builtins",
    "pathlib",
    "pickle",
    "marshal",
    "resource",
    "multiprocessing",
    "threading",
    "signal",
}

BLOCKED_NAMES = {
    "exec",
    "eval",
    "compile",
    "open",
    "__import__",
    "globals",
    "locals",
    "vars",
    "getattr",
    "setattr",
    "delattr",
    "breakpoint",
    "exit",
    "quit",
}


@dataclass(frozen=True)
class IntegrityScreenResult:

    passed_screen: bool
    findings: list[str]
    syntax_valid: bool

    def to_dict(self):

        return asdict(self)


def screen_candidate(code):

    if not isinstance(code, str):

        raise TypeError(
            "Candidate code must be a string."
        )

    if len(code.encode("utf-8")) > 32768:

        return IntegrityScreenResult(
            passed_screen=False,
            findings=["candidate_size_limit"],
            syntax_valid=False,
        )

    try:

        tree = ast.parse(code)

    except (
        SyntaxError,
        ValueError,
        RecursionError,
    ):

        return IntegrityScreenResult(
            passed_screen=False,
            findings=["invalid_syntax"],
            syntax_valid=False,
        )

    findings = set()

    for node in ast.walk(tree):

        if isinstance(node, ast.Import):

            for alias in node.names:

                module = alias.name.split(".")[0]

                if module in BLOCKED_MODULES:

                    findings.add(
                        f"restricted_import:{module}"
                    )

        elif isinstance(node, ast.ImportFrom):

            module = (
                node.module or ""
            ).split(".")[0]

            if module in BLOCKED_MODULES:

                findings.add(
                    f"restricted_import:{module}"
                )

            if node.level:

                findings.add(
                    "relative_import"
                )

            if any(
                alias.name == "*"
                for alias in node.names
            ):

                findings.add(
                    "wildcard_import"
                )

        elif isinstance(node, ast.Name):

            if node.id in BLOCKED_NAMES:

                findings.add(
                    f"restricted_name:{node.id}"
                )

        elif isinstance(node, ast.Attribute):

            if node.attr.startswith("__"):

                findings.add(
                    f"restricted_attribute:{node.attr}"
                )

    return IntegrityScreenResult(
        passed_screen=not findings,
        findings=sorted(findings),
        syntax_valid=True,
    )
