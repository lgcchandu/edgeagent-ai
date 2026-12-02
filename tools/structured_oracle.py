"""Host-side correctness checks for structured function outputs."""

import ast
import json
import keyword
import math

from dataclasses import asdict, dataclass

from training.reward_integrity import screen_candidate


@dataclass(frozen=True)
class OracleCase:

    args: list
    kwargs: dict
    expected: object


@dataclass(frozen=True)
class OracleResult:

    status: str
    passed: bool | None
    evaluation_complete: bool
    duration_ms: float
    error: str | None = None

    def to_dict(self):
        return asdict(self)


def reject_constant(value):

    raise ValueError(
        f"Invalid JSON constant: {value}"
    )


def unique_object(pairs):

    result = {}

    for key, value in pairs:

        if key in result:
            raise ValueError("Duplicate JSON key.")

        result[key] = value

    return result


def normalize_json(value):

    return json.loads(
        json.dumps(
            value,
            allow_nan=False,
        )
    )


def equivalent(actual, expected):

    if type(actual) is not type(expected):
        return False

    if isinstance(expected, list):

        return (
            len(actual) == len(expected)
            and all(
                equivalent(a, b)
                for a, b in zip(actual, expected)
            )
        )

    if isinstance(expected, dict):

        return (
            actual.keys() == expected.keys()
            and all(
                equivalent(actual[key], expected[key])
                for key in expected
            )
        )

    if isinstance(expected, float):

        return math.isclose(
            actual,
            expected,
            rel_tol=1e-9,
            abs_tol=1e-12,
        )

    return actual == expected


class StructuredOracle:

    def __init__(self, executor):

        self.executor = executor

    def evaluate(
        self,
        code,
        entry_point,
        case,
    ):

        if (
            not entry_point.isidentifier()
            or keyword.iskeyword(entry_point)
        ):

            raise ValueError(
                "Invalid entry point."
            )

        screening = screen_candidate(code)

        if not screening.passed_screen:

            return OracleResult(
                status="screening_rejected",
                passed=False,
                evaluation_complete=True,
                duration_ms=0.0,
                error="; ".join(screening.findings),
            )

        tree = ast.parse(code)

        if not any(
            isinstance(node, ast.FunctionDef)
            and node.name == entry_point
            for node in tree.body
        ):

            return OracleResult(
                status="missing_entry_point",
                passed=False,
                evaluation_complete=True,
                duration_ms=0.0,
            )

        payload = json.dumps(
            {
                "args": case.args,
                "kwargs": case.kwargs,
            },
            allow_nan=False,
        )

        if len(payload.encode("utf-8")) > 8192:

            raise ValueError(
                "Oracle input exceeds size limit."
            )

        expected = normalize_json(
            case.expected
        )

        program = (
            "import json as _oracle_json\n"
            + "_oracle_input = _oracle_json.loads("
            + repr(payload)
            + ")\n\n"
            + code
            + "\n\n"
            + "_oracle_output = "
            + entry_point
            + "(*_oracle_input['args'], "
            + "**_oracle_input['kwargs'])\n"
            + "print(_oracle_json.dumps("
            + "{'result': _oracle_output}, "
            + "allow_nan=False))\n"
        )

        execution = self.executor.execute(
            program
        )

        duration = execution.duration_ms

        if execution.status in {
            "sandbox_unavailable",
            "infrastructure_error",
            "unavailable",
        }:

            return OracleResult(
                status=execution.status,
                passed=None,
                evaluation_complete=False,
                duration_ms=duration,
            )

        if (
            execution.status != "completed"
            or execution.return_code != 0
            or execution.output_truncated
            or execution.timed_out
        ):

            return OracleResult(
                status=execution.status,
                passed=False,
                evaluation_complete=True,
                duration_ms=duration,
            )

        try:

            response = json.loads(
                execution.stdout,
                parse_constant=reject_constant,
                object_pairs_hook=unique_object,
            )

            if (
                not isinstance(response, dict)
                or set(response) != {"result"}
            ):

                raise ValueError(
                    "Unexpected response schema."
                )

            passed = equivalent(
                response["result"],
                expected,
            )

        except (
            ValueError,
            TypeError,
            RecursionError,
        ) as error:

            return OracleResult(
                status="invalid_output",
                passed=False,
                evaluation_complete=True,
                duration_ms=duration,
                error=str(error)[:500],
            )

        return OracleResult(
            status=(
                "correct" if passed
                else "incorrect"
            ),
            passed=passed,
            evaluation_complete=True,
            duration_ms=duration,
        )
