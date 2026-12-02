"""Convert supported literal assertions into structured oracle cases."""

import ast

from tools.structured_oracle import OracleCase


def parse_oracle_case(
    assertion,
    entry_point,
):

    tree = ast.parse(assertion)

    if (
        len(tree.body) != 1
        or not isinstance(
            tree.body[0],
            ast.Assert,
        )
    ):

        raise ValueError(
            "Expected exactly one assertion."
        )

    comparison = tree.body[0].test

    if not isinstance(
        comparison,
        ast.Compare,
    ):

        raise ValueError(
            "Expected equality comparison."
        )

    if (
        len(comparison.ops) != 1
        or not isinstance(
            comparison.ops[0],
            ast.Eq,
        )
        or len(comparison.comparators) != 1
    ):

        raise ValueError(
            "Only simple equality is supported."
        )

    call = comparison.left

    if (
        not isinstance(call, ast.Call)
        or not isinstance(call.func, ast.Name)
        or call.func.id != entry_point
    ):

        raise ValueError(
            "Unexpected function invocation."
        )

    args = [
        ast.literal_eval(argument)
        for argument in call.args
    ]

    kwargs = {}

    for argument in call.keywords:

        if argument.arg is None:

            raise ValueError(
                "Expanded keyword arguments "
                "are not supported."
            )

        if argument.arg in kwargs:

            raise ValueError(
                "Duplicate keyword argument."
            )

        kwargs[argument.arg] = (
            ast.literal_eval(
                argument.value
            )
        )

    expected = ast.literal_eval(
        comparison.comparators[0]
    )

    return OracleCase(
        args=args,
        kwargs=kwargs,
        expected=expected,
    )


def convert_task_tests(task):

    return [
        parse_oracle_case(
            assertion,
            task.entry_point,
        )
        for assertion in task.tests
    ]
