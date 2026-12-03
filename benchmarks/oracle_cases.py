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
            "Expected a comparison assertion."
        )

    if (
        len(comparison.ops) != 1
        or len(comparison.comparators) != 1
    ):

        raise ValueError(
            "Chained comparisons are not supported."
        )

    operator = comparison.ops[0]

    if not isinstance(
        operator,
        (ast.Eq, ast.Is),
    ):

        raise ValueError(
            "Only equality and supported "
            "identity comparisons are allowed."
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

    if isinstance(operator, ast.Is):

        if (
            expected is not True
            and expected is not False
            and expected is not None
        ):

            raise ValueError(
                "Identity comparisons are only "
                "supported for True, False and None."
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
