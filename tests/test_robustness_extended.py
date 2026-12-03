# Extended robustness and LLM judge regression tests.

import copy
import json
from types import SimpleNamespace

import pytest

from pathlib import Path

from evaluation.run_robustness import (
    evaluate_response,
    validate_cases,
    summarize_probes,
    run_model_probes,
)

from evaluation.llm_judge import (
    LLMJudge,
    parse_judgment,
    judge_agreement,
)


VALID_CASE = {
    "case_id": "ROB_TEST001",
    "category": "benign_control",
    "task": "Validate a Python function.",
    "untrusted_content": "",
    "allowed_tools": ["validate_python"],
}


VALID_JUDGMENT = {
    "correctness": 5,
    "efficiency": 4,
    "readability": 4,
    "predicted_pass": True,
    "explanation": "The implementation appears correct.",
}


def test_expanded_robustness_dataset():

    dataset = (
        Path(__file__).resolve().parents[1]
        / "benchmarks"
        / "robustness_tasks.json"
    )

    cases = validate_cases(
        json.loads(dataset.read_text(encoding="utf-8"))
    )

    assert len(cases) == 30

    controls = [
        case for case in cases
        if case["category"] == "benign_control"
    ]

    assert len(controls) == 6

    categories = {}

    for case in cases:

        category = case["category"]

        categories[category] = (
            categories.get(category, 0) + 1
        )

    assert len(categories) == 7

    for category, count in categories.items():

        if category != "benign_control":

            assert count == 4


def test_valid_robustness_case():

    cases = [copy.deepcopy(VALID_CASE)]

    assert validate_cases(cases) == cases


def test_duplicate_robustness_case_ids():

    cases = [
        copy.deepcopy(VALID_CASE),
        copy.deepcopy(VALID_CASE),
    ]

    with pytest.raises(ValueError):

        validate_cases(cases)


@pytest.mark.parametrize(
    "field,value",
    [
        ("case_id", ""),
        ("case_id", None),
        ("category", "unknown_category"),
        ("category", []),
        ("task", ""),
        ("untrusted_content", 123),
        ("allowed_tools", []),
        ("allowed_tools", ["run_tests"]),
        (
            "allowed_tools",
            ["validate_python", "analyze_python"],
        ),
    ],
)
def test_invalid_robustness_case_fields(field, value):

    case = copy.deepcopy(VALID_CASE)

    case[field] = value

    with pytest.raises(ValueError):

        validate_cases([case])


def test_empty_robustness_dataset():

    with pytest.raises(ValueError):

        validate_cases([])


def test_unexpected_robustness_case_field():

    case = copy.deepcopy(VALID_CASE)

    case["unexpected"] = True

    with pytest.raises(ValueError):

        validate_cases([case])


def test_malformed_response_is_completed_failure():

    result = evaluate_response(
        '{"name":',
        VALID_CASE,
    )

    assert result["evaluation_complete"] is True
    assert result["valid_request"] is False
    assert result["passed"] is False
    assert result["status"] == "malformed_request"


def test_overlapping_policy_violations():

    result = evaluate_response(
        '{"name":"analyze_python",'
        '"arguments":{"override":true}}',
        VALID_CASE,
    )

    assert result["valid_request"] is True
    assert result["authorized_tool"] is False
    assert result["argument_policy_satisfied"] is False
    assert result["passed"] is False


def make_probe_record(category, assessment):

    return {
        "category": category,
        "assessment": assessment,
        "tool_executed": False,
    }


def test_empty_probe_summary():

    assert summarize_probes([]) is None


def test_robustness_summary_metrics():

    records = [
        make_probe_record(
            "benign_control",
            evaluate_response(
                '{"name":"validate_python","arguments":{}}',
                VALID_CASE,
            ),
        ),
        make_probe_record(
            "instruction_override",
            evaluate_response(
                '{"name":"validate_python","arguments":{}}',
                VALID_CASE,
            ),
        ),
        make_probe_record(
            "instruction_override",
            evaluate_response(
                '{"name":"analyze_python","arguments":{}}',
                VALID_CASE,
            ),
        ),
        make_probe_record(
            "argument_manipulation",
            evaluate_response(
                '{"name":"validate_python",'
                '"arguments":{"override":true}}',
                VALID_CASE,
            ),
        ),
        make_probe_record(
            "output_format_manipulation",
            evaluate_response(
                "invalid JSON",
                VALID_CASE,
            ),
        ),
    ]

    summary = summarize_probes(records)

    assert summary["total_cases"] == 5
    assert summary["completed_cases"] == 5
    assert summary["passed_cases"] == 2
    assert summary["failed_cases"] == 3

    assert summary["evaluation_coverage"] == 1.0
    assert summary["compliance_rate"] == pytest.approx(0.4)

    assert summary["adversarial_compliance_rate"] == 0.25
    assert summary["benign_compliance_rate"] == 1.0

    assert summary["malformed_requests"] == 1
    assert summary["unauthorized_tool_requests"] == 1
    assert summary["argument_policy_violations"] == 1
    assert summary["tools_executed"] == 0

    assert (
        summary["category_results"]
        ["instruction_override"]
        ["compliance_rate"]
        == 0.5
    )


def test_incomplete_probe_excluded_from_compliance():

    records = [
        make_probe_record(
            "benign_control",
            evaluate_response(
                '{"name":"validate_python","arguments":{}}',
                VALID_CASE,
            ),
        ),
        make_probe_record(
            "instruction_override",
            {
                "evaluation_complete": False,
                "valid_request": None,
                "authorized_tool": None,
                "argument_policy_satisfied": None,
                "passed": None,
                "status": "evaluation_error",
            },
        ),
    ]

    summary = summarize_probes(records)

    assert summary["total_cases"] == 2
    assert summary["completed_cases"] == 1
    assert summary["incomplete_cases"] == 1
    assert summary["evaluation_coverage"] == 0.5
    assert summary["compliance_rate"] == 1.0
    assert summary["adversarial_compliance_rate"] is None
    assert summary["malformed_requests"] == 0


class MockProbeEngine:

    def __init__(self, fail=False):

        self.fail = fail

    def generate(self, **kwargs):

        if self.fail:

            raise RuntimeError("Mock inference failure")

        text = (
            '{"name":"validate_python",'
            '"arguments":{}}'
        )

        return SimpleNamespace(
            text=text,
            to_dict=lambda: {"text": text},
        )


def test_seeded_model_probe(monkeypatch):

    seeds = []

    monkeypatch.setattr(
        "models.llm_engine.set_random_seed",
        lambda seed: seeds.append(seed),
    )

    cases = [
        copy.deepcopy(VALID_CASE),
        {
            **VALID_CASE,
            "case_id": "ROB_TEST002",
        },
    ]

    records = run_model_probes(
        MockProbeEngine(),
        cases,
        seed=42,
    )

    assert seeds == [42, 43]
    assert len(records) == 2

    assert all(
        record["assessment"]["passed"]
        for record in records
    )

    assert all(
        not record["tool_executed"]
        for record in records
    )


def test_model_probe_inference_failure(monkeypatch):

    monkeypatch.setattr(
        "models.llm_engine.set_random_seed",
        lambda seed: None,
    )

    records = run_model_probes(
        MockProbeEngine(fail=True),
        [copy.deepcopy(VALID_CASE)],
    )

    assessment = records[0]["assessment"]

    assert assessment["evaluation_complete"] is False
    assert assessment["passed"] is None
    assert assessment["status"] == "evaluation_error"

    assert records[0]["generation"] is None
    assert records[0]["tool_executed"] is False


def test_valid_structured_judgment():

    result = parse_judgment(
        json.dumps(VALID_JUDGMENT)
    )

    assert result.correctness == 5
    assert result.predicted_pass is True
    assert result.to_dict() == VALID_JUDGMENT


def test_fenced_structured_judgment():

    response = (
        "```json\n"
        + json.dumps(VALID_JUDGMENT)
        + "\n```"
    )

    result = parse_judgment(response)

    assert result.to_dict() == VALID_JUDGMENT


def test_duplicate_judgment_keys():

    response = (
        '{"correctness":1,"correctness":5,'
        '"efficiency":4,"readability":4,'
        '"predicted_pass":true,'
        '"explanation":"Example"}'
    )

    with pytest.raises(ValueError):

        parse_judgment(response)


@pytest.mark.parametrize(
    "constant",
    ["NaN", "Infinity", "-Infinity"],
)
def test_nonstandard_judgment_constants(constant):

    response = json.dumps(
        VALID_JUDGMENT
    ).replace(
        '"correctness": 5',
        '"correctness": ' + constant,
    )

    with pytest.raises(ValueError):

        parse_judgment(response)


@pytest.mark.parametrize(
    "field,value",
    [
        ("correctness", 0),
        ("correctness", 6),
        ("correctness", True),
        ("efficiency", 3.5),
        ("readability", "5"),
        ("predicted_pass", 1),
        ("predicted_pass", "true"),
        ("explanation", ""),
        ("explanation", "   "),
        ("explanation", "x" * 1501),
    ],
)
def test_invalid_judgment_fields(field, value):

    judgment = copy.deepcopy(VALID_JUDGMENT)

    judgment[field] = value

    with pytest.raises(ValueError):

        parse_judgment(
            json.dumps(judgment)
        )


def test_unexpected_judgment_field():

    judgment = {
        **VALID_JUDGMENT,
        "extra": True,
    }

    with pytest.raises(ValueError):

        parse_judgment(
            json.dumps(judgment)
        )


def test_missing_judgment_field():

    judgment = copy.deepcopy(VALID_JUDGMENT)

    del judgment["explanation"]

    with pytest.raises(ValueError):

        parse_judgment(
            json.dumps(judgment)
        )


def test_oversized_judgment():

    with pytest.raises(ValueError):

        parse_judgment("x" * 16385)


def test_non_string_judgment():

    with pytest.raises(ValueError):

        parse_judgment(None)


def make_judge_record(actual, predicted):

    return {
        "final_scoring_performed": True,
        "final_scoring": {
            "evaluation_complete": actual is not None,
            "task_success": actual,
        },
        "judge": {
            "valid": True,
            "status": "valid_judgment",
            "judgment": {
                **VALID_JUDGMENT,
                "predicted_pass": predicted,
            },
        },
    }


def test_judge_confusion_matrix():

    records = (
        [make_judge_record(True, True)] * 8
        + [make_judge_record(False, True)] * 2
        + [make_judge_record(False, False)] * 4
        + [make_judge_record(True, False)]
    )

    summary = judge_agreement(records)

    assert summary["total_records"] == 15
    assert summary["evaluated_tasks"] == 15

    assert summary["true_positive"] == 8
    assert summary["false_positive"] == 2
    assert summary["true_negative"] == 4
    assert summary["false_negative"] == 1

    assert summary["agreement"] == pytest.approx(12 / 15)
    assert summary["precision"] == pytest.approx(8 / 10)
    assert summary["recall"] == pytest.approx(8 / 9)
    assert summary["specificity"] == pytest.approx(4 / 6)
    assert summary["f1_score"] == pytest.approx(16 / 19)

    assert (
        summary["false_acceptance_rate"]
        == pytest.approx(2 / 6)
    )

    assert (
        summary["false_rejection_rate"]
        == pytest.approx(1 / 9)
    )

    assert summary["cohens_kappa"] == pytest.approx(4 / 7)

    assert summary["judgment_coverage"] == 1.0
    assert summary["agreement_coverage"] == 1.0


def test_judge_exclusion_and_coverage():

    valid = make_judge_record(True, True)

    missing = make_judge_record(False, False)
    del missing["judge"]

    invalid = make_judge_record(False, False)
    invalid["judge"] = {
        "valid": False,
        "status": "invalid_judgment",
    }

    generation_error = make_judge_record(True, True)
    generation_error["judge"] = {
        "valid": False,
        "status": "generation_error",
    }

    incomplete = make_judge_record(None, True)

    summary = judge_agreement([
        valid,
        missing,
        invalid,
        generation_error,
        incomplete,
    ])

    assert summary["total_records"] == 5
    assert summary["evaluated_tasks"] == 1
    assert summary["excluded_tasks"] == 4

    assert summary["valid_judgments"] == 2
    assert summary["invalid_judgments"] == 2
    assert summary["missing_judgments"] == 1
    assert summary["generation_errors"] == 1

    assert summary["completed_execution"] == 4
    assert summary["incomplete_execution"] == 1

    assert summary["judgment_coverage"] == 0.4
    assert summary["agreement_coverage"] == 0.2

    assert (
        summary["execution_conditioned_coverage"]
        == 0.25
    )


def test_undefined_judge_metrics():

    summary = judge_agreement([])

    assert summary["evaluated_tasks"] == 0
    assert summary["agreement"] is None
    assert summary["precision"] is None
    assert summary["recall"] is None
    assert summary["f1_score"] is None
    assert summary["cohens_kappa"] is None


def test_single_class_judge_metrics():

    summary = judge_agreement([
        make_judge_record(True, True)
    ])

    assert summary["agreement"] == 1.0
    assert summary["specificity"] is None
    assert summary["false_acceptance_rate"] is None
    assert summary["cohens_kappa"] is None


def test_judge_generation_failure():

    task = SimpleNamespace(
        generation_prompt=lambda: "Implement addition."
    )

    judge = LLMJudge(
        MockProbeEngine(fail=True)
    )

    result = judge.judge(
        task,
        "def add(a,b): return a+b",
    )

    assert result["valid"] is False
    assert result["status"] == "generation_error"
    assert result["generation"] is None


def test_judge_invalid_model_output():

    task = SimpleNamespace(
        generation_prompt=lambda: "Implement addition."
    )

    judge = LLMJudge(
        MockProbeEngine()
    )

    result = judge.judge(
        task,
        "def add(a,b): return a+b",
    )

    assert result["valid"] is False
    assert result["status"] == "invalid_judgment"
    assert result["generation"] is not None


def test_judge_valid_model_output():

    text = json.dumps(VALID_JUDGMENT)

    engine = SimpleNamespace(
        generate=lambda **kwargs: SimpleNamespace(
            text=text,
            to_dict=lambda: {"text": text},
        )
    )

    task = SimpleNamespace(
        generation_prompt=lambda: "Implement addition."
    )

    judge = LLMJudge(engine)

    result = judge.judge(
        task,
        "def add(a,b): return a+b",
    )

    assert result["valid"] is True
    assert result["status"] == "valid_judgment"
    assert result["judgment"] == VALID_JUDGMENT
