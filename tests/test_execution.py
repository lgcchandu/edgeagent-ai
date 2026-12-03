"""Tests for execution isolation and correctness evaluation."""

import pytest

from configs import load_config
from evaluation.evaluate_correctness import (
    summarize_correctness,
)
from tools.code_executor import (
    DockerExecutor,
    ExecutionResult,
)
from tools.test_runner import TestRunner as Runner


def test_execution_configuration():

    executor = DockerExecutor.from_config(
        load_config()
    )

    assert executor.memory_limit_mb == 256
    assert executor.timeout_seconds == 10
    assert executor.max_processes == 32


def test_docker_security_flags():

    executor = DockerExecutor()

    command = executor.build_command("test-container")

    assert "--network=none" in command
    assert "--read-only" in command
    assert "--cap-drop=ALL" in command
    assert "--user=10001:10001" in command
    assert "--pull=never" in command
    assert "--security-opt=no-new-privileges:true" in command
    assert "--privileged" not in command
    assert "--volume" not in command
    assert "-v" not in command


def test_host_execution_rejected():

    config = load_config()

    config["execution"]["allow_host_execution"] = True

    with pytest.raises(ValueError):

        DockerExecutor.from_config(config)


def test_network_access_rejected():

    config = load_config()

    config["execution"]["network_enabled"] = True

    with pytest.raises(ValueError):

        DockerExecutor.from_config(config)


def test_invalid_resource_limits():

    with pytest.raises(ValueError):

        DockerExecutor(memory_limit_mb=0)


def test_unavailable_docker(monkeypatch):

    executor = DockerExecutor()

    monkeypatch.setattr(
        executor,
        "available",
        lambda: False,
    )

    result = executor.execute("print(1)")

    assert result.status == "unavailable"
    assert result.return_code is None


def test_invalid_assertion():

    with pytest.raises(ValueError):

        Runner.validate_test("print(1)")


def test_valid_assertion():

    Runner.validate_test("assert add(1, 2) == 3")


def test_correctness_aggregation(monkeypatch):

    executor = DockerExecutor()

    simulated_outputs = iter([
        '{"result": 3}',
        '{"result": 0}',
    ])

    def simulated_execution(code):

        return ExecutionResult(
            status="completed",
            return_code=0,
            stdout=next(simulated_outputs),
            stderr="",
            duration_ms=10.0,
            timed_out=False,
            output_truncated=False,
        )

    monkeypatch.setattr(
        executor,
        "execute",
        simulated_execution,
    )

    runner = Runner(executor)

    result = runner.run(
        "def add(a, b): return a + b",
        [
            "assert add(1, 2) == 3",
            "assert add(0, 0) == 0",
        ],
    )

    assert result.total_tests == 2
    assert result.passed_tests == 2
    assert result.failed_tests == 0
    assert result.evaluation_complete is True
    assert result.task_success is True
    assert result.test_pass_rate == 1.0


def test_infrastructure_failure(monkeypatch):

    executor = DockerExecutor()

    monkeypatch.setattr(
        executor,
        "available",
        lambda: False,
    )

    runner = Runner(executor)

    result = runner.run(
        "def add(a, b): return a + b",
        ["assert add(1, 2) == 3"],
    )

    assert not result.evaluation_complete
    assert result.task_success is None
    assert result.test_pass_rate is None


def test_pass_at_one_summary():

    records = [
        {
            "evaluation_complete": True,
            "task_success": True,
            "test_pass_rate": 1.0,
        },
        {
            "evaluation_complete": True,
            "task_success": False,
            "test_pass_rate": 0.5,
        },
    ]

    summary = summarize_correctness(records)

    assert summary["pass_at_1"] == 0.5
    assert summary["mean_task_test_pass_rate"] == 0.75


def test_incomplete_summary():

    records = [
        {
            "evaluation_complete": False,
            "task_success": None,
            "test_pass_rate": None,
        },
    ]

    summary = summarize_correctness(records)

    assert summary["pass_at_1"] is None


@pytest.fixture
def docker_executor():

    executor = DockerExecutor(
        timeout_seconds=5,
    )

    if not executor.available():

        pytest.skip(
            "Docker sandbox image unavailable."
        )

    return executor


def test_docker_success(docker_executor):

    result = docker_executor.execute(
        "print(2 + 3)"
    )

    assert result.status == "completed"
    assert result.stdout.strip() == "5"


def test_docker_assertion_failure(docker_executor):

    result = docker_executor.execute(
        "assert 1 == 2"
    )

    assert result.status == "execution_error"


def test_docker_non_root(docker_executor):

    result = docker_executor.execute(
        "import os\n"
        "assert os.getuid() != 0"
    )

    assert result.status == "completed"


def test_docker_read_only_filesystem(docker_executor):

    result = docker_executor.execute(
        "from pathlib import Path\n"
        "Path('/forbidden.txt').write_text('test')"
    )

    assert result.status == "execution_error"


def test_docker_timeout(docker_executor):

    result = docker_executor.execute(
        "while True:\n"
        "    pass"
    )

    assert result.timed_out
    assert result.status == "timeout"


def test_docker_output_limit(docker_executor):

    result = docker_executor.execute(
        "print('x' * 100000)"
    )

    assert result.output_truncated
    assert result.status == "output_limit"
    assert len(result.stdout.encode()) <= 16384


def test_docker_functional_correctness(docker_executor):

    runner = Runner(docker_executor)

    result = runner.run(
        "def square(n): return n * n",
        [
            "assert square(3) == 9",
            "assert square(0) == 0",
            "assert square(-2) == 4",
        ],
    )

    assert result.evaluation_complete
    assert result.task_success is True
    assert result.passed_tests == 3
