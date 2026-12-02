"""Unit tests for Edge AI resource instrumentation."""

import hashlib
import time

import pytest

from edge.gguf_engine import (
    GGUFEngine,
    file_sha256,
)

from edge.resource_monitor import (
    ResourceMonitor,
)


def test_resource_monitor():

    with ResourceMonitor(
        interval_seconds=0.005
    ) as monitor:

        data = bytearray(
            1024 * 1024
        )

        time.sleep(0.02)

        assert len(data) == (
            1024 * 1024
        )

    result = monitor.summary()

    assert result["peak_rss_mb"] > 0

    assert result["peak_increase_mb"] >= 0

    assert result["memory_samples"] >= 2

    assert result["elapsed_seconds"] > 0


def test_invalid_sampling_interval():

    with pytest.raises(ValueError):

        ResourceMonitor(
            interval_seconds=0
        )


def test_monitor_summary_before_completion():

    monitor = ResourceMonitor()

    with pytest.raises(RuntimeError):

        monitor.summary()


def test_monitor_reuse_rejected():

    monitor = ResourceMonitor()

    with monitor:
        pass

    with pytest.raises(RuntimeError):

        with monitor:
            pass


def test_file_hash(tmp_path):

    path = tmp_path / "sample.gguf"

    content = b"test model fixture"

    path.write_bytes(content)

    assert file_sha256(path) == (
        hashlib.sha256(
            content
        ).hexdigest()
    )


def test_missing_model_file(tmp_path):

    with pytest.raises(FileNotFoundError):

        GGUFEngine(
            tmp_path / "missing.gguf"
        )


def test_invalid_context_length(tmp_path):

    path = tmp_path / "sample.gguf"

    path.write_bytes(b"fixture")

    with pytest.raises(ValueError):

        GGUFEngine(
            path,
            context_length=32,
        )


def test_invalid_thread_count(tmp_path):

    path = tmp_path / "sample.gguf"

    path.write_bytes(b"fixture")

    with pytest.raises(ValueError):

        GGUFEngine(
            path,
            threads=0,
        )


def test_engine_initialization(tmp_path):

    path = tmp_path / "sample.gguf"

    path.write_bytes(b"fixture")

    engine = GGUFEngine(
        path,
        context_length=2048,
        threads=4,
    )

    assert engine.model is None

    assert engine.threads == 4

    assert engine.context_length == 2048

    engine.close()
