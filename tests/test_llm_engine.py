"""Unit tests for language model inference utilities."""

import pytest
import torch

from configs import load_config

from models.llm_engine import (
    GenerationResult,
    LLMEngine,
    process_memory_mb,
    resolve_device,
    resolve_dtype,
    set_random_seed,
)


def test_configuration_loading():

    config = load_config()

    assert config["project"]["name"] == "edgeagent-ai"
    assert config["project"]["seed"] == 42
    assert "model" in config
    assert "generation" in config


def test_missing_configuration():

    with pytest.raises(FileNotFoundError):

        load_config("missing-config.yaml")


def test_cpu_device_resolution():

    device = resolve_device("cpu")

    assert device.type == "cpu"


def test_cpu_default_dtype():

    dtype = resolve_dtype(
        "auto",
        torch.device("cpu"),
    )

    assert dtype == torch.float32


def test_invalid_dtype():

    with pytest.raises(ValueError):

        resolve_dtype(
            "invalid",
            torch.device("cpu"),
        )


def test_random_seed_reproducibility():

    set_random_seed(42)

    first = torch.rand(5)

    set_random_seed(42)

    second = torch.rand(5)

    assert torch.equal(first, second)


def test_process_memory():

    assert process_memory_mb() > 0


def test_engine_initialization():

    engine = LLMEngine()

    assert engine.model is None
    assert engine.tokenizer is None
    assert engine.seed == 42
    assert engine.max_input_tokens > 0


def test_model_metadata_before_loading():

    engine = LLMEngine()

    info = engine.get_model_info()

    assert info["parameter_count"] is None
    assert info["model_name"] == engine.model_name
    assert "torch_version" in info


def test_generation_result_serialization():

    result = GenerationResult(
        text="def example(): return 1",
        model_name="test-model",
        model_revision="test-revision",
        device="cpu",
        dtype="torch.float32",
        input_tokens=20,
        generated_tokens=10,
        total_tokens=30,
        latency_ms=1000.0,
        tokens_per_second=10.0,
        memory_before_mb=100.0,
        memory_after_mb=105.0,
        gpu_peak_allocated_mb=None,
        reached_token_limit=False,
    )

    data = result.to_dict()

    assert data["generated_tokens"] == 10
    assert data["total_tokens"] == 30
    assert data["device"] == "cpu"


def test_tokenization_requires_loaded_model():

    engine = LLMEngine()

    with pytest.raises(RuntimeError):

        engine.prepare_inputs(
            [
                {
                    "role": "user",
                    "content": "Write Python code.",
                }
            ]
        )
