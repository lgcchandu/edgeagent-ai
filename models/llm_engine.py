"""Transformer-based language model inference engine."""

import argparse
import json
import platform
import random
import time

from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import psutil
import torch

from transformers import AutoModelForCausalLM, AutoTokenizer

from configs import load_config


@dataclass
class GenerationResult:
    """Structured output from a language model inference call."""

    text: str
    model_name: str
    model_revision: str
    device: str
    dtype: str
    input_tokens: int
    generated_tokens: int
    total_tokens: int
    latency_ms: float
    tokens_per_second: float
    memory_before_mb: float
    memory_after_mb: float
    gpu_peak_allocated_mb: float | None
    reached_token_limit: bool

    def to_dict(self):
        return asdict(self)


def set_random_seed(seed):
    """Initialize random number generators."""

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(requested_device="auto"):
    """Select an available inference device."""

    if requested_device == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")

        return torch.device("cpu")

    device = torch.device(requested_device)

    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable.")

    return device


def resolve_dtype(requested_dtype, device):
    """Select a compatible model precision."""

    if requested_dtype == "auto":
        if device.type == "cuda":
            return torch.float16

        return torch.float32

    supported = {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }

    if requested_dtype not in supported:
        raise ValueError(
            f"Unsupported dtype: {requested_dtype}"
        )

    return supported[requested_dtype]


def process_memory_mb():
    """Return current process resident memory in MiB."""

    process = psutil.Process()

    return process.memory_info().rss / (1024 ** 2)


class LLMEngine:
    """Local transformer-based causal language model engine."""

    def __init__(self, config_path=None):

        self.config = load_config(config_path)

        self.model_config = self.config["model"]
        self.generation_config = self.config["generation"]

        self.seed = int(self.config["project"]["seed"])

        set_random_seed(self.seed)

        self.model_name = self.model_config["name"]

        self.requested_revision = self.model_config.get(
            "revision",
            "main",
        )

        self.device = resolve_device(
            self.model_config.get("device", "auto")
        )

        self.dtype = resolve_dtype(
            self.model_config.get("dtype", "auto"),
            self.device,
        )

        self.max_input_tokens = int(
            self.model_config.get("max_input_tokens", 2048)
        )

        self.tokenizer = None
        self.model = None
        self.model_revision = self.requested_revision
        self.load_time_seconds = None

    def load(self):
        """Download and initialize the pretrained model."""

        if self.model is not None:
            return self

        start = time.perf_counter()

        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_name,
            revision=self.requested_revision,
            trust_remote_code=False,
        )

        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            revision=self.requested_revision,
            torch_dtype=self.dtype,
            trust_remote_code=False,
            low_cpu_mem_usage=True,
        )

        self.model.to(self.device)
        self.model.eval()

        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.model_revision = (
            getattr(self.model.config, "_commit_hash", None)
            or self.requested_revision
        )

        self.load_time_seconds = (
            time.perf_counter() - start
        )

        return self

    def _synchronize(self):
        """Synchronize asynchronous GPU operations."""

        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    def prepare_inputs(self, messages):
        """Apply the model chat template and tokenize input."""

        if self.tokenizer is None:
            raise RuntimeError("Load the model before tokenization.")

        if not isinstance(messages, list) or not messages:
            raise ValueError("Messages must be a nonempty list.")

        for message in messages:

            if not isinstance(message, dict):
                raise ValueError("Each message must be a mapping.")

            if message.get("role") not in {
                "system",
                "user",
                "assistant",
            }:
                raise ValueError("Unsupported message role.")

            if not isinstance(message.get("content"), str):
                raise ValueError("Message content must be text.")

        prompt = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            add_special_tokens=False,
            truncation=False,
        )

        input_tokens = inputs["input_ids"].shape[-1]

        if input_tokens > self.max_input_tokens:
            raise ValueError(
                f"Input contains {input_tokens} tokens; "
                f"configured limit is {self.max_input_tokens}."
            )

        return {
            key: value.to(self.device)
            for key, value in inputs.items()
        }

    def generate(self, messages, max_new_tokens=None):
        """Generate a response and record inference metrics."""

        if self.model is None:
            self.load()

        inputs = self.prepare_inputs(messages)

        input_tokens = int(inputs["input_ids"].shape[-1])

        token_limit = int(
            max_new_tokens
            if max_new_tokens is not None
            else self.generation_config.get(
                "max_new_tokens",
                512,
            )
        )

        if token_limit < 1:
            raise ValueError(
                "max_new_tokens must be greater than zero."
            )

        context_limit = getattr(
            self.model.config,
            "max_position_embeddings",
            None,
        )

        if (
            context_limit is not None
            and input_tokens + token_limit > context_limit
        ):
            raise ValueError(
                "Requested generation exceeds model context limit."
            )

        do_sample = bool(
            self.generation_config.get("do_sample", False)
        )

        generation_kwargs = {
            "max_new_tokens": token_limit,
            "do_sample": do_sample,
            "repetition_penalty": float(
                self.generation_config.get(
                    "repetition_penalty",
                    1.0,
                )
            ),
            "pad_token_id": self.tokenizer.pad_token_id,
            "use_cache": True,
        }

        if do_sample:
            generation_kwargs["temperature"] = float(
                self.generation_config.get("temperature", 0.7)
            )

            generation_kwargs["top_p"] = float(
                self.generation_config.get("top_p", 0.95)
            )

        memory_before = process_memory_mb()

        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)

        self._synchronize()

        start = time.perf_counter()

        with torch.inference_mode():

            output = self.model.generate(
                **inputs,
                **generation_kwargs,
            )

        self._synchronize()

        elapsed_seconds = time.perf_counter() - start

        generated_ids = output[0, input_tokens:]

        generated_tokens = int(generated_ids.shape[-1])

        text = self.tokenizer.decode(
            generated_ids,
            skip_special_tokens=True,
        ).strip()

        memory_after = process_memory_mb()

        gpu_peak = None

        if self.device.type == "cuda":

            gpu_peak = (
                torch.cuda.max_memory_allocated(self.device)
                / (1024 ** 2)
            )

        return GenerationResult(
            text=text,
            model_name=self.model_name,
            model_revision=self.model_revision,
            device=str(self.device),
            dtype=str(self.dtype),
            input_tokens=input_tokens,
            generated_tokens=generated_tokens,
            total_tokens=input_tokens + generated_tokens,
            latency_ms=elapsed_seconds * 1000,
            tokens_per_second=(
                generated_tokens / elapsed_seconds
                if elapsed_seconds > 0
                else 0.0
            ),
            memory_before_mb=memory_before,
            memory_after_mb=memory_after,
            gpu_peak_allocated_mb=gpu_peak,
            reached_token_limit=(
                generated_tokens >= token_limit
            ),
        )

    def get_model_info(self):
        """Return model and execution environment metadata."""

        parameter_count = None
        parameter_memory_mb = None

        if self.model is not None:

            parameter_count = sum(
                parameter.numel()
                for parameter in self.model.parameters()
            )

            parameter_memory_mb = sum(
                parameter.numel() * parameter.element_size()
                for parameter in self.model.parameters()
            ) / (1024 ** 2)

        return {
            "model_name": self.model_name,
            "requested_revision": self.requested_revision,
            "resolved_revision": self.model_revision,
            "device": str(self.device),
            "dtype": str(self.dtype),
            "parameter_count": parameter_count,
            "parameter_memory_mb": parameter_memory_mb,
            "load_time_seconds": self.load_time_seconds,
            "process_memory_mb": process_memory_mb(),
            "python_version": platform.python_version(),
            "torch_version": str(torch.__version__),
            "platform": platform.platform(),
            "cpu_count": psutil.cpu_count(logical=True),
            "system_memory_mb": (
                psutil.virtual_memory().total / (1024 ** 2)
            ),
            "cuda_available": torch.cuda.is_available(),
            "seed": self.seed,
        }


def main():
    """Command-line smoke test using actual model inference."""

    parser = argparse.ArgumentParser(
        description="EdgeAgent AI language model inference"
    )

    parser.add_argument(
        "--config",
        default=None,
    )

    parser.add_argument(
        "--prompt",
        default=(
            "Write a Python function named factorial "
            "that returns the factorial of a nonnegative "
            "integer. Return only Python code."
        ),
    )

    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=256,
    )

    parser.add_argument(
        "--output",
        default="results/llm_smoke_test.json",
    )

    args = parser.parse_args()

    engine = LLMEngine(args.config)

    engine.load()

    messages = [
        {
            "role": "system",
            "content": (
                "You are a precise software engineering "
                "assistant. Produce correct, concise code."
            ),
        },
        {
            "role": "user",
            "content": args.prompt,
        },
    ]

    result = engine.generate(
        messages,
        max_new_tokens=args.max_new_tokens,
    )

    report = {
        "model_information": engine.get_model_info(),
        "prompt": args.prompt,
        "generation": result.to_dict(),
        "correctness_verified": False,
    }

    output_path = Path(args.output)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    print("\nGenerated response:\n")
    print(result.text)

    print("\nInference metrics:\n")

    print(
        json.dumps(
            {
                key: value
                for key, value in result.to_dict().items()
                if key != "text"
            },
            indent=2,
        )
    )

    print(f"\nResults saved to: {output_path}")


if __name__ == "__main__":
    main()
