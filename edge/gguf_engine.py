"""CPU-based GGUF model inference with resource measurements."""

import hashlib
import time

from pathlib import Path

from edge.resource_monitor import (
    ResourceMonitor,
)


def file_sha256(path):

    digest = hashlib.sha256()

    with Path(path).open("rb") as source:

        while True:

            block = source.read(
                1024 * 1024
            )

            if not block:
                break

            digest.update(block)

    return digest.hexdigest()


class GGUFEngine:

    def __init__(
        self,
        model_path,
        context_length=2048,
        threads=4,
        seed=42,
    ):

        self.model_path = Path(
            model_path
        ).resolve()

        if not self.model_path.is_file():

            raise FileNotFoundError(
                self.model_path
            )

        if context_length < 256:

            raise ValueError(
                "Context length is too small."
            )

        if threads < 1:

            raise ValueError(
                "Thread count must be positive."
            )

        self.context_length = context_length

        self.threads = threads

        self.seed = seed

        self.model = None

        self.load_metrics = None

    def load(self):

        if self.model is not None:
            return

        from llama_cpp import Llama

        with ResourceMonitor() as monitor:

            self.model = Llama(
                model_path=str(
                    self.model_path
                ),
                n_ctx=self.context_length,
                n_threads=self.threads,
                n_gpu_layers=0,
                seed=self.seed,
                verbose=False,
                chat_format="chatml",
            )

        self.load_metrics = (
            monitor.summary()
        )

    def generate(
        self,
        messages,
        max_new_tokens=256,
        temperature=0.0,
    ):

        if max_new_tokens < 1:

            raise ValueError(
                "Output token limit must be positive."
            )

        self.load()

        self.model.reset()

        start = time.perf_counter()

        with ResourceMonitor() as monitor:

            response = (
                self.model.create_chat_completion(
                    messages=messages,
                    max_tokens=max_new_tokens,
                    temperature=temperature,
                    seed=self.seed,
                    stream=False,
                )
            )

        latency_seconds = (
            time.perf_counter() - start
        )

        usage = response.get(
            "usage",
            {},
        )

        output_tokens = usage.get(
            "completion_tokens"
        )

        return {
            "text": response["choices"][0][
                "message"
            ]["content"] or "",
            "finish_reason": response[
                "choices"
            ][0].get("finish_reason"),
            "input_tokens": usage.get(
                "prompt_tokens"
            ),
            "generated_tokens": output_tokens,
            "total_tokens": usage.get(
                "total_tokens"
            ),
            "latency_ms": (
                latency_seconds * 1000
            ),
            "end_to_end_tokens_per_second": (
                output_tokens / latency_seconds
                if output_tokens is not None
                and latency_seconds > 0
                else None
            ),
            "memory": monitor.summary(),
        }

    def get_model_info(self):

        import llama_cpp

        return {
            "backend": "llama_cpp",
            "backend_version": getattr(
                llama_cpp,
                "__version__",
                "unknown",
            ),
            "model_path": str(
                self.model_path
            ),
            "model_sha256": file_sha256(
                self.model_path
            ),
            "model_file_bytes": (
                self.model_path.stat().st_size
            ),
            "model_file_mb": (
                self.model_path.stat().st_size
                / 1_000_000
            ),
            "context_length": self.context_length,
            "threads": self.threads,
            "gpu_layers": 0,
            "seed": self.seed,
            "load_metrics": self.load_metrics,
        }

    def close(self):

        if self.model is not None:

            self.model.close()

            self.model = None
