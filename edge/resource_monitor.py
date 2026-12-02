"""Sample process memory during inference experiments."""

import threading
import time

import psutil


class ResourceMonitor:

    def __init__(self, interval_seconds=0.02):

        if interval_seconds <= 0:

            raise ValueError(
                "Sampling interval must be positive."
            )

        self.interval_seconds = interval_seconds

        self.process = psutil.Process()

        self._stop = threading.Event()

        self._thread = None

        self._samples = []

        self._start = None

        self._end = None

    def memory_mb(self):

        return (
            self.process.memory_info().rss
            / (1024 ** 2)
        )

    def _sample(self):

        while not self._stop.is_set():

            self._samples.append(
                self.memory_mb()
            )

            self._stop.wait(
                self.interval_seconds
            )

    def __enter__(self):

        if self._thread is not None:

            raise RuntimeError(
                "Monitor cannot be reused."
            )

        self._start = time.perf_counter()

        self._samples = [
            self.memory_mb()
        ]

        self._thread = threading.Thread(
            target=self._sample,
            daemon=True,
        )

        self._thread.start()

        return self

    def __exit__(
        self,
        exc_type,
        exc_value,
        traceback,
    ):

        self._stop.set()

        self._thread.join()

        self._samples.append(
            self.memory_mb()
        )

        self._end = time.perf_counter()

        return False

    def summary(self):

        if self._end is None:

            raise RuntimeError(
                "Monitoring has not completed."
            )

        baseline = self._samples[0]

        peak = max(self._samples)

        return {
            "baseline_rss_mb": baseline,
            "peak_rss_mb": peak,
            "final_rss_mb": self._samples[-1],
            "peak_increase_mb": max(
                0.0,
                peak - baseline,
            ),
            "memory_samples": len(
                self._samples
            ),
            "sampling_interval_seconds": (
                self.interval_seconds
            ),
            "elapsed_seconds": (
                self._end - self._start
            ),
        }
