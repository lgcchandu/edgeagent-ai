"""Restricted Docker-based execution of generated Python."""

import math
import re
import shutil
import subprocess
import threading
import time

from dataclasses import asdict, dataclass
from uuid import uuid4


@dataclass
class ExecutionResult:

    status: str
    return_code: int | None
    stdout: str
    stderr: str
    duration_ms: float
    timed_out: bool
    output_truncated: bool

    def to_dict(self):
        return asdict(self)


class DockerExecutor:
    """Execute untrusted code without a host execution fallback."""

    def __init__(
        self,
        image="edgeagent-sandbox:0.1",
        timeout_seconds=10,
        memory_limit_mb=256,
        cpu_limit=1.0,
        max_processes=32,
        max_output_bytes=16384,
    ):

        if not re.fullmatch(
            r"[a-zA-Z0-9][a-zA-Z0-9._:/-]*",
            image,
        ):
            raise ValueError("Invalid Docker image name.")

        if not 0 < timeout_seconds <= 60:
            raise ValueError("Invalid execution timeout.")

        if not 32 <= memory_limit_mb <= 1024:
            raise ValueError("Invalid memory limit.")

        if not math.isfinite(cpu_limit):
            raise ValueError("Invalid CPU limit.")

        if not 0 < cpu_limit <= 2:
            raise ValueError("Invalid CPU limit.")

        if not 1 <= max_processes <= 128:
            raise ValueError("Invalid process limit.")

        if not 1 <= max_output_bytes <= 65536:
            raise ValueError("Invalid output limit.")

        self.image = image
        self.timeout_seconds = timeout_seconds
        self.memory_limit_mb = memory_limit_mb
        self.cpu_limit = cpu_limit
        self.max_processes = max_processes
        self.max_output_bytes = max_output_bytes

    @classmethod
    def from_config(cls, config):

        settings = config["execution"]

        if settings.get("backend") != "docker":
            raise ValueError("Only Docker is supported.")

        if settings.get("allow_host_execution") is not False:
            raise ValueError("Host execution must be disabled.")

        if settings.get("network_enabled") is not False:
            raise ValueError("Container networking must be disabled.")

        if settings.get("read_only_filesystem") is not True:
            raise ValueError("Read-only filesystem is required.")

        return cls(
            image=settings["image"],
            timeout_seconds=settings["timeout_seconds"],
            memory_limit_mb=settings["memory_limit_mb"],
            cpu_limit=settings["cpu_limit"],
            max_processes=settings["max_processes"],
            max_output_bytes=settings["max_output_bytes"],
        )

    def available(self):

        if shutil.which("docker") is None:
            return False

        try:

            result = subprocess.run(
                [
                    "docker",
                    "image",
                    "inspect",
                    self.image,
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=10,
                check=False,
            )

            return result.returncode == 0

        except (OSError, subprocess.TimeoutExpired):

            return False

    def build_command(self, container_name):

        return [
            "docker",
            "run",
            "--rm",
            "--interactive",
            "--pull=never",
            "--name", container_name,
            "--network=none",
            "--read-only",
            "--cap-drop=ALL",
            "--security-opt=no-new-privileges:true",
            "--user=10001:10001",
            f"--memory={self.memory_limit_mb}m",
            f"--memory-swap={self.memory_limit_mb}m",
            f"--cpus={self.cpu_limit}",
            f"--pids-limit={self.max_processes}",
            "--ulimit", "nofile=64:64",
            "--ulimit", "core=0:0",
            "--tmpfs",
            "/tmp:rw,noexec,nosuid,nodev,size=16m",
            "--workdir=/tmp",
            self.image,
        ]

    def _remove_container(self, container_name):

        try:

            subprocess.run(
                [
                    "docker",
                    "rm",
                    "-f",
                    container_name,
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=10,
                check=False,
            )

        except (OSError, subprocess.TimeoutExpired):

            pass

    def execute(self, code):

        if not isinstance(code, str):
            raise TypeError("Code must be text.")

        payload = code.encode("utf-8")

        if not payload or len(payload) > 65536:
            raise ValueError("Invalid code size.")

        start = time.perf_counter()

        def result(
            status,
            return_code=None,
            stdout="",
            stderr="",
            timed_out=False,
            truncated=False,
        ):

            return ExecutionResult(
                status=status,
                return_code=return_code,
                stdout=stdout,
                stderr=stderr,
                duration_ms=(
                    time.perf_counter() - start
                ) * 1000,
                timed_out=timed_out,
                output_truncated=truncated,
            )

        if not self.available():

            return result(
                "unavailable",
                stderr="Docker or sandbox image unavailable.",
            )

        container_name = (
            "edgeagent-" + uuid4().hex
        )

        process = None
        threads = []

        buffers = {
            "stdout": bytearray(),
            "stderr": bytearray(),
        }

        overflow = threading.Event()
        lock = threading.Lock()
        deadline = (
            time.monotonic() + self.timeout_seconds
        )

        def drain(stream, name):

            try:

                while True:

                    chunk = stream.read(4096)

                    if not chunk:
                        break

                    with lock:

                        used = sum(
                            len(value)
                            for value in buffers.values()
                        )

                        remaining = max(
                            0,
                            self.max_output_bytes - used,
                        )

                        buffers[name].extend(
                            chunk[:remaining]
                        )

                        if len(chunk) > remaining:
                            overflow.set()

            except (OSError, ValueError):

                pass

        def send_input():

            try:

                process.stdin.write(payload)
                process.stdin.close()

            except (OSError, ValueError):

                pass

        timed_out = False
        status = "execution_error"
        return_code = None

        try:

            process = subprocess.Popen(
                self.build_command(container_name),
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                shell=False,
            )

            threads = [
                threading.Thread(
                    target=drain,
                    args=(process.stdout, "stdout"),
                    daemon=True,
                ),
                threading.Thread(
                    target=drain,
                    args=(process.stderr, "stderr"),
                    daemon=True,
                ),
                threading.Thread(
                    target=send_input,
                    daemon=True,
                ),
            ]

            for thread in threads:
                thread.start()

            while process.poll() is None:

                if overflow.is_set():
                    status = "output_limit"
                    break

                if time.monotonic() >= deadline:

                    timed_out = True
                    status = "timeout"
                    break

                time.sleep(0.02)

            else:

                return_code = process.returncode

                if return_code == 0:
                    status = "completed"

                elif return_code == 125:
                    status = "infrastructure_error"

                else:
                    status = "execution_error"

        except OSError as error:

            return result(
                "infrastructure_error",
                stderr=str(error)[:500],
            )

        finally:

            self._remove_container(container_name)

            if process is not None:

                if process.poll() is None:
                    process.kill()

                try:
                    process.wait(timeout=5)

                except subprocess.TimeoutExpired:
                    pass

            for thread in threads:
                thread.join(timeout=2)

        if overflow.is_set() and not timed_out:
            status = "output_limit"

        return result(
            status=status,
            return_code=return_code,
            stdout=buffers["stdout"].decode(
                "utf-8",
                errors="replace",
            ),
            stderr=buffers["stderr"].decode(
                "utf-8",
                errors="replace",
            ),
            timed_out=timed_out,
            truncated=overflow.is_set(),
        )
