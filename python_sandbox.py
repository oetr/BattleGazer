"""Supervise one disposable BattleGazer Python process, outside the Qt thread."""

from __future__ import annotations

from collections.abc import Callable
import json
import os
from pathlib import Path
import select
import signal
import socket
import subprocess
import sys
import sysconfig
from threading import Event
import time

from desktop_control import INPUT_TOOLS, dispatch_action, input_delay, record_capture


MAX_SOURCE = 32768
MAX_OUTPUT = 16384
MAX_REQUEST = 32768
MAX_PYTHON_KEYS = 8
MAX_SECONDS = 25  # The enclosing desktop request expires at 29 seconds.
DEFAULT_SECONDS = 10
CAPTURE_TOOLS = {"screenshot_gaze", "screenshot_pointer", "screenshot_monitor"}
OBSERVATION_TOOLS = {"desktop_state", "draw_overlay", "clear_overlays"} | CAPTURE_TOOLS


def validate_script(code: object, timeout: object) -> None:
    if not isinstance(code, str) or not code.strip() or len(code.encode()) > MAX_SOURCE:
        raise ValueError(f"code must be nonempty Python source up to {MAX_SOURCE} bytes")
    if type(timeout) is not int or not 1 <= timeout <= MAX_SECONDS:
        raise ValueError(f"timeout must be an integer from 1 to {MAX_SECONDS} seconds")


def _command(seconds: int) -> list[str]:
    stdlib = Path(sysconfig.get_path("stdlib"))
    packages = Path(sysconfig.get_path("platlib"))
    multiarch = sysconfig.get_config_var("MULTIARCH")
    libraries = Path("/usr/lib") / multiarch
    if not libraries.is_dir():
        raise RuntimeError(f"Sandbox needs a Linux multiarch runtime at {libraries}")
    command = ["/usr/bin/bwrap", "--die-with-parent", "--unshare-all", "--unshare-user",
               "--cap-drop", "ALL", "--chdir", "/", "--dev-bind", "/dev/urandom", "/dev/urandom",
               "--ro-bind", str(libraries), str(libraries), "--symlink", "usr/lib", "/lib",
               "--ro-bind-try", "/usr/lib64", "/lib64",
               "--ro-bind", str(Path(sys.executable).resolve()), "/runtime/bin/python3",
               "--ro-bind", str(stdlib), f"/runtime/lib/{stdlib.name}",
               "--ro-bind", str(Path(__file__).with_name("sandbox_api.py").resolve()), "/worker.py"]
    for lib in (Path(sys.base_prefix) / "lib").glob("libpython*.so*"):
        command.extend(["--ro-bind", str(lib), f"/runtime/lib/{lib.name}"])
    for name in ("numpy", "cv2", "numpy.libs", "opencv_python.libs", "opencv_contrib_python.libs",
                 "opencv_python_headless.libs", "opencv_contrib_python_headless.libs"):
        if (packages / name).is_dir():
            command.extend(["--ro-bind", str(packages / name), f"/packages/{name}"])
    return [*command, "--remount-ro", "/", "/runtime/bin/python3", "-ISBu", "/worker.py", str(seconds)]


class SandboxJob:
    def __init__(self, code: str, timeout: int = DEFAULT_SECONDS) -> None:
        validate_script(code, timeout)
        self.code = code
        self.timeout = timeout
        self.deadline = time.monotonic() + timeout
        self.cancelled = Event()
        self.captures = {}
        self.capture_id = 0
        self.screenshot_pixels = 0

    def check(self) -> None:
        if self.cancelled.is_set():
            raise InterruptedError("Python stopped")
        if time.monotonic() >= self.deadline:
            raise TimeoutError("Python timed out")

    def register_frame(self, result: dict) -> dict:
        self.capture_id += 1
        capture = record_capture(result, self.captures, self.capture_id)
        if capture.get("ok"):
            self.screenshot_pixels += capture["width"] * capture["height"]
        return capture

    def with_capture_cost(self, result: dict) -> dict:
        return {**result, "screenshot_pixels": self.screenshot_pixels} if self.screenshot_pixels else result

    def run_desktop(self, send: Callable[[dict], dict], allow_input: bool) -> dict:
        next_frame = 0.0

        def dispatch(name: str, arguments: dict) -> dict:
            nonlocal next_frame
            if name not in OBSERVATION_TOOLS and not (allow_input and name in INPUT_TOOLS):
                return {"ok": False, "error": "Tool not permitted in this Python sandbox"}
            # One key chord is an atomic GUI operation, unlike chunked typing.
            if (name == "press_keys" and isinstance(arguments.get("keys"), list)
                    and len(arguments["keys"]) > MAX_PYTHON_KEYS):
                return {"ok": False, "error": f"A Python key chord can contain at most {MAX_PYTHON_KEYS} keys"}
            if name in CAPTURE_TOOLS:
                self.cancelled.wait(next_frame - time.monotonic())
                self.check()
                next_frame = time.monotonic() + 1 / 60
            result = dispatch_action(name, arguments, send, self.captures)
            # Synchronous senders have no GUI bridge to register the frame.
            if name in CAPTURE_TOOLS and result.get("ok") and "capture_id" not in result:
                return self.register_frame(result)
            delay = input_delay(name, arguments)
            if result.get("ok") and delay:
                self.cancelled.wait(min(delay, self.deadline - time.monotonic()))
                self.check()
            return result

        return self.with_capture_cost(self.run(dispatch))

    def run(self, dispatch: Callable[[str, dict], dict]) -> dict:
        output = bytearray()
        try:
            self.check()
            channel, child = socket.socketpair()
            with channel, child:
                process = subprocess.Popen(
                    _command(self.timeout), stdin=child, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                    start_new_session=True, env={"LC_ALL": "C.UTF-8", "OPENBLAS_NUM_THREADS": "1",
                                                 "OPENCV_FOR_THREADS_NUM": "1", "OMP_NUM_THREADS": "1"},
                )
                child.close()
                try:
                    status = self._communicate(process, channel, output, dispatch)
                finally:
                    if process.returncode is None:
                        try:
                            os.killpg(process.pid, signal.SIGKILL)
                        except ProcessLookupError:
                            pass
                    process.wait()
                    process.stdout.close()
            result = {"ok": status == 0}
            if status:
                result["error"] = f"Isolated Python exited with status {status}"
        except InterruptedError:
            result = {"ok": False, "cancelled": True}
        except Exception as exc:
            result = {"ok": False, "error": str(exc)[:512]}
        return {**result, "output": output[:MAX_OUTPUT].decode(errors="replace")}

    def _communicate(self, process, channel: socket.socket, output: bytearray, dispatch: Callable) -> int:
        # Neither an unread frame nor a partial request may block Stop or the deadline.
        channel.setblocking(False)
        pending = memoryview(json.dumps(self.code, ensure_ascii=False).encode() + b"\n")
        request = bytearray()
        readers = [process.stdout, channel]
        while readers:
            self.check()
            readable, writable, _ = select.select(readers, [channel] if pending else [], [], 0.02)
            if process.stdout in readable:
                chunk = os.read(process.stdout.fileno(), 8192)
                if not chunk:
                    readers.remove(process.stdout)
                output.extend(chunk)
                if len(output) > MAX_OUTPUT:
                    raise ValueError("Python output limit exceeded")
            if writable:
                try:
                    pending = pending[channel.send(pending):]
                except BrokenPipeError:
                    pending = memoryview(b"")
            if channel in readable:
                try:
                    chunk = channel.recv(MAX_REQUEST + 1)
                except ConnectionResetError:
                    chunk = b""
                if not chunk:
                    readers.remove(channel)
                    pending = memoryview(b"")
                    continue
                request.extend(chunk)
                if pending or len(request) > MAX_REQUEST:
                    raise ValueError("Invalid or oversized Python request")
                if b"\n" in request:
                    message = json.loads(request)
                    request.clear()
                    if (not isinstance(message, dict) or not isinstance(message.get("name"), str)
                            or not isinstance(message.get("arguments"), dict)):
                        raise ValueError("Invalid Python request")
                    self.check()
                    result = dispatch(message["name"], message["arguments"])
                    pixels = result.pop("pixels", b"")
                    pending = memoryview(json.dumps(result).encode() + b"\n" + pixels)
        while process.poll() is None:
            self.check()
            self.cancelled.wait(0.01)
        return process.returncode
