from __future__ import annotations

import multiprocessing
from pathlib import Path
from typing import Callable
import urllib.error
import urllib.request

from desktop_control import send_command


class AgentStopped(Exception):
    pass


class AgentControl:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.generation = self.state().get("generation")

    def state(self) -> dict[str, object]:
        try:
            state = send_command({"command": "agent_state"}, self.path, timeout=0.5)
            if state.get("ok"):
                return state
        except (OSError, RuntimeError, ValueError):
            pass
        return {"stopped": True, "generation": None}

    def check(self) -> dict[str, object]:
        state = self.state()
        if state.get("stopped", True) or state.get("generation") != self.generation:
            raise AgentStopped()
        return state

    def send(self, request: dict[str, object]) -> dict[str, object]:
        return send_command({**request, "generation": self.generation}, self.path)


def _read_url(connection: object, request: urllib.request.Request | str, timeout: float) -> None:
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            result = (True, response.read())
    except urllib.error.HTTPError as exc:
        result = (False, f"HTTP {exc.code}: {exc.read().decode('utf-8', errors='replace') or exc.reason}")
    except Exception as exc:
        result = (False, str(exc))
    with connection:
        connection.send(result)


class ModelRequests:
    def __init__(self, check: Callable[[], None] | None = None) -> None:
        self.check = check

    def read(self, request: urllib.request.Request | str, timeout: float) -> bytes:
        if self.check is None:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return response.read()
        self.check()
        context = multiprocessing.get_context("spawn")
        receiver, sender = context.Pipe(duplex=False)
        process = context.Process(target=_read_url, args=(sender, request, timeout), daemon=True)
        with receiver, sender:
            process.start()
            sender.close()
            try:
                while not receiver.poll(0.05):
                    self.check()
                self.check()
                ok, result = receiver.recv()
                if not ok:
                    raise urllib.error.URLError(result)
                return result
            except EOFError as exc:
                raise urllib.error.URLError("Model connection closed") from exc
            finally:
                if process.is_alive():
                    process.kill()
                process.join()
                process.close()
