#!/usr/bin/env python3
"""Continuous local Nemotron transcription for BattleGazer."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import threading
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlencode, urlsplit, urlunsplit

from desktop_control import send_command

DEFAULT_ASR_URL = "ws://127.0.0.1:8081/v1/audio/transcriptions/realtime"


@dataclass(frozen=True)
class SpeechEvent:
    revision: int
    text: str
    gaze: list[float] | None = None
    pointer: list[float] | None = None


class VoiceInput:
    def __init__(self, socket: Path | None = None, url: str | None = None) -> None:
        self.socket = socket
        self.url = url or os.environ.get("BATTLEGAZER_NEMOTRON_URL", DEFAULT_ASR_URL)
        api_key = os.environ.get("NEMO_SPEECH_API_KEY")
        if api_key:
            parts = urlsplit(self.url)
            query = f"{parts.query}&{urlencode({'api_key': api_key})}" if parts.query else urlencode({"api_key": api_key})
            self.url = urlunsplit((parts.scheme, parts.netloc, parts.path, query, parts.fragment))
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._events: list[SpeechEvent] = []
        self._revision = 0
        self._thread: threading.Thread | None = None

    @property
    def revision(self) -> int:
        with self._lock:
            return self._revision

    def events_since(self, revision: int) -> list[SpeechEvent]:
        with self._lock:
            events = [event for event in self._events if event.revision > revision]
            self._events = events
            return list(events)

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        try:
            import websocket
        except ImportError as exc:
            raise RuntimeError("voice input needs the websocket-client package") from exc
        if shutil.which("parec") is None:
            raise RuntimeError("voice input needs parec (PulseAudio/PipeWire) to capture audio")
        self._stop.clear()
        self._thread = threading.Thread(target=self._listen, name="battlegazer-voice", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5)
            self._thread = None

    def _snapshot(self) -> tuple[list[float] | None, list[float] | None]:
        try:
            state = send_command({"command": "state"}, self.socket)
        except (OSError, RuntimeError, ValueError):
            return None, None
        gaze = state.get("gaze")
        pointer = state.get("mouse", state.get("pointer"))
        return (
            gaze if isinstance(gaze, list) and len(gaze) == 2 else None,
            pointer if isinstance(pointer, list) and len(pointer) == 2 else None,
        )

    def _finalize(self, text: object) -> None:
        if not isinstance(text, str) or not text.strip():
            return
        gaze, pointer = self._snapshot()
        with self._lock:
            self._revision += 1
            self._events.append(SpeechEvent(self._revision, text.strip(), gaze, pointer))

    def _listen(self) -> None:
        import websocket

        connection = None
        recorder: subprocess.Popen[bytes] | None = None
        sender: threading.Thread | None = None
        try:
            connection = websocket.WebSocket(enable_multithread=True)
            connection.connect(self.url, timeout=5)
            connection.settimeout(0.5)
            while not self._stop.is_set():
                try:
                    payload = connection.recv()
                except websocket.WebSocketTimeoutException:
                    continue
                if not isinstance(payload, str):
                    continue
                event = json.loads(payload)
                event_type = event.get("type")
                if event_type == "session.created":
                    connection.send(json.dumps({"type": "session.update", "session": {
                        "sample_rate": 16000, "automatic_punctuation": True,
                    }}))
                elif event_type == "session.updated" and recorder is None:
                    command = ["parec", "--raw", "--format=s16le", "--channels=1", "--rate=16000"]
                    device = os.environ.get("BATTLEGAZER_AUDIO_DEVICE")
                    if device:
                        command.append(f"--device={device}")
                    recorder = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
                    sender = threading.Thread(
                        target=self._send_audio, args=(recorder, connection, websocket),
                        name="battlegazer-microphone", daemon=True,
                    )
                    sender.start()
                elif event_type == "conversation.item.input_audio_transcription.completed":
                    self._finalize(event.get("transcript"))
                elif event_type == "error":
                    details = event.get("error", {})
                    raise RuntimeError(details.get("message", "Nemotron ASR reported an error"))
        except Exception as exc:
            if not self._stop.is_set():
                print(f"Voice input stopped: {exc}", file=sys.stderr, flush=True)
        finally:
            self._stop.set()
            if recorder is not None and recorder.poll() is None:
                recorder.terminate()
                try:
                    recorder.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    recorder.kill()
            if sender is not None:
                sender.join(timeout=2)
            if connection is not None:
                try:
                    connection.close()
                except OSError:
                    pass

    def _send_audio(self, recorder: subprocess.Popen[bytes], connection: object, websocket: object) -> None:
        try:
            assert recorder.stdout is not None
            while not self._stop.is_set():
                chunk = recorder.stdout.read(3200)
                if not chunk:
                    if not self._stop.is_set():
                        code = recorder.poll()
                        print(f"Voice microphone stopped (exit status {code}).", file=sys.stderr, flush=True)
                        self._stop.set()
                    break
                connection.send(chunk, opcode=websocket.ABNF.OPCODE_BINARY)
        except Exception as exc:
            if not self._stop.is_set():
                print(f"Voice microphone stopped: {exc}", file=sys.stderr, flush=True)
                self._stop.set()
