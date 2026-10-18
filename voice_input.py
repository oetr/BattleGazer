#!/usr/bin/env python3
"""Continuous local Nemotron transcription for BattleGazer."""

from __future__ import annotations

import json
import os
import shutil
import struct
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlencode, urlsplit, urlunsplit

from desktop_control import send_command

DEFAULT_ASR_URL = "ws://127.0.0.1:8081/v1/audio/transcriptions/realtime"
VOICE_RMS_THRESHOLD = 500
VOICE_SILENCE_BYTES = 16000 * 2 * 12 // 10


@dataclass(frozen=True)
class SpeechEvent:
    revision: int
    text: str
    gaze: dict[str, int] | None = None
    pointer: dict[str, int] | None = None


class VoiceInput:
    def __init__(self, socket: Path | None = None, url: str | None = None,
                 debug: bool = False) -> None:
        self.debug = debug
        self.socket = socket
        self.audio_device: str | None = os.environ.get("BATTLEGAZER_AUDIO_DEVICE")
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

    def _log(self, message: str, always: bool = False) -> None:
        if self.debug or always:
            print(f"[voice {time.strftime('%H:%M:%S')}] {message}", file=sys.stderr, flush=True)

    def debug_log(self, message: str) -> None:
        self._log(message)

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            self._log("listener thread is already running")
            return
        try:
            import websocket
        except ImportError as exc:
            raise RuntimeError("voice input needs the websocket-client package") from exc
        if shutil.which("parec") is None:
            raise RuntimeError("voice input needs parec (PulseAudio/PipeWire) to capture audio")
        audio_device = self.audio_device
        if not audio_device and shutil.which("pactl"):
            try:
                source = subprocess.run(
                    ["pactl", "get-default-source"], capture_output=True, text=True,
                    timeout=3, check=True,
                ).stdout.strip()
                audio_device = source or None
            except (OSError, subprocess.SubprocessError):
                pass
        self.audio_device = audio_device
        self._log(f"starting; ASR endpoint={self._display_url()}, audio source={audio_device or 'system default'}")
        self._log(f"capture command: parec --raw --format=s16le --channels=1 --rate=16000"
                  + (f" --device={self.audio_device}" if self.audio_device else ""))
        self._stop.clear()
        self._thread = threading.Thread(target=self._listen, name="battlegazer-voice", daemon=True)
        self._thread.start()
        self._log("background listener thread started")

    def _display_url(self) -> str:
        parts = urlsplit(self.url)
        return urlunsplit((parts.scheme, parts.netloc, parts.path, "", ""))

    def stop(self) -> None:
        self._log("stop requested")
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5)
            if self._thread.is_alive():
                self._log("warning: worker thread did not exit within 5 seconds")
            self._thread = None

    def _snapshot(self) -> tuple[dict[str, int] | None, dict[str, int] | None]:
        try:
            state = send_command({"command": "state"}, self.socket)
        except (OSError, RuntimeError, ValueError) as exc:
            self._log(f"desktop state snapshot unavailable: {exc}", always=True)
            return None, None
        gaze = state.get("gaze")
        pointer = state.get("mouse")
        gaze = gaze if isinstance(gaze, dict) and {"monitor", "x", "y"} <= gaze.keys() else None
        pointer = pointer if isinstance(pointer, dict) and {"monitor", "x", "y"} <= pointer.keys() else None
        self._log(f"utterance-end desktop snapshot: gaze={gaze}, pointer={pointer}")
        return gaze, pointer

    def _finalize(self, text: object) -> None:
        if not isinstance(text, str) or not text.strip():
            self._log(f"final transcript was empty or invalid; ignored ({text!r})")
            return
        text = text.strip()
        self._log(f"final transcript: {text!r}")
        gaze, pointer = self._snapshot()
        with self._lock:
            self._revision += 1
            self._events.append(SpeechEvent(self._revision, text, gaze, pointer))
            revision = self._revision
        self._log(f"queued speech event revision={revision}")

    def _listen(self) -> None:
        connection = None
        recorder: subprocess.Popen[bytes] | None = None
        sender: threading.Thread | None = None
        try:
            import websocket

            self._log("connecting to Nemotron WebSocket")
            connection = websocket.WebSocket(enable_multithread=True)
            connection.connect(self.url, timeout=5)
            connection.settimeout(0.5)
            self._log("WebSocket connected; waiting for ASR session.created")
            while not self._stop.is_set():
                try:
                    payload = connection.recv()
                except websocket.WebSocketTimeoutException:
                    continue
                if not isinstance(payload, str):
                    continue
                event = json.loads(payload)
                event_type = event.get("type")
                self._log(f"ASR event: {event_type or 'unknown'}")
                if event_type == "session.created":
                    self._log(f"ASR session created: {json.dumps(event.get('session', {}), ensure_ascii=False)}")
                    connection.send(json.dumps({"type": "session.update", "session": {
                        "sample_rate": 16000, "automatic_punctuation": True,
                    }}))
                elif event_type == "session.updated" and recorder is None:
                    self._log(f"ASR session configured: {json.dumps(event.get('session', {}), ensure_ascii=False)}")
                    command = ["parec", "--raw", "--format=s16le", "--channels=1", "--rate=16000"]
                    if self.audio_device:
                        command.append(f"--device={self.audio_device}")
                    self._log(f"starting microphone capture: {' '.join(command)}")
                    recorder = subprocess.Popen(command, stdout=subprocess.PIPE)
                    self._log(f"microphone capture process started (pid={recorder.pid})")
                    sender = threading.Thread(
                        target=self._send_audio, args=(recorder, connection, websocket),
                        name="battlegazer-microphone", daemon=True,
                    )
                    sender.start()
                elif event_type == "conversation.item.input_audio_transcription.delta":
                    delta = event.get("delta", "")
                    if delta:
                        self._log(f"partial transcript: {delta!r}")
                elif event_type == "conversation.item.input_audio_transcription.completed":
                    self._finalize(event.get("transcript"))
                elif event_type == "input_audio_buffer.committed":
                    self._log("Nemotron committed the audio buffer; waiting for final transcript")
                elif event_type == "error":
                    details = event.get("error", {})
                    self._log(f"ASR error payload: {json.dumps(event, ensure_ascii=False)}")
                    raise RuntimeError(details.get("message", "Nemotron ASR reported an error"))
        except Exception as exc:
            if not self._stop.is_set():
                self._log(f"voice worker error: {type(exc).__name__}: {exc}", always=True)
        finally:
            self._stop.set()
            self._log("voice worker shutting down")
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
            self._log("voice worker stopped")

    def _send_audio(self, recorder: subprocess.Popen[bytes], connection: object, websocket: object) -> None:
        try:
            assert recorder.stdout is not None
            total_bytes = 0
            last_report = time.monotonic()
            speech_active = False
            silence_bytes = 0
            while not self._stop.is_set():
                chunk = recorder.stdout.read(3200)
                if not chunk:
                    if not self._stop.is_set():
                        code = recorder.poll()
                        self._log(f"microphone capture ended (exit status {code})", always=code != 0)
                        self._stop.set()
                    break
                connection.send(chunk, opcode=websocket.ABNF.OPCODE_BINARY)
                total_bytes += len(chunk)
                sample_count = len(chunk) // 2
                samples = struct.unpack(f"<{sample_count}h", chunk[:sample_count * 2]) if sample_count else ()
                rms = (sum(sample * sample for sample in samples) / max(1, sample_count)) ** 0.5
                if rms >= VOICE_RMS_THRESHOLD:
                    speech_active = True
                    silence_bytes = 0
                elif speech_active:
                    silence_bytes += len(chunk)
                    if silence_bytes >= VOICE_SILENCE_BYTES:
                        connection.send(json.dumps({"type": "input_audio_buffer.commit"}))
                        self._log("detected end of utterance; committed audio buffer")
                        speech_active = False
                        silence_bytes = 0
                now = time.monotonic()
                if total_bytes == len(chunk) or now - last_report >= 5:
                    self._log(f"audio streaming: {total_bytes} bytes sent; current RMS={rms:.0f}, "
                              f"speech_active={speech_active}, silence_bytes={silence_bytes}")
                    last_report = now
        except Exception as exc:
            if not self._stop.is_set():
                self._log(f"audio forwarding error: {type(exc).__name__}: {exc}", always=True)
                self._stop.set()
