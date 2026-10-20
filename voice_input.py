#!/usr/bin/env python3
"""Continuous local Nemotron transcription for BattleGazer."""

from __future__ import annotations

import json
import os
import select
import shutil
import struct
import subprocess
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlencode, urlsplit, urlunsplit

from desktop_control import send_command

DEFAULT_ASR_URL = "ws://127.0.0.1:8081/v1/audio/transcriptions/realtime"
VOICE_RMS_THRESHOLD = 500
VOICE_SILENCE_BYTES = 16000 * 2 * 12 // 10
VOICE_ENDPOINTING_MS = 800


@dataclass(frozen=True)
class SpeechEvent:
    revision: int
    text: str
    gaze: dict[str, int] | None = None
    pointer: dict[str, int] | None = None
    event_id: str | None = None
    start_ms: int | None = None
    end_ms: int | None = None
    silence_before_ms: int | None = None


class VoiceInput:
    def __init__(self, socket: Path | None = None, url: str | None = None,
                 debug: bool = False,
                 on_transcription: object | None = None,
                 on_state: object | None = None,
                 muted: bool = False,
                 event_sender: object | None = None,
                 request_generation: int = 0,
                 endpointing_mode: str = "client") -> None:
        if endpointing_mode not in ("client", "server"):
            raise ValueError("endpointing_mode must be client or server")
        self.debug = debug
        self.endpointing_mode = endpointing_mode
        self.socket = socket
        self.audio_device: str | None = os.environ.get("BATTLEGAZER_AUDIO_DEVICE")
        self.url = url or os.environ.get("BATTLEGAZER_NEMOTRON_URL", DEFAULT_ASR_URL)
        api_key = os.environ.get("NEMO_SPEECH_API_KEY")
        if api_key:
            parts = urlsplit(self.url)
            query = f"{parts.query}&{urlencode({'api_key': api_key})}" if parts.query else urlencode({"api_key": api_key})
            self.url = urlunsplit((parts.scheme, parts.netloc, parts.path, query, parts.fragment))
        self._lock = threading.Lock()
        self._speech_condition = threading.Condition(self._lock)
        self._stop = threading.Event()
        self._capture_failed = threading.Event()
        self._events: list[SpeechEvent] = []
        self._pending_timings: deque[tuple[int, int, int, int]] = deque()
        self._revision = 0
        self._thread: threading.Thread | None = None
        self._state_thread: threading.Thread | None = None
        self._transcription_callback = on_transcription
        self._state_callback = on_state
        self._event_sender = event_sender
        self._ui_queue: deque[dict[str, object]] = deque(maxlen=128)
        self._ui_condition = threading.Condition()
        self._ui_thread: threading.Thread | None = None
        self._connection: object | None = None
        self._available = False
        self._muted = threading.Event()
        self._generation = 0
        self._request_generation = request_generation
        self._discarded_transcription_ids: set[str] = set()
        self._transcription_drafts: dict[str, tuple[str, str]] = {}
        self._completed_transcription_ids: deque[str] = deque(maxlen=256)
        self._utterance_number = 0
        self._legacy_transcription_id: str | None = None
        self._audio_generation = -1
        if muted:
            self._muted.set()

    @property
    def revision(self) -> int:
        with self._lock:
            return self._revision

    def events_since(self, revision: int) -> list[SpeechEvent]:
        with self._lock:
            return [event for event in self._events if event.revision > revision]

    def wait_for_events_since(self, revision: int, timeout_ms: int) -> tuple[str, list[SpeechEvent]]:
        if (isinstance(timeout_ms, bool) or not isinstance(timeout_ms, int)
                or not 0 <= timeout_ms <= 1000):
            raise ValueError("timeout_ms must be an integer from 0 to 1000")
        deadline = time.monotonic() + timeout_ms / 1000
        with self._speech_condition:
            while True:
                events = [event for event in self._events if event.revision > revision]
                if events:
                    return "speech", events
                if self._stop.is_set():
                    return "stopped", []
                if self._muted.is_set():
                    return "muted", []
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return "timeout", []
                self._speech_condition.wait(min(remaining, 0.1))

    def acknowledge(self, revision: int) -> None:
        with self._lock:
            self._events = [event for event in self._events if event.revision > revision]

    def _log(self, message: str, always: bool = False) -> None:
        if self.debug or always:
            print(f"[voice {time.strftime('%H:%M:%S')}] {message}", file=sys.stderr, flush=True)

    def debug_log(self, message: str) -> None:
        self._log(message)

    @property
    def muted(self) -> bool:
        return self._muted.is_set()

    def set_muted(self, muted: bool, request_generation: int | None = None) -> None:
        if not isinstance(muted, bool):
            raise ValueError("muted must be a boolean")
        with self._lock:
            if request_generation is not None:
                if (isinstance(request_generation, bool) or not isinstance(request_generation, int)
                        or request_generation < self._request_generation):
                    return
                self._request_generation = request_generation
            unchanged = muted == self._muted.is_set()
            if unchanged:
                connection = self._connection
                cleared_drafts = []
            else:
                self._generation += 1
                self._audio_generation = -1
                cleared_drafts = []
                if muted:
                    for item_id, (draft_id, _) in self._transcription_drafts.items():
                        self._discarded_transcription_ids.add(item_id)
                        cleared_drafts.append(draft_id)
                    self._transcription_drafts.clear()
                    self._legacy_transcription_id = None
                if muted:
                    self._muted.set()
                else:
                    self._muted.clear()
                connection = self._connection
        if unchanged:
            self._notify_state()
            return
        if connection is not None:
            try:
                connection.send(json.dumps({"type": "input_audio_buffer.clear"}))
            except Exception as exc:
                self._log(f"could not clear muted audio buffer: {exc}")
        self._notify_state()
        if muted:
            for draft_id in cleared_drafts:
                self._notify_transcription({"type": "speech", "id": draft_id, "status": "clear", "text": ""})

    def _clear_transcription_drafts(self) -> None:
        with self._lock:
            drafts = list(self._transcription_drafts.items())
            self._transcription_drafts.clear()
            self._legacy_transcription_id = None
            self._audio_generation = -1
            self._discarded_transcription_ids.update(item_id for item_id, _ in drafts)
        for _, (draft_id, _) in drafts:
            self._notify_transcription({"type": "speech", "id": draft_id, "status": "clear", "text": ""})

    def _notify_state(self, status: str | None = None, available: bool | None = None) -> None:
        with self._lock:
            muted = self._muted.is_set()
            request_generation = self._request_generation
        state = {
            "muted": muted,
            "acknowledged_muted": muted,
            "requested_muted": muted,
            "request_generation": request_generation,
            "pending": False,
            "available": self._available if available is None else available,
            "status": status or ("Muted" if muted else "Listening"),
        }
        if self._state_callback is not None:
            try:
                self._state_callback(state)
            except Exception as exc:
                self._log(f"voice state callback failed: {exc}")
        elif self._event_sender is not None:
            with self._ui_condition:
                if len(self._ui_queue) == self._ui_queue.maxlen:
                    self._ui_queue.popleft()
                self._ui_queue.append({"type": "voice_state", **state})
                self._ui_condition.notify()

    def _notify_transcription(self, event: dict[str, object]) -> None:
        if self._transcription_callback is not None:
            try:
                result = self._transcription_callback(event)
                if isinstance(result, threading.Event):
                    result.wait(0.25)
            except Exception as exc:
                self._log(f"transcription callback failed: {exc}")
        elif self._event_sender is not None:
            with self._ui_condition:
                if len(self._ui_queue) == self._ui_queue.maxlen:
                    self._ui_queue.popleft()
                self._ui_queue.append(dict(event))
                self._ui_condition.notify()

    def _publish_ui_events(self) -> None:
        while True:
            with self._ui_condition:
                if not self._ui_queue:
                    self._ui_condition.wait(timeout=0.2)
                event = self._ui_queue.popleft() if self._ui_queue else None
            if event is None and self._stop.is_set():
                return
            if event is not None:
                try:
                    self._event_sender(event)
                except (OSError, RuntimeError, ValueError) as exc:
                    self._log(f"could not publish live transcript: {exc}")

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
        if self._transcription_callback is None and self._event_sender is not None:
            self._ui_thread = threading.Thread(
                target=self._publish_ui_events, name="battlegazer-voice-ui", daemon=True,
            )
            self._ui_thread.start()
        self._state_thread = threading.Thread(
            target=self._watch_microphone_state, name="battlegazer-microphone-state", daemon=True,
        )
        self._state_thread.start()
        self._notify_state("Connecting to voice service")
        self._thread = threading.Thread(target=self._listen, name="battlegazer-voice", daemon=True)
        self._thread.start()
        self._log("background listener thread started")

    def _display_url(self) -> str:
        parts = urlsplit(self.url)
        return urlunsplit((parts.scheme, parts.netloc, parts.path, "", ""))

    def stop(self) -> None:
        self._log("stop requested")
        self._stop.set()
        with self._speech_condition:
            self._speech_condition.notify_all()
        if self._thread is not None:
            self._thread.join(timeout=5)
            if self._thread.is_alive():
                self._log("warning: worker thread did not exit within 5 seconds")
            self._thread = None
        if self._state_thread is not None:
            self._state_thread.join(timeout=1)
            self._state_thread = None
        self._notify_state("Voice stopped", available=False)
        with self._ui_condition:
            self._ui_condition.notify_all()
        if self._ui_thread is not None:
            self._ui_thread.join(timeout=1)
            self._ui_thread = None

    def _watch_microphone_state(self) -> None:
        last_state: tuple[bool, bool, str] | None = None
        while True:
            if self._stop.wait(0.2):
                return
            try:
                state = send_command({"command": "microphone_state"}, self.socket)
                muted = state.get("requested_muted", state.get("muted"))
                generation = state.get("request_generation", self._request_generation)
                available = state.get("available") is not False
                if (isinstance(muted, bool) and isinstance(generation, int)
                        and not isinstance(generation, bool) and generation > self._request_generation):
                    self.set_muted(muted, generation)
                elif ("request_generation" not in state and isinstance(muted, bool)
                      and muted != self.muted):
                    self.set_muted(muted)
                status = state.get("status") if isinstance(state.get("status"), str) else None
                signature = (self.muted, available, status or "")
                if signature != last_state:
                    self._notify_state(status, available=available)
                    last_state = signature
            except (OSError, RuntimeError, ValueError):
                continue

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

    def _finalize(self, text: object, generation: int | None = None,
                  timing: tuple[int, int, int] | None = None,
                  event_id: str | None = None) -> bool:
        with self._lock:
            if self._muted.is_set() or (generation is not None and generation != self._generation):
                self._log("stale or muted final transcript ignored")
                return False
        if not isinstance(text, str) or not text.strip():
            self._log(f"final transcript was empty or invalid; ignored ({text!r})")
            return False
        text = text.strip()
        self._log(f"final transcript: {text!r}")
        gaze, pointer = self._snapshot()
        with self._speech_condition:
            if self._muted.is_set() or (generation is not None and generation != self._generation):
                return False
            self._revision += 1
            event_id = event_id or f"voice-draft-{self._utterance_number + 1}"
            start_ms, end_ms, silence_before_ms = timing or (None, None, None)
            self._events.append(SpeechEvent(
                self._revision, text, gaze, pointer, event_id,
                start_ms, end_ms, silence_before_ms,
            ))
            revision = self._revision
            self._speech_condition.notify_all()
        self._notify_transcription({
            "type": "speech", "id": event_id,
            "status": "final", "text": text, "revision": revision,
        })
        self._log(f"queued speech event revision={revision}")
        return True

    def _listen(self) -> None:
        while not self._stop.is_set():
            self._notify_state("Connecting to voice service", available=False)
            self._listen_session()
            if not self._stop.is_set():
                self._stop.wait(1)
        self._notify_state("Voice stopped", available=False)

    def _listen_session(self) -> None:
        connection = None
        recorder: subprocess.Popen[bytes] | None = None
        sender: threading.Thread | None = None
        generation = self._generation
        failure_status = "Voice unavailable"
        self._capture_failed.clear()
        try:
            import websocket

            with self._lock:
                self._completed_transcription_ids.clear()
                self._discarded_transcription_ids.clear()
                self._legacy_transcription_id = None
                self._audio_generation = -1
            self._log("connecting to Nemotron WebSocket")
            connection = websocket.WebSocket(enable_multithread=True)
            connection.connect(self.url, timeout=5)
            self._connection = connection
            connection.settimeout(0.5)
            self._log("WebSocket connected; waiting for ASR session.created")
            capture_started = False
            while not self._stop.is_set():
                try:
                    payload = connection.recv()
                except websocket.WebSocketTimeoutException:
                    if self._capture_failed.is_set():
                        failure_status = "Voice error"
                        raise RuntimeError("Microphone capture stopped unexpectedly")
                    continue
                if not isinstance(payload, str):
                    if payload is None:
                        break
                    continue
                event = json.loads(payload)
                event_type = event.get("type")
                if event_type != "conversation.item.input_audio_transcription.delta" or event.get("delta"):
                    self._log(f"ASR event: {event_type or 'unknown'}")
                if event_type == "session.created":
                    self._log(f"ASR session created: {json.dumps(event.get('session', {}), ensure_ascii=False)}")
                    session = {"sample_rate": 16000, "automatic_punctuation": True}
                    if self.endpointing_mode == "server":
                        session["endpointing_ms"] = VOICE_ENDPOINTING_MS
                    connection.send(json.dumps({"type": "session.update", "session": session}))
                elif event_type == "session.updated" and not capture_started:
                    try:
                        recorder, sender = self._start_capture(connection, websocket)
                    except Exception:
                        failure_status = "Voice error"
                        raise
                    capture_started = True
                    with self._lock:
                        self._available = True
                    self._notify_state("Muted" if self.muted else "Listening", available=True)
                elif event_type == "conversation.item.input_audio_transcription.delta":
                    delta = event.get("delta", "")
                    item_id = event.get("item_id")
                    item_id = item_id if isinstance(item_id, str) and item_id else None
                    key = item_id or self._legacy_transcription_id or "legacy"
                    full_transcript = event.get("transcript")
                    with self._lock:
                        generation = self._generation
                        stale_item = (key in self._discarded_transcription_ids
                                      or key in self._completed_transcription_ids)
                        accepting = (not stale_item and not self._muted.is_set()
                                     and self._audio_generation == generation)
                        if not accepting and self._muted.is_set() and isinstance(item_id, str):
                            self._discarded_transcription_ids.add(item_id)
                        previous = self._transcription_drafts.get(key)
                        if accepting and (isinstance(full_transcript, str) or isinstance(delta, str) and delta):
                            if previous is None:
                                self._utterance_number += 1
                                draft_id = f"voice-draft-{self._utterance_number}"
                                if not isinstance(item_id, str):
                                    self._legacy_transcription_id = key
                                previous_text = ""
                            else:
                                draft_id, previous_text = previous
                            transcript = (full_transcript if isinstance(full_transcript, str)
                                          else previous_text + delta)
                            changed = transcript != previous_text
                            if transcript:
                                self._transcription_drafts[key] = (draft_id, transcript)
                            elif previous is not None:
                                self._transcription_drafts.pop(key, None)
                        else:
                            transcript = ""
                            draft_id = ""
                            changed = False
                    if accepting and (isinstance(full_transcript, str)
                                      or isinstance(delta, str) and delta) and changed:
                        if transcript:
                            self._notify_transcription({
                                "type": "speech", "id": draft_id, "status": "draft",
                                "text": transcript,
                            })
                        elif previous is not None:
                            self._notify_transcription({
                                "type": "speech", "id": draft_id, "status": "clear", "text": "",
                            })
                        if transcript:
                            if isinstance(full_transcript, str) and previous is not None and transcript != previous[1]:
                                self._log(f"partial transcript revised: {transcript!r}")
                            else:
                                self._log(f"partial transcript delta: {delta!r}")
                elif event_type == "conversation.item.input_audio_transcription.completed":
                    item_id = event.get("item_id")
                    item_id = item_id if isinstance(item_id, str) and item_id else None
                    timing = None
                    with self._lock:
                        key = item_id or self._legacy_transcription_id or "legacy"
                        generation = self._generation
                        stale_item = (key in self._discarded_transcription_ids
                                      or key in self._completed_transcription_ids)
                        accepting = (not stale_item and not self._muted.is_set()
                                     and self._audio_generation == generation)
                        if not accepting and self._muted.is_set() and isinstance(item_id, str):
                            self._discarded_transcription_ids.add(item_id)
                        if accepting:
                            draft = self._transcription_drafts.pop(key, None)
                            if not isinstance(item_id, str):
                                self._legacy_transcription_id = None
                            if isinstance(item_id, str):
                                self._completed_transcription_ids.append(item_id)
                            while self._pending_timings and self._pending_timings[0][0] < generation:
                                self._pending_timings.popleft()
                            if self._pending_timings and self._pending_timings[0][0] == generation:
                                _, start_ms, end_ms, silence_before_ms = self._pending_timings.popleft()
                                timing = (start_ms, end_ms, silence_before_ms)
                    if accepting:
                        transcript = event.get("transcript")
                        if isinstance(transcript, str) and transcript.strip():
                            if draft is None:
                                with self._lock:
                                    self._utterance_number += 1
                                    draft_id = f"voice-draft-{self._utterance_number}"
                            else:
                                draft_id = draft[0]
                            finalized = self._finalize(transcript, generation, timing, draft_id)
                            if not finalized and draft is not None:
                                self._notify_transcription({
                                    "type": "speech", "id": draft[0], "status": "clear", "text": "",
                                })
                        elif draft is not None:
                            self._notify_transcription({
                                "type": "speech", "id": draft[0], "status": "clear", "text": "",
                            })
                            self._log("empty final transcript; cleared unfinished draft")
                elif event_type == "input_audio_buffer.committed":
                    self._log("Nemotron committed the audio buffer; waiting for final transcript")
                elif event_type == "error":
                    details = event.get("error", {})
                    self._log(f"ASR error payload: {json.dumps(event, ensure_ascii=False)}")
                    failure_status = "Voice error"
                    raise RuntimeError(details.get("message", "Nemotron ASR reported an error"))
        except Exception as exc:
            if failure_status != "Voice error":
                failure_status = "Voice unavailable"
            if not self._stop.is_set():
                self._log(f"voice worker error: {type(exc).__name__}: {exc}", always=True)
        finally:
            with self._lock:
                self._available = False
            self._clear_transcription_drafts()
            if not self._stop.is_set():
                self._notify_state(failure_status, available=False)
            self._log("voice worker shutting down")
            if recorder is not None and recorder.poll() is None:
                recorder.terminate()
                try:
                    recorder.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    recorder.kill()
            if sender is not None:
                sender.join(timeout=2)
            if recorder is not None and recorder.stdout is not None:
                recorder.stdout.close()
            if connection is not None:
                try:
                    connection.close()
                except OSError:
                    pass
            self._connection = None
            self._log("voice worker stopped")

    def _start_capture(self, connection: object, websocket: object) -> tuple[
        subprocess.Popen[bytes], threading.Thread
    ]:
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
        return recorder, sender

    def _send_audio(self, recorder: subprocess.Popen[bytes], connection: object, websocket: object) -> None:
        try:
            assert recorder.stdout is not None
            total_bytes = 0
            last_report = time.monotonic()
            timeline_origin = time.monotonic()
            speech_active = False
            silence_bytes = 0
            speech_start_ms: int | None = None
            speech_end_ms: int | None = None
            last_speech_end_ms = 0
            while not self._stop.is_set():
                with self._lock:
                    chunk_generation = None if self._muted.is_set() else self._generation
                try:
                    ready, _, _ = select.select([recorder.stdout], [], [], 0.1)
                except (OSError, ValueError):
                    ready = [recorder.stdout]
                if not ready:
                    continue
                chunk = recorder.stdout.read(3200)
                if not chunk:
                    if not self._stop.is_set():
                        code = recorder.poll()
                        self._log(f"microphone capture ended (exit status {code})", always=code != 0)
                        self._capture_failed.set()
                    break
                chunk_end_time = max(
                    time.monotonic(), timeline_origin + (total_bytes + len(chunk)) / 32000,
                )
                chunk_end_ms = round((chunk_end_time - timeline_origin) * 1000)
                chunk_start_ms = max(0, chunk_end_ms - round(len(chunk) * 1000 / 32000))
                if chunk_generation is None:
                    speech_active = False
                    silence_bytes = 0
                    speech_start_ms = None
                    speech_end_ms = None
                    last_speech_end_ms = chunk_end_ms
                    total_bytes += len(chunk)
                    continue
                with self._lock:
                    if self._muted.is_set() or chunk_generation != self._generation:
                        total_bytes += len(chunk)
                        continue
                    if self._audio_generation != chunk_generation:
                        self._discarded_transcription_ids.discard("legacy")
                    connection.send(chunk, opcode=websocket.ABNF.OPCODE_BINARY)
                    self._audio_generation = chunk_generation
                total_bytes += len(chunk)
                now = time.monotonic()
                if self.endpointing_mode == "server":
                    if total_bytes == len(chunk) or now - last_report >= 5:
                        self._log(f"audio streaming: {total_bytes} bytes sent; server endpointing active")
                        last_report = now
                    continue
                sample_count = len(chunk) // 2
                samples = struct.unpack(f"<{sample_count}h", chunk[:sample_count * 2]) if sample_count else ()
                rms = (sum(sample * sample for sample in samples) / max(1, sample_count)) ** 0.5
                if rms >= VOICE_RMS_THRESHOLD:
                    if not speech_active:
                        speech_start_ms = chunk_start_ms
                    speech_active = True
                    silence_bytes = 0
                    speech_end_ms = chunk_end_ms
                elif speech_active:
                    silence_bytes += len(chunk)
                    if silence_bytes >= VOICE_SILENCE_BYTES:
                        with self._lock:
                            current = (not self._muted.is_set()
                                       and chunk_generation == self._generation)
                            if current:
                                start_ms = speech_start_ms if speech_start_ms is not None else chunk_start_ms
                                end_ms = speech_end_ms if speech_end_ms is not None else start_ms
                                silence_before_ms = max(0, start_ms - last_speech_end_ms)
                                self._pending_timings.append((
                                    chunk_generation, start_ms, end_ms, silence_before_ms,
                                ))
                                connection.send(json.dumps({"type": "input_audio_buffer.commit"}))
                            else:
                                connection.send(json.dumps({"type": "input_audio_buffer.clear"}))
                        self._log("detected end of utterance; committed audio buffer")
                        if current and speech_end_ms is not None:
                            last_speech_end_ms = speech_end_ms
                        speech_active = False
                        silence_bytes = 0
                        speech_start_ms = None
                        speech_end_ms = None
                if total_bytes == len(chunk) or now - last_report >= 5:
                    self._log(f"audio streaming: {total_bytes} bytes sent; current RMS={rms:.0f}, "
                              f"speech_active={speech_active}, silence_bytes={silence_bytes}")
                    last_report = now
        except Exception as exc:
            if not self._stop.is_set():
                self._log(f"audio forwarding error: {type(exc).__name__}: {exc}", always=True)
                self._capture_failed.set()
