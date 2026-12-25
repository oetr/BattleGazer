#!/usr/bin/env python3
"""Continuous local Nemotron transcription for BattleGazer."""

from __future__ import annotations

import json
import os
import struct
import sys
import threading
import time
import uuid
from collections import deque
from dataclasses import dataclass
from queue import Empty, Full, Queue
from urllib.parse import urlencode, urlsplit, urlunsplit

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


@dataclass(frozen=True)
class _QueuedSpeech(SpeechEvent):
    _sampled_ns: int = 0
    _pointer_epoch: int | None = None


def join_speech(prefix: str, continuation: str) -> str:
    return " ".join(part.strip() for part in (prefix, continuation) if part.strip())


class VoiceInput:
    AUDIO_CHUNK_BYTES = 3200

    def __init__(self, url: str | None = None,
                 debug: bool = False,
                 on_transcription: object | None = None,
                 on_state: object | None = None,
                 muted: bool = False,
                 request_generation: int = 0,
                 endpointing_mode: str = "client",
                 snapshot: object | None = None) -> None:
        if endpointing_mode not in ("client", "server"):
            raise ValueError("endpointing_mode must be client or server")
        self.debug = debug
        self.instance_id = uuid.uuid4().hex
        self.endpointing_mode = endpointing_mode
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
        self._microphone_failed = threading.Event()
        self._session_ready = threading.Event()
        self._clear_requested = threading.Event()
        self._close_requested = threading.Event()
        self._close_requested = threading.Event()
        self._pause_drain_deadline = 0.0
        self._audio_queue: Queue[tuple[bytes, int]] = Queue(maxsize=5)
        self._audio_pending = bytearray()
        self._audio_input_lock = threading.Lock()
        self._captured_bytes = 0
        self._sent_bytes = 0
        self._diagnostic_lock = threading.Lock()
        self._listening_since = time.monotonic()
        self._last_pcm = self._last_sent = self._last_transcript = self._awaiting_text = None
        self._overruns = 0
        self._diagnostic_time = time.monotonic()
        self._events: list[SpeechEvent] = []
        self._pending_timings: deque[tuple[int, int, int, int]] = deque()
        self._revision = 0
        self._thread: threading.Thread | None = None
        self._transcription_callback = on_transcription
        self._state_callback = on_state
        self._connection: object | None = None
        self._snapshot_callback = snapshot
        self._available = False
        self._mic_available = False
        self._muted = threading.Event()
        self._generation = 0
        self._request_generation = request_generation
        self._discarded_transcription_ids: set[str] = set()
        self._transcription_drafts: dict[str, tuple[str, str]] = {}
        self._draft_started_ns: dict[str, int] = {}
        self._paused_fragment: tuple[str, str] | None = None
        self._paused_had_draft = False
        self._paused_base_text = ""
        self._paused_source_text = ""
        self._paused_source_base_text = ""
        self._paused_source_item_id: str | None = None
        self._paused_source_generation: int | None = None
        self._paused_continuation_item_id: str | None = None
        self._completed_transcription_ids: deque[str] = deque(maxlen=256)
        self._utterance_number = 0
        self._legacy_transcription_id: str | None = None
        self._audio_generation = -1
        self._main_delivery = True
        self._main_since_ns = 0
        self._restart_for_main = threading.Event()
        self._session_started_ns: int | None = None
        self._session_invalidated = False
        self._worker_drain_deadline: float | None = None
        self._private_drafts = set()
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
                if self._muted.is_set():
                    return "muted", []
                events = [event for event in self._events if event.revision > revision]
                if events:
                    return "speech", events
                if self._stop.is_set():
                    return "stopped", []
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return "timeout", []
                self._speech_condition.wait(min(remaining, 0.1))

    def acknowledge(self, revision: int) -> None:
        with self._lock:
            self._events = [event for event in self._events if event.revision > revision]

    def set_main_delivery(self, enabled):
        """The Qt transcript signal also feeds workers, independently of the main agent's queue."""
        with self._lock:
            if enabled and not self._main_delivery and self._connection is not None:
                # The server may still have private audio without a draft ID. Finish
                # the outstanding receive for workers, then reconnect before sharing.
                self._restart_for_main.set()
                self._session_ready.clear()
                self._pending_timings.clear()
            if enabled and not self._main_delivery:
                self._main_since_ns = time.monotonic_ns()
            self._main_delivery = enabled
            self._events.clear()
            # A draft can span the transition out of Focus. Don't replay it to the main agent.
            self._private_drafts.update(identifier for identifier, _ in self._transcription_drafts.values())
            if self._paused_fragment:
                self._private_drafts.add(self._paused_fragment[0])

    def _for_main(self, identifier, observed_ns):
        # Finalization can pause for a desktop snapshot across a privacy boundary.
        origin = min(observed_ns, self._draft_started_ns.get(identifier, observed_ns),
                     self._session_started_ns or observed_ns)
        return (self._main_delivery and origin > self._main_since_ns
                and not self._restart_for_main.is_set() and identifier not in self._private_drafts)

    def join_worker(self, approved_ns: int) -> None:
        # ASR may hold audio without a draft or timestamp. Only a fresh session
        # can safely serve the new subscriber. Let existing listeners finish first.
        with self._lock:
            if (self._session_started_ns is not None and self._session_started_ns <= approved_ns
                    and self._worker_drain_deadline is None):
                self._worker_drain_deadline = time.monotonic() + 2.0

    def _restart_due(self) -> bool:
        if self._restart_for_main.is_set():
            return True
        deadline = self._worker_drain_deadline
        if deadline is None:
            return False
        return (time.monotonic() >= deadline or
                not (self._transcription_drafts or self._pending_timings or self._awaiting_text is not None))

    def _log(self, message: str, always: bool = False) -> None:
        if self.debug or always:
            print(f"[voice {time.strftime('%H:%M:%S')}] {message}", file=sys.stderr, flush=True)

    def debug_log(self, message: str) -> None:
        self._log(message)

    @property
    def muted(self) -> bool:
        return self._muted.is_set()

    def set_microphone_available(self, available: bool) -> None:
        if not isinstance(available, bool):
            raise ValueError("available must be a boolean")
        self._mic_available = available
        if available:
            self._microphone_failed.clear()
        else:
            self._microphone_failed.set()
            self._session_ready.clear()
            self._discard_audio()
            if self._connection is not None:
                self._close_requested.set()
        self._notify_state(available=self._available and available)

    def health(self):
        now = time.monotonic()
        with self._diagnostic_lock:
            audio, sent, text = self._last_pcm, self._last_sent, self._last_transcript
            waiting, since = self._awaiting_text, self._listening_since
        if self.muted or self._stop.is_set():
            state = 'Muted' if self.muted else 'Stopped'
        elif self._microphone_failed.is_set() or self._capture_failed.is_set():
            state = 'Capture error'
        elif now - (audio or since) > 3:
            state = 'No audio data'
        elif not self._session_ready.is_set() or self._worker_drain_deadline is not None:
            state = 'ASR reconnecting'
        elif now - (sent or since) > 3:
            state = 'Audio sender stalled'
        elif waiting is not None and now - waiting > 12:
            state = 'Audio activity without transcription'
        else:
            state = 'Listening' if audio else 'Waiting for audio'
        return dict(status=state, audio_ms_ago=None if audio is None else round((now - audio) * 1000),
                    transcript_ms_ago=None if text is None else round((now - text) * 1000))

    def set_muted(self, muted: bool, request_generation: int | None = None, *, discard: bool = False) -> None:
        """A workspace mute discards the stream instead of continuing an interrupted utterance."""
        if not isinstance(muted, bool):
            raise ValueError("muted must be a boolean")
        with self._lock:
            if request_generation is not None:
                if (isinstance(request_generation, bool) or not isinstance(request_generation, int)
                        or request_generation < self._request_generation):
                    return
                self._request_generation = request_generation
            cut = muted and discard
            unchanged = muted == self._muted.is_set() and not cut
            if unchanged:
                connection_active = False
            else:
                connection_active = self._connection is not None
                old_generation = self._generation
                old_audio_generation = self._audio_generation
                self._generation += 1
                self._audio_generation = -1
                self._pending_timings.clear()
                if cut:
                    self._muted.set()
                    self._session_ready.clear()
                    self._available = False
                    self._paused_source_generation = None
                    self._pause_drain_deadline = 0.0
                    self._events.clear()
                    if connection_active:
                        self._restart_for_main.set()
                elif muted:
                    if self._transcription_drafts:
                        self._paused_had_draft = True
                        item_id, (draft_id, text) = next(reversed(self._transcription_drafts.items()))
                        for stale_id, (identifier, _) in self._transcription_drafts.items():
                            if stale_id != item_id:
                                self._discarded_transcription_ids.add(stale_id)
                                self._draft_started_ns.pop(identifier, None)
                        if self._paused_fragment is not None:
                            event_id = self._paused_fragment[0]
                            if self._paused_continuation_item_id == item_id:
                                base_text = self._paused_base_text
                                source_text = (text[len(base_text):].strip()
                                               if text.startswith(base_text) else text)
                            else:
                                base_text = ""
                                source_text = text
                        else:
                            event_id = draft_id
                            base_text = ""
                            source_text = text
                        if event_id != draft_id:
                            # The newest draft takes the paused ID but keeps its original timestamp.
                            self._draft_started_ns[event_id] = self._draft_started_ns.pop(
                                draft_id, self._session_started_ns or 0)
                        self._paused_base_text = base_text
                        self._paused_source_base_text = base_text
                        self._paused_source_text = source_text
                        self._paused_source_item_id = item_id
                        self._paused_source_generation = old_generation
                        self._paused_fragment = (event_id, join_speech(base_text, source_text))
                    else:
                        self._paused_had_draft = self._paused_fragment is not None
                        self._paused_base_text = (
                            self._paused_fragment[1] if self._paused_fragment is not None else ""
                        )
                        self._paused_source_text = ""
                        self._paused_source_base_text = self._paused_base_text
                        self._paused_source_item_id = None
                        self._paused_source_generation = (
                            old_generation if old_audio_generation == old_generation else None
                        )
                    self._paused_continuation_item_id = None
                    self._transcription_drafts.clear()
                    self._legacy_transcription_id = None
                    self._muted.set()
                    self._session_ready.clear()
                    self._pause_drain_deadline = time.monotonic() + 2.0

                    self._available = False
                else:
                    self._paused_base_text = (
                        self._paused_fragment[1] if self._paused_fragment is not None else ""
                    )
                    self._paused_continuation_item_id = None
                    self._pause_drain_deadline = 0.0
                    self._muted.clear()
        if cut:
            self._clear_transcription_drafts()
        if not unchanged:
            self._discard_audio()
            with self._diagnostic_lock:
                self._listening_since = time.monotonic()
                self._last_pcm = self._last_sent = self._last_transcript = self._awaiting_text = None
            if muted:
                self._clear_requested.set()
            if muted and connection_active:
                self._close_requested.set()
            with self._speech_condition:
                self._speech_condition.notify_all()
        if unchanged:
            self._notify_state()
            return
        self._notify_state(
            ("Muted" if muted else
             "Voice error" if self._microphone_failed.is_set() else
             "Listening" if self._available else "Connecting to voice service"),
            available=self._available,
        )

    def _clear_transcription_drafts(self, *, preserve_paused: bool = False) -> None:
        with self._lock:
            # A device error or revocation can race a continuation already assembled
            # by the listener. Invalidate it before clearing its original timestamp.
            if self._session_started_ns is not None:
                self._session_invalidated = True
            drafts = list(self._transcription_drafts.items())
            drafts_to_clear = {draft_id for _, (draft_id, _) in drafts}
            if preserve_paused and self._paused_fragment is not None:
                if self._paused_continuation_item_id is not None:
                    continuation = self._transcription_drafts.get(
                        self._paused_continuation_item_id
                    )
                    if (continuation is not None
                            and continuation[0] == self._paused_fragment[0]
                            and continuation[1].strip()):
                        self._paused_fragment = (
                            self._paused_fragment[0], continuation[1],
                        )
                drafts_to_clear.discard(self._paused_fragment[0])
                self._paused_had_draft = True
                self._paused_base_text = self._paused_fragment[1]
                self._paused_source_text = ""
                self._paused_source_base_text = self._paused_base_text
                self._paused_source_item_id = None
                self._paused_source_generation = None
                self._paused_continuation_item_id = None
            else:
                if self._paused_fragment is not None:
                    drafts_to_clear.add(self._paused_fragment[0])
                self._paused_fragment = None
                self._paused_had_draft = False
                self._paused_base_text = ""
                self._paused_source_text = ""
                self._paused_source_base_text = ""
                self._paused_source_item_id = None
                self._paused_source_generation = None
                self._paused_continuation_item_id = None
            self._transcription_drafts.clear()
            self._legacy_transcription_id = None
            self._audio_generation = -1
            self._discarded_transcription_ids.update(item_id for item_id, _ in drafts)
        for draft_id in drafts_to_clear:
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
            "available": (self._mic_available and self._available)
            if available is None else available,
            "status": status or ("Muted" if muted else "Listening"),
        }
        if self._state_callback is not None:
            try:
                self._state_callback(state)
            except Exception as exc:
                self._log(f"voice state callback failed: {exc}")

    def _notify_transcription(self, event: dict[str, object], *, observed_ns: int | None = None) -> None:
        if observed_ns is None:
            observed_ns = time.monotonic_ns()
        if event['status'] != 'clear':
            with self._diagnostic_lock:
                self._last_transcript = time.monotonic()
                self._awaiting_text = None
        with self._lock:
            if self._session_invalidated and event['status'] != 'clear':
                return
            if self._session_started_ns is not None:
                observed_ns = min(observed_ns, self._session_started_ns)
            # A queued revision or final still belongs to the original utterance.
            if event['status'] == 'draft':
                started_ns = self._draft_started_ns.setdefault(event['id'], observed_ns)
            else:
                started_ns = self._draft_started_ns.pop(event['id'], observed_ns)
            event = dict(event, _utterance_ns=min(observed_ns, started_ns))
            if not self._for_main(event['id'], event['_utterance_ns']):
                event['worker_only'] = True
                if event['status'] == 'draft' and self._restart_for_main.is_set():
                    self._private_drafts.add(event['id'])
            if event['status'] in ('clear', 'final'):
                self._private_drafts.discard(event['id'])
        if self._transcription_callback is not None:
            try:
                result = self._transcription_callback(event)
                if isinstance(result, threading.Event):
                    result.wait(0.25)
            except Exception as exc:
                self._log(f"transcription callback failed: {exc}")

    def _discard_audio(self) -> None:
        with self._audio_input_lock:
            self._audio_pending.clear()
        while True:
            try:
                self._audio_queue.get_nowait()
            except Empty:
                break

    def enqueue_audio(self, pcm: bytes) -> None:
        """Accept microphone PCM without waiting for the Nemotron sender."""
        if not isinstance(pcm, bytes) or not pcm:
            return
        with self._diagnostic_lock:
            self._captured_bytes += len(pcm)
            self._last_pcm = time.monotonic()
        if (self._stop.is_set() or self._muted.is_set() or self._capture_failed.is_set()
                or not self._session_ready.is_set()):
            return
        overrun = False
        with self._audio_input_lock:
            if (self._stop.is_set() or self._muted.is_set() or self._capture_failed.is_set()
                    or not self._session_ready.is_set()):
                return
            self._audio_pending.extend(pcm)
            while len(self._audio_pending) >= self.AUDIO_CHUNK_BYTES:
                chunk = bytes(self._audio_pending[:self.AUDIO_CHUNK_BYTES])
                del self._audio_pending[:self.AUDIO_CHUNK_BYTES]
                try:
                    self._audio_queue.put_nowait((chunk, self._generation))
                except Full:
                    self._audio_pending.clear()
                    overrun = True
                    break
        if overrun:
            self._handle_audio_overrun()

    def microphone_error(self, message: str) -> None:
        self._microphone_failed.set()
        self._mic_available = False
        self._capture_failed.set()
        self._session_ready.clear()
        with self._lock:
            self._available = False
        self._discard_audio()
        self._clear_transcription_drafts()
        self._clear_requested.set()
        if self._connection is not None:
            self._close_requested.set()
        self._notify_state("Voice error", available=False)
        self._log(f"Qt microphone capture failed: {message}", always=True)

    def _handle_audio_overrun(self) -> None:
        self._overruns += 1
        self._capture_failed.set()
        self._clear_requested.set()
        if self._connection is not None:
            self._close_requested.set()
        with self._lock:
            self._generation += 1
            self._audio_generation = -1
            self._pending_timings.clear()
        self._discard_audio()
        self._log("audio overrun: queued audio exceeded 500 ms; resetting Nemotron session", always=True)
        self._clear_transcription_drafts()

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            self._log("listener thread is already running")
            return
        self._log(f"starting; ASR endpoint={self._display_url()}")
        self._microphone_failed.clear()
        self._mic_available = True
        self._capture_failed.clear()
        self._stop.clear()
        self._notify_state("Connecting to voice service")
        self._thread = threading.Thread(target=self._listen, name="battlegazer-voice", daemon=True)
        self._thread.start()
        self._log("background listener thread started")

    def _display_url(self) -> str:
        parts = urlsplit(self.url)
        return urlunsplit((parts.scheme, parts.netloc, parts.path, "", ""))

    def stop(self, *, wait=True) -> None:
        self._log("stop requested")
        self._stop.set()
        self._session_ready.clear()
        self._discard_audio()
        with self._speech_condition:
            self._speech_condition.notify_all()
        if wait and self._thread is not None:
            self._thread.join(timeout=5)
            if self._thread.is_alive():
                self._log("warning: worker thread did not exit within 5 seconds")
            self._thread = None
        self._notify_state("Voice stopped", available=False)

    def _snapshot(self) -> dict[str, object]:
        if not callable(self._snapshot_callback):
            return {}
        try:
            state = self._snapshot_callback()
        except Exception as exc:
            self._log(f"desktop state snapshot unavailable: {exc}", always=True)
            return {}
        gaze = state.get("gaze")
        pointer = state.get("mouse")
        gaze = gaze if isinstance(gaze, dict) and {"monitor", "x", "y"} <= gaze.keys() else None
        pointer = pointer if isinstance(pointer, dict) and {"monitor", "x", "y"} <= pointer.keys() else None
        self._log(f"utterance-end desktop snapshot: gaze={gaze}, pointer={pointer}")
        return dict(gaze=gaze, pointer=pointer, _sampled_ns=state.get('_sampled_ns', 0),
                    _pointer_epoch=state.get('_pointer_epoch'))

    def _finalize(self, text: object, generation: int | None = None,
                  timing: tuple[int, int, int] | None = None,
                  event_id: str | None = None,
                  allow_paused: bool = False,
                  transcription_key: str | None = None,
                  clear_paused: bool = False) -> bool:
        observed_ns = time.monotonic_ns()
        with self._lock:
            paused_session = (allow_paused and generation is not None
                              and generation == self._paused_source_generation)
            if ((self._muted.is_set() and not paused_session)
                    or (generation is not None and generation != self._generation and not paused_session)):
                self._log("stale or muted final transcript ignored")
                return False
        if not isinstance(text, str) or not text.strip():
            self._log(f"final transcript was empty or invalid; ignored ({text!r})")
            return False
        text = text.strip()
        self._log(f"final transcript: {text!r}")
        snapshot = self._snapshot()
        with self._speech_condition:
            paused_session = (allow_paused and generation is not None
                              and generation == self._paused_source_generation)
            if (self._session_invalidated or (self._muted.is_set() and not paused_session)
                    or (generation is not None and generation != self._generation and not paused_session)):
                return False
            self._revision += 1
            event_id = event_id or f"voice-draft-{self._utterance_number + 1}"
            start_ms, end_ms, silence_before_ms = timing or (None, None, None)
            if self._for_main(event_id, observed_ns):
                self._events.append(_QueuedSpeech(
                    self._revision, text, event_id=event_id, start_ms=start_ms, end_ms=end_ms,
                    silence_before_ms=silence_before_ms, **snapshot,
                ))
            revision = self._revision
            if transcription_key is not None:
                self._transcription_drafts.pop(transcription_key, None)
            if clear_paused:
                self._paused_fragment = None
                self._paused_had_draft = False
                self._paused_base_text = ""
                self._paused_source_text = ""
                self._paused_source_base_text = ""
                self._paused_source_item_id = None
                self._paused_source_generation = None
                self._paused_continuation_item_id = None

            self._speech_condition.notify_all()
        self._notify_transcription({
            "type": "speech", "id": event_id,
            "status": "final", "text": text, "revision": revision,
        }, observed_ns=observed_ns)
        self._log(f"queued speech event revision={revision}")
        return True

    def _listen(self) -> None:
        while not self._stop.is_set():
            if self._muted.is_set():
                self._stop.wait(0.1)
                continue
            if self._microphone_failed.is_set():
                self._notify_state("Voice error", available=False)
                self._stop.wait(0.1)
                continue
            if not self._muted.is_set():
                self._notify_state("Connecting to voice service", available=False)
            self._listen_session()
            if (not self._stop.is_set() and not self._restart_for_main.is_set()
                    and self._worker_drain_deadline is None):
                self._stop.wait(0.1 if self._muted.is_set() else 1)
        self._notify_state("Voice stopped", available=False)

    def _listen_session(self) -> None:
        if self._stop.is_set() or self._muted.is_set() or self._microphone_failed.is_set():
            return
        connection = None
        sender: threading.Thread | None = None
        failure_status = "Voice unavailable"
        self._session_ready.clear()
        self._discard_audio()
        self._clear_requested.clear()
        self._capture_failed.clear()
        with self._diagnostic_lock:
            self._awaiting_text = None
        with self._lock:
            self._restart_for_main.clear()
            self._session_invalidated = False
            self._worker_drain_deadline = None
            self._pending_timings.clear()
            session_generation = self._generation
        try:
            import websocket

            with self._lock:
                paused_item_id = (
                    self._paused_source_item_id
                    if self._paused_source_generation is not None
                    and self._paused_source_generation != session_generation else None
                )
                self._completed_transcription_ids.clear()
                self._discarded_transcription_ids.clear()
                if paused_item_id is not None:
                    self._discarded_transcription_ids.add(paused_item_id)
                    self._paused_source_item_id = None
                    self._paused_source_generation = None
                self._legacy_transcription_id = None
                self._audio_generation = -1
            self._log("connecting to Nemotron WebSocket")
            connection = websocket.WebSocket(enable_multithread=True)
            connection.connect(self.url, timeout=5)
            self._connection = connection
            connection.settimeout(0.5)
            self._log("WebSocket connected; waiting for ASR session.created")
            capture_started = False
            while not self._stop.is_set() and not self._restart_due():
                try:
                    payload = connection.recv()
                except websocket.WebSocketTimeoutException:
                    if self._close_requested.is_set():
                        if (self._muted.is_set()
                                and time.monotonic() < self._pause_drain_deadline):
                            continue
                        self._close_requested.clear()
                        break
                    if self._capture_failed.is_set():
                        failure_status = "Voice error"
                        raise RuntimeError("Audio sender failed or its bounded queue overflowed")
                    continue
                if self._capture_failed.is_set():
                    failure_status = "Voice error"
                    raise RuntimeError("Audio sender failed or its bounded queue overflowed")
                if (self._close_requested.is_set() and not self._muted.is_set()):
                    self._close_requested.clear()
                    if not isinstance(payload, str):
                        break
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
                    if self._microphone_failed.is_set():
                        failure_status = "Voice error"
                        raise RuntimeError("Qt microphone capture is unavailable")
                    with self._lock:
                        if self._muted.is_set() or session_generation != self._generation:
                            break
                        self._session_started_ns = time.monotonic_ns()
                        self._available = True
                        self._session_ready.set()
                    sender = threading.Thread(
                        target=self._send_audio, args=(connection, websocket),
                        name="battlegazer-audio-sender", daemon=True,
                    )
                    sender.start()
                    capture_started = True
                    self._notify_state("Muted" if self.muted else "Listening", available=self._available)
                elif event_type == "conversation.item.input_audio_transcription.delta":
                    delta = event.get("delta", "")
                    item_id = event.get("item_id")
                    item_id = item_id if isinstance(item_id, str) and item_id else None
                    key = item_id or self._legacy_transcription_id or "legacy"
                    full_transcript = event.get("transcript")
                    with self._lock:
                        generation = session_generation
                        stale_item = (key in self._discarded_transcription_ids
                                      or key in self._completed_transcription_ids)
                        paused_result = (
                            (self._muted.is_set()
                             or self._audio_generation != self._generation)
                            and generation == self._paused_source_generation
                            and not stale_item
                            and self._paused_continuation_item_id is None
                            and (self._paused_source_item_id is None
                                 or item_id is None or item_id == self._paused_source_item_id)
                            and (isinstance(full_transcript, str)
                                 or isinstance(delta, str) and bool(delta))
                        )
                        accepting = (not stale_item and not self._muted.is_set()
                                     and not self._capture_failed.is_set()
                                     and not self._microphone_failed.is_set()
                                     and generation == self._generation
                                     and self._audio_generation == generation)
                        previous = self._transcription_drafts.get(key)
                        if paused_result:
                            previous_paused = (
                                self._paused_fragment[1]
                                if self._paused_fragment is not None else ""
                            )
                            had_draft = self._paused_had_draft
                            source_text = (full_transcript if isinstance(full_transcript, str)
                                           else self._paused_source_text + delta)
                            self._paused_source_text = source_text
                            if self._paused_fragment is None:
                                self._utterance_number += 1
                                self._paused_fragment = (
                                    f"voice-draft-{self._utterance_number}", "",
                                )
                                self._paused_had_draft = True
                            self._paused_fragment = (
                                self._paused_fragment[0],
                                join_speech(self._paused_source_base_text, source_text),
                            )
                            draft_id = self._paused_fragment[0]
                            transcript = self._paused_fragment[1]
                            changed = transcript != previous_paused
                            if not had_draft:
                                self._paused_source_item_id = item_id
                                self._paused_source_generation = generation
                        elif accepting and (isinstance(full_transcript, str) or isinstance(delta, str) and delta):
                            if previous is None:
                                if self._paused_fragment is not None and self._paused_continuation_item_id is None:
                                    draft_id = self._paused_fragment[0]
                                    self._paused_base_text = self._paused_fragment[1]
                                    self._paused_continuation_item_id = key
                                else:
                                    self._utterance_number += 1
                                    draft_id = f"voice-draft-{self._utterance_number}"
                                if not isinstance(item_id, str):
                                    self._legacy_transcription_id = key
                                previous_text = ""
                            else:
                                draft_id, previous_text = previous
                            continuation = (full_transcript if isinstance(full_transcript, str)
                                            else (previous_text[len(self._paused_base_text):]
                                                  if self._paused_continuation_item_id == key
                                                  else previous_text) + delta)
                            transcript = (
                                join_speech(self._paused_base_text, continuation)
                                if self._paused_continuation_item_id == key
                                else continuation
                            )
                            changed = transcript != previous_text
                            if transcript:
                                self._transcription_drafts[key] = (draft_id, transcript)
                                # A second mute can reassign the paused ID before notification.
                                # Keep this revision's original timestamp with its text.
                                draft_started_ns = self._draft_started_ns.get(draft_id)
                            elif previous is not None:
                                self._transcription_drafts.pop(key, None)
                        else:
                            transcript = ""
                            draft_id = ""
                            changed = False
                    if paused_result and changed:
                        self._notify_transcription({
                            "type": "speech", "id": draft_id, "status": "draft",
                            "text": transcript,
                        })
                    if accepting and (isinstance(full_transcript, str)
                                      or isinstance(delta, str) and delta) and changed:
                        if transcript:
                            self._notify_transcription({
                                "type": "speech", "id": draft_id, "status": "draft",
                                "text": transcript,
                            }, observed_ns=draft_started_ns)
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
                        generation = session_generation
                        stale_item = (key in self._discarded_transcription_ids
                                      or key in self._completed_transcription_ids)
                        paused_result = (
                            (self._muted.is_set()
                             or self._audio_generation != self._generation)
                            and generation == self._paused_source_generation
                            and self._paused_continuation_item_id is None
                            and not stale_item
                            and (self._paused_source_item_id is None
                                 or item_id is None or item_id == self._paused_source_item_id)
                        )
                        accepting = (not stale_item and not self._muted.is_set()
                                     and not self._capture_failed.is_set()
                                     and not self._microphone_failed.is_set()
                                     and generation == self._generation
                                     and self._audio_generation == generation)
                        if paused_result:
                            transcript = event.get("transcript")
                            if isinstance(transcript, str) and transcript.strip():
                                if self._paused_had_draft or self._paused_fragment is not None:
                                    self._paused_had_draft = True
                                    self._paused_source_text = transcript
                                    if self._paused_fragment is None:
                                        self._utterance_number += 1
                                        self._paused_fragment = (
                                            f"voice-draft-{self._utterance_number}", "",
                                        )
                                    self._paused_fragment = (
                                        self._paused_fragment[0],
                                        join_speech(self._paused_source_base_text, transcript),
                                    )
                                    paused_draft = self._paused_fragment
                                    paused_final_event = None
                                else:
                                    self._utterance_number += 1
                                    paused_draft = None
                                    event_id = (
                                        self._paused_fragment[0]
                                        if self._paused_fragment is not None
                                        else f"voice-draft-{self._utterance_number}"
                                    )
                                    paused_final_event = (transcript, event_id)
                                if isinstance(item_id, str):
                                    self._completed_transcription_ids.append(item_id)
                            else:
                                paused_draft = None
                                paused_final_event = None
                            if isinstance(item_id, str):
                                self._discarded_transcription_ids.add(item_id)
                        else:
                            paused_draft = None
                            paused_final_event = None
                        if accepting:
                            draft = self._transcription_drafts.get(key)
                            if not isinstance(item_id, str):
                                self._legacy_transcription_id = None
                            if isinstance(item_id, str):
                                self._completed_transcription_ids.append(item_id)
                            while self._pending_timings and self._pending_timings[0][0] < generation:
                                self._pending_timings.popleft()
                            if self._pending_timings and self._pending_timings[0][0] == generation:
                                _, start_ms, end_ms, silence_before_ms = self._pending_timings.popleft()
                                timing = (start_ms, end_ms, silence_before_ms)
                        else:
                            draft = None
                    if paused_draft is not None:
                        self._notify_transcription({
                            "type": "speech", "id": paused_draft[0], "status": "draft",
                            "text": paused_draft[1],
                        })
                    if paused_final_event is not None:
                        self._finalize(
                            paused_final_event[0], generation, event_id=paused_final_event[1],
                            allow_paused=True, transcription_key=key,
                        )
                    if accepting:
                        transcript = event.get("transcript")
                        if isinstance(transcript, str) and transcript.strip():
                            continuation_item = self._paused_continuation_item_id == key
                            if draft is None and continuation_item:
                                draft_id = self._paused_fragment[0] if self._paused_fragment else None
                            elif draft is None:
                                with self._lock:
                                    if self._paused_fragment is not None and self._paused_continuation_item_id is None:
                                        self._paused_base_text = self._paused_fragment[1]
                                        self._paused_continuation_item_id = key
                                        continuation_item = True
                                        draft_id = self._paused_fragment[0]
                                    else:
                                        self._utterance_number += 1
                                        draft_id = f"voice-draft-{self._utterance_number}"
                            else:
                                draft_id = draft[0]
                                continuation_item = self._paused_continuation_item_id == key
                            final_text = (
                                join_speech(self._paused_base_text, transcript)
                                if continuation_item else transcript
                            )
                            if draft_id is not None:
                                finalized = self._finalize(
                                    final_text, generation,
                                    None if continuation_item else timing, draft_id,
                                    transcription_key=key, clear_paused=continuation_item,
                                )
                            else:
                                finalized = False
                            if not finalized and draft is not None:
                                with self._lock:
                                    if (not self._muted.is_set()
                                            and self._generation == generation
                                            and self._transcription_drafts.get(key) == draft):
                                        self._transcription_drafts.pop(key, None)
                                        clear_draft = True
                                    else:
                                        clear_draft = False
                                if clear_draft:
                                    self._notify_transcription({
                                        "type": "speech", "id": draft[0], "status": "clear", "text": "",
                                    })
                        elif draft is not None and self._paused_continuation_item_id != key:
                            with self._lock:
                                if (not self._muted.is_set()
                                        and self._transcription_drafts.get(key) == draft):
                                    self._transcription_drafts.pop(key, None)
                                    clear_draft = True
                                else:
                                    clear_draft = False
                            if clear_draft:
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
            self._session_ready.clear()
            self._discard_audio()
            with self._lock:
                self._available = False
                self._session_started_ns = None
                same_session = session_generation == self._generation
                if (not self._muted.is_set()
                        and self._paused_source_generation is not None
                        and self._paused_source_generation != session_generation):
                    self._paused_source_generation = None
                    self._paused_source_item_id = None
            if same_session and not self._muted.is_set():
                preserve_paused = not (
                    self._stop.is_set() or self._microphone_failed.is_set()
                    or self._capture_failed.is_set()
                )
                self._clear_transcription_drafts(preserve_paused=preserve_paused)
            if self._muted.is_set():
                failure_status = "Muted"
                self._notify_state("Muted", available=False)
            elif not self._stop.is_set():
                self._notify_state(failure_status, available=False)
            self._log("voice worker shutting down")
            if sender is not None:
                sender.join(timeout=1)
            if connection is not None:
                try:
                    connection.close()
                except OSError:
                    pass
            self._connection = None
            self._close_requested.clear()
            self._log("voice worker stopped")

    def _send_audio(self, connection: object, websocket: object) -> None:
        try:
            total_bytes = 0
            last_report = time.monotonic()
            with self._diagnostic_lock:
                last_report_captured = self._captured_bytes
                last_report_sent = self._sent_bytes
            timeline_origin = time.monotonic()
            stream_bytes = 0
            speech_active = False
            silence_bytes = 0
            speech_start_ms: int | None = None
            speech_end_ms: int | None = None
            last_speech_end_ms = 0
            while not self._stop.is_set() and self._session_ready.is_set():
                if self._clear_requested.is_set():
                    self._clear_requested.clear()
                    connection.send(json.dumps({"type": "input_audio_buffer.clear"}))
                    speech_active = False
                    silence_bytes = 0
                    speech_start_ms = None
                    speech_end_ms = None
                    if self._capture_failed.is_set():
                        break
                try:
                    chunk, chunk_generation = self._audio_queue.get(timeout=0.1)
                except Empty:
                    if self._capture_failed.is_set():
                        break
                    continue
                if self._clear_requested.is_set():
                    self._clear_requested.clear()
                    connection.send(json.dumps({"type": "input_audio_buffer.clear"}))
                    speech_active = False
                    silence_bytes = 0
                    speech_start_ms = None
                    speech_end_ms = None
                    if self._capture_failed.is_set():
                        break
                if (not self._session_ready.is_set() or self._capture_failed.is_set()
                        or self._muted.is_set() or chunk_generation != self._generation):
                    continue
                capture_time = time.monotonic()
                chunk_end_time = max(
                    capture_time, timeline_origin + (stream_bytes + len(chunk)) / 32000,
                )
                chunk_end_ms = round((chunk_end_time - timeline_origin) * 1000)
                chunk_start_ms = max(0, chunk_end_ms - round(len(chunk) * 1000 / 32000))
                if self._audio_generation != chunk_generation:
                    self._discarded_transcription_ids.discard("legacy")
                if self._muted.is_set() or chunk_generation != self._generation:
                    continue
                connection.send(chunk, opcode=websocket.ABNF.OPCODE_BINARY)
                sent_at = time.monotonic()
                with self._lock:
                    still_current = not self._muted.is_set() and chunk_generation == self._generation
                    if still_current:
                        self._audio_generation = chunk_generation
                if not still_current:
                    continue
                total_bytes += len(chunk)
                sample_count = len(chunk) // 2
                samples = struct.unpack(f"<{sample_count}h", chunk[:sample_count * 2]) if sample_count else ()
                rms = (sum(sample * sample for sample in samples) / max(1, sample_count)) ** 0.5
                with self._diagnostic_lock:
                    self._sent_bytes += len(chunk)
                    self._last_sent = sent_at
                    if rms >= VOICE_RMS_THRESHOLD and self._awaiting_text is None:
                        self._awaiting_text = sent_at
                stream_bytes += len(chunk)
                now = sent_at
                if self.endpointing_mode == "server":
                    if now - last_report >= 5:
                        self._report_audio_diagnostics(last_report_captured, last_report_sent)
                        with self._diagnostic_lock:
                            last_report_captured = self._captured_bytes
                            last_report_sent = self._sent_bytes
                        last_report = now
                    continue
                if rms >= VOICE_RMS_THRESHOLD:
                    if not speech_active:
                        speech_start_ms = chunk_start_ms
                    speech_active = True
                    silence_bytes = 0
                    speech_end_ms = chunk_end_ms
                elif speech_active:
                    silence_bytes += len(chunk)
                    if silence_bytes >= VOICE_SILENCE_BYTES:
                        current = not self._muted.is_set() and chunk_generation == self._generation
                        if current:
                            start_ms = speech_start_ms if speech_start_ms is not None else chunk_start_ms
                            end_ms = speech_end_ms if speech_end_ms is not None else start_ms
                            silence_before_ms = max(0, start_ms - last_speech_end_ms)
                            with self._lock:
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
                if now - last_report >= 5:
                    if self.debug:
                        self._log(f"audio streaming: {total_bytes} bytes sent; current RMS={rms:.0f}, "
                                  f"speech_active={speech_active}, silence_bytes={silence_bytes}")
                    self._report_audio_diagnostics(last_report_captured, last_report_sent)
                    with self._diagnostic_lock:
                        last_report_captured = self._captured_bytes
                        last_report_sent = self._sent_bytes
                    last_report = now
        except Exception as exc:
            if not self._stop.is_set():
                self._log(f"audio forwarding error: {type(exc).__name__}: {exc}", always=True)
                self._capture_failed.set()
                if self._connection is not None:
                    self._close_requested.set()
        finally:
            if self._clear_requested.is_set():
                self._clear_requested.clear()
                try:
                    connection.send(json.dumps({"type": "input_audio_buffer.clear"}))
                except Exception as exc:
                    if not self._stop.is_set():
                        self._log(f"could not clear server audio buffer: {exc}")

    def _report_audio_diagnostics(self, previous_captured: int, previous_sent: int) -> None:
        if not self.debug:
            return
        now = time.monotonic()
        if now - self._diagnostic_time < 5:
            return
        with self._diagnostic_lock:
            captured = self._captured_bytes - previous_captured
            sent = self._sent_bytes - previous_sent
            captured_total = self._captured_bytes
            sent_total = self._sent_bytes
        previous_captured = captured_total
        previous_sent = sent_total
        self._diagnostic_time = now
        with self._audio_input_lock:
            queued = self._audio_queue.qsize() * self.AUDIO_CHUNK_BYTES + len(self._audio_pending)
        self._log(f"captured: {captured} bytes, sent: {sent} bytes, "
                  f"queued: {queued} bytes, overruns: {self._overruns}")
