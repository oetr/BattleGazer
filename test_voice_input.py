from __future__ import annotations

import io
import json
import struct
import unittest
import threading
import time
from unittest.mock import patch
from contextlib import redirect_stderr
from io import StringIO
from types import SimpleNamespace

from voice_input import VOICE_SILENCE_BYTES, VoiceInput


class VoiceInputTests(unittest.TestCase):
    def test_detailed_voice_logs_are_opt_in(self) -> None:
        voice = VoiceInput(debug=False)
        output = StringIO()
        with redirect_stderr(output):
            voice.debug_log("hidden by default")
        self.assertEqual(output.getvalue(), "")

        voice.debug = True
        with redirect_stderr(output):
            voice.debug_log("visible with debug enabled")
        self.assertIn("visible with debug enabled", output.getvalue())

    def test_audio_silence_commits_each_finalized_utterance(self) -> None:
        silence = b"\0" * 3200
        speech = struct.pack("<1600h", *([2000, -2000] * 800))
        silence_run = silence * (VOICE_SILENCE_BYTES // len(silence))
        audio = silence + speech + silence_run
        audio += speech + silence_run

        class Recorder:
            stdout = io.BytesIO(audio)

            @staticmethod
            def poll() -> int:
                return 0

        class Connection:
            def __init__(self) -> None:
                self.sent = []

            def send(self, payload, opcode=None) -> None:
                self.sent.append((payload, opcode))

        fake_websocket = SimpleNamespace(ABNF=SimpleNamespace(OPCODE_BINARY=2))
        connection = Connection()
        voice = VoiceInput(debug=False)
        voice._stop = threading.Event()

        voice._send_audio(Recorder(), connection, fake_websocket)

        commits = [json.loads(payload) for payload, opcode in connection.sent
                   if opcode is None]
        self.assertEqual(
            commits,
            [
                {"type": "input_audio_buffer.commit"},
                {"type": "input_audio_buffer.commit"},
            ],
        )
        timings = list(voice._pending_timings)
        self.assertEqual(len(timings), 2)
        self.assertLessEqual(timings[0][1], timings[0][2])
        self.assertLess(timings[0][1], timings[1][1])
        self.assertGreaterEqual(timings[1][3], 900)
        self.assertTrue(all(opcode == fake_websocket.ABNF.OPCODE_BINARY
                            for _, opcode in connection.sent if isinstance(_, bytes)))

    def test_wait_for_finalized_speech_and_timeout(self) -> None:
        voice = VoiceInput()
        result = []
        waiting = threading.Event()

        def wait_for_speech():
            waiting.set()
            result.append(voice.wait_for_events_since(0, 500))

        with patch.object(voice, "_snapshot", return_value=(None, None)):
            listener = threading.Thread(target=wait_for_speech)
            listener.start()
            self.assertTrue(waiting.wait(0.5))
            voice._finalize("continue the request", timing=(1200, 1700, 800))
            listener.join(0.5)

        self.assertFalse(listener.is_alive())
        self.assertEqual(result[0][0], "speech")
        event = result[0][1][0]
        self.assertEqual((event.start_ms, event.end_ms, event.silence_before_ms),
                         (1200, 1700, 800))

        started = time.monotonic()
        status, events = voice.wait_for_events_since(1, 80)
        elapsed = time.monotonic() - started
        self.assertEqual((status, events), ("timeout", []))
        self.assertGreaterEqual(elapsed, 0.04)
        self.assertLess(elapsed, 0.5)

    def test_muting_and_stopping_wake_a_blocked_speech_listener(self) -> None:
        for action, expected in ((lambda voice: voice.set_muted(True), "muted"),
                                 (lambda voice: voice.stop(), "stopped")):
            with self.subTest(expected=expected):
                voice = VoiceInput()
                result = []
                ready = threading.Event()

                def wait_for_speech():
                    ready.set()
                    result.append(voice.wait_for_events_since(0, 1000))

                listener = threading.Thread(target=wait_for_speech)
                listener.start()
                self.assertTrue(ready.wait(0.5))
                action(voice)
                listener.join(0.5)
                self.assertFalse(listener.is_alive())
                self.assertEqual(result[0], (expected, []))

    def test_muted_startup_processes_nemotron_handshake_and_starts_capture_once(self) -> None:
        import json

        class FakeWebSocket:
            class WebSocketTimeoutException(Exception):
                pass

            class ABNF:
                OPCODE_BINARY = 2

            instances = []
            WebSocket = None

            def __init__(self, **kwargs):
                self.events = iter((
                    json.dumps({"type": "session.created", "session": {"id": "s"}}),
                    json.dumps({"type": "session.updated"}),
                ))
                self.sent = []
                self.closed = False
                self.__class__.instances.append(self)

            def connect(self, url, timeout):
                self.url = url

            def settimeout(self, timeout):
                self.timeout = timeout

            def recv(self):
                try:
                    return next(self.events)
                except StopIteration:
                    voice._stop.set()
                    return json.dumps({"type": "stop"})

            def send(self, payload, opcode=None):
                self.sent.append((payload, opcode))

            def close(self):
                self.closed = True

        FakeWebSocket.WebSocket = FakeWebSocket
        voice = VoiceInput(muted=True)
        capture_calls = []
        fake_recorder = type("Recorder", (), {"poll": staticmethod(lambda: 0), "stdout": None})()
        fake_sender = threading.Thread(target=lambda: None)
        fake_sender.start()

        def start_capture(connection, websocket):
            capture_calls.append((connection, websocket))
            return fake_recorder, fake_sender

        with patch.dict("sys.modules", {"websocket": FakeWebSocket}), \
                patch.object(voice, "_start_capture", side_effect=start_capture), \
                patch.object(voice, "_notify_state"):
            voice._stop.clear()
            voice._listen()

        connection = FakeWebSocket.instances[-1]
        self.assertEqual(len(capture_calls), 1)
        self.assertEqual(json.loads(connection.sent[0][0]), {
            "type": "session.update", "session": {"sample_rate": 16000, "automatic_punctuation": True},
        })
        self.assertTrue(connection.closed)

    def test_stale_muted_fragment_is_rejected_after_unmute_and_new_audio(self) -> None:
        voice = VoiceInput()
        updates = []
        voice._transcription_callback = updates.append
        voice._audio_generation = voice._generation
        voice._partial_text = "unfinished"
        voice.set_muted(True, 1)
        voice.set_muted(False, 2)
        voice._audio_generation = voice._generation
        voice._finalize("old utterance", generation=0)
        voice._finalize("new utterance", generation=voice._generation)

        self.assertEqual([event["status"] for event in updates], ["clear", "final"])
        self.assertEqual(updates[-1]["text"], "new utterance")
        self.assertEqual([event.text for event in voice.events_since(0)], ["new utterance"])

    def test_audio_chunk_read_before_mute_is_not_forwarded_after_unmute(self) -> None:
        class Recorder:
            def __init__(self):
                self.stdout = io.BytesIO(b"\x01\0" * 1600)

            @staticmethod
            def poll():
                return 0

        class Connection:
            def __init__(self):
                self.sent = []

            def send(self, payload, opcode=None):
                self.sent.append((payload, opcode))

        recorder = Recorder()
        original_read = recorder.stdout.read
        voice = VoiceInput()
        voice._stop.clear()
        voice._generation = 0
        connection = Connection()

        def read_then_toggle(size):
            chunk = original_read(size)
            voice.set_muted(True, 1)
            voice.set_muted(False, 2)
            voice._stop.set()
            return chunk

        recorder.stdout.read = read_then_toggle
        voice._send_audio(recorder, connection, type("WS", (), {"ABNF": type("ABNF", (), {"OPCODE_BINARY": 2})}))
        self.assertFalse(any(isinstance(payload, bytes) for payload, _ in connection.sent))

    def test_older_socket_request_generation_cannot_unmute_newer_mute(self) -> None:
        updates = []
        voice = VoiceInput(on_state=updates.append, muted=True, request_generation=8)
        voice.set_muted(False, 7)
        self.assertTrue(voice.muted)
        self.assertEqual(voice._request_generation, 8)
        voice.set_muted(False, 9)
        self.assertFalse(voice.muted)
        self.assertEqual(updates[-1]["request_generation"], 9)

    def test_connection_readiness_and_failure_are_reported_without_stopping_reconnect_loop(self) -> None:
        voice = VoiceInput()
        states = []
        voice._state_callback = states.append

        class FakeWebSocket:
            class WebSocketTimeoutException(Exception):
                pass

            class ABNF:
                OPCODE_BINARY = 2

            WebSocket = None

            def __init__(self, **kwargs):
                self.events = iter((
                    json.dumps({"type": "session.created", "session": {"id": "session"}}),
                    json.dumps({"type": "session.updated"}),
                    json.dumps({"type": "error", "error": {"message": "ASR failed"}}),
                ))

            def connect(self, url, timeout):
                return None

            def settimeout(self, timeout):
                return None

            def recv(self):
                return next(self.events)

            def send(self, payload, opcode=None):
                return None

            def close(self):
                return None

        FakeWebSocket.WebSocket = FakeWebSocket
        sender = threading.Thread(target=lambda: None)
        sender.start()
        with patch.dict("sys.modules", {"websocket": FakeWebSocket}), \
                patch.object(voice, "_start_capture", return_value=(
                    type("Recorder", (), {"poll": staticmethod(lambda: 0), "stdout": None})(), sender
                )):
            voice._listen_session()

        self.assertEqual([state["status"] for state in states], ["Listening", "Voice error"])
        self.assertEqual([state["available"] for state in states], [True, False])
        self.assertFalse(voice._stop.is_set())

    def test_websocket_partial_updates_finalize_one_stable_draft(self) -> None:
        class FakeWebSocket:
            class WebSocketTimeoutException(Exception):
                pass

            class ABNF:
                OPCODE_BINARY = 2

            WebSocket = None

            def __init__(self, **kwargs):
                self.events = iter([
                    {"type": "session.created", "session": {"id": "session"}},
                    {"type": "session.updated"},
                    {"type": "conversation.item.input_audio_transcription.delta",
                     "item_id": "utterance", "delta": "Open"},
                    {"type": "conversation.item.input_audio_transcription.delta",
                     "item_id": "utterance", "delta": " the app"},
                    {"type": "conversation.item.input_audio_transcription.completed",
                     "item_id": "utterance", "transcript": "Open the app"},
                ])

            def connect(self, url, timeout):
                return None

            def settimeout(self, timeout):
                return None

            def recv(self):
                try:
                    return json.dumps(next(self.events))
                except StopIteration:
                    voice._stop.set()
                    return None

            def send(self, payload, opcode=None):
                return None

            def close(self):
                return None

        FakeWebSocket.WebSocket = FakeWebSocket
        voice = VoiceInput(on_transcription=lambda event: updates.append(dict(event)))
        updates = []
        recorder = type("Recorder", (), {"poll": staticmethod(lambda: 0), "stdout": None})()
        sender = threading.Thread(target=lambda: None)
        sender.start()

        def start_capture(connection, websocket):
            voice._audio_generation = voice._generation
            return recorder, sender

        with patch.dict("sys.modules", {"websocket": FakeWebSocket}), \
                patch.object(voice, "_snapshot", return_value=(None, None)), \
                patch.object(voice, "_start_capture", side_effect=start_capture):
            voice._listen_session()

        self.assertEqual([event["status"] for event in updates], ["draft", "draft", "final"])
        self.assertEqual([event["id"] for event in updates], ["voice-draft-0"] * 3)
        self.assertEqual([event["text"] for event in updates], ["Open", "Open the app", "Open the app"])
        self.assertEqual([event.text for event in voice.events_since(0)], ["Open the app"])


if __name__ == "__main__":
    unittest.main()
