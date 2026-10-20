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


if __name__ == "__main__":
    unittest.main()
