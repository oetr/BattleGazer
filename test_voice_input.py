from __future__ import annotations

import io
import json
import struct
import unittest
import threading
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
        self.assertTrue(all(opcode == fake_websocket.ABNF.OPCODE_BINARY
                            for _, opcode in connection.sent if isinstance(_, bytes)))


if __name__ == "__main__":
    unittest.main()
