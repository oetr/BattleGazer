from __future__ import annotations

import os
import unittest
from unittest.mock import patch

from conversation_window import ConversationHistory, create_conversation_window
from qwen_agent import compact_history, run_turn
from voice_input import SpeechEvent, VoiceInput


class ConversationWindowTests(unittest.TestCase):
    def test_message_and_tool_ids_update_in_order_outside_compactable_context(self) -> None:
        visible = ConversationHistory()
        visible.apply({"type": "message", "id": "user-1", "role": "user", "text": "Hello"})
        visible.apply({"type": "message", "id": "assistant-1", "role": "assistant", "text": "Thinking"})
        visible.apply({"type": "tool", "id": "tool-1", "name": "click", "description": "Click at (2, 3)", "status": "proposed"})
        visible.apply({"type": "tool", "id": "tool-1", "name": "click", "description": "Click at (2, 3)", "status": "completed"})
        visible.apply({"type": "message", "id": "assistant-1", "role": "assistant", "text": "Done"})

        context = [
            {"role": "system", "content": "prompt"},
            {"role": "user", "content": "old " * 500},
            {"role": "assistant", "content": "answer " * 500},
            {"role": "user", "content": "current"},
            {"role": "assistant", "content": "current result"},
            {"role": "user", "content": "new task"},
        ]
        compacted = compact_history(
            context,
            lambda prompt, tools: {"content": '{"durable_additions":[],"durable_updates":[],"durable_removals":[],"working_summary":"older turn summarized"}'},
            lambda messages: sum(len(str(message.get("content", ""))) for message in messages),
            compact_when=100,
        )
        self.assertTrue(compacted)
        items, before = visible.latest()
        self.assertEqual(before, 0)
        self.assertEqual([item["id"] for item in items], ["user-1", "assistant-1", "tool-1"])
        self.assertEqual(items[1]["text"], "Done")
        self.assertEqual(items[2]["status"], "completed")

    def test_speech_draft_final_and_delivery_keep_one_bubble(self) -> None:
        history = ConversationHistory()
        history.apply({"type": "speech", "id": "voice-draft-1", "status": "draft", "text": "Open"})
        history.apply({"type": "speech", "id": "voice-draft-1", "status": "draft", "text": "Open the"})
        history.apply({"type": "speech", "id": "voice-draft-1", "status": "final", "text": "Open the correct page"})
        history.apply({"type": "speech", "id": "voice-draft-1", "status": "sent", "text": "Open the correct page"})
        items, _ = history.latest()
        self.assertEqual(len(items), 1)
        self.assertEqual(items[0]["text"], "Open the correct page")
        self.assertEqual(items[0]["status"], "sent")

        voice = VoiceInput()
        updates = []
        voice._transcription_callback = updates.append
        voice._audio_generation = voice._generation
        voice._draft_id = "voice-draft-1"
        voice._utterance_number = 1
        voice._notify_transcription({"type": "speech", "id": "voice-draft-1", "status": "draft", "text": "Open"})
        with patch.object(voice, "_snapshot", return_value=(None, None)):
            voice._finalize("Open the correct page", voice._generation)
        self.assertEqual(updates[-1]["status"], "final")
        self.assertEqual(updates[-1]["text"], "Open the correct page")
        self.assertEqual(voice.events_since(0)[0].event_id, "voice-draft-1")

    def test_mute_clears_inflight_transcript_and_stops_outgoing_audio(self) -> None:
        updates = []
        voice = VoiceInput(on_transcription=updates.append)
        voice._audio_generation = voice._generation
        voice._notify_transcription({"type": "speech", "id": "voice-draft-1", "status": "draft", "text": "partial"})
        stale_generation = voice._generation
        voice.set_muted(True)
        voice._finalize("must not deliver", stale_generation)
        self.assertTrue(voice.muted)
        self.assertEqual(updates[-1]["status"], "clear")
        self.assertEqual(voice.events_since(0), [])

        class Recorder:
            def __init__(self) -> None:
                self.stdout = __import__("io").BytesIO(b"\x10\x00" * 1600)

            @staticmethod
            def poll() -> int:
                return 0

        class Connection:
            def __init__(self) -> None:
                self.sent = []

            def send(self, payload, opcode=None) -> None:
                self.sent.append((payload, opcode))

        import threading
        import time
        recorder, connection = Recorder(), Connection()
        voice._stop = threading.Event()
        def stop_after_read(*args):
            result = original_read(*args)
            voice._stop.set()
            return result
        original_read = recorder.stdout.read
        recorder.stdout.read = stop_after_read
        voice._send_audio(recorder, connection, type("WS", (), {"ABNF": type("ABNF", (), {"OPCODE_BINARY": 2})}))
        self.assertFalse(any(isinstance(payload, bytes) for payload, _ in connection.sent))
        voice.set_muted(False)
        self.assertFalse(voice.muted)

    def test_voice_worker_observes_socket_mute_state_independently(self) -> None:
        updates = []
        voice = VoiceInput(on_state=updates.append)
        states = iter(({"muted": True, "available": True, "status": "Muted"},))
        from unittest.mock import patch
        import threading
        voice._stop = threading.Event()
        def read_state(request, path=None):
            state = next(states)
            voice._stop.set()
            return state

        with patch("voice_input.send_command", side_effect=read_state):
            voice._stop.clear()
            voice._watch_microphone_state()
        self.assertTrue(voice.muted)
        self.assertEqual(updates[-1]["status"], "Muted")

    def test_tool_reconsideration_cancels_only_unexecuted_proposal(self) -> None:
        events = []
        responses = iter((
            {"tool_calls": [{"id": "pending", "function": {"name": "click", "arguments": '{"button":"left"}'}}]},
            {"content": "Cancelled."},
        ))
        class FakeVoice:
            def __init__(self) -> None:
                self.delivered = False
                self.pending = False

            def events_since(self, revision):
                if self.pending and not self.delivered:
                    self.delivered = True
                    return [SpeechEvent(1, "stop", event_id="speech-1")]
                return []

            @staticmethod
            def debug_log(message):
                return None

        voice = FakeVoice()
        def ask(messages, tools):
            response = next(responses)
            if response.get("tool_calls"):
                voice.pending = True
            return response

        result = run_turn(
            [{"role": "user", "content": "Click."}],
            ask,
            lambda name, args: {"ok": True},
            voice=voice,
            speech_cursor=[0],
            on_conversation_event=events.append,
        )
        self.assertEqual(result, "Cancelled.")
        self.assertEqual(sum(event.get("status") == "completed" for event in events), 0)
        cancelled = [event for event in events if event.get("status") == "cancelled"]
        self.assertEqual([event["id"] for event in cancelled], ["tool-pending"])

    def test_equivalent_replacement_tool_call_has_a_new_proposal_identity(self) -> None:
        events = []
        equivalent = '{"button":"left"}'
        responses = iter((
            {"tool_calls": [{"id": "first-id", "function": {"name": "click", "arguments": equivalent}}]},
            {"tool_calls": [{"id": "replacement-id", "function": {"name": "click", "arguments": equivalent}}]},
            {"content": "Done."},
        ))

        class FakeVoice:
            delivered = False
            ready = False

            def events_since(self, revision):
                if self.ready and not self.delivered:
                    self.delivered = True
                    return [SpeechEvent(1, "continue", event_id="speech-1")]
                return []

            @staticmethod
            def debug_log(message):
                return None

        actions = []
        fake_voice = FakeVoice()

        def ask(messages, tools):
            response = next(responses)
            if response.get("tool_calls") and response["tool_calls"][0]["id"] == "first-id":
                fake_voice.ready = True
            return response

        result = run_turn(
            [{"role": "user", "content": "Click."}],
            ask,
            lambda name, arguments: actions.append((name, arguments)) or {"ok": True},
            voice=fake_voice, speech_cursor=[0], on_conversation_event=events.append,
        )

        self.assertEqual(result, "Done.")
        self.assertEqual(len(actions), 1)
        self.assertEqual(actions[0][0], "click")
        by_id = {}
        for event in events:
            if event.get("type") == "tool":
                by_id.setdefault(event["id"], []).append(event["status"])
        self.assertEqual(by_id["tool-first-id"], ["proposed", "cancelled"])
        self.assertEqual(by_id["tool-replacement-id"], ["proposed", "running", "completed"])

    def test_offscreen_window_can_hide_reopen_and_handles_large_history(self) -> None:
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        os.environ.setdefault("QTWEBENGINE_DISABLE_SANDBOX", "1")
        from PySide6.QtCore import QSettings
        from PySide6.QtWidgets import QApplication

        app = QApplication.instance() or QApplication([])
        history = ConversationHistory()
        for index in range(2500):
            history.apply({"type": "message", "id": f"m{index}", "role": "assistant", "text": f"line {index}"})
        latest, before = history.latest()
        older, next_before = history.older(before)
        self.assertEqual(len(latest), 50)
        self.assertEqual(len(older), 40)
        self.assertEqual(next_before, 2410)
        settings = QSettings("BattleGazerTests", "ConversationWindow")
        window = create_conversation_window(
            history, settings,
            lambda: {"muted": False, "available": True, "status": "Listening"},
            lambda muted: None,
            lambda text: None,
        )
        window.resize(740, 520)
        window.show()
        app.processEvents()
        self.assertTrue(window.isVisible())
        window.hide()
        app.processEvents()
        window.show()
        app.processEvents()
        self.assertTrue(window.isVisible())
        self.assertIn("textContent", __import__("conversation_window").HTML)
        self.assertNotIn("innerHTML", __import__("conversation_window").HTML)
        window.close()
        app.processEvents()


if __name__ == "__main__":
    unittest.main()
