from __future__ import annotations

import os
import json
import time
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

        self.assertEqual(history.apply({
            "type": "speech", "id": "voice-draft-1", "status": "clear", "text": "",
        })["status"], "sent")
        self.assertEqual(len(history), 1)

    def test_clear_removes_only_unfinished_speech_draft(self) -> None:
        history = ConversationHistory()
        history.apply({"type": "speech", "id": "unfinished", "status": "draft", "text": "partial"})
        history.apply({"type": "speech", "id": "finalized", "status": "final", "text": "complete"})
        history.apply({"type": "speech", "id": "sent", "status": "sent", "text": "delivered"})

        history.apply({"type": "speech", "id": "unfinished", "status": "clear", "text": ""})
        history.apply({"type": "speech", "id": "finalized", "status": "clear", "text": ""})
        history.apply({"type": "speech", "id": "sent", "status": "clear", "text": ""})
        items, _ = history.latest()

        self.assertEqual([(item["id"], item["status"]) for item in items], [
            ("finalized", "final"), ("sent", "sent"),
        ])

        voice = VoiceInput()
        updates = []
        voice._transcription_callback = updates.append
        voice._audio_generation = voice._generation
        voice._notify_transcription({"type": "speech", "id": "voice-draft-1", "status": "draft", "text": "Open"})
        with patch.object(voice, "_snapshot", return_value=(None, None)):
            voice._finalize("Open the correct page", voice._generation, event_id="voice-draft-1")
        self.assertEqual(updates[-1]["status"], "final")
        self.assertEqual(updates[-1]["text"], "Open the correct page")
        self.assertEqual(voice.events_since(0)[0].event_id, "voice-draft-1")

    def test_mute_preserves_inflight_transcript_and_stops_outgoing_audio(self) -> None:
        updates = []
        voice = VoiceInput(on_transcription=updates.append)
        voice._audio_generation = voice._generation
        voice._transcription_drafts["item-1"] = ("voice-draft-1", "partial")
        voice._notify_transcription({"type": "speech", "id": "voice-draft-1", "status": "draft", "text": "partial"})
        stale_generation = voice._generation
        voice.set_muted(True)
        voice._finalize("must not deliver", stale_generation)
        self.assertTrue(voice.muted)
        self.assertEqual(updates[-1]["status"], "draft")
        self.assertEqual(updates[-1]["text"], "partial")
        self.assertEqual(voice._paused_fragment, ("voice-draft-1", "partial"))
        self.assertEqual(voice.events_since(0), [])

        from queue import Queue
        voice._session_ready.set()
        voice.enqueue_audio(b"\x10\x00" * 1600)
        voice.set_muted(True)
        self.assertEqual(voice._audio_queue.qsize(), 0)
        self.assertEqual(voice._audio_pending, bytearray())
        voice.set_muted(False)
        self.assertFalse(voice.muted)

    def test_voice_mute_is_applied_locally_without_socket_polling(self) -> None:
        updates = []
        voice = VoiceInput(on_state=updates.append)
        voice.set_muted(True, 1)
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
        app.setQuitOnLastWindowClosed(False)
        history = ConversationHistory()
        for index in range(2500):
            history.apply({"type": "message", "id": f"m{index}", "role": "assistant", "text": f"line {index}"})
        latest, before = history.latest()
        older, next_before = history.older(before)
        self.assertEqual(len(latest), 50)
        self.assertEqual(len(older), 40)
        self.assertEqual(next_before, 2410)
        settings = QSettings("BattleGazerTests", "ConversationWindow")
        mute_requests = []
        window = create_conversation_window(
            history, settings,
            lambda: {"muted": False, "available": True, "status": "Listening"},
            lambda muted, generation: (mute_requests.append((muted, generation)) or {
                "muted": muted, "requested_muted": muted,
                "request_generation": generation, "pending": False,
                "available": True, "status": "Listening",
            }),
            lambda text: None,
        )
        window.resize(500, 520)
        window.show()
        app.processEvents()
        self.assertTrue(window.isVisible())
        window.hide()
        app.processEvents()
        window.show()
        app.processEvents()
        self.assertTrue(window.isVisible())
        self.assertIn("textContent", __import__("conversation_window").HTML)
        self.assertIn("var QWebChannel", __import__("conversation_window").HTML)
        window.close()
        app.processEvents()
        self.assertFalse(app.quitOnLastWindowClosed())

    def test_conversation_metadata_is_validated_and_forwarded(self) -> None:
        from gaze_overlay import OverlayApplication

        class Window:
            def __init__(self):
                self.metadata = []

            def set_conversation_metadata(self, metadata):
                self.metadata.append(dict(metadata))

        controller = object.__new__(OverlayApplication)
        controller.conversation_window = Window()
        controller.conversation_metadata_state = {}
        response = controller.conversation_metadata({
            "provider": " Local ", "model": " Test Model ", "context_tokens": 1234,
        })
        expected = {"provider": "Local", "model": "Test Model", "context_tokens": 1234}
        self.assertEqual(response, {"metadata": expected})
        self.assertEqual(controller.conversation_metadata_state, expected)
        self.assertEqual(controller.conversation_window.metadata, [expected])
        with self.assertRaises(ValueError):
            controller.conversation_metadata({"provider": "Local", "model": "x", "context_tokens": True})

    def test_requested_mute_generation_ignores_delayed_voice_ack(self) -> None:
        from gaze_overlay import OverlayApplication

        class Window:
            def __init__(self):
                self.states = []

            def set_microphone_state(self, state):
                self.states.append(dict(state))

        controller = object.__new__(OverlayApplication)
        controller.microphone_muted = False
        controller.microphone_available = True
        controller.microphone_status = "Listening"
        controller.microphone_request_generation = 0
        controller.microphone_pending = False
        controller.args = type("Args", (), {"socket": None})()
        controller.conversation_window = Window()

        with patch("desktop_control.send_command") as socket_command:
            requested = controller.set_microphone_muted(True, 4)
        socket_command.assert_not_called()

        self.assertTrue(requested["pending"])
        self.assertFalse(requested["acknowledged_muted"])
        controller._apply_voice_update({
            "muted": True, "available": True, "status": "Muted", "request_generation": 3,
        })
        self.assertTrue(controller.microphone_pending)
        self.assertFalse(controller.microphone_muted)
        controller._apply_voice_update({
            "muted": True, "available": True, "status": "Muted", "request_generation": 4,
        })
        self.assertFalse(controller.microphone_pending)
        self.assertTrue(controller.microphone_muted)
        controller._apply_voice_update({
            "muted": False, "available": True, "status": "Listening", "request_generation": 4,
        })
        controller.set_microphone_muted(True, 5)
        controller._apply_voice_update({
            "muted": False, "available": True, "status": "Listening", "request_generation": 4,
        })
        self.assertTrue(controller.microphone_pending)
        self.assertFalse(controller.microphone_muted)
        controller._apply_voice_update({
            "muted": True, "available": True, "status": "Muted", "request_generation": 5,
        })
        self.assertFalse(controller.microphone_pending)
        self.assertTrue(controller.microphone_muted)
        self.assertTrue(controller.current_microphone_state()["acknowledged_muted"])

    def test_real_webengine_webchannel_loads_history_events_and_mic_commands(self) -> None:
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        os.environ.setdefault("QTWEBENGINE_DISABLE_SANDBOX", "1")
        from PySide6.QtCore import QEventLoop, QSettings, QTimer
        from PySide6.QtWidgets import QApplication

        app = QApplication.instance() or QApplication([])
        history = ConversationHistory()
        history.apply({"type": "message", "id": "initial", "role": "assistant", "text": (
            "## Initial heading\n\n**Bold** and *italic*.\n\n1. First item\n2. Second item\n\n"
            "| Col | Val |\n| --- | --- |\n| A | B |\n\n```python\nprint(1)\n```\n\n"
            "> Quote\n\n[Link](https://example.com) and `code`"
        )})
        microphone = {"muted": False, "available": False, "status": "Connecting to voice service"}
        microphone_requests = []
        submitted = []
        window = create_conversation_window(
            history, QSettings("BattleGazerTests", "WebChannel"),
            lambda: dict(microphone),
            lambda muted, generation: (
                microphone_requests.append((muted, generation)) or {
                    "muted": False, "requested_muted": muted,
                    "request_generation": generation, "pending": True,
                    "available": True, "status": "Listening",
                }
            ),
            submitted.append,
            lambda: {"provider": "Local", "model": "Test Model", "context_tokens": 1840},
        )
        window.publish({"type": "message", "id": "early", "role": "assistant", "text": "Worker started early"})
        microphone.update(available=True, status="Listening")
        window.show()

        def javascript(script: str, predicate, timeout: float = 8.0):
            result: list[object] = []
            loop = QEventLoop()
            deadline = time.monotonic() + timeout

            def poll() -> None:
                window.view.page().runJavaScript(script, check)

            def check(value: object) -> None:
                if predicate(value):
                    result.append(value)
                    loop.quit()
                elif time.monotonic() >= deadline:
                    result.append(value)
                    loop.quit()
                else:
                    QTimer.singleShot(50, poll)

            QTimer.singleShot(0, poll)
            loop.exec()
            self.assertTrue(predicate(result[0]), f"JavaScript condition timed out: {result[0]!r}")
            return result[0]

        javascript(
            "JSON.stringify({channel: typeof QWebChannel, content: document.getElementById('stream')?.innerText || ''})",
            lambda value: isinstance(value, str) and "Initial heading" in value
            and "Bold" in value and "First item" in value and "Quote" in value
            and "Worker started early" in value and '"channel":"function"' in value,
        )
        javascript(
            "JSON.stringify({heading: !!document.querySelector('#stream h2'), "
            "bold: !!document.querySelector('#stream strong'), "
            "ordered: !!document.querySelector('#stream ol'), "
            "table: !!document.querySelector('#stream table'), "
            "code: !!document.querySelector('#stream pre code'), "
            "quote: !!document.querySelector('#stream blockquote'), "
            "link: !!document.querySelector('#stream a')})",
            lambda value: isinstance(value, str) and json.loads(value) == {
                "heading": True, "bold": True, "ordered": True, "table": True,
                "code": True, "quote": True, "link": True,
            },
        )
        window.publish({"type": "message", "id": "unsafe-markdown", "role": "assistant",
                        "text": '<img src=x onerror="window.__assistantXss = true">'})
        javascript(
            "JSON.stringify({handler: document.querySelector('[data-id=\\\"unsafe-markdown\\\"] img')?.getAttribute('onerror') || null, "
            "executed: window.__assistantXss === true})",
            lambda value: isinstance(value, str) and json.loads(value) == {
                "handler": None, "executed": False,
            },
        )
        javascript(
            "JSON.stringify({provider: document.getElementById('metadata-provider').textContent, "
            "model: document.getElementById('metadata-model').textContent, "
            "context: document.getElementById('metadata-context').textContent})",
            lambda value: isinstance(value, str) and json.loads(value) == {
                "provider": "Local", "model": "Test Model", "context": "≈1.8k tokens",
            },
        )
        window.set_conversation_metadata({"provider": "DeepSeek", "model": "deepseek-flash",
                                          "context_tokens": 24100})
        javascript("document.getElementById('metadata-context').textContent",
                   lambda value: value == "≈24.1k tokens")
        javascript("document.getElementById('voice-label').textContent",
                   lambda value: value == "Listening")
        window.set_microphone_state({"muted": False, "available": False, "status": "Voice error"})
        javascript("document.getElementById('voice-label').textContent",
                   lambda value: value == "Voice error")
        window.set_microphone_state({"muted": False, "available": False, "status": "Voice unavailable"})
        javascript("document.getElementById('voice-label').textContent",
                   lambda value: value == "Voice unavailable")
        window.set_microphone_state({"muted": False, "available": True, "status": "Listening"})
        window.set_microphone_state({"muted": True, "available": False, "status": "Muted"})
        javascript("document.getElementById('voice-label').textContent",
                   lambda value: value == "Muted")
        window.set_microphone_state({"muted": False, "available": True, "status": "Listening"})
        javascript("document.getElementById('voice-label').textContent",
                   lambda value: value == "Listening")
        window.publish({"type": "message", "id": "incremental", "role": "user", "text": "Socket update"})
        javascript(
            "document.getElementById('stream').innerText",
            lambda value: isinstance(value, str) and "Socket update" in value,
        )
        window.publish({"type": "message", "id": "short-user", "role": "user", "text": "Hi"})
        window.publish({"type": "message", "id": "long-user", "role": "user",
                        "text": "Long user message " * 18})
        javascript(
            "JSON.stringify((() => {const feed=document.getElementById('feed').getBoundingClientRect(); "
            "const short=document.querySelector('[data-id=\\\"short-user\\\"] .bubble').getBoundingClientRect(); "
            "const long=document.querySelector('[data-id=\\\"long-user\\\"] .bubble').getBoundingClientRect(); "
            "return {shortWidth:short.width,longWidth:long.width,feedWidth:feed.width,shortRight:short.right,longRight:long.right,feedRight:feed.right};})())",
            lambda value: isinstance(value, str) and (lambda r: (
                0 < r['shortWidth'] < r['feedWidth'] * 0.35
                and r['longWidth'] <= r['feedWidth'] * 0.7
                and abs(r['shortRight'] - r['longRight']) < 1
                and r['shortRight'] < r['feedRight']
            ))(json.loads(value)),
        )
        window.resize(920, 760)
        app.processEvents()
        javascript(
            "JSON.stringify((() => {const feed=document.getElementById('feed').getBoundingClientRect(); "
            "const short=document.querySelector('[data-id=\\\"short-user\\\"] .bubble').getBoundingClientRect(); "
            "const long=document.querySelector('[data-id=\\\"long-user\\\"] .bubble').getBoundingClientRect(); "
            "return {shortWidth:short.width,longWidth:long.width,feedWidth:feed.width,shortRight:short.right,longRight:long.right};})())",
            lambda value: isinstance(value, str) and (lambda r: (
                0 < r['shortWidth'] < r['feedWidth'] * 0.35
                and r['longWidth'] <= r['feedWidth'] * 0.7
                and abs(r['shortRight'] - r['longRight']) < 1
            ))(json.loads(value)),
        )
        window.resize(500, 520)
        app.processEvents()
        window.publish({"type": "tool", "id": "gaze-icon", "name": "screenshot_gaze",
                        "description": "hidden coordinates", "status": "completed"})
        window.publish({"type": "tool", "id": "pointer-icon", "name": "screenshot_pointer",
                        "description": "hidden coordinates", "status": "completed"})
        window.publish({"type": "tool", "id": "monitor-icon", "name": "screenshot_monitor",
                        "description": "hidden coordinates", "status": "completed"})
        javascript(
            "JSON.stringify(['gaze-icon','pointer-icon','monitor-icon'].map(id => "
            "document.querySelector(`[data-id=\\\"${id}\\\"] svg`).innerHTML))",
            lambda value: isinstance(value, str) and len(set(json.loads(value))) == 3,
        )
        for status, text in (("draft", "Open"), ("draft", "Open the"),
                             ("final", "Open the app"), ("sent", "Open the app")):
            window.publish({"type": "speech", "id": "speech-one", "status": status, "text": text})
        javascript("document.querySelectorAll('[data-id=\"speech-one\"]').length",
                   lambda value: value == 1)
        javascript("document.querySelector('[data-id=\"speech-one\"] .bubble').innerText",
                   lambda value: value == "Open the app\nsent")
        javascript("document.querySelector('[data-id=\"speech-one\"]').className",
                   lambda value: value == "entry user")
        window.publish({"type": "message", "id": "agent-check", "role": "assistant", "text": "Reply"})
        javascript("document.querySelector('[data-id=\"agent-check\"]').className",
                   lambda value: value == "entry agent")
        window.view.page().runJavaScript("document.getElementById('mic').click()")
        javascript(
            "document.getElementById('mic').classList.contains('pending')",
            lambda value: value is True,
        )
        self.assertEqual(microphone_requests, [(True, 1)])
        javascript("document.getElementById('mic').classList.contains('muted')",
                   lambda value: value is False)
        window.set_microphone_state({"muted": True, "acknowledged_muted": True,
                                     "requested_muted": True, "request_generation": 1,
                                     "pending": False, "available": True, "status": "Muted"})
        javascript(
            "document.getElementById('mic-label').textContent",
            lambda value: value == "Microphone muted",
        )
        window.view.page().runJavaScript("document.getElementById('mic').click()")
        javascript("document.getElementById('mic-label').textContent",
                   lambda value: value == "Unmuting…")
        self.assertEqual(microphone_requests[-1], (False, 2))
        javascript("document.getElementById('mic-label').textContent",
                   lambda value: value == "Unmuting…")
        window.set_microphone_state({"muted": True, "acknowledged_muted": True,
                                     "requested_muted": True, "request_generation": 1,
                                     "pending": False, "available": True, "status": "Muted"})
        javascript("document.getElementById('mic-label').textContent",
                   lambda value: value == "Unmuting…")
        window.set_microphone_state({"muted": False, "acknowledged_muted": False,
                                     "requested_muted": False, "request_generation": 2,
                                     "pending": False, "available": True, "status": "Listening"})
        javascript("document.getElementById('mic-label').textContent",
                   lambda value: value == "Microphone on")
        window.set_microphone_state({"muted": True, "acknowledged_muted": True,
                                     "requested_muted": True, "request_generation": 3,
                                     "pending": False, "available": True, "status": "Muted"})
        javascript("document.getElementById('mic').classList.contains('muted')",
                   lambda value: value is True)
        window.set_microphone_state({"muted": False, "acknowledged_muted": False,
                                     "requested_muted": False, "request_generation": 4,
                                     "pending": False, "available": True, "status": "Listening"})
        javascript("document.getElementById('mic-label').textContent",
                   lambda value: value == "Microphone on")
        window.set_agent_status("done")
        javascript("document.getElementById('agent-status').textContent",
                   lambda value: value == "Ready")
        window.view.page().runJavaScript(
            "const input=document.getElementById('message-input');"
            "input.value='first line\\nsecond line';"
            "input.dispatchEvent(new Event('input'));"
            "input.dispatchEvent(new KeyboardEvent('keydown',{key:'Enter',bubbles:true}));"
        )
        javascript("document.getElementById('message-input').value",
                   lambda value: value == "")
        self.assertEqual(submitted, ["first line\nsecond line"])
        window.close()
        app.processEvents()

    def test_webengine_history_window_stays_bounded_with_live_messages(self) -> None:
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        os.environ.setdefault("QTWEBENGINE_DISABLE_SANDBOX", "1")
        from PySide6.QtCore import QEventLoop, QSettings, QTimer
        from PySide6.QtWidgets import QApplication

        app = QApplication.instance() or QApplication([])
        history = ConversationHistory()
        total = 5000
        for index in range(total):
            identifier = f"history-{index:04d}"
            if index == 20:
                history.apply({"type": "tool", "id": identifier, "name": "click",
                               "description": "Old click", "status": "proposed"})
            else:
                history.apply({"type": "message", "id": identifier,
                               "role": "assistant", "text": f"history item {index}"})
        window = create_conversation_window(
            history, QSettings("BattleGazerTests", "LongConversation"),
            lambda: {"muted": False, "available": True, "status": "Listening"},
            lambda muted, generation: {"muted": muted, "requested_muted": muted,
                                       "request_generation": generation, "pending": False,
                                       "available": True, "status": "Listening"},
            lambda text: None,
        )
        window.resize(760, 520)
        window.show()

        def wait_for(script, expected, timeout=10):
            result = []
            loop = QEventLoop()
            deadline = time.monotonic() + timeout

            def poll():
                window.view.page().runJavaScript(script, checked)

            def checked(value):
                if expected(value) or time.monotonic() >= deadline:
                    result.append(value)
                    loop.quit()
                else:
                    QTimer.singleShot(50, poll)

            QTimer.singleShot(0, poll)
            loop.exec()
            self.assertTrue(expected(result[0]), f"WebEngine condition timed out: {result[0]!r}")
            return result[0]

        ready_deadline = time.monotonic() + 8
        while not window.is_ready() and time.monotonic() < ready_deadline:
            app.processEvents()
            time.sleep(0.01)
        wait_for("document.getElementById('stream')?.innerText || ''",
                 lambda value: isinstance(value, str) and "history item 4999" in value)
        self.assertLessEqual(wait_for("document.getElementById('stream').children.length",
                                      lambda value: isinstance(value, (int, float))), 180)

        def first_id():
            return wait_for("document.getElementById('stream').firstElementChild?.dataset.id || ''",
                            lambda value: isinstance(value, str) and bool(value))

        def load_older_once():
            previous = first_id()
            window.view.page().runJavaScript(
                "document.getElementById('feed').scrollTop=0;"
                "document.getElementById('feed').dispatchEvent(new Event('scroll'))"
            )
            current = wait_for("document.getElementById('stream').firstElementChild?.dataset.id || ''",
                               lambda value: isinstance(value, str) and value != previous)
            count = wait_for("document.getElementById('stream').children.length",
                             lambda value: isinstance(value, (int, float)))
            self.assertLessEqual(count, 180)
            return current

        for _ in range(130):
            if first_id() == "history-0000":
                break
            load_older_once()
        self.assertEqual(first_id(), "history-0000")
        self.assertEqual(history.apply({"type": "tool", "id": "history-0020", "name": "click",
                                        "description": "Old click", "status": "completed"})["status"], "completed")
        window.publish(history.apply({"type": "tool", "id": "history-0020", "name": "click",
                                      "description": "Old click", "status": "completed"}))
        wait_for("document.querySelector('[data-id=\"history-0020\"]')?.className || ''",
                 lambda value: isinstance(value, str) and "completed" in value)

        initial_view = wait_for("JSON.stringify({id:document.getElementById('stream').firstElementChild.dataset.id,top:document.getElementById('stream').firstElementChild.getBoundingClientRect().top})",
                                lambda value: isinstance(value, str))
        for index in range(100):
            item = history.apply({"type": "message", "id": f"live-{index:03d}", "role": "user",
                                  "text": f"live item {index}"})
            window.publish(item)
        current_view = wait_for("JSON.stringify({id:document.getElementById('stream').firstElementChild.dataset.id,top:document.getElementById('stream').firstElementChild.getBoundingClientRect().top})",
                                lambda value: isinstance(value, str))
        self.assertEqual(json.loads(current_view)["id"], json.loads(initial_view)["id"])
        self.assertAlmostEqual(json.loads(current_view)["top"], json.loads(initial_view)["top"], delta=1)
        self.assertNotIn("live item 99", wait_for("document.getElementById('stream').innerText",
                                                    lambda value: isinstance(value, str)))

        for _ in range(140):
            last_id = wait_for("document.getElementById('stream').lastElementChild?.dataset.id || ''",
                               lambda value: isinstance(value, str) and bool(value))
            if last_id == "live-099":
                break
            window.view.page().runJavaScript(
                "(function(){const feed=document.getElementById('feed');feed.scrollTop=feed.scrollHeight;"
                "feed.dispatchEvent(new Event('scroll'))})()"
            )
            wait_for("document.getElementById('stream').lastElementChild?.dataset.id || ''",
                     lambda value: isinstance(value, str) and value != last_id)
            count = wait_for("document.getElementById('stream').children.length",
                             lambda value: isinstance(value, (int, float)))
            self.assertLessEqual(count, 180)
        self.assertEqual(wait_for("document.getElementById('stream').lastElementChild?.dataset.id || ''",
                                  lambda value: isinstance(value, str)), "live-099")
        ids = wait_for("JSON.stringify(Array.from(document.getElementById('stream').children, e=>e.dataset.id))",
                       lambda value: isinstance(value, str))
        ids = json.loads(ids)
        self.assertEqual(len(ids), len(set(ids)))
        window.view.page().runJavaScript("document.getElementById('jump').click()")
        wait_for("document.getElementById('stream').lastElementChild?.dataset.id || ''",
                 lambda value: value == "live-099")
        window.close()
        app.processEvents()


    def test_reopening_window_restores_history_and_persisted_geometry(self) -> None:
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        os.environ.setdefault("QTWEBENGINE_DISABLE_SANDBOX", "1")
        from PySide6.QtCore import QEventLoop, QSettings, QTimer
        from PySide6.QtWidgets import QApplication

        app = QApplication.instance() or QApplication([])
        app.setQuitOnLastWindowClosed(False)
        history = ConversationHistory()
        history.apply({"type": "message", "id": "persisted", "role": "assistant", "text": "Restored conversation"})
        settings = QSettings("BattleGazerTests", "ReopenConversation")
        settings.remove("geometry")

        def make_window():
            return create_conversation_window(
                history, settings,
                lambda: {"muted": False, "available": True, "status": "Listening"},
                lambda muted, generation: {"muted": muted, "available": True, "status": "Listening"},
                lambda text: None,
            )

        def wait_for_history(window):
            result = []
            loop = QEventLoop()
            deadline = time.monotonic() + 8

            def poll():
                window.view.page().runJavaScript(
                    "document.getElementById('stream')?.innerText || ''", check,
                )

            def check(value):
                if isinstance(value, str) and "Restored conversation" in value:
                    result.append(value)
                    loop.quit()
                elif time.monotonic() >= deadline:
                    result.append(value)
                    loop.quit()
                else:
                    QTimer.singleShot(50, poll)

            QTimer.singleShot(0, poll)
            loop.exec()
            self.assertTrue(result and "Restored conversation" in result[0])

        first = make_window()
        first.resize(810, 610)
        first.show()
        wait_for_history(first)
        expected_size = first.size()
        first.close()
        app.processEvents()
        self.assertFalse(first.isVisible())

        second = make_window()
        second.show()
        wait_for_history(second)
        self.assertEqual(second.size().height(), expected_size.height())
        self.assertGreaterEqual(second.size().width(), 480)
        second.close()
        app.processEvents()

if __name__ == "__main__":
    unittest.main()
