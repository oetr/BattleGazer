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

    def test_native_panels_switch_without_deciding_pending_requests(self):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        os.environ.setdefault("QTWEBENGINE_DISABLE_SANDBOX", "1")
        from types import SimpleNamespace
        from PySide6.QtCore import QSettings, Qt
        from PySide6.QtTest import QTest
        from PySide6.QtWidgets import QApplication, QPushButton
        from desktop_control import ToolProfile
        from permissions import AGENT, Permissions, Terms

        app = QApplication.instance() or QApplication([])
        window = create_conversation_window(
            ConversationHistory(), QSettings("BattleGazerTests", "Panels"),
            lambda: {}, lambda *args: None, lambda text: None, screenshots_enabled=True,
        )
        self.addCleanup(window.close)
        store = Permissions(ToolProfile.DESKTOP)
        window.install_tasks(SimpleNamespace(tasks={}, links={}, restore_errors=[]))
        window.install_permissions(SimpleNamespace(permissions=store, stopped=False))
        tasks, permissions = window.task_panel, window.permission_panel
        window.resize(480, 400)
        window.show()
        window.activateWindow()
        app.processEvents()
        tasks.toggle.click()
        self.assertTrue(tasks.isVisible())
        request = store.propose([Terms('gaze')])
        permissions.refresh()
        self.assertTrue(permissions.isVisible())
        self.assertFalse(tasks.isVisible())
        self.assertFalse(tasks.toggle.isChecked())
        self.assertEqual(window.width(), 480)
        approve = next(b for b in permissions.findChildren(QPushButton) if b.text().startswith('Allow '))
        QTest.mousePress(approve, Qt.MouseButton.LeftButton)
        tasks.toggle.click()
        QTest.mouseRelease(approve, Qt.MouseButton.LeftButton)
        permissions.refresh(force=True)
        self.assertTrue(tasks.isVisible())
        self.assertFalse(permissions.isVisible())
        permissions.toggle.click()
        self.assertFalse(tasks.isVisible())
        self.assertTrue(permissions.isVisible())
        QTest.keyClick(permissions.close_button, Qt.Key.Key_Escape)
        self.assertFalse(window.panels.isVisible())
        self.assertIs(store.pending[AGENT], request)
        self.assertFalse(store.grants)
        tasks.toggle.click()
        window.agent_toggle_button.click()
        tasks.toggle.click()
        self.assertFalse(window.panels.isVisible())
        self.assertFalse(window.message_input.isEnabled())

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

    def test_conversation_history_finds_latest_case_insensitive_match(self) -> None:
        history = ConversationHistory()
        history.apply({"type": "message", "id": "old", "role": "assistant", "text": "An earlier Needle."})
        history.apply({"type": "message", "id": "new", "role": "user", "text": "needle again"})
        self.assertEqual(history.find_latest("NEEDLE"), "new")
        self.assertIsNone(history.find_latest("missing"))
        with self.assertRaises(ValueError):
            history.find_latest("  ")

    def test_real_webengine_blocks_external_navigation_and_remote_requests(self) -> None:
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        os.environ.setdefault("QTWEBENGINE_DISABLE_SANDBOX", "1")
        from PySide6.QtCore import QEventLoop, QSettings, QTimer, QUrl
        from PySide6.QtWidgets import QApplication

        app = QApplication.instance() or QApplication([])
        history = ConversationHistory()
        history.apply({"type": "message", "id": "safe", "role": "assistant",
                       "text": "![pixel](data:image/gif;base64,R0lGODlhAQABAAD/ACwAAAAAAQABAAACADs=)\n\n```python\nprint(1)\n```"})
        window = create_conversation_window(
            history, QSettings("BattleGazerTests", "RestrictedWebEngine"),
            lambda: {"muted": True, "available": False}, lambda *args: None, lambda text: None,
        )
        window.show()
        result: list[object] = []
        loop = QEventLoop()
        window.view.loadFinished.connect(lambda ok: (result.append(ok), loop.quit()))
        QTimer.singleShot(8000, loop.quit)
        loop.exec()
        self.assertEqual(result, [True])

        page = window.view.page()
        self.assertFalse(page.settings().testAttribute(
            page.settings().WebAttribute.JavascriptCanOpenWindows))
        self.assertFalse(page.settings().testAttribute(
            page.settings().WebAttribute.PluginsEnabled))
        self.assertFalse(page.settings().testAttribute(
            page.settings().WebAttribute.LocalContentCanAccessRemoteUrls))
        self.assertFalse(page.settings().testAttribute(
            page.settings().WebAttribute.LocalContentCanAccessFileUrls))

        navigation = []
        self.assertFalse(page.acceptNavigationRequest(
            QUrl("https://example.com"), page.NavigationType.NavigationTypeLinkClicked, True
        ))

        javascript_result: list[object] = []
        window.view.page().runJavaScript(
            "const remote = new Image(); remote.src='https://example.invalid/tracker.png';"
            "document.body.appendChild(remote); true",
            lambda value: (javascript_result.append(value), loop.quit()),
        )
        loop.exec()
        QTimer.singleShot(150, loop.quit)
        loop.exec()
        self.assertTrue(any("example.invalid" in url for url in window.offline_interceptor.blocked_requests))

        javascript_result.clear()
        window.view.page().runJavaScript(
            "JSON.stringify({text:document.getElementById('stream').innerText, "
            "highlighted:!!document.querySelector('pre code .hljs-number'), "
            "image:document.querySelector('#stream img')?.naturalWidth || 0})",
            lambda value: (javascript_result.append(value), loop.quit()),
        )
        loop.exec()
        state = json.loads(javascript_result[0])
        self.assertIn("print(1)", state["text"])
        self.assertTrue(state["highlighted"])
        self.assertEqual(state["image"], 1)

        window.close()
        app.processEvents()

    def test_desktop_controller_navigates_latest_matching_history_message(self) -> None:
        from gaze_overlay import DesktopController

        history = ConversationHistory()
        history.apply({"type": "message", "id": "first", "role": "user", "text": "Needle"})
        history.apply({"type": "message", "id": "second", "role": "assistant", "text": "needle again"})
        class Window:
            def __init__(self): self.navigated = []
            def navigate_to_message(self, identifier): self.navigated.append(identifier)
        desktop = type("Desktop", (), {
            "conversation_history": history, "conversation_window": Window(),
        })()
        controller = DesktopController(desktop)
        self.assertEqual(controller.dispatch({"command": "navigate_conversation", "query": "NEEDLE"}),
                         {"ok": True, "id": "second"})
        self.assertEqual(desktop.conversation_window.navigated, ["second"])
        missing = controller.dispatch({"command": "navigate_conversation", "query": "missing"})
        self.assertFalse(missing["ok"])
        self.assertIn("No conversation message matched", missing["error"])

    def test_native_unmute_starts_audio_without_authorizing_other_requests(self):
        from types import SimpleNamespace
        from unittest.mock import MagicMock, Mock
        from desktop_control import ToolProfile
        from gaze_overlay import OverlayApplication
        from permissions import AGENT, Permissions, Terms

        p = Permissions(ToolProfile.DESKTOP)
        c = object.__new__(OverlayApplication)
        c.control_bridge = SimpleNamespace(permissions=p, stopped=False)
        c.active_devices = {}
        c.microphone_muted = True
        c.microphone_pending = c.microphone_available = False
        c.microphone_status = 'Muted'
        c.microphone_request_generation = 0
        c.microphone = Mock(audio_source=None)
        c.voice = MagicMock()
        c.conversation_window = Mock()
        c._refresh_voice_snapshot = Mock()
        p.changed = c.permissions_changed
        c.set_microphone_muted(False, 1)
        self.assertFalse(p.pending)
        c.microphone.start.assert_called_once_with()
        c.voice.set_muted.assert_called_once_with(False, 1)

        grant = p.require(AGENT, 'microphone')
        p.manage(grant, enabled=False)
        original = p.propose([Terms('overlay'), Terms('microphone')])
        c.set_microphone_muted(False, 1)
        self.assertIsNone(p.get(AGENT, 'microphone'))
        c.set_microphone_muted(False, 3)
        self.assertIs(p.require(AGENT, 'microphone'), grant)
        self.assertEqual(p.pending[AGENT].terms, (Terms('overlay'),))
        self.assertIsNone(p.get(AGENT, 'overlay'))
        with self.assertRaises(ValueError):
            p.decide(original, [Terms('overlay')])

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

    def test_native_controls_and_read_only_webchannel(self) -> None:
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        os.environ.setdefault("QTWEBENGINE_DISABLE_SANDBOX", "1")
        from PySide6.QtCore import QEventLoop, QSettings, QTimer, Qt
        from PySide6.QtWidgets import QApplication, QPushButton

        app = QApplication.instance() or QApplication([])
        app.setQuitOnLastWindowClosed(False)
        history = ConversationHistory()
        history.apply({"type": "message", "id": "start", "role": "assistant", "text": "Visible conversation"})
        microphone = {"muted": True, "available": False, "request_generation": 0}
        muted_requests = []
        submitted = []
        enabled_requests = []
        def set_microphone_muted(muted, generation):
            muted_requests.append((muted, generation))
            microphone.update(muted=muted, request_generation=generation)
            return dict(microphone)

        window = create_conversation_window(
            history, QSettings("BattleGazerTests", "NativeControls"), lambda: microphone,
            set_microphone_muted, submitted.append, set_agent_enabled=enabled_requests.append,
            screenshots_enabled=True,
        )
        self.assertTrue(window.message_input and window.send_button and window.microphone_button)
        from PySide6.QtGui import QPalette
        self.assertEqual(window.message_input.palette().color(QPalette.ColorRole.Text).name(), "#edf1f6")
        self.assertEqual(window.message_input.palette().color(
            QPalette.ColorRole.PlaceholderText).name(), "#929dab")
        self.assertTrue(window.microphone_button.iconSize().width() == 18)
        self.assertEqual(window.microphone_button.toolTip(), "Enable microphone")
        self.assertEqual(window.microphone_button.accessibleName(), "Enable microphone")
        self.assertFalse(window.microphone_button.icon().isNull())
        self.assertFalse(hasattr(window, "microphone_status"))
        window.show()
        clown = window.clown_vision_button
        self.assertTrue(clown.isVisible())
        self.assertFalse(clown.icon().isNull())
        self.assertEqual(clown.accessibleName(), "Clown Vision")
        self.assertFalse(window.clown_vision_enabled())
        clown.click()
        self.assertTrue(window.clown_vision_enabled())
        loop = QEventLoop()
        loaded = []
        window.view.loadFinished.connect(lambda ok: (loaded.append(ok), loop.quit()))
        QTimer.singleShot(8000, loop.quit)
        loop.exec()
        self.assertEqual(loaded, [True])

        result = []
        deadline = time.monotonic() + 8

        def check_bridge():
            if time.monotonic() >= deadline:
                loop.quit()
                return
            window.view.page().runJavaScript(
                "window.qt && qt.webChannelTransport ? "
                "JSON.stringify(Object.keys(window.bridge || {})) : null",
                lambda value: (result.append(value), loop.quit())
                if isinstance(value, str) else QTimer.singleShot(50, check_bridge),
            )

        window.view.page().runJavaScript(
            "new QWebChannel(qt.webChannelTransport, channel => { window.bridge = channel.objects.bridge; })"
        )
        QTimer.singleShot(0, check_bridge)
        QTimer.singleShot(8000, loop.quit)
        loop.exec()
        if not result:
            self.fail("WebChannel bridge did not initialize")
        exposed = json.loads(result[0])
        self.assertFalse(any(name in exposed for name in (
            "setMicrophoneMuted", "submitMessage", "microphoneState", "messageSubmitted",
            "getMicrophoneState", "getAgentStatus", "getConversationMetadata",
        )))

        window.message_input.setPlainText("First line")
        window.message_input.append("second line")
        window.message_input.send_requested.emit()
        self.assertEqual(submitted, ["First line\nsecond line"])
        self.assertEqual(window.message_input.toPlainText(), "")
        window._toggle_microphone()
        self.assertEqual(muted_requests, [(False, 1)])
        window.set_microphone_state({"muted": False, "available": True, "request_generation": 1})
        self.assertEqual(window.microphone_button.toolTip(), "Mute microphone")
        self.assertEqual(window.microphone_button.accessibleName(), "Mute microphone")
        self.assertEqual(window.microphone_button.text(), "")
        self.assertFalse(window.microphone_button.icon().isNull())
        window.set_agent_status("done")
        self.assertEqual(window.agent_status.text(), "● Ready")
        window.set_agent_status("working")
        self.assertEqual(window.agent_status.text(), "● Working…")
        activity = {"type": "tool", "name": "run_python", "description": "Python · Inspect <b>contrast</b>"}
        for outcome in ("completed", "failed", "cancelled"):
            event = dict(activity, id=f"script-{outcome}")
            window.set_agent_status("working")
            window.publish(history.apply(dict(event, status="proposed")))
            self.assertEqual(window.agent_status.text(), "● Working…")
            window.publish(history.apply(dict(event, status="running")))
            window.set_agent_status("thinking")
            window.publish(history.apply(dict(activity, id="other", status="cancelled")))
            self.assertEqual(window.agent_status.textFormat(), Qt.TextFormat.PlainText)
            self.assertEqual(window.agent_status.text(), "● " + activity["description"])
            window.publish(history.apply(dict(event, status=outcome)))
            self.assertEqual(window.agent_status.text(), "● Thinking…")
        window.set_agent_status("listening")
        self.assertEqual(window.agent_status.text(), "● Listening...")
        window.set_agent_status("ready")
        self.assertEqual(window.agent_status.text(), "● Ready")
        window.set_conversation_metadata({
            "provider": "Codex", "model": "gpt-6.1-sol", "context_tokens": 27100,
        })
        self.assertEqual(window.provider_model.text(), "Codex · gpt-6.1-sol")
        from PySide6.QtCore import Qt
        self.assertTrue(window.provider_model.textInteractionFlags()
                        & Qt.TextInteractionFlag.TextSelectableByMouse)
        self.assertTrue(window.provider_model.textInteractionFlags()
                        & Qt.TextInteractionFlag.TextSelectableByKeyboard)
        self.assertEqual(window.provider_model.palette().color(
            window.provider_model.foregroundRole()).name(), "#929dab")
        self.assertEqual(window.context_tokens.text(), "≈27.1k context")
        window._toggle_microphone()
        self.assertEqual(muted_requests[-1], (True, 2))
        button = window.agent_toggle_button
        self.assertEqual([b for b in window.findChildren(QPushButton)
                          if b.text() in ("■ Stop", "▶ Start")], [button])
        self.assertEqual(button.text(), "■ Stop")
        window.resize(480, 400)
        app.processEvents()
        stop_position = button.geometry()
        long_label = "Python · <b>Inspect</b> " + "W" * 100
        running = dict(activity, id="long", status="running", description=long_label)
        window.publish(history.apply(running))
        app.processEvents()
        self.assertEqual(button.geometry(), stop_position)
        self.assertTrue(window.agent_status.text().startswith("● Python"))
        self.assertIn(long_label, window.agent_status.accessibleName())
        self.assertNotIn("<b>", window.agent_status.toolTip())
        button.click()
        self.assertEqual(button.text(), "▶ Start")
        window.publish(history.apply(running))
        window.set_agent_status("working")
        self.assertEqual(window.agent_status.text(), "■ Stopped")
        self.assertEqual(window.agent_status.toolTip(), "")
        self.assertFalse(window.message_input.isEnabled())
        window.message_input.setPlainText("Cannot restart through chat")
        window.message_input.send_requested.emit()
        self.assertEqual(len(submitted), 1)
        button.click()
        self.assertEqual(button.text(), "■ Stop")
        self.assertEqual(window.agent_status.text(), "● Ready")
        self.assertTrue(window.message_input.isEnabled())
        self.assertEqual(enabled_requests, [False, True])
        self.assertTrue(window.clown_vision_enabled())
        clown.click()
        self.assertFalse(window.clown_vision_enabled())
        window.set_agent_enabled(False)
        self.assertEqual(button.text(), "▶ Start")
        self.assertEqual(enabled_requests, [False, True])
        window.close()
        app.processEvents()

    @unittest.skip("Legacy test exercises controls that now live in native Qt widgets.")
    def test_real_webengine_webchannel_renders_sanitized_history(self) -> None:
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
            "JSON.stringify({shortRole:document.querySelector('[data-id=\\\"short-user\\\"]').className, "
            "shortText:document.querySelector('[data-id=\\\"short-user\\\"] .bubble').innerText, "
            "longRole:document.querySelector('[data-id=\\\"long-user\\\"]').className, "
            "longText:document.querySelector('[data-id=\\\"long-user\\\"] .bubble').innerText, "
            "userRule:[...document.styleSheets[0].cssRules].some(r => String(r.cssText).includes('68%'))})",
            lambda value: isinstance(value, str) and (lambda result: (
                result["shortRole"] == "entry user" and result["shortText"] == "Hi"
                and result["longRole"] == "entry user" and len(result["longText"]) > 200
                and result["userRule"]
            ))(json.loads(value)),
        )
        window.resize(920, 760)
        app.processEvents()
        javascript(
            "JSON.stringify(['short-user','long-user'].map(id => "
            "document.querySelector(`[data-id=\\\"${id}\\\"]`).classList.contains('user'))) ",
            lambda value: value == "[true,true]",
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
        window.set_agent_status("done")
        javascript("document.getElementById('agent-status').textContent",
                   lambda value: value == "Ready")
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
        label = "Python · Measuring <b>contrast</b>"
        for status in ("running", "completed"):
            window.publish(history.apply({"type": "tool", "id": "analysis", "name": "run_python",
                                          "description": label, "status": status}))
            wait_for("Array.from(document.querySelectorAll('[data-id=analysis]'), row => row.innerText).join('|')",
                     lambda value: isinstance(value, str) and value.startswith(label)
                     and value.endswith(status) and "|" not in value)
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
