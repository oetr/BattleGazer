from __future__ import annotations

import json
import struct
import unittest
import threading
import time
from unittest.mock import patch
from contextlib import redirect_stderr
from io import StringIO
from types import SimpleNamespace
from queue import Queue

from voice_input import VOICE_SILENCE_BYTES, VoiceInput


class VoiceInputTests(unittest.TestCase):
    def run_websocket_events(self, events, endpointing_mode="client", voice=None,
                             on_transcription=None):
        class FakeWebSocket:
            class WebSocketTimeoutException(Exception):
                pass

            class ABNF:
                OPCODE_BINARY = 2

            WebSocket = None
            instances = []

            def __init__(self, **kwargs):
                self.events = iter([
                    {"type": "session.created", "session": {"id": "session"}},
                    {"type": "session.updated"},
                    *events,
                ])
                self.sent = []
                self.__class__.instances.append(self)

            def connect(self, url, timeout):
                return None

            def settimeout(self, timeout):
                return None

            def recv(self):
                try:
                    event = next(self.events)
                    if event.get("type") not in ("session.created", "session.updated"):
                        voice._audio_generation = voice._generation
                    return json.dumps(event)
                except StopIteration:
                    voice._stop.set()
                    return None

            def send(self, payload, opcode=None):
                self.sent.append((payload, opcode))

            def close(self):
                return None

        FakeWebSocket.WebSocket = FakeWebSocket
        updates = []
        callback = on_transcription or updates.append
        if voice is None:
            voice = VoiceInput(on_transcription=callback, endpointing_mode=endpointing_mode)
        else:
            voice._transcription_callback = callback
        with patch.dict("sys.modules", {"websocket": FakeWebSocket}), patch.object(voice, "_send_audio"):
            voice._listen_session()
        return voice, updates, FakeWebSocket.instances[-1]

    def test_feed_health_distinguishes_silence_from_lost_audio_and_stalled_transcription(self):
        voice = VoiceInput()
        voice._session_ready.set()
        with patch('voice_input.time.monotonic', return_value=40):
            voice._last_pcm = voice._last_sent = 39
            self.assertEqual(voice.health()['status'], 'Listening')
            voice._awaiting_text = 20
            self.assertIn('without transcription', voice.health()['status'])
            voice._finalize('Here')
            self.assertEqual(voice.health()['status'], 'Listening')
            voice._last_pcm = 30
            self.assertEqual(voice.health()['status'], 'No audio data')

    def test_late_focus_speech_without_a_draft_stays_private_until_reconnect(self):
        for muted in (False, True):
            with self.subTest(muted=muted):
                updates = []
                voice = VoiceInput(on_transcription=updates.append)
                voice.set_main_delivery(False)
                voice._connection = object()
                voice._audio_generation = generation = voice._generation
                if muted:
                    voice.set_muted(True)
                voice.set_main_delivery(True)
                voice._finalize('Private', generation, allow_paused=muted)
                self.assertEqual(updates[-1]['text'], 'Private')
                self.assertTrue(updates[-1]['worker_only'])
                self.assertFalse(voice.events_since(0))
                voice.set_muted(False)
                self.run_websocket_events([
                    dict(type='conversation.item.input_audio_transcription.completed', transcript='New speech'),
                ], voice=voice)
                self.assertEqual([e.text for e in voice.events_since(0)], ['New speech'])

    def test_audio_handoff_is_nonblocking_and_chunks_variable_qt_buffers(self) -> None:
        voice = VoiceInput()
        voice._session_ready.set()
        voice.enqueue_audio(b"x" * 7000)
        first = voice._audio_queue.get_nowait()[0]
        second = voice._audio_queue.get_nowait()[0]
        self.assertEqual((len(first), len(second)), (3200, 3200))
        self.assertEqual(len(voice._audio_pending), 600)

    def test_audio_queue_overrun_resets_stream_and_rejects_more_audio(self) -> None:
        voice = VoiceInput()
        voice._session_ready.set()
        voice.enqueue_audio(b"x" * (3200 * 6))
        self.assertTrue(voice._capture_failed.is_set())
        self.assertEqual(voice._audio_queue.qsize(), 0)
        self.assertEqual(voice._audio_pending, bytearray())
        voice._session_ready.set()
        voice.enqueue_audio(b"y" * 3200)
        self.assertEqual(voice._audio_queue.qsize(), 0)
        self.assertEqual(voice._overruns, 1)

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

        class Connection:
            def __init__(self, voice: VoiceInput) -> None:
                self.sent = []
                self.voice = voice

            def send(self, payload, opcode=None) -> None:
                self.sent.append((payload, opcode))
                if opcode is None and json.loads(payload).get("type") == "input_audio_buffer.commit":
                    commits = [item for item, op in self.sent if op is None and
                               json.loads(item).get("type") == "input_audio_buffer.commit"]
                    if len(commits) == 2:
                        self.voice._stop.set()

        fake_websocket = SimpleNamespace(ABNF=SimpleNamespace(OPCODE_BINARY=2))
        voice = VoiceInput(debug=False)
        voice._stop = threading.Event()
        voice._session_ready.set()
        voice._audio_queue = Queue(maxsize=100)
        voice.enqueue_audio(audio)
        connection = Connection(voice)

        voice._send_audio(connection, fake_websocket)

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

    def test_server_endpointing_forwards_audio_without_client_commits(self) -> None:
        silence = b"\0" * VOICE_SILENCE_BYTES
        speech = struct.pack("<1600h", *([2000, -2000] * 800))
        audio = speech + silence

        websocket = SimpleNamespace(ABNF=SimpleNamespace(OPCODE_BINARY=2))
        expected_frames = len(audio) // VoiceInput.AUDIO_CHUNK_BYTES
        class Connection:
            def __init__(self, voice: VoiceInput) -> None:
                self.sent = []
                self.voice = voice

            def send(self, payload, opcode=None) -> None:
                self.sent.append((payload, opcode))
                frames = [item for item, op in self.sent if op == websocket.ABNF.OPCODE_BINARY]
                if len(frames) == expected_frames:
                    self.voice._stop.set()

        voice = VoiceInput(endpointing_mode="server")
        voice._stop = threading.Event()
        voice._session_ready.set()
        voice._audio_queue = Queue(maxsize=100)
        voice.enqueue_audio(audio)
        connection = Connection(voice)
        voice._send_audio(connection, websocket)

        audio_frames = [payload for payload, opcode in connection.sent
                        if opcode == websocket.ABNF.OPCODE_BINARY]
        controls = [json.loads(payload) for payload, opcode in connection.sent
                    if opcode is None]
        self.assertEqual(b"".join(audio_frames), audio)
        self.assertEqual(controls, [])

    def test_server_endpointing_sets_session_threshold_and_keeps_final_delivery(self) -> None:
        voice, updates, connection = self.run_websocket_events([
            {"type": "conversation.item.input_audio_transcription.completed",
             "item_id": "server-item", "transcript": "Server finalized this."},
        ], endpointing_mode="server")

        self.assertEqual(json.loads(connection.sent[0][0]), {
            "type": "session.update", "session": {
                "sample_rate": 16000, "automatic_punctuation": True, "endpointing_ms": 800,
            },
        })
        self.assertEqual([(event["status"], event["text"]) for event in updates], [
            ("final", "Server finalized this."),
        ])
        self.assertEqual(voice.events_since(0)[0].text, "Server finalized this.")

    def test_wait_for_finalized_speech_and_timeout(self) -> None:
        voice = VoiceInput()
        result = []
        waiting = threading.Event()

        def wait_for_speech():
            waiting.set()
            result.append(voice.wait_for_events_since(0, 500))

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

    def test_muted_startup_does_not_connect_or_forward_audio(self) -> None:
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

        def start_sender(connection, websocket):
            capture_calls.append((connection, websocket))

        with patch.dict("sys.modules", {"websocket": FakeWebSocket}), \
                patch.object(voice, "_send_audio", side_effect=start_sender), \
                patch.object(voice, "_notify_state"):
            voice._stop.set()
            voice._listen()

        self.assertEqual(FakeWebSocket.instances, [])
        self.assertEqual(capture_calls, [])

    def test_discarding_mute_resumes_live_without_replaying_pcm_finals_or_fragments(self):
        voice = VoiceInput()
        voice._finalize('Unread')
        revision = voice.revision
        original = voice._generation

        def mute_on_draft(event):
            if event['status'] == 'draft':
                voice.enqueue_audio(b'x' * 4000)
                voice.set_muted(True, discard=True)
                voice.set_muted(False)

        self.run_websocket_events([
            dict(type='conversation.item.input_audio_transcription.delta', item_id='a', delta='Earlier'),
        ], voice=voice, on_transcription=mute_on_draft)
        self.assertNotEqual(voice._generation, original)
        self.assertFalse(voice._finalize('Late', original, allow_paused=True))
        self.assertFalse(voice.events_since(0) or voice._audio_pending)
        self.assertTrue(voice._audio_queue.empty())
        voice._stop.clear()
        self.run_websocket_events([
            dict(type='conversation.item.input_audio_transcription.completed', item_id='b', transcript='Fresh'),
        ], voice=voice)
        self.assertEqual([(e.revision, e.text) for e in voice.events_since(0)], [(revision + 1, 'Fresh')])

    def test_stale_muted_fragment_is_rejected_after_unmute_and_new_audio(self) -> None:
        voice = VoiceInput()
        updates = []
        voice._transcription_callback = updates.append
        voice._audio_generation = voice._generation
        voice._transcription_drafts["old-item"] = ("voice-draft-1", "unfinished")
        voice.set_muted(True, 1)
        voice.set_muted(False, 2)
        voice._audio_generation = voice._generation
        voice._finalize("old utterance", generation=0)
        voice._finalize("new utterance", generation=voice._generation)

        self.assertEqual([event["status"] for event in updates], ["final"])
        self.assertEqual(voice._paused_fragment, ("voice-draft-1", "unfinished"))
        self.assertEqual(updates[-1]["text"], "new utterance")
        self.assertEqual([event.text for event in voice.events_since(0)], ["new utterance"])

    def test_late_final_after_quick_mute_unmute_is_received_once(self) -> None:
        class FakeWebSocket:
            class WebSocketTimeoutException(Exception):
                pass

            class ABNF:
                OPCODE_BINARY = 2

            WebSocket = None

            def __init__(self, **kwargs):
                self.events = iter((
                    {"type": "session.created", "session": {"id": "old-session"}},
                    {"type": "session.updated"},
                    {"type": "conversation.item.input_audio_transcription.completed",
                     "item_id": "late-item", "transcript": "Open Firefox"},
                    {"type": "conversation.item.input_audio_transcription.completed",
                     "item_id": "late-item", "transcript": "Open Firefox"},
                ))

            def connect(self, url, timeout):
                return None

            def settimeout(self, timeout):
                return None

            def recv(self):
                try:
                    event = next(self.events)
                    if event.get("type") == "conversation.item.input_audio_transcription.completed":
                        if voice._audio_generation == -1:
                            voice._audio_generation = voice._generation
                            voice.set_muted(True, 1)
                            voice.set_muted(False, 2)
                    return json.dumps(event)
                except StopIteration:
                    voice._stop.set()
                    return None

            def send(self, payload, opcode=None):
                return None

            def close(self):
                return None

        FakeWebSocket.WebSocket = FakeWebSocket
        voice = VoiceInput()
        with patch.dict("sys.modules", {"websocket": FakeWebSocket}), \
                patch.object(voice, "_send_audio"):
            voice._listen_session()

        events = voice.events_since(0)
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0].text, "Open Firefox")

    def test_failed_reconnect_preserves_paused_and_continuation_speech(self) -> None:
        updates = []
        voice = VoiceInput()

        def pause_after_draft(event):
            updates.append(dict(event))
            if event.get("status") == "draft":
                voice.set_muted(True, 1)

        voice, _, _ = self.run_websocket_events([
            {"type": "conversation.item.input_audio_transcription.delta",
             "item_id": "original-item", "delta": "Please open the",
             "transcript": "Please open the"},
        ], voice=voice, on_transcription=pause_after_draft)
        draft_id = updates[0]["id"]
        voice._stop.clear()
        voice.set_muted(False, 2)

        class FailedWebSocket:
            WebSocket = None

            def __init__(self, **kwargs):
                pass

            def connect(self, url, timeout):
                raise ConnectionError("temporary connection failure")

            def close(self):
                return None

        FailedWebSocket.WebSocket = FailedWebSocket
        with patch.dict("sys.modules", {"websocket": FailedWebSocket}), \
                patch.object(voice, "_send_audio"):
            voice._listen_session()

        self.assertEqual(voice._paused_fragment, (draft_id, "Please open the"))
        self.assertFalse(any(event["status"] == "clear" for event in updates))

        voice._stop.clear()
        voice, _, _ = self.run_websocket_events([
            {"type": "conversation.item.input_audio_transcription.delta",
             "item_id": "continuation-1", "delta": "browser and",
             "transcript": "browser and"},
            {"type": "error", "error": {"message": "transient disconnect"}},
        ], voice=voice, on_transcription=updates.append)

        self.assertEqual(
            voice._paused_fragment, (draft_id, "Please open the browser and"),
        )
        self.assertFalse(any(event["status"] == "clear" for event in updates))

        voice._stop.clear()
        voice, _, _ = self.run_websocket_events([
            {"type": "conversation.item.input_audio_transcription.delta",
             "item_id": "continuation-2", "delta": "search", "transcript": "search"},
            {"type": "conversation.item.input_audio_transcription.completed",
             "item_id": "continuation-2", "transcript": "search"},
        ], voice=voice, on_transcription=updates.append)

        events = voice.events_since(0)
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0].text, "Please open the browser and search")
        self.assertEqual(events[0].event_id, draft_id)
        self.assertEqual((updates[-1]["status"], updates[-1]["id"], updates[-1]["text"]),
                         ("final", draft_id, "Please open the browser and search"))

    def test_pause_resume_joins_late_final_and_new_session_continuation_once(self) -> None:
        voice = VoiceInput()
        voice._generation = 0
        voice._audio_generation = 0
        first_updates = []

        def mute_after_draft(event):
            first_updates.append(dict(event))
            if event.get("status") == "draft":
                voice.set_muted(True, 1)

        voice, _, _ = self.run_websocket_events([
            {"type": "conversation.item.input_audio_transcription.delta",
             "item_id": "interrupted", "delta": "Open the", "transcript": "Open the"},
            {"type": "conversation.item.input_audio_transcription.completed",
             "item_id": "interrupted", "transcript": "Open the browser"},
        ], voice=voice, on_transcription=mute_after_draft)

        self.assertEqual(voice._paused_fragment, ("voice-draft-1", "Open the browser"))
        self.assertEqual([event["status"] for event in first_updates], ["draft", "draft"])
        self.assertFalse(voice.events_since(0))
        self.assertEqual(voice.wait_for_events_since(0, 0), ("muted", []))

        voice.set_muted(False, 2)
        voice._stop.clear()
        resumed_updates = []

        def mute_again(event):
            resumed_updates.append(dict(event))
            if event.get("status") == "draft":
                voice.set_muted(True, 3)

        voice, _, _ = self.run_websocket_events([
            {"type": "conversation.item.input_audio_transcription.delta",
             "item_id": "continued", "delta": "and search", "transcript": "and search"},
            {"type": "conversation.item.input_audio_transcription.completed",
             "item_id": "continued", "transcript": "and search docs"},
        ], voice=voice, on_transcription=mute_again)

        self.assertEqual(voice._paused_fragment,
                         ("voice-draft-1", "Open the browser and search docs"))
        self.assertFalse(voice.events_since(0))
        voice.set_muted(False, 4)
        voice._stop.clear()
        voice, final_updates, _ = self.run_websocket_events([
            {"type": "conversation.item.input_audio_transcription.delta",
             "item_id": "continued-again", "delta": "for Python docs",
             "transcript": "for Python docs"},
            {"type": "conversation.item.input_audio_transcription.completed",
             "item_id": "continued-again", "transcript": "for Python docs"},
        ], voice=voice)

        events = voice.events_since(0)
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0].text,
                         "Open the browser and search docs for Python docs")
        self.assertEqual(events[0].event_id, "voice-draft-1")
        self.assertEqual([event["status"] for event in resumed_updates], ["draft", "draft"])
        self.assertEqual([event["id"] for event in resumed_updates], ["voice-draft-1"] * 2)
        self.assertEqual([event["status"] for event in final_updates], ["draft", "final"])
        self.assertEqual([event["id"] for event in final_updates], ["voice-draft-1"] * 2)
        self.assertIsNone(events[0].start_ms)
        self.assertIsNone(events[0].end_ms)
        self.assertIsNone(events[0].silence_before_ms)
        self.assertEqual([event["id"] for event in resumed_updates], ["voice-draft-1"] * 2)
        self.assertIsNone(voice._paused_fragment)

    def test_repeated_pause_keeps_overlapping_speech_older_than_worker_approval(self):
        voice = VoiceInput()
        for texts in [('First',), ('Continuation', 'Private')]:
            def pause(event):
                if event['text'] == texts[-1]:
                    voice.set_muted(True)

            self.run_websocket_events([
                dict(type='conversation.item.input_audio_transcription.delta', item_id=text, transcript=text)
                for text in texts
            ], voice=voice, on_transcription=pause)
            voice._stop.clear()
            voice.set_muted(False)

        approval = time.monotonic_ns()
        voice.join_worker(approval)
        _, updates, _ = self.run_websocket_events([
            dict(type='conversation.item.input_audio_transcription.completed', item_id='new', transcript='continued')
        ], voice=voice)
        self.assertEqual(updates[-1]['text'], 'Private continued')
        self.assertLess(updates[-1]['_utterance_ns'], approval)

    def test_mute_during_revision_keeps_private_and_new_drafts_separate(self):
        def delta(item, text):
            return dict(type='conversation.item.input_audio_transcription.delta', item_id=item, transcript=text)

        voice = VoiceInput()
        self.run_websocket_events([delta('a', 'Private')], voice=voice,
                                  on_transcription=lambda event: voice.set_muted(True))
        approval = time.monotonic_ns()
        voice.join_worker(approval)
        voice._stop.clear()
        voice.set_muted(False)
        notify = voice._notify_transcription

        def mute_on_revision(event, **kwargs):
            if event['text'] == 'Private revised':
                voice.set_muted(True)
            notify(event, **kwargs)

        with patch.object(voice, '_notify_transcription', mute_on_revision):
            _, drafts, _ = self.run_websocket_events([
                delta('b', 'resumed'), delta('c', 'Public'), delta('b', 'revised')
            ], voice=voice)
        voice._stop.clear()
        voice.set_muted(False)
        _, finals, _ = self.run_websocket_events([
            dict(type='conversation.item.input_audio_transcription.completed', item_id='d', transcript='continued')
        ], voice=voice)
        self.assertEqual([e['text'] for e in drafts + finals if e['_utterance_ns'] > approval],
                         ['Public', 'Public continued'])

    def test_capture_loss_cannot_revive_a_paused_utterance_during_notification(self):
        for kind, reason in [('delta', 'overrun'), ('delta', 'revoked'), ('completed', 'unplugged')]:
            with self.subTest(reason=reason):
                voice = VoiceInput()
                self.run_websocket_events([
                    dict(type='conversation.item.input_audio_transcription.delta', item_id='a', transcript='Private')
                ], voice=voice, on_transcription=lambda event: voice.set_muted(True))
                voice.join_worker(time.monotonic_ns())
                voice._stop.clear()
                voice.set_muted(False)
                notify = voice._notify_transcription

                def interrupt(event, **kwargs):
                    if event['status'] == 'draft':
                        if reason == 'overrun':
                            voice._handle_audio_overrun()
                        else:
                            voice.set_muted(True)
                            voice._clear_transcription_drafts()
                            voice.set_muted(False)
                    notify(event, **kwargs)

                voice._snapshot_callback = lambda: voice.microphone_error('unplugged') or {}
                with patch.object(voice, '_notify_transcription', interrupt):
                    _, updates, _ = self.run_websocket_events([
                        dict(type='conversation.item.input_audio_transcription.' + kind,
                             item_id='b', transcript='continued')
                    ], voice=voice)
                self.assertEqual([(e['status'], e['text']) for e in updates], [('clear', '')])
                self.assertEqual(voice.events_since(0), [])

    def test_mute_discards_queued_and_partial_audio_without_socket_io(self) -> None:
        voice = VoiceInput()
        voice._session_ready.set()
        voice.enqueue_audio(b"x" * 4000)
        voice.set_muted(True, 1)
        self.assertEqual(voice._audio_queue.qsize(), 0)
        self.assertEqual(voice._audio_pending, bytearray())
        self.assertTrue(voice.muted)
        voice.set_muted(False, 2)
        voice._session_ready.set()
        voice.enqueue_audio(b"y" * 3200)
        self.assertEqual(voice._audio_queue.qsize(), 1)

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
        with patch.dict("sys.modules", {"websocket": FakeWebSocket}), \
                patch.object(voice, "_send_audio"):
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
                    event = next(self.events)
                    if event.get("type") not in ("session.created", "session.updated"):
                        voice._audio_generation = voice._generation
                    return json.dumps(event)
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
        with patch.dict("sys.modules", {"websocket": FakeWebSocket}), \
                patch.object(voice, "_send_audio"):
            voice._listen_session()

        self.assertEqual([event["status"] for event in updates], ["draft", "draft", "final"])
        self.assertEqual([event["id"] for event in updates], ["voice-draft-1"] * 3)
        self.assertEqual([event["text"] for event in updates], ["Open", "Open the app", "Open the app"])
        self.assertEqual([event.text for event in voice.events_since(0)], ["Open the app"])

    def test_full_hypotheses_replace_revisions_and_keep_utterances_independent(self) -> None:
        voice, updates, _ = self.run_websocket_events([
            {"type": "conversation.item.input_audio_transcription.delta",
             "item_id": "first", "delta": "I scream", "transcript": "I scream"},
            {"type": "conversation.item.input_audio_transcription.delta",
             "item_id": "first", "delta": "Ice cream", "transcript": "Ice cream"},
            {"type": "conversation.item.input_audio_transcription.completed",
             "item_id": "first", "transcript": "Ice cream is good."},
            {"type": "conversation.item.input_audio_transcription.delta",
             "item_id": "second", "delta": "Next one", "transcript": "Next one"},
            {"type": "conversation.item.input_audio_transcription.completed",
             "item_id": "second", "transcript": "Next one."},
        ])

        drafts = [event for event in updates if event["status"] == "draft"]
        self.assertEqual([event["text"] for event in drafts], ["I scream", "Ice cream", "Next one"])
        self.assertEqual(drafts[0]["id"], drafts[1]["id"])
        self.assertNotEqual(drafts[1]["id"], drafts[2]["id"])
        self.assertEqual([event.text for event in voice.events_since(0)], [
            "Ice cream is good.", "Next one.",
        ])

    def test_legacy_server_deltas_without_item_ids_keep_sequential_utterances_separate(self) -> None:
        voice, updates, _ = self.run_websocket_events([
            {"type": "conversation.item.input_audio_transcription.delta", "delta": "Hello"},
            {"type": "conversation.item.input_audio_transcription.delta", "delta": ""},
            {"type": "conversation.item.input_audio_transcription.delta", "delta": " world"},
            {"type": "conversation.item.input_audio_transcription.completed",
             "transcript": "Hello world"},
            {"type": "conversation.item.input_audio_transcription.delta", "delta": "Next"},
            {"type": "conversation.item.input_audio_transcription.completed", "transcript": "Next"},
        ])

        drafts = [event for event in updates if event["status"] == "draft"]
        finals = [event for event in updates if event["status"] == "final"]
        self.assertEqual([event["text"] for event in drafts], ["Hello", "Hello world", "Next"])
        self.assertNotEqual(drafts[0]["id"], drafts[-1]["id"])
        self.assertEqual([event["id"] for event in finals], [drafts[0]["id"], drafts[-1]["id"]])
        self.assertEqual([event.text for event in voice.events_since(0)], ["Hello world", "Next"])

    def test_empty_completion_clears_draft_without_queueing_speech(self) -> None:
        voice, updates, _ = self.run_websocket_events([
            {"type": "conversation.item.input_audio_transcription.delta",
             "item_id": "empty", "delta": "Something...", "transcript": "Something..."},
            {"type": "conversation.item.input_audio_transcription.completed",
             "item_id": "empty", "transcript": ""},
        ])

        self.assertEqual([event["status"] for event in updates], ["draft", "clear"])
        self.assertEqual(voice.events_since(0), [])

    def test_reconnect_clears_unfinished_drafts_without_clearing_final_items(self) -> None:
        voice, updates, _ = self.run_websocket_events([
            {"type": "conversation.item.input_audio_transcription.delta",
             "item_id": "unfinished", "delta": "Draft", "transcript": "Draft"},
            {"type": "conversation.item.input_audio_transcription.completed",
             "item_id": "finished", "transcript": "Final"},
            {"type": "error", "error": {"message": "disconnect"}},
        ])

        self.assertEqual([event["status"] for event in updates], ["draft", "final", "clear"])
        self.assertEqual(updates[-1]["id"], updates[0]["id"])
        self.assertEqual(voice.events_since(0)[0].text, "Final")


if __name__ == "__main__":
    unittest.main()
