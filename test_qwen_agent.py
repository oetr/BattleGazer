from __future__ import annotations

import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import qwen_agent
from qwen_agent import compact_history, run_turn


class QwenAgentTests(unittest.TestCase):
    def test_tool_result_is_returned_before_the_final_answer(self) -> None:
        requests = []
        responses = iter((
            {"tool_calls": [{"id": "move-1", "function": {
                "name": "move_pointer", "arguments": '{"x":12,"y":34}'}}]},
            {"content": "Done."},
        ))
        actions = []

        def ask(messages, tools):
            requests.append(list(messages))
            return next(responses)

        def desktop(name, arguments):
            actions.append((name, arguments))
            return {"ok": True, "mouse": [arguments["x"], arguments["y"]]}

        history = [{"role": "user", "content": "Move the mouse."}]
        answer = run_turn(history, ask, desktop)
        self.assertEqual(answer, "Done.")
        self.assertEqual(actions, [("move_pointer", {"x": 12, "y": 34})])
        self.assertEqual(requests[1][-1]["role"], "tool")
        self.assertIn('"mouse":[12,34]', requests[1][-1]["content"])

    def test_timed_scroll_finishes_before_the_next_model_step(self) -> None:
        events = []
        responses = iter((
            {"tool_calls": [{"id": "scroll-1", "function": {
                "name": "scroll", "arguments": '{"dy":-120,"duration":4}'}}]},
            {"content": "Done."},
        ))

        def ask(messages, tools):
            events.append("ask")
            return next(responses)

        def desktop(name, arguments):
            events.append("desktop")
            return {"ok": True}

        def sleep(duration):
            events.append(("sleep", duration))

        with patch.object(qwen_agent.time, "sleep", side_effect=sleep):
            answer = run_turn([], ask, desktop)

        self.assertEqual(answer, "Done.")
        self.assertEqual(events, ["ask", "desktop", ("sleep", 4), "ask"])

    def test_tool_names_and_results_are_printed(self) -> None:
        responses = iter((
            {"tool_calls": [
                {"id": "state-1", "function": {"name": "desktop_state", "arguments": "{}"}},
                {"id": "click-1", "function": {"name": "click", "arguments": '{"button":"left"}'}},
                {"id": "type-1", "function": {"name": "type_text", "arguments": '{"text":"hello"}'}},
                {"id": "keys-1", "function": {"name": "press_keys", "arguments": '{"keys":["ctrl","c"]}'}},
                {"id": "pointer-1", "function": {"name": "screenshot_pointer", "arguments": "{}"}},
                {"id": "gaze-1", "function": {"name": "screenshot_gaze", "arguments": "{}"}},
                {"id": "monitor-1", "function": {"name": "screenshot_monitor", "arguments": '{"monitor":2,"mode":"combined"}'}},
            ]},
            {"content": "Finished."},
        ))
        output = StringIO()

        def desktop(name, arguments):
            if name == "desktop_state":
                return {"ok": True, "gaze": [10, 20], "mouse": [30, 40]}
            if name == "click":
                return {"ok": True, "mouse": [30, 40]}
            if name == "screenshot_pointer":
                return {"ok": True, "gaze": [10, 20], "pointer": [30, 40], "monitor": 0,
                        "image": "image", "width": 10, "height": 10}
            if name == "screenshot_gaze":
                return {"ok": True, "gaze": [10, 20], "pointer": [30, 40], "monitor": 1,
                        "image": "image", "width": 10, "height": 10}
            if name == "screenshot_monitor":
                return {"ok": True, "monitor": arguments["monitor"], "mode": arguments.get("mode", "desktop"),
                        "gaze": [10, 20], "pointer": [30, 40],
                        "image": "image", "width": 10, "height": 10}
            return {"ok": name != "press_keys"}

        with redirect_stdout(output):
            answer = run_turn(
                [],
                lambda messages, tools: next(responses),
                desktop,
            )

        self.assertEqual(answer, "Finished.")
        self.assertEqual(output.getvalue().splitlines(), [
            "Tool desktop_state: OK — gaze at (10, 20), pointer at (30, 40)",
            "Tool click: OK — left click at (30, 40)",
            "Tool type_text: OK — text: 'hello'",
            "Tool press_keys: FAILED — keys: ctrl+c",
            "Tool screenshot_pointer: OK — screenshot desktop — pointer; gaze at (10, 20), pointer at (30, 40), monitor 1 (index 0)",
            "Tool screenshot_gaze: OK — screenshot desktop — gaze; gaze at (10, 20), pointer at (30, 40), monitor 2 (index 1)",
            "Tool screenshot_monitor: OK — screenshot combined — monitor 3 (index 2); gaze at (10, 20), pointer at (30, 40)",
        ])

    def test_progress_update_reaches_user_before_desktop_action(self) -> None:
        responses = iter((
            {"tool_calls": [{"id": "progress-1", "function": {
                "name": "thinking_about", "arguments": '{"message":"Checking the screen before clicking."}'}}]},
            {"tool_calls": [{"id": "click-1", "function": {
                "name": "click", "arguments": '{"button":"left"}'}}]},
            {"content": "Done."},
        ))
        events = []

        def ask(messages, tools):
            events.append("ask")
            return next(responses)

        def desktop(name, arguments):
            events.append(("desktop", name))
            return {"ok": True, "mouse": [30, 40]}

        answer = run_turn(
            [], ask, desktop,
            on_thinking=lambda message: events.append(("user", message)),
        )

        self.assertEqual(answer, "Done.")
        self.assertEqual(events, [
            "ask",
            ("user", "Checking the screen before clicking."),
            "ask",
            ("desktop", "click"),
            "ask",
        ])

    def test_tool_call_limit_stops_a_repeating_model(self) -> None:
        calls = []

        def ask(messages, tools):
            return {"tool_calls": [{"id": str(len(calls)), "function": {
                "name": "desktop_state", "arguments": "{}"}}]}

        def desktop(name, arguments):
            calls.append(name)
            return {"ok": True}

        with self.assertRaisesRegex(RuntimeError, "Maximum of 2"):
            run_turn([], ask, desktop, max_calls=2)
        self.assertEqual(len(calls), 2)

    def test_context_compaction_keeps_recent_turns_and_summarized_memory(self) -> None:
        messages = [
            {"role": "system", "content": "base prompt"},
            {"role": "user", "content": "Always call me Alex; use short replies."},
            {"role": "assistant", "content": "Understood."},
            {"role": "user", "content": "Move the pointer to the terminal."},
            {"role": "assistant", "tool_calls": [{"id": "m1", "function": {
                "name": "move_pointer", "arguments": '{"x":20,"y":30}'}}]},
            {"role": "tool", "tool_call_id": "m1", "name": "move_pointer",
             "content": '{"ok":true,"mouse":[20,30]}'},
            {"role": "assistant", "content": "Moved it."},
            {"role": "user", "content": "Now click it."},
        ]
        summaries = []
        compacted = compact_history(
            messages,
            lambda prompt, tools: (summaries.append(prompt), {"content": "User is Alex and prefers short replies. Recent action: pointer moved to terminal."})[1],
            lambda current: 1000,
            compact_when=100,
            keep_recent=2,
        )
        self.assertTrue(compacted)
        self.assertIn("Alex", messages[1]["content"])
        self.assertEqual(messages[-1]["content"], "Now click it.")
        self.assertTrue(any(message.get("tool_call_id") == "m1" for message in messages))

    def test_screenshot_result_attaches_image_to_tool_feedback(self) -> None:
        requests = []
        responses = iter((
            {"tool_calls": [{"id": "screen-1", "function": {
                "name": "screenshot_pointer", "arguments": "{}"}}]},
            {"content": "A desktop view."},
        ))
        with tempfile.TemporaryDirectory() as directory:
            history = []
            answer = run_turn(
                history,
                lambda messages, tools: (requests.append(list(messages)), next(responses))[1],
                lambda name, args: {"ok": True, "image": "c21hbGwgdGVzdCBpbWFnZQ==", "mime_type": "image/png", "width": 480, "height": 320, "mode": "overlays"},
            )
        self.assertEqual(answer, "A desktop view.")
        tool_result = requests[1][-1]
        self.assertEqual(tool_result["role"], "tool")
        self.assertTrue(any(part["type"] == "image_url" for part in tool_result["content"]))
        self.assertIn('"mode": "overlays"', tool_result["content"][0]["text"])


if __name__ == "__main__":
    unittest.main()
