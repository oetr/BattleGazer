from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from qwen_agent import run_turn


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

    def test_screenshot_result_attaches_image_to_tool_feedback(self) -> None:
        requests = []
        responses = iter((
            {"tool_calls": [{"id": "screen-1", "function": {
                "name": "screenshot_pointer", "arguments": "{}"}}]},
            {"content": "A desktop view."},
        ))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "shot.png"
            path.write_bytes(b"small test image")
            history = []
            answer = run_turn(
                history,
                lambda messages, tools: (requests.append(list(messages)), next(responses))[1],
                lambda name, args: {"ok": True, "path": str(path)},
            )
        self.assertEqual(answer, "A desktop view.")
        tool_result = requests[1][-1]
        self.assertEqual(tool_result["role"], "tool")
        self.assertTrue(any(part["type"] == "image_url" for part in tool_result["content"]))


if __name__ == "__main__":
    unittest.main()
