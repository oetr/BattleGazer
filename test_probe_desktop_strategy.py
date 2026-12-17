import json
import unittest

from probe_desktop_strategy import Panel, trial


def batch(*keys):
    calls = [{"name": "press_keys", "arguments": {"keys": [key]}} for key in keys]
    calls.append({"name": "screenshot_monitor", "arguments": {"monitor": 0}})
    return {"tool_calls": [{"id": "panel", "function": {"name": "run_tools", "arguments":
            json.dumps({"mode": "sequential", "calls": calls})}}]}


class StrategyProbeTests(unittest.TestCase):
    def test_corrected_route_requires_receipt_not_just_successful_keypresses(self):
        layout = Panel(False, 1, lambda: 0)
        stale = "b" if layout.target == "a" else "a"
        for answer, verified in ((layout.receipt, True), ("Done!", False)):
            replies = iter([batch(stale, "enter"), batch(layout.target, "enter"), {"content": answer}])
            row = trial(lambda *_: next(replies), "route", "correction", 1)
            self.assertTrue(row["correction_retained"])
            self.assertEqual(row["verified"], verified)
            self.assertEqual((row["strategy_hints"], row["model_requests"], row["tool_calls"]), (0, 3, 3))

    def test_only_captures_during_signal_count_as_observation(self):
        for delay, expected in ((0.1, 0.1), (1, None)):
            now = 0
            panel = Panel(True, 1, lambda: now)
            panel.send(dict(command="keys", keys=["space"], action="press", duration=0))
            now = delay
            panel.send(dict(command="screenshot_monitor"), raw=True)
            self.assertEqual(panel.observed_at, expected)
