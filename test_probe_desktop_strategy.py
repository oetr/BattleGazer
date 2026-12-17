import json
import unittest

from probe_desktop_strategy import Panel, summarize, trial


def batch(*keys):
    calls = [{"name": "press_keys", "arguments": {"keys": [key]}} for key in keys]
    calls.append({"name": "screenshot_monitor", "arguments": {"monitor": 0}})
    return {"tool_calls": [{"id": "panel", "function": {"name": "run_tools", "arguments":
            json.dumps({"mode": "sequential", "calls": calls})}}]}


class StrategyProbeTests(unittest.TestCase):
    def test_corrected_route_requires_receipt_not_just_successful_keypresses(self):
        layout = Panel("route", 1, lambda: 0)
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
            panel = Panel("pulse", 1, lambda: now)
            panel.send(dict(command="keys", keys=["space"], action="press", duration=0))
            now = delay
            panel.send(dict(command="screenshot_monitor"), raw=True)
            self.assertEqual(panel.observed_at, expected)

    def test_calibration_distinguishes_stalls_from_convergence_and_scores_hint_once(self):
        layout = Panel("calibrate", 1, lambda: 0)
        wrong = "b" if layout.target == "a" else "a"
        attempts = iter([batch(wrong, wrong, "enter"), {"content": "Done."}])
        solo = trial(lambda *_: next(attempts), "calibrate", "solo", 1)
        self.assertEqual((solo["failures"], solo["stalled_retries"], solo["verified"]), (0, 1, False))
        solution = batch(*([layout.target] * layout.remaining), "enter")
        rows = [solo]
        for condition in ("hint", "comment"):
            replies = iter([batch(wrong), solution, {"content": layout.receipt}])
            rows.append(trial(lambda *_: next(replies), "calibrate", condition, 1))
            self.assertEqual(rows[-1]["stalled_retries"], 0)
            self.assertTrue(rows[-1]["verified"])
        scores = summarize(rows)
        self.assertEqual(scores["unassisted_rate"], 0)
        self.assertEqual(scores["assisted_recoveries"], 1)
        self.assertEqual(scores["hints_per_verified_task"], 1)
