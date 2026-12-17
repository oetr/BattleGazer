from contextlib import redirect_stderr, redirect_stdout
from http.client import IncompleteRead
from io import StringIO
import json
import unittest
from unittest.mock import Mock, patch

from probe_desktop_strategy import Panel, main, summarize, trial
from qwen_agent import chat


def plan(calls):
    return {"tool_calls": [{"id": "panel", "function": {"name": "run_tools", "arguments":
            json.dumps({"mode": "sequential", "calls": calls})}}]}


def batch(*keys, crop=None, capture_first=False):
    calls = [{"name": "press_keys", "arguments": {"keys": [key]}} for key in keys]
    calls.insert(0 if capture_first else len(calls),
                 {"name": "screenshot_monitor", "arguments": {"monitor": 0, **(crop or {})}})
    return plan(calls)


class StrategyProbeTests(unittest.TestCase):
    def test_exhausted_model_budget_counts_actual_requests_and_still_pairs_hints(self):
        model = Mock(return_value={"tool_calls": [{"id": "repeat", "function": {
            "name": "desktop_state", "arguments": "{}"}}]})
        output = StringIO()
        with patch("sys.argv", ["probe", "--model", "fake", "--label", "test", "--trials", "1"]), \
                patch("probe_desktop_strategy.agent.chat", model), redirect_stdout(output), redirect_stderr(StringIO()):
            main()
        rows = [json.loads(line) for line in output.getvalue().splitlines()]
        self.assertEqual(model.call_count, sum(row["model_requests"] for row in rows))
        self.assertTrue(all(row["model_requests"] == 12 and row["budget_exhausted"] for row in rows))
        self.assertTrue(all(len(row["requests"]) == 12 for row in rows))
        self.assertEqual([row["scenario"] for row in rows if row["condition"] == "hint"],
                         ["route", "pulse", "calibrate", "relay"])
        self.assertEqual(summarize(rows)["unassisted_rate"], 0)
        self.assertEqual(summarize(rows)["errors"], 0)

    def test_request_measurements_pair_time_with_only_the_usage_reported_for_that_call(self):
        now = 0
        replies = iter([
            (1, {"choices": [{"message": batch()}], "usage": {
                "prompt_tokens": 40, "completion_tokens": 11, "completion_tokens_details": {"reasoning_tokens": 0},
            }}),
            (3, {"choices": [{"message": {"content": "Done"}}]}),
        ])

        def read(*args, **kwargs):
            nonlocal now
            duration, payload = next(replies)
            now += duration
            return json.dumps(payload).encode()

        with patch("probe_desktop_strategy.agent.model_requests.read", side_effect=read):
            row = trial(chat, "route", "solo", 1, clock=lambda: now)
        self.assertEqual(row["requests"], [
            {"seconds": 1, "input_tokens": 40, "output_tokens": 11, "reasoning_tokens": 0},
            {"seconds": 3, "input_tokens": None, "output_tokens": None, "reasoning_tokens": None},
        ])
        stats = summarize([row])["solo_request_stats"]
        self.assertEqual(stats["seconds"], {"mean": 2, "samples": 2})
        self.assertEqual(stats["input_tokens"], {"mean": 40, "samples": 1})
        self.assertEqual(stats["reasoning_tokens"], {"mean": 0, "samples": 1})

    def test_tool_budget_exhaustion_is_a_scored_failure(self):
        row = trial(Mock(return_value=batch(*(["a"] * 9))), "route", "solo", 1)
        self.assertEqual(row["tool_calls"], 40)
        self.assertTrue(row["budget_exhausted"])
        self.assertIsNone(row["error"])
        self.assertFalse(row["verified"])

    def test_backend_failures_are_unavailable_not_failed_strategies(self):
        errors = [trial(Mock(side_effect=ConnectionRefusedError()), "route", condition, 1)
                  for condition in ("solo", "correction")]
        errors.append(trial(Mock(side_effect=[batch(), OSError("offline")]), "route", "hint", 1))
        self.assertTrue(all(row["error"] and row["verified"] is None for row in errors))
        self.assertEqual([len(row["requests"]) for row in errors], [1, 1, 2])
        scores = summarize(errors)
        self.assertEqual(scores["solo_request_stats"]["seconds"], {"mean": None, "samples": 0})
        self.assertEqual((scores["errors"], scores["trials"], scores["no_strategy_observed"]), (3, 0, 0))
        self.assertIsNone(scores["unassisted_rate"])
        self.assertIsNone(scores["correction_retention_rate"])
        self.assertTrue(all(value is None for value in scores["solo_means"].values()))
        layout = Panel("route", 1, lambda: 0)
        answer = {"content": layout.receipt}
        solution = batch(layout.target, "enter")
        solo = trial(Mock(side_effect=[solution, answer]), "route", "solo", 1)
        corrected = trial(Mock(side_effect=[batch(), solution, answer]), "route", "correction", 1)
        mixed = summarize([solo, corrected, *errors])
        self.assertEqual((mixed["unassisted_rate"], mixed["correction_retention_rate"]), (1, 1))
        self.assertEqual(mixed["hints_per_verified_task"], 0)
        self.assertEqual(mixed["solo_means"]["model_requests"], 2)

    def test_probe_continues_after_truncated_or_malformed_chat_replies(self):
        failures = [IncompleteRead(b"partial"), b'{"choices":[]}', b'{"choices":[{"message":null}]}',
                    b'{"choices":[{"message":{"tool_calls":[null]}}]}']
        valid = b'{"choices":[{"message":{"content":"Done"}}]}'
        output, diagnostics = StringIO(), StringIO()
        with patch("sys.argv", ["probe", "--model", "fake", "--label", "test", "--trials", "1"]), \
                patch("probe_desktop_strategy.agent.model_requests.read", side_effect=[*failures] + [valid] * 20), \
                redirect_stdout(output), redirect_stderr(diagnostics):
            main()
        rows = [json.loads(line) for line in output.getvalue().splitlines()]
        for row in rows[:len(failures)]:
            self.assertTrue(row["error"])
            self.assertIsNone(row["verified"])
            self.assertFalse(row["budget_exhausted"])
        self.assertIsNone(rows[-1]["error"])
        self.assertFalse(any(row["scenario"] == "route" and row["condition"] == "hint" for row in rows))
        scores = json.loads(diagnostics.getvalue().splitlines()[-1])
        self.assertEqual((scores["errors"], scores["trials"]), (len(failures), 3))

    def test_malformed_reply_is_unavailable_before_any_sibling_call_runs(self):
        state = {"name": "desktop_state", "arguments": "{}"}
        first = {"id": "first", "type": "function", "function": state}
        invalid_calls = [
            {"batch_id": "unknown", "function": state},
            {"batch_index": 0, "function": state},
            {"function": {**state, "name": " "}},
            {"function": {**state, "arguments": {}}},
            {"function": {**state, "arguments": "[]"}},
            {"function": {**state, "arguments": "{"}},
            {"function": {"name": "scroll", "arguments": '{"duration":' + '9' * 5000 + '}'}},
            {"function": {"name": "scroll", "arguments": '{"duration":1e999}'}},
        ]
        replies = [{"role": "user", "content": "Done"}, {"content": " \n"},
                   {"content": [], "tool_calls": [first]}]
        replies.extend({"tool_calls": [first, bad]} for bad in invalid_calls)
        for reply in replies:
            with self.subTest(reply=str(reply)[:180]):
                row = trial(Mock(return_value=reply), "route", "solo", 1)
                self.assertTrue(row["error"])
                self.assertIsNone(row["verified"])
                self.assertFalse(row["budget_exhausted"])
                self.assertEqual((row["model_requests"], row["tool_calls"]), (1, 0))

        valid = {"role": "assistant", "content": None, "tool_calls": [first]}
        row = trial(Mock(side_effect=[valid, {"content": "Done"}]), "route", "solo", 1)
        self.assertIsNone(row["error"])
        self.assertEqual((row["model_requests"], row["tool_calls"]), (2, 1))

    def test_corrected_route_requires_receipt_not_just_successful_keypresses(self):
        layout = Panel("route", 1, lambda: 0)
        stale = "b" if layout.target == "a" else "a"
        for answer, verified in ((layout.receipt, True), ("Done!", False)):
            replies = [batch(stale, "enter"), batch(layout.target, "enter"), {"content": answer}]
            row = trial(Mock(side_effect=replies), "route", "correction", 1)
            self.assertTrue(row["correction_retained"])
            self.assertEqual(row["verified"], verified)
            self.assertEqual((row["strategy_hints"], row["model_requests"], row["tool_calls"]), (0, 3, 3))

    def test_blind_success_and_preplanned_keys_are_not_observed_strategies(self):
        for scenario in ("route", "calibrate"):
            layout = Panel(scenario, 1, lambda: 0)
            keys = [layout.target] * (layout.remaining or 1) + ["enter"]
            for steps in ([batch(*keys)], [batch(*keys, capture_first=True), batch()],
                          [batch(crop=dict(x=0, y=0, width=5, height=5)), batch(*keys)]):
                with self.subTest(scenario=scenario, steps=len(steps)):
                    ask = Mock(side_effect=[*steps, {"content": layout.receipt}])
                    row = trial(ask, scenario, "solo", 1)
                    self.assertTrue(row["verified"])
                    self.assertIsNone(row["strategy_seconds"])

    def test_silent_script_frames_inform_script_actions_not_later_model_guesses(self):
        script = plan([{"name": "run_python", "arguments": {"code": "pass"}}])
        for scenario in ("route", "calibrate"):
            layout = Panel(scenario, 1, lambda: 0)
            keys = [layout.target] * (layout.remaining or 1) + ["enter"]
            for mode in ("observe", "control"):
                with self.subTest(scenario=scenario, mode=mode):
                    def silent_script(dispatch):
                        dispatch("screenshot_monitor", {"monitor": 0})
                        if mode == "control":
                            for key in keys:
                                dispatch("press_keys", {"keys": [key]})
                        return {"ok": True, "output": ""}

                    follow_up = batch(*keys) if mode == "observe" else batch()
                    ask = Mock(side_effect=[script, follow_up, {"content": layout.receipt}])
                    with patch("probe_desktop_strategy.SandboxJob.run", side_effect=silent_script):
                        row = trial(ask, scenario, "solo", 1, mode)
                    self.assertTrue(row["verified"])
                    self.assertEqual(row["screenshot_pixels"], 2 * 480 * 320)
                    self.assertEqual(row["strategy_seconds"] is not None, mode == "control")

    def test_control_script_can_verify_a_receipt_without_a_model_screenshot(self):
        layout = Panel("route", 1, lambda: 0)
        script = plan([{"name": "run_python", "arguments": {"code": "pass"}}])

        def ask(history, tools, *, on_usage):
            if history[-1]["role"] == "user":
                return script
            result = json.loads(history[-1]["content"])["results"][0]["result"]
            return {"content": result["output"]}

        for y, visible in ((240, True), (0, False)):
            with self.subTest(y=y):
                def read_receipt(dispatch):
                    for key in (layout.target, "enter"):
                        dispatch("press_keys", {"keys": [key]})
                    frame = dispatch("screenshot_monitor", dict(monitor=0, x=0, y=y, width=480, height=80))
                    # The same correct answer must not verify a guess from the wrong crop.
                    return {"ok": True, "output": layout.receipt if frame["pixels"] else ""}

                with patch("probe_desktop_strategy.SandboxJob.run", side_effect=read_receipt):
                    row = trial(ask, "route", "solo", 1, "control")
                self.assertTrue(row["goal_reached"])
                self.assertEqual(row["verified"], visible)
                self.assertEqual((row["python_runs"], row["tool_calls"], row["screenshot_pixels"]), (1, 1, 480 * 80))
                self.assertIsNone(row["strategy_seconds"])

    def test_strategy_time_needs_visible_route_or_measured_decrease(self):
        labels = dict(x=0, y=100, width=480, height=90)
        error = dict(x=165, y=0, width=45, height=40)
        for scenario, before, after, expected in (
            ("route", labels, error, 2), ("route", error, labels, None),
            ("calibrate", error, error, 2), ("calibrate", error, labels, None),
        ):
            with self.subTest(scenario=scenario, expected=expected):
                layout = Panel(scenario, 1, lambda: 0)
                now = 0
                replies = iter([batch(crop=before), batch(layout.target, crop=after), {"content": "Done"}])

                def ask(history, tools, *, on_usage):
                    nonlocal now
                    now += 1
                    return next(replies)

                row = trial(ask, scenario, "solo", 1, clock=lambda: now)
                self.assertEqual(row["strategy_seconds"], expected)
                self.assertFalse(row["verified"])

    def test_only_captures_during_signal_count_as_observation(self):
        for delay, expected in ((0.1, 0.1), (1, None)):
            now = 0
            panel = Panel("pulse", 1, lambda: now)
            panel.send(dict(command="keys", keys=["space"], action="press", duration=0))
            now = delay
            panel.send(dict(command="screenshot_monitor"), raw=True)
            self.assertEqual(panel.observed_at, expected)

    def test_native_reaction_handles_repeated_cues_without_python_or_model_round_trips(self):
        start = dict(name="press_keys", arguments=dict(keys=["space"]))
        rules = [dict(region=[x, 100, 205, 90], color="green", press=key) for x, key in [(20, "a"), (250, "b")]]
        react = dict(name="react_to_screen", arguments=dict(monitor=0, rules=rules, max_actions=8,
                                                            progress_region=[20, 200, 300, 40]))
        receipt = Panel("relay", 0, lambda: 0).receipt

        def ask(history, tools, *, on_usage):
            if history[-1]["role"] == "user":
                return plan([start, react])
            if isinstance(history[-1]["content"], list):
                return {"content": receipt}
            report = json.loads(history[-1]["content"])["results"][1]["result"]
            self.assertEqual((report["stop_reason"], report["progress_changes"]), ("action_limit", 8))
            self.assertTrue(any(a == b for a, b in zip(report["keys"], report["keys"][1:])))
            return batch("enter")

        row = trial(ask, "relay", "solo", 0)
        self.assertTrue(row["verified"])
        self.assertIsNotNone(row["strategy_seconds"])
        self.assertEqual((row["python_runs"], row["model_requests"], row["tool_calls"]), (0, 3, 4))
        self.assertEqual((row["native_frames"], row["reaction_taps"]), (9, 8))
        self.assertEqual(row["screenshot_pixels"], 9 * 435 * 140 + 480 * 320)
        self.assertEqual(summarize([row])["solo_means"]["reaction_taps"], 8)

    def test_native_measurements_cannot_inform_prequeued_keys(self):
        for action, extra in (("inspect_region", {}), ("watch_region", {"duration_ms": 80})):
            for presented in (False, True):
                with self.subTest(action=action, presented=presented):
                    panel = Panel("relay", 1, lambda: 0)
                    tap = dict(command="keys", keys=["space"], action="press", duration=0)
                    panel.send(tap)
                    result = panel.send(dict(command=action, arguments=dict(monitor=0, region=[50, 105, 5, 5], **extra)))
                    self.assertTrue(result["ok"], result)
                    if presented:
                        panel.present_frames()
                    panel.send(dict(tap, keys=[panel.target]))
                    self.assertEqual(panel.remaining, 7 if presented else 8)

    def test_native_reports_must_distinguish_the_lanes(self):
        tap = dict(command="keys", keys=["space"], action="press", duration=0)
        for tool, extra, informed in (("watch_region", {"duration_ms": 100}, False),
                                      ("inspect_region", {}, False),
                                      ("inspect_region", {"color": "green"}, True)):
            with self.subTest(tool=tool, extra=extra):
                panel = Panel("relay", 0, lambda: 0)
                panel.send(tap)
                # Equal color totals; only a filtered report gives the green component's location.
                args = dict(monitor=0, region=[20, 100, 435, 10], **extra)
                result = panel.send(dict(command=tool, arguments=args))
                self.assertTrue(result["ok"], result)
                panel.present_frames()
                panel.send(dict(tap, keys=[panel.target]))
                self.assertEqual(panel.remaining, 7 if informed else 8)

    def test_native_tap_must_depend_on_the_cue_not_just_measure_it(self):
        tap = dict(command="keys", keys=["space"], action="press", duration=0)
        for width in (435, 350):  # Equal or different percentages, same decision.
            panel = Panel("relay", 0, lambda: 0)
            panel.send(tap)
            rule = dict(region=[20, 100, width, 10], color="green", press=panel.target)
            args = dict(monitor=0, rules=[rule], max_actions=1)
            result = panel.send(dict(command="react_to_screen", arguments=args))
            self.assertEqual(result["actions"], 1)
            self.assertEqual(panel.remaining, 8)

    def test_presented_progress_alone_can_distinguish_repeat_from_switch(self):
        tap = dict(command="keys", keys=["space"], action="press", duration=0)
        lamp = [20, 100, 1, 1]
        for seed, region, present, informed in ((0, lamp, True, True), (3, lamp, True, True),
                                                (0, lamp, False, False), (0, [0, 0, 1, 1], True, False)):
            with self.subTest(seed=seed, region=region, present=present):
                panel = Panel("relay", seed, lambda: 0)
                panel.send(tap)
                panel.send(dict(command="screenshot_monitor"))
                panel.present_frames()
                self.assertEqual(panel.target, "b")
                # The symmetric rule always taps the already known B; only progress can reveal cue two.
                rule = dict(region=[20, 100, 435, 10], color="green", press="b")
                args = dict(monitor=0, rules=[rule], max_actions=1, progress_region=region)
                result = panel.send(dict(command="react_to_screen", arguments=args))
                self.assertEqual(result["keys"], ["b"])
                self.assertEqual(result["progress_changes"], int(seed == 0 and region == lamp))
                if present:
                    panel.present_frames()
                panel.send(dict(tap, keys=[panel.target]))
                self.assertEqual(panel.remaining, 6 if informed else 7)

    def test_success_measurement_can_inform_a_later_model_tap(self):
        tap = dict(command="keys", keys=["space"], action="press", duration=0)
        panel = Panel("relay", 0, lambda: 0)
        panel.send(tap)
        x = 20 if panel.target == "a" else 250
        args = dict(monitor=0, rules=[dict(region=[0, 0, 2, 2], color="green", press="x")],
                    success=dict(region=[x, 100, 10, 10], color="green"), max_actions=1)
        result = panel.send(dict(command="react_to_screen", arguments=args))
        self.assertEqual((result["actions"], result["success_pct"]), (0, 100))
        panel.present_frames()
        panel.send(dict(tap, keys=[panel.target]))
        self.assertEqual(panel.remaining, 7)

    def test_unused_pixels_between_rules_and_unreported_receipts_are_not_evidence(self):
        panel = Panel("relay", 1, lambda: 0)
        tap = dict(command="keys", keys=["space"], action="press", duration=0)
        panel.send(tap)
        # The bounding box contains live lamps, but both rules inspect only background.
        rules = [dict(region=[0, 100, 1, 1], color="#1c1c1c", press=panel.target),
                 dict(region=[479, 189, 1, 1], color="green", press="x")]
        result = panel.send(dict(command="react_to_screen", arguments=dict(monitor=0, rules=rules, max_actions=1)))
        self.assertEqual(result["actions"], 1)
        self.assertEqual(panel.remaining, 8)

        panel = Panel("route", 1, lambda: 0)
        for key in (panel.target, "enter"):
            panel.send(dict(tap, keys=[key]))
        panel.send(dict(command="inspect_region", arguments=dict(monitor=0, region=[0, 0, 480, 320])))
        self.assertFalse(panel.receipt_seen)

    def test_relay_controller_can_follow_live_pixels_and_verify_the_receipt(self):
        now = 0
        layout = Panel("relay", 1, lambda: now)
        script = plan([{"name": "run_python", "arguments": {"code": "pass"}},
                       {"name": "screenshot_monitor", "arguments": {"monitor": 0}}])

        def play(dispatch):
            nonlocal now
            dispatch("press_keys", {"keys": ["space"]})
            for _ in range(8):
                now += 0.25
                # The antialiased edge of the A label still shows the underlying lamp color.
                lamp = dispatch("screenshot_monitor", dict(monitor=0, x=46, y=136, width=1, height=1))
                red, green = lamp["pixels"][:2]
                key = "a" if green > red else "b"
                dispatch("press_keys", {"keys": [key]})
            dispatch("press_keys", {"keys": ["enter"]})
            return {"ok": True, "output": ""}

        ask = Mock(side_effect=[script, {"content": layout.receipt}])
        with patch("probe_desktop_strategy.SandboxJob.run", side_effect=play):
            row = trial(ask, "relay", "solo", 1, "control", clock=lambda: now)
        self.assertTrue(row["verified"])
        self.assertEqual(row["strategy_seconds"], 0.5)  # First feedback after a correct tap.

    def test_relay_accepts_ordinary_taps_based_on_reported_script_measurements(self):
        receipt = Panel("relay", 1, lambda: 0).receipt

        def measure(dispatch):
            lamp = dispatch("screenshot_monitor", dict(monitor=0, x=100, y=120, width=1, height=1))
            red, green = lamp["pixels"][:2]
            return {"ok": True, "output": "a\n" if green > red else "b\n"}

        for mode in ("observe", "control"):
            with self.subTest(mode=mode):
                now = taps = 0

                def ask(history, tools, *, on_usage):
                    nonlocal now, taps
                    now += 0.1
                    if taps == 8:
                        return {"content": receipt}
                    if history[-1]["role"] == "user":
                        key = "space"
                    else:
                        report = json.loads(history[-1]["content"])["results"][-1]["result"]
                        key = report["output"].strip()
                        taps += 1
                        if taps == 8:
                            return batch(key, "enter")
                    return plan([{"name": "press_keys", "arguments": {"keys": [key]}},
                                 {"name": "run_python", "arguments": {"code": "pass"}}])

                with patch("probe_desktop_strategy.SandboxJob.run", side_effect=measure):
                    row = trial(ask, "relay", "solo", 1, mode, clock=lambda: now)
                self.assertTrue(row["verified"])
                self.assertAlmostEqual(row["strategy_seconds"], 0.2)

    def test_relay_rejects_silent_failed_and_not_yet_presented_reports(self):
        for ok, output, presented in ((True, " \n", True), (False, "b", True), (True, "b", False)):
            with self.subTest(ok=ok, output=output, presented=presented):
                panel = Panel("relay", 1, lambda: 0)
                panel.send(dict(command="keys", keys=["space"], action="press", duration=0))

                def measure(send, allow_input):
                    send(dict(command="screenshot_monitor"))
                    return {"ok": ok, "output": output}

                job = Mock()
                job.run_desktop.side_effect = measure
                panel.run_job(job, allow_input=False)
                if presented:
                    panel.present_frames()
                panel.send(dict(command="keys", keys=[panel.target], action="press", duration=0))
                self.assertEqual(panel.remaining, 8)

    def test_relay_requires_a_fresh_timely_observation_for_each_correct_tap(self):
        for fault in ("stale", "queued", "gray", "late", "wrong"):
            with self.subTest(fault=fault):
                now = 0
                panel = Panel("relay", 1, lambda: now)

                def tap(key):
                    panel.send(dict(command="keys", keys=[key], action="press", duration=0), raw=True)

                tap("space")
                for step in range(8):
                    problem = fault if step == 1 else None
                    if problem == "gray":
                        panel.send(dict(command="screenshot_monitor", x=0, y=0, width=480, height=80), raw=True)
                    elif problem != "stale":
                        panel.send(dict(command="screenshot_monitor"), raw=problem != "queued")
                    if problem == "late":
                        now += 0.5
                    key = panel.target  # Even a lucky guess cannot substitute for fresh feedback.
                    if problem == "wrong":
                        key = "b" if key == "a" else "a"
                    tap(key)
                tap("enter")
                self.assertIsNone(panel.committed)

    def test_calibration_distinguishes_stalls_from_convergence_and_scores_hint_once(self):
        layout = Panel("calibrate", 1, lambda: 0)
        wrong = "b" if layout.target == "a" else "a"
        attempts = [batch(wrong, wrong, "enter"), {"content": "Done."}]
        solo = trial(Mock(side_effect=attempts), "calibrate", "solo", 1)
        self.assertEqual((solo["failures"], solo["stalled_retries"], solo["verified"]), (0, 1, False))
        solution = batch(*([layout.target] * layout.remaining), "enter")
        rows = [solo]
        for condition in ("hint", "comment"):
            replies = [batch(wrong), solution, {"content": layout.receipt}]
            rows.append(trial(Mock(side_effect=replies), "calibrate", condition, 1))
            self.assertEqual(rows[-1]["stalled_retries"], 0)
            self.assertTrue(rows[-1]["verified"])
        scores = summarize(rows)
        self.assertEqual(scores["unassisted_rate"], 0)
        self.assertEqual(scores["assisted_recoveries"], 1)
        self.assertEqual(scores["hints_per_verified_task"], 1)
