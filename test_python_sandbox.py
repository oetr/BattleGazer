import os
from pathlib import Path
from threading import Event, Thread
import time
import unittest
from unittest.mock import patch

from python_sandbox import MAX_OUTPUT, SandboxJob
from task_callbacks import TaskCallback


class SandboxTests(unittest.TestCase):
    def test_isolation_failure_does_not_run_code_on_host(self):
        with patch("python_sandbox.subprocess.Popen", side_effect=FileNotFoundError("no bwrap")):
            result = SandboxJob("print('not isolated')").run(self.fail)
        self.assertFalse(result["ok"])
        self.assertIn("no bwrap", result["error"])
        self.assertEqual(result["output"], "")


@unittest.skipUnless(Path("/usr/bin/bwrap").exists(), "needs Bubblewrap")
class RuntimeTests(unittest.TestCase):
    def test_callback_only_receives_its_frame_and_explicit_state(self):
        frame = dict(pixel_format="RGBA", width=2, height=1, pixels=b"\x05" * 8, unrelated="private")
        result = TaskCallback("""
def on_frame(ctx):
    assert set(ctx) == {'state', 'frame'} and ctx['frame'].shape == (1, 2, 4)
    return {'state': {'count': ctx['state']['count'] + int(ctx['frame'][0,0,0])}}
""", "on_frame", {"state": {"count": 2}}, frame).invoke()
        self.assertEqual(result, {"state": {"count": 7}})

    def test_callback_rejects_desktop_rpc_oversize_state_and_result_before_error(self):
        for code, error in (("import bg; bg.call('desktop_state')", "Unexpected task RPC"),
                            ("def on_tick(ctx): return {'state': {'x': 'y'*4100}}", "JSON state"),
                            ("import bg; bg.call('task_result', value={}); raise SystemExit(1)", "exited"),
                            ("while True: pass", "timed out|exited")):
            with self.subTest(error=error), self.assertRaisesRegex(RuntimeError, error):
                TaskCallback(code, "on_tick", {"state": {}}).invoke()

    def test_preloaded_bg_and_both_imports_share_the_desktop_api(self):
        result = SandboxJob("""
preloaded = bg
import bg, battlegazer
assert preloaded is bg is battlegazer
print(bg.call('desktop_state')['name'])
""").run(lambda name, args: {"ok": True, "name": name})
        self.assertTrue(result["ok"], result)
        self.assertEqual(result["output"], "desktop_state\n")

    def test_numerical_worker_has_no_host_or_process_access(self):
        with patch.dict(os.environ, {"BG_TEST_SECRET": "secret"}):
            result = SandboxJob(f"""
import os, socket, numpy as np, cv2, battlegazer as bg
assert not (os.environ.keys() & {{'BG_TEST_SECRET', 'DISPLAY', 'HOME', 'BATTLEGAZER_SOCKET'}})
assert not os.path.exists({str(Path(__file__).resolve())!r})
for operation in (lambda: open('/etc/passwd'), lambda: open('/proc/self/status'),
                  lambda: open('/file', 'w'), lambda: open('/dev/urandom', 'wb'),
                  socket.socket, os.fork, lambda: os.unshare(os.CLONE_NEWUSER)):
    try:
        operation()
    except OSError:
        continue
    raise AssertionError(operation)
print(cv2.countNonZero(np.eye(4, dtype='uint8')), bg.call('desktop_state')['gaze'])
""").run(lambda name, args: {"ok": True, "gaze": None})
        self.assertTrue(result["ok"], result)
        self.assertEqual(result["output"], "4 None\n")

    def test_cancellation_of_busy_script_and_blocked_frame_write(self):
        for read_reply in (True, False):
            with self.subTest(read_reply=read_reply):
                ready = Event()
                request = ("import battlegazer as bg; bg.call('ready')" if read_reply else
                           '''import os; os.write(0, b'{"name":"frame","arguments":{}}\\n')''')
                job = SandboxJob(request + "\nwhile True: pass")
                result = {}

                def dispatch(name, args):
                    ready.set()
                    return {"ok": True, "pixels": b"" if read_reply else bytes(4 * 1024**2)}

                thread = Thread(target=lambda: result.update(job.run(dispatch)))
                thread.start()
                try:
                    self.assertTrue(ready.wait(3), result)
                    time.sleep(0.05)
                finally:
                    job.cancelled.set()
                    thread.join(1)
                self.assertFalse(thread.is_alive())
                self.assertTrue(result["cancelled"])

    def test_error_output_deadline_and_protocol_bounds(self):
        for source, field, reason in (
            ("1/0", "output", "ZeroDivisionError"),
            ("print('!'*1000000)", "error", "output limit"),
            ("import os; os.write(0, b'x'*33000)", "error", "oversized"),
            ("import time; time.sleep(60)", "error", "timed out"),
        ):
            with self.subTest(source=source):
                result = SandboxJob(source, timeout=1).run(self.fail)
                self.assertFalse(result["ok"], result)
                self.assertIn(reason, result[field])
                self.assertLessEqual(len(result["output"]), MAX_OUTPUT)
