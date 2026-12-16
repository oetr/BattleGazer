from __future__ import annotations

import os
from pathlib import Path
import subprocess
from threading import Event
import time
import unittest
from unittest.mock import Mock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication

from desktop_control import ToolProfile
from gaze_overlay import DesktopController, DesktopControlBridge, OverlayApplication


class PythonDesktopTests(unittest.TestCase):
    def setUp(self):
        self.app = QApplication.instance() or QApplication([])
        self.desktop = Mock()
        self.desktop.desktop_state.return_value = {"gaze": None}
        self.bridge = DesktopControlBridge(DesktopController(self.desktop), python_mode="observe")
        self.addCleanup(self.bridge.stop_tools)

    def request(self, command, **params):
        envelope = {"request": {"command": command, "generation": self.bridge.generation, **params},
                    "done": Event(), "expired": Event(), "cancelled": self.bridge.cancelled,
                    "generation": self.bridge.generation}
        self.bridge.execute(envelope)
        return envelope

    def wait(self, condition, timeout=3):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            self.app.processEvents()
            if condition():
                return
            time.sleep(0.001)
        self.fail("GUI did not complete operation")

    def script(self, code, timeout=5):
        return self.request("run_python", code="import battlegazer as bg\n" + code, timeout=timeout)

    def result(self, envelope):
        self.wait(envelope["done"].is_set)
        return envelope["response"]

    def test_requires_opt_in_desktop_profile_and_current_generation(self):
        self.assertFalse(self.script("print(1)", timeout=26)["response"]["ok"])
        self.assertFalse(self.request("run_python", generation="old", code="print(1)")["response"]["ok"])
        for profile in ToolProfile:
            mode = None if profile is ToolProfile.DESKTOP else "control"
            self.bridge = DesktopControlBridge(DesktopController(self.desktop), profile, mode)
            self.assertNotIn("python_sandbox", self.request("agent_state")["response"])
            self.assertFalse(self.script("print(1)")["response"]["ok"])

    @unittest.skipUnless(Path("/usr/bin/bwrap").exists(), "needs Bubblewrap")
    def test_gui_stop_reaps_busy_worker_and_invalidates_old_generation(self):
        processes = []
        launch = subprocess.Popen
        def record(*args, **kwargs):
            processes.append(launch(*args, **kwargs))
            return processes[-1]
        self.enterContext(patch("python_sandbox.subprocess.Popen", side_effect=record))
        self.desktop.control_bridge = self.bridge
        self.desktop.voice = None
        generation = self.bridge.generation
        run = self.script("bg.call('desktop_state')\nwhile True: pass")
        self.wait(lambda: self.desktop.desktop_state.called)
        self.assertFalse(self.script("print(1)")["response"]["ok"])
        OverlayApplication.set_agent_enabled(self.desktop, False)
        self.assertTrue(run["response"]["cancelled"])
        self.assertFalse(self.script("print(1)")["response"]["ok"])
        self.wait(lambda: processes[0].returncode is not None, timeout=1)
        self.assertNotEqual(processes[0].returncode, 0)
        OverlayApplication.set_agent_enabled(self.desktop, True)
        self.assertFalse(self.request("run_python", generation=generation, code="print(1)")["response"]["ok"])
        self.assertEqual(self.result(self.script("print('new')"))["output"], "new\n")

    @unittest.skipUnless(Path("/usr/bin/bwrap").exists(), "needs Bubblewrap")
    def test_stop_discards_rpc_even_if_gui_resumes_before_dispatch(self):
        posted = Event()
        self.bridge.request.connect(lambda _: posted.set(), Qt.ConnectionType.DirectConnection)
        run = self.script("bg.call('desktop_state')")
        self.assertTrue(posted.wait(3))
        self.request("stop_all_tools")
        self.request("resume_tools")
        self.assertTrue(self.result(run)["cancelled"])
        self.desktop.desktop_state.assert_not_called()

    @unittest.skipUnless(Path("/usr/bin/bwrap").exists(), "needs Bubblewrap")
    def test_broker_gates_tools_and_uses_existing_typing_path(self):
        result = self.result(self.script("""
for name in ['click', 'resume_tools', 'run_python', 'take_typed_messages', 'type_text']:
    try:
        bg.call(name, text='blocked')
    except RuntimeError:
        continue
    raise AssertionError(name)
print(bg.call('desktop_state', command='type', text='blocked')['gaze'])
"""))
        self.assertTrue(result["ok"], result)
        self.assertEqual(result["output"], "None\n")
        self.desktop.type_text.assert_not_called()
        self.desktop.click.assert_not_called()
        self.bridge.python_mode = "control"
        self.desktop.type_text.return_value = {}
        result = self.result(self.script("print(bg.call('type_text', text='123456789')['characters'])"))
        self.assertTrue(result["ok"], result)
        self.assertEqual(result["output"], "9\n")
        self.assertEqual(''.join(c.args[0] for c in self.desktop.type_text.call_args_list), '123456789')
