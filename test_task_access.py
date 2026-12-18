import os
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
import unittest
import time
from unittest.mock import Mock, patch

from PySide6.QtWidgets import QApplication
from gaze_overlay import DesktopController, DesktopControlBridge, paint_annotation
from task_layers import LayerTasks
from permissions import Permissions


class GrantedTasks(LayerTasks):
    """Existing drawing/callback fixtures run under explicit local approvals."""
    def bind_permissions(self):
        b = self.desktop.control_bridge
        if not isinstance(b, DesktopControlBridge):
            b.permissions = Permissions(b.profile, getattr(b, 'python_mode', None))
            b.permissions.changed = self.permissions_changed
            b.access = Mock(holders={})
        super().bind_permissions()

    def changed(self, old, new):
        super().changed(old, new)
        if new and new.waiting:
            req = self.request_access(new.id, [])
            self.permissions.decide(req, req.terms)


class TaskContracts(unittest.TestCase):
    def setUp(self):
        self.app = QApplication.instance() or QApplication([])
        self.desktop = d = Mock(geometry=(0, 0, 640, 480), screen_geometries=[(0, 0, 640, 480)])
        d.overlay.task_layers = {}
        d.control_bridge = DesktopControlBridge(DesktopController(d), python_mode='control')
        self.tasks = LayerTasks(d, paint_annotation)
        self.addCleanup(self.tasks.close)
        self.p = self.tasks.permissions

    def stream(self, simulate):
        self.enterContext(patch('live_tasks.LiveWorker'))
        b = self.desktop.control_bridge
        b.access.monitor.open = b.access.monitor.sync = Mock()
        self.desktop.press_keys.return_value = {}
        spec = dict(kind='live', sources=[], monitor=0, code='def on_frame(ctx): pass', simulate=simulate,
                    inputs=[dict(kind='keyboard_write', operations=['hold'], keys=['left'], hold_ms=900,
                                 rate=4, total=100)])
        owner = self.tasks.execute('task_start', dict(spec=spec))['id']
        req = self.p.pending[owner]
        self.p.decide(req, req.terms)
        if not simulate:
            self.p.manage(self.p.grants[owner, 'keyboard_write'], enabled=True)
        s = self.tasks.live.streams[owner]
        s.intents = [['set_keys', ['left']]]
        s.submitted = time.monotonic_ns()
        return s

    def test_sixty_frames_count_one_press_and_revoke_releases(self):
        s = self.stream(False)
        for _ in range(60):
            self.tasks.deliver(s)
        self.desktop.press_keys.assert_called_once_with(['left'], .9, 'hold', sandbox=False)
        self.assertEqual(self.tasks.health(s.task.id)['usage']['keyboard_write'], 1)
        self.p.invalidate(s.task.id)
        self.desktop.key_hold.stop.assert_called_once()
        self.tasks.deliver(s)
        self.desktop.press_keys.assert_called_once()

    def test_simulation_never_grants_write_or_uses_backend(self):
        s = self.stream(True)
        self.tasks.deliver(s)
        self.assertEqual(s.task.usage, {'simulated': 1})
        self.assertNotIn((s.task.id, 'keyboard_write'), self.p.grants)
        self.desktop.press_keys.assert_not_called()

    def test_restored_definition_has_no_active_layer(self):
        info = self.tasks.execute('task_start', dict(spec=dict(kind='clock', restore=True)))
        self.assertEqual(info['status'], 'waiting')
        identity = info['id']
        self.assertNotIn(identity, self.tasks.layers)
        req = self.p.pending[identity]
        self.p.decide(req, req.terms)
        self.assertIn(identity, self.tasks.layers)
        saved, = self.tasks.snapshot()
        self.tasks.update(identity, 1, dict(action='remove'))
        self.tasks.restore(saved)
        self.assertFalse(self.p.grants)
        self.assertNotIn(identity, self.tasks.layers)
        self.assertTrue(self.tasks.tasks[identity].waiting)

    def test_no_worker_until_grant_and_script_edit_invalidates_but_move_does_not(self):
        worker = self.enterContext(patch('live_tasks.LiveWorker'))
        spec = dict(kind='live', sources=[], monitor=0, code='def on_frame(ctx): pass')
        identity = self.tasks.execute('task_start', dict(spec=spec))['id']
        worker.assert_not_called()
        req = self.p.pending[identity]
        self.tasks.update(identity, 1, dict(z_index=44))
        self.p.decide(req, req.terms)
        worker.assert_called_once()
        self.tasks.update(identity, 2, dict(action='configure', code='def on_frame(ctx): return None'))
        self.assertFalse(self.p.grants)
        worker.return_value.close.assert_called()
        self.assertEqual(self.tasks.health(identity)['status'], 'waiting')
        stale = self.tasks.request_access(identity, [])
        self.tasks.update(identity, 3, dict(action='configure', sources=[dict(name='foo', monitor=0)]))
        with self.assertRaises(ValueError):
            self.p.decide(stale, stale.terms)
