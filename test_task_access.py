import os
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
import unittest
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
