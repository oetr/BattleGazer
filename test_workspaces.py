import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QApplication

from desktop_control import CANVAS_Z, monitor_layout
from gaze_overlay import DesktopController, DesktopControlBridge, OverlayApplication, paint_annotation
from task_layers import LayerTasks, canvas
from workspaces import WorkspaceStore


class WorkspaceTests(unittest.TestCase):
    def setUp(self):
        self.desktop = d = OverlayApplication.__new__(OverlayApplication)
        d.application = QApplication.instance() or QApplication([])
        d.monitor_layout = monitor_layout(d.application.screens())
        d.screen_geometries = [s[3] for s in d.monitor_layout]
        d.geometry = d.screen_geometries[0]
        d.overlay = Mock(task_layers={}, canvas_z=CANVAS_Z.copy(), annotation_canvas=canvas(100, 100))
        d.control_bridge = self.bridge = DesktopControlBridge(DesktopController(d), python_mode='control')
        d.tasks = LayerTasks(d, paint_annotation)
        self.addCleanup(lambda: d.tasks.close())
        self.path = str(Path(self.enterContext(TemporaryDirectory())) / 'workspace.ini')
        d.conversation_settings = QSettings(self.path, QSettings.Format.IniFormat)
        self.store = d.workspaces = WorkspaceStore(d.conversation_settings, d)

    def test_only_configuration_survives_reload(self):
        tasks = self.desktop.tasks
        timer = tasks.start(dict(kind='stopwatch', restore=True, offset=[7, 9]), key='old-request')
        callback = tasks.start(dict(kind='custom_python', hook='on_event', source_id=timer.id,
                                    code='def on_event(ctx): return {}'))
        tasks.tasks = {callback.id: callback, timer.id: timer}
        callback.state = {'old': 'transient'}
        timer.visible, timer.elapsed, timer.sequence = False, 32, 7
        self.store.save('Practice', 'Design a timer')
        settings = QSettings(self.path, QSettings.Format.IniFormat)
        store = WorkspaceStore(settings, self.desktop)
        self.assertEqual(store.names(), ['Practice'])
        data = json.loads(settings.value(store.key('Practice')))
        self.assertEqual(data['tasks'], [dict(id=callback.id, spec=callback.spec, visible=True),
                                        dict(id=timer.id, spec=dict(kind='stopwatch', offset=[7, 9]), visible=False)])
        context, restored = store.stage('Practice')
        self.addCleanup(restored.close)
        self.assertEqual(context, dict(name='Practice', brief='Design a timer'))
        self.assertEqual(list(restored.tasks), [callback.id, timer.id])
        self.assertEqual(restored.tasks[callback.id].state, {})
        watch = restored.tasks[timer.id]
        self.assertEqual((watch.visible, watch.status, watch.elapsed, watch.sequence), (False, 'suspended', 0, 0))
        self.assertIs(self.bridge.tasks, tasks)
        self.assertFalse(self.bridge.permissions.pending)
        self.assertFalse(tasks.layers)

    def test_bad_definition_does_not_replace_current_tasks_or_bind_permissions(self):
        tasks = self.desktop.tasks
        tasks.start(dict(kind='clock'))
        tasks.start(dict(kind='stopwatch'))
        self.store.save('Live', '')
        key = self.store.key('Live')
        data = json.loads(self.store.settings.value(key))
        data['tasks'][1]['spec']['monitor'] = 9999
        self.store.settings.setValue(key, json.dumps(data))
        with self.assertRaisesRegex(ValueError, 'monitor'):
            self.store.stage('Live')
        self.assertIs(self.bridge.tasks, tasks)
        self.assertEqual(self.bridge.permissions.current, tasks.current_request)
        self.assertEqual(len(tasks.tasks), 2)

    def test_names_are_scoped_and_create_never_overwrites(self):
        self.store.save('Practice', 'keep', blank=True)
        for name in ('', '../practice', 'practice', 'Practice'):
            with self.assertRaises(ValueError):
                self.store.save(name, '', blank=True)
        self.bridge.python_mode = None
        self.assertEqual(WorkspaceStore(self.store.settings, self.desktop).names(), [])
        self.assertEqual(json.loads(self.store.settings.value(self.store.key('Practice')))['brief'], 'keep')
