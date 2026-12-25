from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from threading import Event
import numpy as np
from unittest.mock import Mock, patch

from PySide6.QtCore import QPoint, QSettings, Qt
from PySide6.QtGui import QColor
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QHBoxLayout, QPushButton, QVBoxLayout, QWidget

from conversation_panel import PanelOverlay
from desktop_control import LAYER_PRESETS, ToolProfile, monitor_layout
from gaze_overlay import DesktopControlBridge, paint_annotation, screenshot_image
from task_layers import canvas
from test_task_access import GrantedTasks as LayerTasks
from task_panel import TaskPanel


class LayerTests(unittest.TestCase):
    def setUp(self):
        self.app = QApplication.instance() or QApplication([])
        self.now = 0
        self.desktop = SimpleNamespace(geometry=(-200, 0, 500, 300),
                        screen_geometries=[(-200, 0, 200, 300), (0, 0, 300, 300)],
                        control_bridge=SimpleNamespace(profile=ToolProfile.DESKTOP),
                        overlay=SimpleNamespace(task_layers={}, update=Mock()))
        self.manager = LayerTasks(self.desktop, paint_annotation, clock=lambda: self.now, wall=lambda: self.now)

    def test_independent_compositing_clips_at_monitor_edge(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch("task_layers.PICTURES", root))
        image = canvas(20, 20)
        image.fill(QColor("green"))
        self.assertTrue(image.save(str(root / "icon.png")))
        pic = self.manager.start(dict(kind="picture", image="icon.png", offset=[190, 0]))
        watch = self.manager.start(dict(kind="stopwatch", monitor=1))
        art = self.manager.start(dict(kind="drawing", elements=[dict(type="image", x=20, y=30, image="icon.png")]))
        self.assertEqual(self.manager.layers[art.id].parts[0][1], QPoint(20, 30))
        self.manager.update(art.id, 1, {"anchor": "top_right"})
        self.assertEqual(self.manager.layers[art.id].parts[0][1], QPoint(180, 0))
        self.manager.update(art.id, 2, {"action": "hide"})
        self.now = 2
        self.manager.frame(QPoint())
        self.assertEqual(watch.state["text"], "00:00:02")
        crop = screenshot_image(LAYER_PRESETS["overlays"], None, canvas(500, 300), (-10, 0, 20, 5), self.desktop.geometry,
                                layers=self.manager.layers)
        self.assertEqual(crop.pixelColor(5, 1), QColor("green"))
        self.assertEqual(crop.pixelColor(11, 1).alpha(), 0)
        self.manager.update(pic.id, 1, {"action": "remove"})
        self.assertEqual(list(self.manager.layers), [watch.id])

    def test_equal_z_drawings_keep_creation_order_after_edits_and_reload(self):
        path = str(Path(self.enterContext(TemporaryDirectory())) / "settings.ini")
        self.manager.open_store(QSettings(path, QSettings.Format.IniFormat), ["display"])
        line = dict(type="line", x1=0, y1=5, x2=20, y2=5, stroke_width=6)
        red = self.manager.start(dict(kind="drawing", restore=True, z_index=30, elements=[dict(line, color="red")]))
        blue = self.manager.start(dict(kind="drawing", restore=True, z_index=20, elements=[dict(line, color="blue")]))

        def top_color():
            image = screenshot_image(frozenset((f"task:{blue.id}", f"task:{red.id}")), None, canvas(500, 300),
                                     (-195, 5, 1, 1), self.desktop.geometry, layers=self.desktop.overlay.task_layers)
            return image.pixelColor(0, 0)

        self.assertEqual(top_color(), QColor("red"))
        self.manager.update(red.id, 1, {"z_index": 20})
        self.assertEqual(top_color(), QColor("blue"))
        self.manager.update(red.id, 2, {"action": "hide"})
        self.manager.update(red.id, 3, {"action": "show"})
        self.assertEqual(top_color(), QColor("blue"))
        self.manager.settings.sync()
        self.manager.close()
        self.desktop.overlay.task_layers.clear()
        restored = LayerTasks(self.desktop, paint_annotation)
        self.addCleanup(restored.close)
        restored.open_store(QSettings(path, QSettings.Format.IniFormat), ["display"])
        for task in list(restored.tasks.values()):
            restored.update(task.id, task.revision, {"action": "resume"})
        self.assertEqual(top_color(), QColor("blue"))
        restored.update(blue.id, restored.tasks[blue.id].revision, {"action": "hide"})
        self.assertEqual(top_color(), QColor("red"))

    def test_reload_restores_the_definition_but_not_mail_or_links(self):
        path = str(Path(self.enterContext(TemporaryDirectory())) / 'settings.ini')
        bridge = self.desktop.control_bridge
        bridge.stopped, bridge.cancelled = False, Event()
        tasks = self.manager
        tasks.open_store(QSettings(path, QSettings.Format.IniFormat), ['display'])
        task = tasks.start(dict(kind='clock', restore=True))
        tasks.request_link(dict(sender='agent', recipient=task.id, alias='private-alias'))
        route, = tasks.links
        tasks.decide_link(route, True)
        tasks.request_link(dict(sender=task.id, recipient='agent', delivery='inbox', channel='private-offer'))
        item = dict(id=task.id, key='private-retry', message={'text': 'private-message'})
        tasks.execute('task_send', item)
        tasks.save()
        tasks.settings.sync()
        self.assertNotIn('private-', tasks.settings.value(tasks.store_key))
        tasks.close()
        self.desktop.overlay.task_layers.clear()
        restored = LayerTasks(self.desktop, paint_annotation)
        self.addCleanup(restored.close)
        restored.open_store(QSettings(path, QSettings.Format.IniFormat), ['display'])
        saved = restored.tasks[task.id]
        self.assertEqual(saved.status, 'suspended')
        restored.update(saved.id, saved.revision, dict(action='resume'))
        self.assertFalse(restored.links)
        self.assertEqual(restored.read_mail(task.id), [])
        with self.assertRaises(ValueError):
            restored.decide_link(route, True)
        self.assertTrue(restored.execute('task_send', item)['pending'])
        self.assertFalse(restored.read_mail(task.id))

    def test_delayed_trail_across_monitors_and_pause(self):
        trail = self.manager.start(dict(kind="pointer_trail"))
        self.manager.frame(QPoint(-10, 50))
        self.now = .34
        self.manager.frame(QPoint(50, 50))
        self.assertEqual(self.manager.layers[trail.id].parts[0][1].x(), 190)
        self.manager.update(trail.id, 1, {"action": "pause"})
        self.now = 5
        self.manager.frame(QPoint(260, 50))
        self.assertEqual(self.manager.layers[trail.id].parts[0][1].x(), 190)
        frozen = self.manager.layers[trail.id].parts.copy()
        self.manager.update(trail.id, 2, {"z_index": -5})
        self.assertEqual(self.manager.layers[trail.id].z_index, -5)
        self.assertEqual(self.manager.layers[trail.id].parts, frozen)

    def test_hidden_trail_requests_no_repaint_until_shown(self):
        trail = self.manager.start(dict(kind="pointer_trail", delay_ms=0))
        self.manager.update(trail.id, 1, {"action": "hide"})
        self.desktop.overlay.update.reset_mock()
        for self.now in range(10):
            self.manager.frame(None)
        self.desktop.overlay.update.assert_not_called()
        self.manager.update(trail.id, 2, {"action": "show"})
        self.manager.frame(QPoint(50, 50))
        self.assertTrue(self.manager.layers[trail.id].parts)

    def test_companion_cannot_follow_pointer_or_load_arbitrary_files(self):
        self.manager.profile = ToolProfile.COMPANION
        clock = self.manager.start(dict(kind="clock"))
        with self.assertRaises(ValueError):
            self.manager.update(clock.id, 1, {"anchor": "pointer"})
        with self.assertRaises(ValueError):
            self.manager.start(dict(kind="picture", image="../secret.png"))
        self.assertEqual(list(self.manager.layers), [clock.id])

    def test_stop_suspends_even_after_internal_resume_and_rejects_late_commands(self):
        bridge = DesktopControlBridge(Mock())
        bridge.tasks = self.manager

        def send(command, args=None, token=None):
            request = dict(command=command, generation=bridge.generation, arguments=args)
            envelope = dict(request=request, done=Event(), expired=Event(), generation=bridge.generation,
                            cancelled=token or bridge.cancelled)
            bridge.execute(envelope)
            return envelope["response"]

        token = bridge.cancelled
        task = send("task_start", dict(spec=dict(kind="clock", delivery="immediate")))
        self.assertTrue(task["ok"])
        self.assertIsNone(bridge.active_job)
        self.manager.emit(self.manager.tasks[task["id"]], "pending")
        self.assertTrue(send("stop_all_tools")["ok"])
        self.assertTrue(send("resume_tools")["ok"])
        self.assertFalse(send("take_task_events")["events"])
        self.assertEqual(send("task_list", {})["tasks"][0]["status"], "suspended")
        self.assertTrue(send("task_start", dict(spec=dict(kind="clock")), token)["cancelled"])
        bridge.set_enabled(False)
        self.assertTrue(send("task_list", {})["cancelled"])

    def open_task_panel(self):
        window = QWidget()
        self.addCleanup(window.close)
        window.resize(480, 400)
        layout = QVBoxLayout(window)
        layout.setContentsMargins(0, 0, 0, 0)
        header = QWidget()
        QHBoxLayout(header).addStretch()
        layout.addWidget(header)
        overlay = PanelOverlay(header)
        layout.addWidget(overlay, 1)
        panel = TaskPanel(self.manager, overlay)
        window.show()
        panel.toggle.click()
        return panel

    def test_task_list_grows_and_scrolls_with_controls_without_losing_selection(self):
        self.desktop.control_bridge.cancelled = Event()
        first = self.manager.start(dict(kind='clock'))
        panel = self.open_task_panel()
        QTest.qWait(30)
        compact = panel.height()
        self.assertEqual(panel.scroll.verticalScrollBar().maximum(), 0)
        self.manager.start(dict(kind='clock'))
        panel.refresh()
        QTest.qWait(30)
        self.assertGreater(panel.height(), compact)
        for i in range(13):
            self.manager.start(dict(kind='clock', name=f'Clock {i}'))
        last = self.manager.start(dict(kind='clock', name='W' * 80))
        panel.refresh()
        QTest.qWait(30)
        self.assertGreater(panel.height(), compact)
        self.assertEqual(panel.rows.verticalScrollBar().maximum(), 0)
        self.assertGreater(panel.scroll.verticalScrollBar().maximum(), 0)
        QTest.keyClick(panel.rows, Qt.Key.Key_End)
        QTest.qWait(30)
        self.assertGreater(panel.scroll.verticalScrollBar().value(), 0)
        self.assertEqual(panel.scroll.horizontalScrollBar().maximum(), 0)
        self.assertIn('W' * 80, panel.summary.accessibleName())
        self.manager.update(first.id, first.revision, dict(action='remove'))
        panel.refresh()
        self.assertEqual(panel.selection, (last.id, last.revision))
        panel.remove.click()
        self.assertNotIn(last.id, self.manager.tasks)

    def test_mark_tasks_with_clicks_and_drag_survives_refresh_and_rejects_stale_press(self):
        self.desktop.control_bridge.cancelled = Event()
        tasks = [self.manager.start(dict(kind='clock', name=str(i))) for i in range(6)]
        panel = self.open_task_panel()
        QTest.qWait(20)
        rows = panel.rows
        def point(i):
            return rows.visualItemRect(rows.item(i)).center()
        left = Qt.MouseButton.LeftButton
        QTest.mousePress(rows.viewport(), left, pos=point(1))
        QTest.mouseMove(rows.viewport(), point(2))
        QTest.mouseRelease(rows.viewport(), left, pos=point(2))
        self.assertEqual(len(rows.selectedItems()), 2)
        QTest.mouseClick(rows.viewport(), left, Qt.KeyboardModifier.ShiftModifier, point(3))
        QTest.mouseClick(rows.viewport(), left, Qt.KeyboardModifier.ControlModifier, point(5))
        self.manager.update(tasks[0].id, 1, dict(action='remove'))
        panel.refresh()
        self.assertEqual(panel.remove.text(), 'Remove 4')
        QTest.mousePress(panel.remove, left)
        self.manager.update(tasks[1].id, 1, dict(action='hide'))
        panel.refresh()
        QTest.mouseMove(panel.remove, QPoint(-5, -5))
        QTest.mouseMove(panel.remove, panel.remove.rect().center())
        QTest.mouseRelease(panel.remove, left)
        self.assertEqual(len(self.manager.tasks), 5)
        QTest.mousePress(panel.remove, left)
        panel.refresh()
        QTest.mouseMove(panel.remove, QPoint(-5, -5))
        QTest.mouseMove(panel.remove, panel.remove.rect().center())
        QTest.mouseRelease(panel.remove, left)
        self.assertEqual(list(self.manager.tasks), [tasks[4].id])

    def test_stale_bulk_removal_leaves_every_task_until_reconfirmed(self):
        self.desktop.control_bridge.cancelled = Event()
        path = str(Path(self.enterContext(TemporaryDirectory())) / 'settings.ini')
        tasks = self.manager
        tasks.open_store(QSettings(path, QSettings.Format.IniFormat), ['display'])
        first, second = [tasks.start(dict(kind='clock', restore=True)) for _ in range(2)]
        panel = self.open_task_panel()
        panel.rows.selectAll()
        tasks.update(second.id, second.revision, dict(action='hide'))
        panel.remove.click()
        self.assertEqual(list(tasks.tasks), [first.id, second.id])
        panel.remove.click()
        self.assertFalse(tasks.tasks)
        tasks.settings.sync()
        restored = LayerTasks(self.desktop, paint_annotation)
        self.addCleanup(restored.close)
        restored.open_store(QSettings(path, QSettings.Format.IniFormat), ['display'])
        self.assertFalse(restored.restore_errors)
        self.assertFalse(restored.tasks)

    def test_ctrl_deselect_keeps_details_and_actions_on_the_remaining_task(self):
        self.desktop.control_bridge.cancelled = Event()
        first, second = [self.manager.start(dict(kind='clock', name=name)) for name in ('First', 'Second')]
        panel = self.open_task_panel()
        self.app.processEvents()
        rows = panel.rows
        for _ in range(2):
            QTest.mouseClick(rows.viewport(), Qt.MouseButton.LeftButton, Qt.KeyboardModifier.ControlModifier,
                             rows.visualItemRect(rows.item(1)).center())
        panel.refresh()
        self.assertEqual(panel.summary.text(), 'First')
        panel.pause.click()
        self.assertEqual(self.manager.tasks[first.id].status, 'paused')
        panel.remove.click()
        self.assertEqual(list(self.manager.tasks), [second.id])
        self.assertFalse(panel.remove.isEnabled())

    def test_native_panel_edits_and_only_opted_in_tasks_reload_on_matching_layout(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        path = str(root / "settings.ini")
        self.desktop.control_bridge.cancelled = Event()
        self.manager.open_store(QSettings(path, QSettings.Format.IniFormat), ["display"])
        timer = self.manager.start(dict(kind="countdown", duration_ms=5000))
        self.manager.start(dict(kind="clock"))
        panel = self.open_task_panel()
        self.assertEqual(panel.rows.count(), 2)
        self.now = 2
        panel.visibility.click()
        panel.pause.click()
        panel.restore.click()
        self.manager.settings.sync()
        self.manager.close()
        self.now = 200
        self.desktop.overlay.task_layers.clear()
        new = LayerTasks(self.desktop, paint_annotation, clock=lambda: self.now)
        new.open_store(QSettings(path, QSettings.Format.IniFormat), ["display"])
        saved, = new.execute("task_list", {})["tasks"]
        self.assertEqual((saved["id"], saved["remaining_ms"], saved["visible"], saved["status"]),
                         (timer.id, 3000, False, "paused"))
        changed = LayerTasks(self.desktop, paint_annotation)
        changed.open_store(QSettings(path, QSettings.Format.IniFormat), ["other"])
        self.assertFalse(changed.tasks)
        self.assertTrue(changed.restore_errors)

    def test_approval_click_cannot_switch_targets_during_refresh(self):
        self.desktop.control_bridge.cancelled = Event()
        self.desktop.task_target = Mock(return_value=(123, 456, "Player"))
        watcher = self.manager.start(dict(kind="color_watcher", monitor=0, region=[2, 4, 20, 10],
                                          color="red", press="x"))
        self.manager.react(watcher, None, dict(captured_at=self.now))
        panel = self.open_task_panel()
        QTest.qWait(30)
        self.assertEqual(panel.scroll.horizontalScrollBar().maximum(), 0)
        left = Qt.MouseButton.LeftButton
        self.assertIn("Player", panel.approve.text())
        held = panel.approve
        QTest.mousePress(held, left)
        panel.close_button.click()
        panel.toggle.click()
        QTest.mouseRelease(held, left)
        self.assertIsNone(watcher.approved_at)
        QTest.mousePress(panel.approve, left)
        self.now = 1
        self.desktop.task_target.return_value = (321, 654, "Other")
        self.manager.react(watcher, None, dict(captured_at=self.now))
        panel.refresh()
        self.assertIn("Other", panel.approve.text())
        QTest.mouseMove(panel.approve, QPoint(-5, -5))
        QTest.mouseMove(panel.approve, panel.approve.rect().center())
        QTest.mouseRelease(panel.approve, left)
        self.assertIsNone(watcher.approved_at)

        QTest.mousePress(panel.approve, left)
        panel.refresh()
        QTest.mouseRelease(panel.approve, left)
        self.assertEqual(watcher.approved_at, self.now)

    def test_only_current_native_link_offer_can_be_approved_or_revoked(self):
        bridge = self.desktop.control_bridge
        bridge.stopped, bridge.cancelled = False, Event()
        task = self.manager.start(dict(kind='clock'))
        args = dict(sender='agent', recipient=task.id)
        self.manager.request_link(args)
        panel = self.open_task_panel()

        def button(text):
            return next(b for b in panel.findChildren(QPushButton) if b.text() == text and b.isEnabled())

        stale = button('Allow link')
        button('Reject').click()
        self.manager.request_link(args)
        panel.refresh()
        stale.click()
        self.assertTrue(self.manager.request_link(args)['pending'])
        button('Allow link').click()
        self.manager.bus.send('agent', dict(id=task.id, message={'private': 'secret'}))
        panel.more.click()
        panel.refresh()
        self.assertIn('1/64 pending', panel.details.text())
        self.assertNotIn('secret', panel.details.text())
        button('Revoke link').click()
        self.assertIn('1 cancelled', panel.details.text())
        self.assertFalse(self.manager.bus.read(task.id))

    def test_bulk_revoke_links_cancels_mail_and_offers_without_retargeting(self):
        from conversation_panel import SelectionList
        from permission_panel import PermissionPanel
        bridge = self.desktop.control_bridge
        bridge.stopped, bridge.cancelled = False, Event()
        tasks = self.manager
        task = tasks.start(dict(kind='clock'))
        tasks.permissions.configure('custom', [], messaging=['to_tasks'])
        tasks.execute('task_send', dict(id=task.id, message={}))
        reverse = dict(sender=task.id, recipient='agent', delivery='inbox')
        tasks.request_link(reverse)
        panel = PermissionPanel(bridge, self.open_task_panel().overlay)
        panel.open()
        def button(text):
            return next(b for b in panel.findChildren(QPushButton) if b.text() == text and b.isEnabled())
        button('Bulk revoke…').click()
        rows = panel.findChild(SelectionList)
        rows.item(rows.count() - 2).setSelected(True)
        rows.item(rows.count() - 1).setSelected(True)
        tasks.decide_link(next(reversed(tasks.links)), False)
        tasks.request_link(reverse)
        panel.refresh()
        button('Revoke selected · 1').click()
        self.assertFalse(tasks.read_mail(task.id))
        self.assertEqual(list(tasks.links.values()), [False])
        self.assertTrue(tasks.execute('task_send', dict(id=task.id, message={}))['pending'])

    def test_native_inboxes_accept_only_typed_operations_and_never_change_definitions(self):
        bridge = self.desktop.control_bridge
        bridge.stopped, bridge.cancelled = False, Event()
        tasks = self.manager
        note = tasks.start(dict(kind='drawing', elements=[dict(type='text', x=1, y=50, text='I')]))
        timer = tasks.start(dict(kind='stopwatch'))
        for sender, recipient in [('agent', note.id), ('agent', timer.id), (timer.id, 'agent')]:
            tasks.request_link(dict(sender=sender, recipient=recipient, delivery='inbox' if recipient == 'agent' else 'local'))
            tasks.decide_link(next(reversed(tasks.links)), True)
        before = note.asset.width()
        self.now = 2
        for message in [dict(type='set_text', text='A longer note'), dict(type='remove')]:
            tasks.bus.send('agent', dict(id=note.id, message=message))
        tasks.bus.send('agent', dict(id=timer.id, message=dict(type='reset')))
        self.assertEqual(timer.seconds(self.now), 2)
        tasks.frame(QPoint())
        self.assertEqual(timer.seconds(self.now), 0)
        self.assertGreater(note.asset.width(), before)
        self.assertEqual((note.revision, note.spec['elements'][0]['text']), (1, 'I'))
        moved = tasks.update(note.id, note.revision, dict(offset=[2, 1]))
        self.assertEqual(moved.asset, note.asset)
        self.assertEqual(moved.spec['elements'][0]['text'], 'I')
        self.assertEqual(tasks.bus.boxes[note.id].counts['unsupported'], 1)
        self.now = 3
        query = tasks.bus.send('agent', dict(id=timer.id, message=dict(type='get_status')))
        tasks.frame(QPoint())
        answer, = tasks.read_mail('agent')
        self.assertEqual((answer['reply_to'], answer['data']['elapsed_ms']), (query['message_id'], 1000))

    def test_countdown_translation_uses_exact_approval_and_never_asks_agent(self):
        bridge = self.desktop.control_bridge
        bridge.stopped, bridge.cancelled = False, Event()
        tasks = self.manager
        timer = tasks.start(dict(kind='countdown', duration_ms=1000))
        paper = tasks.start(dict(kind='drawing', name='Paper Post', elements=[dict(type='text', x=1, y=50, text='I')]))
        args = dict(sender=timer.id, recipient='paper post', event='expired',
                    message=dict(type='set_text', text='Time is up!'))
        self.assertTrue(tasks.execute('task_link', args)['pending'])
        self.assertNotIn('Time is up!', str(tasks.execute('task_list', {})))
        args['message']['text'] = 'changed'
        with self.assertRaisesRegex(ValueError, 'Revoke'):
            tasks.execute('task_link', args)
        tasks.decide_link(next(iter(tasks.links)), True)
        self.now = 1
        tasks.frame(QPoint())
        tasks.frame(QPoint())
        self.assertEqual(paper.display_text, 'Time is up!')
        self.assertFalse(tasks.events.take(self.now)['events'])
        self.assertFalse(tasks.read_mail('agent'))

    def test_translated_expiration_reset_cycle_cannot_restart_forwarding_depth(self):
        bridge = self.desktop.control_bridge
        bridge.stopped, bridge.cancelled = False, Event()
        tasks = self.manager
        tasks.permissions.configure('custom', [], messaging=['between_tasks'])
        first, second = [tasks.start(dict(kind='countdown', duration_ms=1000)) for _ in range(2)]
        for sender, recipient in [(first, second), (second, first)]:
            tasks.request_link(dict(sender=sender.id, recipient=recipient.id, event='expired', message=dict(type='reset')))
        for self.now in range(30):
            tasks.frame(QPoint())
        for task in first, second:
            self.assertEqual(task.status, 'finished')
            self.assertEqual(tasks.bus.boxes[task.id].counts['blocked'], 1)

    def test_only_local_approval_can_arm_one_fresh_match(self):
        target = (123, 456, "Player")
        self.desktop.control_bridge.cancelled = Event()
        self.desktop.task_target = Mock(return_value=target)
        self.desktop.task_tap = Mock()
        spec = dict(kind="color_watcher", monitor=0, region=[2, 4, 20, 10], color="red", press="x")
        with self.assertRaises(ValueError):
            self.manager.execute("task_start", {"spec": dict(spec, approved=True)})
        watcher = self.manager.start(spec)

        def match():
            return self.manager.react(watcher, "matched", dict(captured_at=self.now,
                                                               tap_grant=(target, watcher.approved_at)))

        self.assertEqual(match(), {})
        self.desktop.task_tap.assert_not_called()
        other = (321, 654, "Other")
        self.desktop.task_target.return_value = other
        self.now = 1
        match()
        self.manager.approve(watcher.id, 1, target)
        self.assertIsNone(watcher.approved_at)
        self.assertEqual(watcher.target, other)
        self.desktop.task_target.return_value = target
        self.now = 2
        match()
        self.manager.approve(watcher.id, 1, target)
        self.now = 32
        self.assertEqual(match(), {})
        self.manager.approve(watcher.id, 1, target)
        self.assertEqual(match(), {"tap": "sent"})
        self.assertEqual(match(), {})
        self.desktop.task_tap.assert_called_once_with(spec, target, 32.25)

    def test_clock_trail_and_progress_share_desktop_without_losing_history(self):
        vars(self.desktop.control_bridge).update(stopped=False, generation="current", cancelled=Event())
        self.desktop.application = Mock()
        self.desktop.application.screens.return_value = [Mock(geometry=lambda: self.manager.screens[0])]
        self.desktop.monitor_layout = monitor_layout(self.desktop.application.screens())
        bar = np.zeros((4, 100, 4), dtype=np.uint8)
        bar[:, :, 3] = 255
        bar[:, :72, 0] = 255

        def capture(monitor, *, request, raw, check_task, viewer):
            check_task()
            self.assertTrue(raw)
            self.assertEqual(request, dict(generation="current", x=8, y=12, width=100, height=4,
                                           layers=["desktop"], color_mode="original"))
            return dict(monitor=monitor, region=request, width=100, height=4, pixel_format="RGBA",
                        pixels=bar.tobytes(), captured_at=self.now)

        self.desktop.capture_monitor = Mock(side_effect=capture)
        clock = self.manager.start(dict(kind="stopwatch"))
        trail = self.manager.start(dict(kind="pointer_trail"))
        crop = dict(monitor=0, region=[8, 12, 100, 4])
        watcher = self.manager.start(dict(kind="progress_watcher", delivery="immediate", **crop))
        self.manager.start(dict(kind="region_watcher", **crop))
        self.manager.frame(QPoint())
        self.assertEqual(self.desktop.capture_monitor.call_count, 1)
        self.manager.update(trail.id, 1, {"action": "remove"})
        for self.now in (12, 30, 31):
            self.manager.frame(QPoint())
        self.assertEqual(clock.state["text"], "00:00:31")
        event, = self.manager.events.take(31)["events"]
        self.assertEqual((event["task"], event["event"], event["last_fill"], event["count"]),
                         (watcher.id, "stalled", .72, 1))
        bar[:, 72:75, 0] = 255
        self.now = 32
        self.manager.frame(QPoint())
        self.now = 62
        self.manager.frame(QPoint())
        self.assertEqual(self.manager.events.take(62)["events"][0]["last_fill"], .75)
        bar[:] = 0
        for self.now in (63, 95):
            self.manager.frame(QPoint())
        event, = self.manager.events.take(95)["events"]
        self.assertEqual((event["event"], event["count"]), ("lost_tracking", 1))

    @unittest.skipUnless(Path("/usr/bin/bwrap").exists(), "needs Bubblewrap")
    def test_on_message_forwarding_loop_stops_even_at_low_rates(self):
        self.desktop.control_bridge = SimpleNamespace(stopped=False, cancelled=Event(),
            profile=ToolProfile.DESKTOP, python_mode='observe')
        tasks = LayerTasks(self.desktop, paint_annotation, clock=lambda: self.now)
        self.addCleanup(tasks.close)
        first, second = [tasks.start(dict(kind='custom_python', hook='on_message', code='''
def on_message(ctx):
    ctx.publish('echo', {})
    return {}
''')) for _ in range(2)]
        for args in [dict(sender='agent', recipient=first.id),
                     dict(sender=first.id, recipient=second.id, channel='echo'),
                     dict(sender=second.id, recipient=first.id, channel='echo')]:
            tasks.request_link(args)
            tasks.decide_link(next(reversed(tasks.links)), True)
        tasks.execute('task_send', dict(id=first.id, message={}))
        for self.now in range(9):
            tasks.frame(QPoint())
            current = (first, second)[self.now % 2]
            tasks.inflight[current.id][2].result(timeout=3)
        self.now += 1
        tasks.frame(QPoint())
        self.assertFalse(tasks.inflight)
        self.assertEqual(tasks.bus.boxes[first.id].counts['blocked'], 1)
        tasks.execute('task_send', dict(id=first.id, message={}))
        tasks.frame(QPoint())
        self.assertIn(first.id, tasks.inflight)

    @unittest.skipUnless(Path("/usr/bin/bwrap").exists(), "needs Bubblewrap")
    def test_on_message_sleeps_and_publishes_to_authorized_peer_only(self):
        self.desktop.control_bridge = SimpleNamespace(stopped=False, cancelled=Event(),
            profile=ToolProfile.DESKTOP, python_mode='observe')
        tasks = LayerTasks(self.desktop, paint_annotation, clock=lambda: self.now)
        self.addCleanup(tasks.close)
        receiver = tasks.start(dict(kind='custom_python', hook='on_message', code='''
def on_message(ctx):
    assert ctx.messages[0].sender == 'agent'
    ctx.publish('alerts', {'type': 'updated', 'n': len(ctx.messages)})
    return {'state': {'n': len(ctx.messages)}}
'''))
        peer = tasks.start(dict(kind='custom_python', hook='on_message', code='''
def on_message(ctx):
    return {'state': ctx.messages[0].data}
'''))
        for args in [dict(sender='agent', recipient=receiver.id),
                     dict(sender=receiver.id, recipient=peer.id, channel='alerts')]:
            tasks.request_link(args)
            tasks.decide_link(next(reversed(tasks.links)), True)
        tasks.frame(QPoint())
        self.assertFalse(tasks.inflight)
        for i in range(2):
            tasks.bus.send('agent', dict(id=receiver.id, message={'number': i}))
        for current in (receiver, peer):
            tasks.frame(QPoint())
            self.assertEqual(list(tasks.inflight), [current.id])
            tasks.inflight[current.id][2].result(timeout=3)
        tasks.frame(QPoint())
        self.assertEqual(peer.state, {'n': 2})
        self.assertFalse(tasks.events.take(self.now)['events'])
        self.assertFalse(tasks.read_mail('agent'))
        tasks.bus.send('agent', dict(id=receiver.id, message={}))
        tasks.frame(QPoint())
        self.assertFalse(tasks.inflight)
        self.now = .5
        tasks.frame(QPoint())
        self.assertIn(receiver.id, tasks.inflight)

    @unittest.skipUnless(Path("/usr/bin/bwrap").exists(), "needs Bubblewrap")
    def test_isolated_callbacks_keep_state_and_discard_superseded_results(self):
        spec = dict(kind="custom_python", hook="on_tick", code="""
def on_tick(ctx):
    return {'state': {'n': ctx['state'].get('n', 0) + 1}, 'event': 'pulse',
            'elements': [{'type':'text', 'text':'Hi', 'x':1, 'y':30}]}
""")
        with self.assertRaises(ValueError):
            self.manager.start(spec)
        self.desktop.control_bridge = SimpleNamespace(stopped=False, cancelled=Event(),
                           profile=ToolProfile.DESKTOP, python_mode="observe")
        tasks = LayerTasks(self.desktop, paint_annotation, clock=lambda: self.now)
        self.addCleanup(tasks.close)
        effect = tasks.start(spec)
        for self.now in range(3):
            tasks.frame(QPoint())
            tasks.inflight[effect.id][2].result(timeout=3)
            if self.now == 2:
                tasks.update(effect.id, 1, {"action": "pause"})
            tasks.collect_callbacks()
        self.assertIn(effect.id, tasks.layers)
        self.assertEqual(tasks.tasks[effect.id].state, {"n": 2})
        self.assertEqual(tasks.tasks[effect.id].sequence, 2)

        timer = tasks.start(dict(kind="countdown", duration_ms=500))
        reaction = tasks.start(dict(kind="custom_python", source_id=timer.id, hook="on_event",
            code="def on_event(ctx): return {'state': {'received': ctx['event']['event']}}"))
        self.now += 1
        tasks.frame(QPoint())
        tasks.inflight[reaction.id][2].result(timeout=3)
        tasks.collect_callbacks()
        self.assertEqual(reaction.state, {"received": "expired"})
