import os
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
import unittest
import time
from concurrent.futures import Future
from contextlib import contextmanager
from dataclasses import replace
from threading import Event
from unittest.mock import Mock, patch

from PySide6.QtWidgets import QApplication
from PySide6.QtCore import QRect
from desktop_control import CANVAS_Z, monitor_layout
from gaze_overlay import DesktopController, DesktopControlBridge, OverlayApplication, paint_annotation
from task_layers import LayerTasks
from permissions import Permissions, Terms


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
        self.desktop = d = Mock(geometry=(0, 0, 1920, 480),
                                screen_geometries=[(x, 0, 640, 480) for x in (0, 640, 1280)])
        d.overlay.task_layers = {}
        d.application.screens.return_value = [Mock(geometry=Mock(return_value=QRect(*rect)), devicePixelRatio=lambda: 1)
                                              for rect in d.screen_geometries]
        d.monitor_layout = monitor_layout(d.application.screens())
        d.overlay.canvas_z = CANVAS_Z.copy()
        d.control_bridge = DesktopControlBridge(DesktopController(d), python_mode='control')
        self.tasks = LayerTasks(d, paint_annotation)
        self.addCleanup(self.tasks.close)
        self.p = self.tasks.permissions

    def stream(self, simulate, *extra):
        self.enterContext(patch('live_tasks.LiveWorker'))
        b = self.desktop.control_bridge
        b.access.monitor.open = b.access.monitor.sync = Mock()
        self.desktop.press_keys.return_value = {}
        spec = dict(kind='live', sources=[], monitor=0, code='def on_frame(ctx): pass', simulate=simulate,
                    inputs=[dict(kind='keyboard_write', operations=['hold'], keys=['left'], hold_ms=900,
                                 rate=4, total=100), *extra])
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

    def test_saved_access_renews_validated_scripts_and_requests_only_uncovered_input(self):
        workers = self.enterContext(patch('live_tasks.LiveWorker'))
        bridge = self.desktop.control_bridge
        bridge.access.monitor.open = bridge.access.monitor.sync = Mock()
        rule = Terms.parse(dict(kind='mouse_write', operations=['click'], rate=0, total=0))
        self.p.configure('custom', [Terms('task'), Terms('overlay'), Terms('python'), rule],
                         messaging=['to_agent', 'wake', 'between_tasks'])
        spec = dict(kind='live', sources=[], monitor=0, code='def on_frame(ctx): pass',
                    inputs=[rule.rule_data(), dict(kind='keyboard_read', keys=['left'])])
        result = self.tasks.execute('task_start', dict(spec=spec))
        owner = result['id']
        self.assertEqual(result['status'], 'running')
        self.assertEqual([t.kind for t in self.p.pending[owner].terms], ['keyboard_read'])
        self.assertEqual(self.p.require(owner, 'mouse_write').terms, rule)
        old = self.tasks.live.streams[owner]
        consumer = self.event_consumer(old.task)
        before = self.p.require(consumer.id, 'python')
        script = self.p.require(owner, 'python')
        self.assertEqual(workers.call_count, 1)
        result = self.tasks.execute('task_update', dict(id=owner, revision=1, change=dict(
            action='configure', code='def on_frame(ctx): return None', inputs=[rule.rule_data()])))
        self.assertNotIn('pending', result)
        self.assertTrue(old.cancelled)
        self.assertEqual(workers.call_count, 2)
        current = self.p.require(owner, 'python')
        self.assertNotEqual(script.terms.detail, current.terms.detail)
        self.assertEqual(current.request.revision, 2)
        self.assertIsNot(before, self.p.require(consumer.id, 'python'))
        self.assertTrue(self.tasks.permitted(consumer))
        self.p.revoke(owner, 'mouse_write')
        self.tasks.update(owner, 2, dict(action='configure', code=spec['code']))
        self.assertIsNone(self.p.get(owner, 'mouse_write'))

    def test_pause_start_allows_revision_renewal_but_tightening_does_not(self):
        self.enterContext(patch('live_tasks.LiveWorker'))
        self.p.configure('custom', [Terms('task'), Terms('overlay'), Terms('python')])
        task = self.tasks.start(dict(kind='live', sources=[], monitor=0, code='def on_frame(ctx): pass'))
        for revision in (1, 2):
            grant = self.p.require(task.id, 'python')
            if revision == 2:
                self.p.manage(grant, total=3)
            self.p.manage(grant, enabled=False)
            self.p.manage(grant, enabled=True)
            result = self.tasks.execute('task_update', dict(id=task.id, revision=revision, change=dict(
                action='configure', code=f'def on_frame(ctx): return {revision}')))
            if revision == 1:
                self.assertNotIn('pending', result)
                self.assertIsNot(self.p.require(task.id, 'python'), grant)
        self.assertIsNone(self.p.get(task.id, 'python'))
        self.assertEqual([t.kind for t in self.p.pending[task.id].terms], ['python'])

    def test_saved_access_restores_definition_but_does_not_run_worker(self):
        workers = self.enterContext(patch('live_tasks.LiveWorker'))
        self.p.configure('custom', [Terms('task'), Terms('overlay'), Terms('python')])
        task = self.tasks.start(dict(kind='live', sources=[], monitor=0, code='def on_frame(ctx): pass', restore=True))
        record, = self.tasks.snapshot()
        self.tasks.update(task.id, 1, dict(action='remove'))
        self.tasks.restore(record)
        self.assertEqual(self.tasks.tasks[task.id].status, 'suspended')
        self.assertFalse(self.tasks.live.streams)
        self.tasks.update(task.id, 2, dict(action='resume'))
        self.assertEqual(workers.call_count, 2)
        self.assertIn(task.id, self.tasks.live.streams)

    def test_saving_access_after_ask_restore_requires_individual_resume(self):
        workers = self.enterContext(patch('live_tasks.LiveWorker'))
        task = self.tasks.start(dict(kind='live', sources=[], monitor=0, code='def on_frame(ctx): pass', restore=True))
        record, = self.tasks.snapshot()
        self.tasks.update(task.id, 1, dict(action='remove'))
        self.tasks.restore(record)
        self.assertEqual(self.tasks.health(task.id)['status'], 'suspended')
        self.p.configure('custom', [Terms('task'), Terms('overlay'), Terms('python')])
        self.assertFalse(self.p.pending)
        workers.assert_not_called()
        self.tasks.update(task.id, 2, dict(action='resume'))
        workers.assert_called_once()

    def test_resume_adds_revoked_python_to_pending_keyboard_request(self):
        workers = self.enterContext(patch('live_tasks.LiveWorker'))
        monitor = self.desktop.control_bridge.access.monitor
        monitor.open = monitor.sync = Mock()
        self.p.configure('custom', [Terms('task'), Terms('overlay'), Terms('python')])
        read = Terms('keyboard_read', keys=('left',))
        spec = dict(kind='live', sources=[], monitor=0, code='def on_frame(ctx): pass', inputs=[read.rule_data()])
        owner = self.tasks.execute('task_start', dict(spec=spec))['id']
        original = self.p.pending[owner]
        self.assertEqual(original.terms, (read,))
        self.tasks.update(owner, 1, dict(action='pause'))
        self.p.revoke(owner, 'python')
        with self.assertRaisesRegex(ValueError, 'already pending'):
            self.tasks.request_access(owner, [])
        resumed = self.tasks.update(owner, 2, dict(action='resume'))
        self.assertEqual(resumed.display_status, 'waiting')
        updated = self.p.pending[owner]
        self.assertEqual([t.kind for t in updated.terms], ['keyboard_read', 'python'])
        version = self.p.version
        self.assertIs(self.tasks.request_access(owner, []), updated)
        self.assertEqual(self.p.version, version)
        with self.assertRaises(ValueError):
            self.p.decide(original, original.terms)
        workers.assert_called_once()
        self.p.decide(updated, updated.terms)
        self.assertEqual(workers.call_count, 2)
        self.assertIn(owner, self.tasks.live.streams)

    def test_retry_after_resume_keeps_revoked_python_pending_when_keyboard_recovers(self):
        self.enterContext(patch('live_tasks.LiveWorker'))
        access = self.desktop.control_bridge.access
        access.monitor.open = Mock(side_effect=ConnectionError('offline'))
        access.monitor.sync = Mock()
        read = Terms('keyboard_read', keys=('left',))
        self.p.configure('custom', [Terms('task'), Terms('overlay'), Terms('python'), read])
        spec = dict(kind='live', sources=[], monitor=0, code='def on_frame(ctx): pass', inputs=[read.rule_data()])
        owner = self.tasks.execute('task_start', dict(spec=spec))['id']
        self.tasks.update(owner, 1, dict(action='pause'))
        self.p.revoke(owner, 'python')
        self.tasks.update(owner, 2, dict(action='resume'))
        offer = self.p.pending[owner]
        self.assertEqual([t.kind for t in offer.terms], ['keyboard_read', 'python'])
        version = self.p.version
        args = dict(recipient=owner, permissions=[])
        retry = access.command('request_permissions', args)
        self.assertEqual((retry['pending'], retry['activated']), (offer.id, []))
        self.assertIs(self.p.pending[owner], offer)
        self.assertEqual(self.p.version, version)

        access.monitor.open.side_effect = None
        recovered = access.command('request_permissions', args)
        self.assertEqual((recovered['pending'], recovered['activated']), (offer.id, ['keyboard_read']))
        self.assertEqual(self.p.pending[owner].terms, (offer.terms[1],))
        self.assertNotIn(owner, self.tasks.live.streams)
        with self.assertRaises(ValueError):
            self.p.decide(offer, offer.terms)

    def test_resume_preserves_narrow_offer_and_renews_only_missing_kinds(self):
        workers = self.enterContext(patch('live_tasks.LiveWorker'))
        self.p.configure('custom', [Terms('task'), Terms('overlay')])
        task = self.tasks.start(dict(kind='live', sources=[], monitor=0, code='def on_frame(ctx): pass'))
        original = self.tasks.request_access(task.id, [Terms('python', total=2)])
        self.tasks.update(task.id, 1, dict(action='pause'))
        self.p.revoke(task.id, 'task', 'Expired')
        self.p.revoke(task.id, 'overlay')
        result = self.tasks.execute('task_update', dict(id=task.id, revision=2, change=dict(action='resume')))
        updated = self.p.pending[task.id]
        self.assertEqual(result['pending'], updated.id)
        self.assertEqual(updated.terms, (*original.terms, Terms('overlay', monitor=0)))
        self.assertTrue(self.p.require(task.id, 'task').automatic)
        workers.assert_not_called()
        self.p.decide(updated, updated.terms)
        self.assertEqual(self.p.require(task.id, 'python').terms.total, 2)
        workers.assert_called_once()

    def connect_input(self):
        monitor = self.desktop.control_bridge.access.monitor
        monitor.display = display = Mock()
        display.display.info.resource_id_mask = 0x1fffff
        display.display.info.resource_id_base = 0x200000
        display.pending_events.return_value = 0
        monitor.errors = Mock()
        monitor.errors.get_error.return_value = None
        monitor.opcode = 123
        return display

    def disconnect_on_second_sync(self):
        from Xlib.ext import ge, xinput as xi

        display = self.connect_input()
        display.pending_events.side_effect = [0, 1]
        display.next_event.return_value = Mock(type=ge.GenericEventCode, send_event=False,
                                               extension=self.desktop.control_bridge.access.monitor.opcode,
                                               evtype=xi.HierarchyChanged)
        return display

    def offline_input_task(self, mouse):
        self.enterContext(patch('live_tasks.LiveWorker'))
        keyboard = Terms('keyboard_read', keys=('left',))
        scoped = dict(keyboard.rule_data(), window=0x400001, pid=os.getpid() + 1)
        spec = dict(kind='live', sources=[], monitor=0, code='def on_frame(ctx): pass',
                    inputs=[mouse.rule_data(), scoped])
        with patch.object(self.desktop.control_bridge.access.monitor, 'open', side_effect=ConnectionError('offline')):
            self.p.configure('custom', [Terms('task'), Terms('overlay'), Terms('python'), mouse, keyboard])
            owner = self.tasks.execute('task_start', dict(spec=spec))['id']
        return self.p.pending[owner]

    def test_task_refresh_reconciles_inputs_recovered_after_monitor_loss(self):
        access = self.desktop.control_bridge.access
        monitor = access.monitor
        offer = self.offline_input_task(Terms('mouse_read', operations=('scroll',)))
        self.p.revoke_group('agent')
        self.p.decision = Mock()
        self.disconnect_on_second_sync()
        open_monitor = monitor.open

        def reconnect():
            if monitor.display is None:
                self.connect_input()
            open_monitor()

        with patch.object(monitor, 'open', reconnect), patch('input_monitor._pid', return_value=0):
            self.p.apply_rules()
            monitor.record('mouse', 'scroll', 5)
            self.assertEqual(access.read(offer.owner, 'mouse')['events'], [('scroll', 5)])
            partial = self.p.pending[offer.owner]
            self.assertEqual((partial.id, partial.terms), (offer.id, (offer.terms[1],)))
            with self.assertRaises(ValueError):
                self.p.decide(offer, [])
            self.assertIs(self.tasks.request_access(offer.owner, []), partial)
            self.p.decision.assert_called_once_with(replace(offer, terms=(offer.terms[0],)), 'Partially granted')
            self.p.decision.reset_mock()

        key = partial.terms[0]
        delivery = Mock(active=True, windows={key.window: key.pid})
        with patch('input_monitor._pid', return_value=key.pid), patch('input_monitor.KeyDelivery', return_value=delivery):
            self.p.apply_rules()
            self.p.apply_rules()
        self.assertNotIn(offer.owner, self.p.pending)
        self.assertTrue(self.p.require(offer.owner, 'keyboard_read').automatic)
        self.p.decision.assert_called_once_with(partial, 'Granted')

    def test_pid_change_at_subscription_keeps_keyboard_pending_on_refresh_and_retry(self):
        access = self.desktop.control_bridge.access
        offer = self.offline_input_task(Terms('mouse_read', operations=('scroll',)))
        self.p.revoke_group('agent')
        self.connect_input()
        self.p.decision = Mock()
        key = offer.terms[1]
        # The first attempt misses; refresh passes preparation but loses the PID at subscription.
        with patch('input_monitor._pid', side_effect=[0, key.pid, 0]):
            self.p.apply_rules()
        partial = self.p.pending[offer.owner]
        self.assertEqual((partial.id, partial.terms), (offer.id, (key,)))
        self.assertIsNone(self.p.get(offer.owner, 'keyboard_read'))
        with patch('input_monitor._pid', side_effect=[key.pid, 0]):
            reply = access.command('request_permissions', dict(recipient=offer.owner, permissions=[]))
        self.assertEqual((reply['pending'], reply['activated']), (offer.id, []))
        self.assertIs(self.p.pending[offer.owner], partial)
        self.p.decision.assert_called_once_with(replace(offer, terms=(offer.terms[0],)), 'Partially granted')
        access.monitor.record('mouse', 'scroll', 4)
        self.assertEqual(access.read(offer.owner, 'mouse')['events'], [('scroll', 4)])

    def second_keyboard_offer(self, window=None):
        monitor = self.desktop.control_bridge.access.monitor
        first = self.offline_input_task(Terms('mouse_read', operations=('scroll',)))
        key = first.terms[1]
        self.p.revoke_group('agent')
        self.connect_input()
        monitor.pid_atom, monitor.active_atom = 30, 31
        client = Mock()
        with patch('input_monitor._pid', return_value=key.pid), self.record_client(client):
            self.assertIsNone(self.tasks.request_access(first.owner, []))
        original = self.p.require(first.owner, key.kind)
        spec = dict(kind='live', sources=[], monitor=0, code='def on_frame(ctx): pass',
                    inputs=[dict(key.rule_data(), window=window or key.window, pid=key.pid)])
        with patch.object(monitor, 'open', side_effect=ConnectionError('offline')):
            owner = self.tasks.execute('task_start', dict(spec=spec))['id']
        return original, self.p.pending[owner], client

    def test_shared_verifier_rechecks_pid_before_completing_a_second_offer(self):
        from Xlib import X

        original, offer, _ = self.second_keyboard_offer()
        key, = offer.terms
        owner = offer.owner
        monitor = self.desktop.control_bridge.access.monitor
        display = monitor.display
        self.p.decision = Mock()
        queued = []
        display.pending_events.side_effect = lambda: len(queued)
        display.next_event.side_effect = queued.pop
        pids = iter((0, key.pid))

        def changing_pid(d, window):
            pid = next(pids, 0)
            if pid == key.pid:
                queued.append(Mock(type=X.PropertyNotify, atom=monitor.pid_atom,
                                   window=Mock(id=key.window), send_event=False))
            return pid

        with patch('input_monitor._pid', side_effect=changing_pid):
            self.p.apply_rules()
        self.assertFalse(queued)
        self.assertIs(self.p.pending[owner], offer)
        self.assertIsNone(self.p.get(owner, key.kind))
        self.assertIs(self.p.require(original.request.owner, key.kind), original)
        self.p.decision.assert_not_called()
        with patch('input_monitor._pid', return_value=key.pid):
            self.assertIsNone(self.tasks.request_access(owner, []))
        self.assertTrue(self.p.require(owner, key.kind).automatic)
        self.p.decision.assert_called_once_with(offer, 'Granted')

    def test_record_client_refusal_preserves_unrelated_mouse_reader_and_queued_scroll(self):
        from Xlib.error import DisplayConnectionError

        access = self.desktop.control_bridge.access
        mouse = Terms('mouse_read', operations=('scroll',))
        offer = self.offline_input_task(mouse)
        self.p.revoke_group('agent')
        request = self.p.propose([mouse])
        display = self.connect_input()
        self.p.decide(request, request.terms)
        original = self.p.require('agent', 'mouse_read')
        access.monitor.record('mouse', 'scroll', 3)
        key = offer.terms[1]
        with patch('input_monitor._pid', return_value=key.pid), \
                patch('Xlib.display.Display', side_effect=DisplayConnectionError('secondary', 'refused')):
            reply = access.command('request_permissions', dict(recipient=offer.owner, permissions=[]))
        self.assertEqual((reply['pending'], reply['activated']), (offer.id, ['mouse_read']))
        self.assertEqual(self.p.pending[offer.owner].terms, (key,))
        display.close.assert_not_called()
        self.assertIs(self.p.require('agent', 'mouse_read'), original)
        self.assertEqual(access.read('agent', 'mouse')['events'], [('scroll', 3)])

    @contextmanager
    def record_client(self, client):
        from Xlib.ext import record

        def enable(receive, **kwargs):
            receive(Mock(category=record.StartOfData))

        with patch('Xlib.display.Display', return_value=client) as connect, \
                patch('input_monitor.record.EnableContext', enable), \
                patch('input_monitor.select.select', return_value=([client], [], [])):
            yield connect

    def test_failed_keyboard_extension_preserves_running_reader(self):
        from Xlib.error import DisplayConnectionError

        access = self.desktop.control_bridge.access
        monitor = access.monitor
        grant, offer, original = self.second_keyboard_offer(0x600001)
        key, = offer.terms
        owner = grant.request.owner
        stream = self.tasks.live.streams[owner]
        monitor.record('keyboard', 'left', True, (1, 2), delivered=grant.terms.window)
        self.p.decision = Mock()
        trial = Mock()
        monitor.display.create_resource_object.side_effect = lambda kind, xid: Mock(id=xid)

        def pid(d, window):
            # Only the added window changes PID after the RECORD handshake.
            return 0 if window.id == key.window and trial.pending_events.called else key.pid

        with patch('input_monitor._pid', side_effect=pid), self.record_client(trial) as connect:
            connect.side_effect = [trial, DisplayConnectionError('secondary', 'refused')]
            self.assertIs(self.tasks.request_access(offer.owner, []), offer)
        self.assertIsNone(self.p.get(offer.owner, key.kind))
        self.p.decision.assert_not_called()
        self.assertIs(self.p.get(owner, key.kind), grant)
        self.assertFalse(stream.cancelled)
        with patch.object(monitor, 'focused', return_value=True):
            self.assertEqual(access.read(owner, 'keyboard')['events'], [('left', True)])
        connect.assert_called_once()
        trial.close.assert_called_once()
        original.close.assert_not_called()

        with patch('input_monitor._pid', return_value=key.pid), self.record_client(Mock()):
            self.assertIsNone(self.tasks.request_access(offer.owner, []))
        original.close.assert_called_once()
        self.p.decision.assert_called_once_with(offer, 'Granted')
        self.assertIs(self.p.require(owner, key.kind), grant)

    def test_record_disconnect_after_handshake_keeps_mouse_and_keyboard_offer(self):
        from Xlib.error import ConnectionClosedError

        access = self.desktop.control_bridge.access
        mouse = Terms('mouse_read', operations=('scroll',))
        offer = self.offline_input_task(mouse)
        self.p.revoke_group('agent')
        request = self.p.propose([mouse])
        display = self.connect_input()
        self.p.decide(request, request.terms)
        access.monitor.record('mouse', 'scroll', 3)
        client = Mock()
        client.pending_events.side_effect = [0, ConnectionClosedError('secondary')]
        key = offer.terms[1]
        with patch('input_monitor._pid', return_value=key.pid), self.record_client(client):
            reply = access.command('request_permissions', dict(recipient=offer.owner, permissions=[]))
        self.assertEqual((reply['pending'], reply['activated']), (offer.id, ['mouse_read']))
        self.assertEqual(self.p.pending[offer.owner].terms, (key,))
        client.close.assert_called_once()
        display.close.assert_not_called()
        self.assertEqual(access.read('agent', 'mouse')['events'], [('scroll', 3)])

    def test_running_record_disconnect_withdraws_only_scoped_keyboard(self):
        from Xlib.error import ConnectionClosedError

        access = self.desktop.control_bridge.access
        offer = self.offline_input_task(Terms('mouse_read', operations=('scroll',)))
        self.p.revoke_group('agent')
        display = self.connect_input()
        client = Mock()
        with patch('input_monitor._pid', return_value=offer.terms[1].pid), self.record_client(client):
            self.assertIsNone(self.tasks.request_access(offer.owner, []))
        access.monitor.record('mouse', 'scroll', 4)
        client.pending_events.side_effect = ConnectionClosedError('secondary')
        self.assertEqual(access.read(offer.owner, 'mouse')['events'], [('scroll', 4)])
        self.assertIsNone(self.p.get(offer.owner, 'keyboard_read'))
        self.assertIs(access.monitor.display, display)
        client.close.assert_called_once()

    def test_implicit_retry_and_refresh_preserve_narrow_offer(self):
        self.enterContext(patch('live_tasks.LiveWorker'))
        rules = [Terms('task'), Terms('overlay')]
        self.p.configure('custom', rules)
        task = self.tasks.start(dict(kind='live', sources=[], monitor=0, code='def on_frame(ctx): pass'))
        offer = self.tasks.request_access(task.id, [Terms('python', total=2)])
        self.assertIs(self.tasks.request_access(task.id, []), offer)
        with self.assertRaisesRegex(ValueError, 'already pending'):
            self.tasks.request_access(task.id, [Terms('python', total=3)])

        def unavailable_once(term):
            if term == offer.terms[0]:
                self.p.prepare = prepare
                raise ConnectionError('retry during refresh')
            return prepare(term)

        prepare = self.p.prepare
        self.p.prepare = unavailable_once
        self.p.configure('custom', [*rules, Terms('python')])
        self.assertNotIn(task.id, self.p.pending)
        self.assertEqual(self.p.require(task.id, 'python').terms.total, 2)

    def test_shared_disconnect_withdraws_all_inputs_before_notifying_either_owner(self):
        from Xlib.error import ConnectionClosedError

        access = self.desktop.control_bridge.access
        offer = self.offline_input_task(Terms.parse(dict(kind='mouse_write', operations=['click'])))
        self.p.revoke_group('agent')
        reader = self.p.propose([Terms('mouse_read', operations=('scroll',))])
        self.connect_input()
        self.p.decide(reader, reader.terms)
        seen = {}

        def updated(owner, kind, event):
            if event == 'Monitoring lost':
                seen[owner] = self.p.get('agent', 'mouse_read'), self.p.get(offer.owner, 'mouse_write')
                if owner == 'agent':
                    raise RuntimeError('listener failed')

        access.updated = updated
        with patch('input_monitor._pid', side_effect=[0, ConnectionClosedError('server')]):
            self.p.apply_rules()
        self.assertEqual(seen, {'agent': (None, None), offer.owner: (None, None)})
        self.assertIsNone(access.monitor.display)
        self.assertIs(self.p.pending[offer.owner], offer)

    def test_live_pid_disconnect_withdraws_both_readers_without_failing_task(self):
        from Xlib.error import ConnectionClosedError

        d = self.desktop
        d.application.screens()[0].refreshRate.return_value = 60
        d.overlay.winId.return_value = 99
        d.overlay.temporary_canvas = d.overlay.annotation_canvas = None
        offer = self.offline_input_task(Terms('mouse_read', operations=('scroll',)))
        self.p.revoke_group('agent')
        display = self.connect_input()
        key = offer.terms[1]
        delivery = Mock(active=True, windows={key.window: key.pid})
        with patch('input_monitor._pid', return_value=key.pid), patch('input_monitor.KeyDelivery', return_value=delivery):
            self.assertIsNone(self.tasks.request_access(offer.owner, []))
        engine = self.tasks.live
        stream = engine.streams[offer.owner]
        engine.advance()
        engine.pending[0].result(timeout=2)
        with patch('gaze_overlay.active_x11_window_id', return_value=key.window), \
                patch('input_monitor._pid', side_effect=ConnectionClosedError('server')):
            engine.collect()
        display.close.assert_called_once()
        self.assertFalse(d.control_bridge.access.monitor.readers)
        for term in offer.terms:
            self.assertIsNone(self.p.get(offer.owner, term.kind))
        self.assertEqual(stream.task.status, 'running')
        self.assertIn(offer.owner, engine.streams)
        stream.worker.submit.assert_not_called()

    def test_scoped_pid_transport_failure_invalidates_mouse_but_wrong_pid_does_not(self):
        from Xlib.error import ConnectionClosedError

        access = self.desktop.control_bridge.access
        mouse = Terms.parse(dict(kind='mouse_write', operations=['click']))
        offer = self.offline_input_task(mouse)
        args = dict(recipient=offer.owner, permissions=[])
        before = self.p.version, list(self.p.history), self.p.cutoff.copy()
        display = self.connect_input()
        with patch('input_monitor._pid', side_effect=ConnectionClosedError('server')):
            retry = access.command('request_permissions', args)
        display.close.assert_called_once()
        self.assertIsNone(access.monitor.display)
        self.assertEqual((retry['pending'], retry['activated']), (offer.id, []))
        self.assertIs(self.p.pending[offer.owner], offer)
        self.assertEqual((self.p.version, list(self.p.history), self.p.cutoff), before)

        display = self.connect_input()
        with patch('input_monitor._pid', return_value=0):
            partial = access.command('request_permissions', args)
        display.close.assert_not_called()
        self.assertEqual((partial['pending'], partial['activated']), (offer.id, ['mouse_write']))
        self.assertEqual(self.p.pending[offer.owner].terms, (offer.terms[1],))

    def test_input_recovery_requires_a_live_monitor_after_both_preparations(self):
        access = self.desktop.control_bridge.access
        monitor = access.monitor
        terms = [Terms('keyboard_read', keys=('left',)), Terms('mouse_read', operations=('scroll',))]
        args = dict(permissions=[t.rule_data() for t in terms])
        with patch.object(monitor, 'open', side_effect=ConnectionError('offline')):
            self.p.configure('custom', terms)
            offer = self.p.propose(terms)
        before = self.p.version, list(self.p.history), self.p.cutoff.copy()

        display = self.disconnect_on_second_sync()
        reply = access.command('request_permissions', args)
        display.close.assert_called_once()
        self.assertEqual((reply['pending'], reply['activated'], reply['active']), (offer.id, [], []))
        self.assertIs(self.p.pending['agent'], offer)
        self.assertFalse(self.p.grants)
        self.assertEqual((self.p.version, list(self.p.history), self.p.cutoff), before)

        self.connect_input()
        recovered = access.command('request_permissions', args)
        self.assertIsNone(recovered['pending'])
        self.assertCountEqual(recovered['activated'], ['keyboard_read', 'mouse_read'])
        monitor.record('keyboard', 'left', True)
        self.assertEqual(access.read('agent', 'keyboard')['events'], [('left', True)])

    def test_failed_input_subscription_cannot_start_or_leave_microphone_access(self):
        d = self.desktop
        d.active_devices = {}
        d.voice = None
        access = d.control_bridge.access
        access.updated = lambda *args: OverlayApplication.permissions_changed(d, *args)
        read, mic = Terms('keyboard_read', keys=('left',)), Terms('microphone')
        args = dict(permissions=[read.rule_data(), mic.rule_data()])
        with patch.object(access.monitor, 'open', side_effect=ConnectionError('offline')):
            self.p.configure('custom', [read, mic])
        offer = self.p.propose([Terms('overlay')])
        self.disconnect_on_second_sync()
        with self.assertRaises(PermissionError):
            access.command('request_permissions', args)
        self.assertIs(self.p.pending['agent'], offer)
        self.assertFalse(self.p.grants)
        self.assertIsNone(access.monitor.display)
        d.set_microphone_muted.assert_not_called()

        self.connect_input()
        retry = access.command('request_permissions', args)
        self.assertCountEqual(retry['activated'], ['keyboard_read', 'microphone'])
        self.assertIs(self.p.pending['agent'], offer)
        d.set_microphone_muted.assert_called_once_with(False)

    def test_rejected_device_recovery_closes_only_unowned_monitoring(self):
        access = self.desktop.control_bridge.access
        monitor = access.monitor
        displays = []

        def open_monitor():
            if monitor.display is None:
                monitor.display = Mock()
                displays.append(monitor.display)

        monitor.open = open_monitor
        monitor.sync = Mock()
        self.desktop.gaze_enabled = False
        gaze = Terms('gaze')
        read = Terms('keyboard_read', keys=('right',))
        mouse = Terms('mouse_read', operations=('scroll',))
        self.p.configure('custom', [read, mouse, gaze])
        access.lost()
        pending = self.p.propose([Terms('overlay')])
        version = self.p.version
        with self.assertRaisesRegex(ValueError, 'already pending'):
            self.p.propose([read, gaze])
        self.assertIsNone(monitor.display)
        displays[-1].close.assert_called_once()
        self.assertFalse(self.p.grants)
        self.assertEqual(self.p.version, version)

        self.assertIsNone(self.p.propose([mouse]))
        monitor.record('mouse', 'scroll', 5)
        with self.assertRaisesRegex(ValueError, 'already pending'):
            self.p.propose([gaze, read])
        self.assertIs(self.p.pending['agent'], pending)
        displays[-1].close.assert_not_called()
        self.assertEqual(access.read('agent', 'mouse')['events'], [('scroll', 5)])
        reply = access.command('request_permissions', dict(permissions=[read.rule_data()]))
        self.assertEqual(reply['activated'], ['keyboard_read'])

    @contextmanager
    def failed_keyboard_validation(self):
        monitor = self.desktop.control_bridge.access.monitor
        display, notifier = Mock(), Mock()

        def open_monitor():
            monitor.display, monitor.reader = display, notifier

        monitor.open = open_monitor
        with patch('desktop_access.KeyDelivery.validate', side_effect=PermissionError('wrong PID')) as validate:
            yield
        validate.assert_called_once_with(display, 5, 8)
        self.assertIsNone(monitor.display)
        self.assertIsNone(monitor.reader)
        self.assertFalse(monitor.readers)
        display.close.assert_called_once()
        notifier.setEnabled.assert_called_with(False)
        notifier.deleteLater.assert_called_once()

    def test_failed_automatic_preparation_closes_monitor_without_a_grant(self):
        self.desktop.control_bridge.access.monitor.open = Mock(side_effect=ConnectionError('offline'))
        self.p.configure('custom', [Terms('keyboard_read', keys=('left',))])
        with self.failed_keyboard_validation():
            task = self.tasks.start(dict(kind='live', sources=[], monitor=0, code='def on_frame(ctx): pass',
                                         inputs=[dict(kind='keyboard_read', keys=['left'], window=5, pid=8)]))
        self.assertFalse(self.p.grants)
        self.assertEqual((self.p.history[-1]['owner'], self.p.history[-1]['event']), (task.id, 'Unavailable'))

    def test_saved_controls_restart_independently_after_display_refusal(self):
        from Xlib.error import DisplayConnectionError
        monitor = self.desktop.control_bridge.access.monitor
        self.connect_input()
        mouse = Terms('mouse_write', operations=('click',))
        keyboard = Terms('keyboard_write', operations=('tap',), keys=('x',))
        self.p.configure('custom', [mouse, keyboard])
        for term in (mouse, keyboard):
            self.p.manage(self.p.require('agent', term.kind), enabled=False)

        def reconnect():
            if monitor.open.call_count == 1:
                raise DisplayConnectionError('test', 'refused')
            self.connect_input()

        with patch.object(monitor, 'open', side_effect=reconnect):
            self.p.start_saved_controls()
        self.assertEqual(self.p.health('agent')['saved_status'], dict(mouse_write='unavailable', keyboard_write='active'))
        started, = self.tasks.events.take(0)['events']
        self.assertEqual(started['permissions'], {'keyboard_write': 'active'})
        self.p.start_saved_controls()
        recovered, = self.tasks.events.take(0)['events']
        self.assertEqual(recovered['permissions'], {'mouse_write': 'active'})
        self.assertEqual(self.p.health('agent')['saved_status'], dict(mouse_write='active', keyboard_write='active'))

    def test_failed_native_start_closes_monitor_and_keeps_grant_paused(self):
        monitor = self.desktop.control_bridge.access.monitor
        monitor.open = monitor.sync = Mock()
        read = Terms('keyboard_read', keys=('left',), window=5, pid=8)
        with patch('desktop_access.KeyDelivery.validate'):
            self.p.decide(self.p.propose([read]), [read])
        grant = self.p.require('agent', 'keyboard_read')
        self.p.manage(grant, enabled=False)
        before = self.p.version, list(self.p.history), self.p.cutoff.copy()
        with self.failed_keyboard_validation(), self.assertRaisesRegex(PermissionError, 'wrong PID'):
            self.p.manage(grant, enabled=True)
        self.assertIs(self.p.grants['agent', 'keyboard_read'], grant)
        self.assertFalse(grant.enabled)
        self.assertEqual((self.p.version, list(self.p.history), self.p.cutoff), before)

    def test_failed_microphone_activation_stays_pending_until_real_recovery(self):
        d = self.desktop
        d.active_devices = {}
        d.voice = None
        d.gaze_enabled = True
        access = d.control_bridge.access
        access.updated = lambda *args: OverlayApplication.permissions_changed(d, *args)
        mic, gaze = Terms('microphone'), Terms('gaze')
        self.p.configure('custom', [mic])
        self.p.propose([mic])
        grant = self.p.require('agent', 'microphone')
        self.p.manage(grant, enabled=False)
        offer = self.p.propose([mic, gaze])

        def offline(muted):
            if not muted:
                raise RuntimeError('Microphone disconnected')

        d.set_microphone_muted.side_effect = offline
        self.p.decision = Mock()
        self.p.manage(grant, enabled=True)
        self.p.configure('custom', [mic, gaze])
        partial = self.p.pending['agent']
        self.assertEqual((partial.id, partial.terms), (offer.id, (mic,)))
        self.assertTrue(self.p.require('agent', 'gaze').automatic)
        with self.assertRaises(ValueError):
            self.p.decide(offer, offer.terms)

        args = dict(permissions=[mic.rule_data()])
        retry = access.command('request_permissions', args)
        self.assertEqual((retry['pending'], retry['activated']), (offer.id, []))
        self.assertIs(self.p.pending['agent'], partial)
        self.assertIsNone(self.p.get('agent', 'microphone'))
        self.assertEqual(self.p.history[-1]['event'], 'Device unavailable')
        self.p.decision.assert_called_once_with(replace(offer, terms=(gaze,)), 'Partially granted')
        self.p.decision.reset_mock()

        d.set_microphone_muted.side_effect = None
        recovered = access.command('request_permissions', args)
        self.assertEqual((recovered['pending'], recovered['activated']), (None, ['microphone']))
        self.assertNotIn('agent', self.p.pending)
        self.p.decision.assert_called_once_with(partial, 'Granted')

    def test_policy_changes_reconcile_on_active_turn_without_waking_idle_agent(self):
        bridge = self.desktop.control_bridge
        bridge.access.monitor.open = bridge.access.monitor.sync = Mock()
        terms = [Terms('keyboard_write', keys=('a',), operations=('tap',)),
                 Terms('mouse_write', operations=('click',))]
        self.p.configure('custom', terms)
        self.p.manage(self.p.require('agent', 'keyboard_write'), enabled=False)
        self.p.revoke('agent', 'mouse_write')
        self.assertFalse(self.tasks.events.take(time.monotonic())['events'])
        def active():
            env = dict(done=Event(), expired=Event(), cancelled=bridge.cancelled, generation=bridge.generation,
                       request=dict(command='take_permission_events', generation=bridge.generation, active=True))
            bridge.execute(env)
            return env['response']['events']
        status, = active()
        self.assertEqual(status['changes'], dict(keyboard_write='Paused', mouse_write='Revoked'))
        self.assertEqual(status['current'], dict(keyboard_write='paused', mouse_write='revoked'))
        self.assertFalse(active())
        self.p.configure('custom', [terms[0], Terms('overlay')])
        self.assertEqual(active()[0]['current'], dict(mouse_write='inactive', overlay='active'))

    def test_watcher_retry_cannot_mask_policy_edits_during_an_answer(self):
        import json
        from qwen_agent import run_turn
        access = self.desktop.control_bridge.access
        access.monitor.open = access.monitor.sync = Mock()
        self.desktop.task_target.return_value = (123, 456, 'Player')
        now = 100
        self.tasks.clock = self.p.clock = lambda: now
        rules = [Terms('task'), Terms('capture'), Terms('keyboard_write', keys=('x',), operations=('tap',), seconds=1)]
        mouse = Terms('mouse_write', operations=('click',))
        self.p.configure('custom', rules)
        watcher = self.tasks.start(dict(kind='color_watcher', monitor=0, region=[2, 4, 20, 10], color='red', press='x'))
        self.tasks.arm_saved_tap(watcher)

        def take():
            return self.tasks.events.take(now, permissions_only=True, active=True, reconcile=access.reconcile)['events']

        def check(edit, expected):
            published = []
            replies = iter(['Before renewal', 'Stale answer', 'Updated answer'])

            def ask(messages, tools):
                nonlocal now
                reply = next(replies)
                if reply == 'Stale answer':
                    edit()
                if reply == 'Updated answer':
                    events = json.loads(messages[-1]['content'])['events']
                    agent = next(e for e in events if e['task'] == 'agent')
                    self.assertEqual(agent['current'][mouse.kind], expected)
                now += 1
                self.p.expire()
                self.tasks.arm_saved_tap(watcher)
                self.assertIsNotNone(watcher.approved_at)
                return dict(content=reply)

            run_turn([], ask, self.fail, max_calls=1, take_permission_events=take,
                     on_conversation_event=published.append)
            self.assertEqual([e['text'] for e in published], ['Updated answer'])

        check(lambda: self.p.configure('custom', [*rules, mouse]), 'active')
        check(lambda: self.p.manage(self.p.require('agent', mouse.kind), enabled=False), 'paused')
        check(lambda: self.p.revoke('agent', mouse.kind), 'revoked')
        # The new activation expires before the agent reads the Save.
        check(lambda: self.p.configure('custom', [*rules, replace(mouse, seconds=1)]), 'saved')
        self.p.configure('custom', [*rules, mouse])
        check(lambda: self.p.revoke_group('agent'), 'revoked')

    def test_individual_and_grouped_starts_resolve_only_matching_pending_terms(self):
        access = self.desktop.control_bridge.access
        access.monitor.open = access.monitor.sync = Mock()
        mouse = Terms('mouse_write', operations=('click',), total=10)
        keyboard = Terms('keyboard_write', operations=('tap',), keys=('x',), total=10)
        self.p.configure('custom', [mouse, keyboard])
        click = self.p.require('agent', mouse.kind)
        tap = self.p.require('agent', keyboard.kind)
        self.p.manage(click, enabled=False)
        self.p.manage(tap, enabled=False, total=3)
        offer = self.p.propose([mouse, tap.terms])
        self.p.manage(click, enabled=True)
        partial, = self.tasks.events.take(0, reconcile=access.reconcile)['events']
        self.assertEqual(partial['request'], offer.id)
        self.assertEqual(partial['permissions'], {'mouse_write': 'active'})
        self.assertEqual(partial['pending'], ['keyboard_write'])
        self.p.start_saved_controls()
        final, = self.tasks.events.take(0, reconcile=access.reconcile)['events']
        self.assertEqual(final['request'], offer.id)
        self.assertEqual(final['permissions'], {'keyboard_write': 'active'})
        self.assertEqual(final['pending'], [])
        self.assertEqual(tap.terms.total, 3)

        self.p.manage(click, enabled=False)
        different = self.p.propose([replace(mouse, operations=('move',))])
        self.p.manage(click, enabled=True)
        self.assertIs(self.p.pending['agent'], different)

    def test_rollback_reports_rejected_replacement_separately_from_surviving_grant(self):
        access = self.desktop.control_bridge.access
        access.monitor.open = access.monitor.sync = Mock()
        self.desktop.gaze_enabled = True
        self.p.configure('custom', [Terms('mouse_write', operations=('click',))])
        old = self.p.require('agent', 'mouse_write')
        selected = [Terms('keyboard_write', operations=('tap',), keys=('x',)), Terms('gaze')]
        offer = self.p.propose([Terms('mouse_write', operations=('move',)), *selected])

        def lose_gaze(owner, kind, event):
            if event == 'Partially granted':
                self.p.revoke(owner, 'gaze', 'Device unavailable')

        access.updated = lose_gaze
        with self.assertRaisesRegex(PermissionError, 'Could not start'):
            self.p.decide(offer, selected, start=True)
        decision, = self.tasks.events.take(0, reconcile=access.reconcile)['events']
        self.assertEqual((decision['request'], decision['decision']), (offer.id, 'Unavailable'))
        self.assertEqual(decision['permissions'], dict(mouse_write='rejected', keyboard_write='unavailable',
                                                       gaze='unavailable'))
        self.assertEqual(decision['current'], dict(mouse_write='active', keyboard_write='unavailable',
                                                   gaze='unavailable'))
        self.assertIs(self.p.require('agent', 'mouse_write'), old)

    def test_decisions_survive_expiry_and_overflow_without_consuming_task_events(self):
        bridge = self.desktop.control_bridge
        bridge.access.monitor.open = bridge.access.monitor.sync = Mock()
        def take(generation):
            env = dict(done=Event(), expired=Event(), cancelled=bridge.cancelled, generation=bridge.generation,
                       request=dict(command='take_permission_events', generation=generation))
            bridge.execute(env)
            return env['response']

        now = 0
        self.p.clock = lambda: now
        terms = [Terms('keyboard_write', keys=('a',), operations=('tap',), seconds=4),
                 Terms('mouse_write', operations=('click',))]
        request = self.p.propose([*terms, Terms('overlay')])
        self.p.decide(request, terms)
        for t in terms:
            self.p.manage(self.p.grants['agent', t.kind], enabled=True)
        now = 70
        for _ in range(130):
            self.tasks.events.push(now, 'immediate', dict(task='other', event='ready', at=now))
        self.assertFalse(take('old')['ok'])
        result = take(bridge.generation)
        approval, keyboard, mouse = result['events']
        self.assertEqual(approval['request'], request.id)
        self.assertEqual(approval['permissions'], dict(keyboard_write='paused', mouse_write='paused', overlay='rejected'))
        self.assertEqual(keyboard['permissions'], dict(keyboard_write='active'))
        self.assertEqual(keyboard['current'], dict(keyboard_write='inactive'))
        self.assertEqual(mouse['current'], dict(mouse_write='active'))
        self.assertFalse(take(bridge.generation)['events'])
        normal = self.tasks.events.take(now)
        self.assertEqual((normal['dropped'], normal['events'][0]['count']), (2, 128))

    def test_permission_wakes_follow_contract_not_cosmetic_changes_or_stop(self):
        task = self.tasks.execute('task_start', dict(spec=dict(kind='clock')))
        req = self.p.pending[task['id']]
        self.p.decide(req, req.terms)
        self.tasks.update(req.owner, 1, dict(z_index=44))
        self.assertEqual([e['contract_revision'] for e in self.tasks.events.decisions], [1])
        self.tasks.update(req.owner, 2, dict(action='remove'))
        self.assertFalse(self.tasks.events.take(0)['events'])
        self.p.decide(self.p.propose([Terms('gaze')]), [])
        self.desktop.control_bridge.stop_tools()
        self.assertFalse(self.tasks.events.take(0)['events'])

    def test_saving_access_notifies_partial_and_final_resolution_and_starts_once(self):
        workers = self.enterContext(patch('live_tasks.LiveWorker'))
        spec = dict(kind='live', sources=[], monitor=0, code='def on_frame(ctx): pass')
        owner = self.tasks.execute('task_start', dict(spec=spec))['id']
        self.p.configure('custom', [Terms('task'), Terms('overlay')])
        partial, = self.tasks.events.take(time.monotonic())['events']
        self.assertEqual(partial['permissions'], {'task': 'active', 'overlay': 'active'})
        self.p.configure('custom', [Terms('task'), Terms('overlay'), Terms('python')])
        self.assertNotIn(owner, self.p.pending)
        event, = self.tasks.events.take(time.monotonic())['events']
        self.assertEqual((event['task'], event['decision']), (owner, 'Granted'))
        workers.assert_called_once()
        self.tasks.start(spec)
        self.assertFalse(self.tasks.events.take(time.monotonic())['events'])

    def test_simulation_never_grants_write_or_uses_backend(self):
        s = self.stream(True)
        self.tasks.deliver(s)
        self.assertEqual(s.task.usage, {'simulated': 1})
        self.assertNotIn((s.task.id, 'keyboard_write'), self.p.grants)
        self.desktop.press_keys.assert_not_called()

    def test_watcher_uses_saved_tap_only_for_verified_target_and_shared_quota(self):
        d = self.desktop
        monitor = d.control_bridge.access.monitor
        monitor.open = monitor.sync = Mock()
        monitor.focused = Mock(return_value=True)
        target = d.task_target.return_value = (123, 456, 'Player')
        terms = [Terms('task'), Terms('capture')]
        tap = Terms.parse(dict(kind='keyboard_write', keys=['x'], operations=['tap']))
        self.p.configure('custom', [*terms, replace(tap, keys=('y',))])
        task = self.tasks.start(dict(kind='color_watcher', monitor=0, region=[2, 4, 20, 10], color='red', press='x'))
        self.tasks.arm_saved_tap(task)
        self.assertIsNone(task.approved_at)
        self.p.configure('custom', [*terms, tap])
        self.tasks.arm_saved_tap(task)
        grant = self.p.require(task.id, 'keyboard_write')
        self.assertEqual((grant.terms.window, grant.terms.pid), target[:2])
        result = self.tasks.react(task, 'matched', dict(captured_at=task.approved_at, tap_grant=None))
        self.assertEqual(result['tap'], 'stopped')
        d.task_tap.assert_not_called()
        self.assertIsNone(self.p.get(task.id, 'keyboard_write'))
        self.tasks.arm_saved_tap(task)
        self.assertIsNot(self.p.require(task.id, 'keyboard_write'), grant)
        stamp = task.approved_at
        self.assertEqual(self.tasks.react(task, 'matched', dict(captured_at=stamp, tap_grant=(target, stamp))),
                         {'tap': 'sent'})
        d.task_tap.assert_called_once()
        self.tasks.arm_saved_tap(task)
        self.assertIsNone(task.approved_at)
        self.assertEqual(self.p.health('agent')['shared_remaining'], {'keyboard_write': 0})

    def test_restarted_watcher_requires_a_fresh_capture_without_extending_the_tap(self):
        d = self.desktop
        monitor = d.control_bridge.access.monitor
        monitor.open = monitor.sync = Mock()
        monitor.focused = Mock(return_value=True)
        now = 100
        self.tasks.clock = self.p.clock = lambda: now
        target = d.task_target.return_value = (123, 456, 'Player')
        tap = Terms.parse(dict(kind='keyboard_write', keys=['x'], operations=['tap'], simultaneous=True))
        self.p.configure('custom', [Terms('task'), Terms('capture'), tap])
        task = self.tasks.start(dict(kind='color_watcher', monitor=0, region=[2, 4, 20, 10], color='red', press='x'))

        def capture(monitor, *, request, raw, check_task, viewer):
            check_task()
            return dict(monitor=monitor, region=request, width=20, height=10, pixel_format='RGBA', captured_at=now)

        d.capture_monitor.side_effect = capture
        self.tasks.captures = {}
        old = self.tasks.sample(task)
        grant = self.p.require(task.id, tap.kind)
        self.p.manage(grant, enabled=False)
        self.tasks.arm_saved_tap(task)
        self.assertIsNone(task.approved_at)
        self.p.manage(grant, enabled=True)
        for other in ((321, 456, 'Player'), (123, 654, 'Player')):
            d.task_target.return_value = other
            self.tasks.arm_saved_tap(task)
            self.assertIsNone(task.approved_at)
        d.task_target.return_value = target
        now = 129.9
        self.tasks.captures.clear()
        fresh = self.tasks.sample(task)
        self.assertIs(self.p.require(task.id, tap.kind), grant)
        self.assertEqual(self.tasks.react(task, 'matched', old), {})
        self.assertEqual(self.tasks.react(task, 'matched', fresh), {'tap': 'sent'})
        self.assertEqual(self.tasks.react(task, 'matched', fresh), {})
        d.task_tap.assert_called_once_with(task.spec, target, 130)
        self.assertEqual(grant.count, 1)
        self.assertEqual(self.p.health('agent')['shared_remaining'], {'keyboard_write': 0})

    def test_watcher_keeps_stricter_priority_but_cannot_rearm_manual_consent(self):
        d = self.desktop
        monitor = d.control_bridge.access.monitor
        monitor.open = monitor.sync = Mock()
        target = d.task_target.return_value = (123, 456, 'Player')
        self.p.configure('custom', [Terms('task'), Terms('capture'), Terms.unrestricted('keyboard_write')])
        task = self.tasks.start(dict(kind='color_watcher', monitor=0, region=[2, 4, 20, 10], color='red', press='x'))
        self.tasks.arm_saved_tap(task)
        grant = self.p.require(task.id, 'keyboard_write')
        self.p.manage(grant, priority=True)
        self.tasks.arm_saved_tap(task)
        self.assertIsNotNone(task.approved_at)
        self.assertFalse(self.p.require(task.id, 'keyboard_write').terms.simultaneous)
        self.tasks.approve(task.id, task.revision, target)
        manual = self.p.require(task.id, 'keyboard_write')
        self.assertFalse(manual.automatic)
        self.p.manage(manual, enabled=False)
        self.p.manage(manual, enabled=True)
        self.tasks.arm_saved_tap(task)
        self.assertIsNone(task.approved_at)

    def test_last_shared_tap_stops_reporting_active_and_allows_renewal(self):
        self.enterContext(patch('live_tasks.LiveWorker'))
        access = self.desktop.control_bridge.access
        access.monitor.open = access.monitor.sync = Mock()
        self.desktop.press_keys.return_value = {}
        tap = Terms.parse(dict(kind='keyboard_write', operations=['tap'], keys=['x']))
        self.p.configure('custom', [Terms('task'), Terms('overlay'), Terms('python'), tap])
        task = self.tasks.start(dict(kind='live', sources=[], monitor=0, code='def on_frame(ctx): pass',
                                     inputs=[tap.rule_data()]))
        agent = self.p.require('agent', tap.kind)
        self.p.charge(agent)
        self.p.finish(agent)
        stream = self.tasks.live.streams[task.id]
        stream.submitted = time.monotonic_ns()
        stream.intents = [['tap', ['x']]]
        self.tasks.deliver(stream)
        self.desktop.press_keys.assert_not_called()
        self.assertEqual(task.usage['last_block'], 'total limit')
        self.assertNotIn(tap.kind, self.tasks.execute('task_list', {})['tasks'][0]['permissions'])
        state = access.command('permission_status', dict(recipient=task.id))
        spent = next(g for g in state['grants'] if g['kind'] == tap.kind)
        self.assertFalse(spent['enabled'])
        self.assertTrue(spent['exhausted'])
        reply = access.command('request_permissions', dict(recipient=task.id, permissions=[]))
        self.assertNotIn(tap.describe(), reply['active'])
        request = self.p.pending[task.id]
        self.assertEqual(reply['pending'], request.id)
        self.assertEqual(request.terms, (tap,))
        self.p.decide(request, request.terms)
        stream = self.tasks.live.streams[task.id]
        stream.submitted = time.monotonic_ns()
        stream.intents = [['tap', ['x']]]
        self.tasks.deliver(stream)
        self.desktop.press_keys.assert_called_once()

    def test_task_click_does_not_use_main_agent_position_permission(self):
        from test_desktop_access import authorize
        authorize(self.desktop.control_bridge, [dict(kind='mouse_read', operations=['position'])])
        s = self.stream(False, dict(kind='mouse_write', operations=['click'], total=3))
        mouse = self.p.grants[s.task.id, 'mouse_write']
        self.p.manage(mouse, enabled=True)
        self.desktop.click.return_value = dict(mouse=dict(x=1, y=2, monitor=0))
        s.submitted = time.monotonic_ns()
        s.intents = [['click', 'left']]
        self.tasks.deliver(s)
        self.assertEqual(mouse.count, 1)
        self.assertEqual(self.p.get('agent', 'mouse_read').count, 0)

    def test_write_pause_is_device_local_and_restart_requires_a_fresh_intent(self):
        s = self.stream(False, dict(kind='mouse_write', operations=['click'], total=3))
        self.tasks.deliver(s)
        mouse = self.p.grants[s.task.id, 'mouse_write']
        self.p.manage(mouse, enabled=True)
        self.p.manage(mouse, enabled=False)
        self.assertIs(self.tasks.live.streams[s.task.id], s)
        self.desktop.key_hold.stop.assert_not_called()
        keyboard = self.p.grants[s.task.id, 'keyboard_write']
        self.p.manage(keyboard, enabled=False)
        self.desktop.key_hold.stop.assert_called_once()
        s.submitted = time.monotonic_ns()
        self.tasks.deliver(s)
        self.assertEqual(keyboard.blocked['permission paused'], 1)
        self.p.manage(keyboard, enabled=True)
        self.tasks.deliver(s)
        self.assertEqual(keyboard.count, 1)
        s.submitted = time.monotonic_ns()
        self.tasks.deliver(s)
        self.assertEqual(keyboard.count, 2)

    def test_input_queues_follow_individual_resume_not_saved_grants(self):
        self.enterContext(patch('live_tasks.LiveWorker'))
        bridge = self.desktop.control_bridge
        monitor = bridge.access.monitor
        monitor.open = monitor.sync = Mock()
        read = Terms.parse(dict(kind='keyboard_read', keys=['x']))
        self.p.configure('custom', [Terms('task'), Terms('overlay'), Terms('python'), read])
        task = self.tasks.start(dict(kind='live', sources=[], monitor=0, code='def on_frame(ctx): pass',
                                     inputs=[read.rule_data()], restore=True))
        owner = task.id
        edges = [('x', True), ('x', False)]

        def type_x():
            for key, pressed in edges:
                monitor.record('keyboard', key, pressed)

        def resume():
            type_x()
            with self.assertRaises(PermissionError):
                bridge.access.read(owner, 'keyboard')
            self.tasks.update(owner, self.tasks.tasks[owner].revision, dict(action='resume'))
            self.assertEqual(bridge.access.read(owner, 'keyboard')['events'], [])
            type_x()
            self.assertEqual(bridge.access.read(owner, 'keyboard')['events'], edges)

        type_x()
        self.tasks.update(owner, task.revision, dict(action='pause'))
        resume()
        self.assertEqual(bridge.access.read('agent', 'keyboard')['events'], edges * 3)
        bridge.pause_permissions(True)
        bridge.pause_permissions(False)
        resume()
        record, = self.tasks.snapshot()
        self.tasks.update(owner, record['revision'], dict(action='remove'))
        self.tasks.restore(record)
        resume()

    def test_rejected_live_submission_preserves_quota_and_queued_input(self):
        self.desktop.application.screens()[0].refreshRate.return_value = 60
        self.desktop.overlay.winId.return_value = 99
        self.desktop.overlay.temporary_canvas = self.desktop.overlay.annotation_canvas = None
        stream = self.stream(True, dict(kind='keyboard_read', keys=['right', 'left']))
        owner = stream.task.id
        stream.worker.submit.side_effect = RuntimeError('closed')
        access = self.desktop.control_bridge.access
        read = Terms('keyboard_read', keys=('left',))
        self.p.decide(self.p.propose([read]), [read])
        access.monitor.record('keyboard', 'right', True)
        engine = self.tasks.live
        engine.advance()
        self.assertIsNotNone(engine.pending, stream.task.error)
        engine.pending[0].result(timeout=2)
        engine.collect()
        stream.worker.submit.assert_called_once()
        monitor = access.monitor
        monitor.record('keyboard', 'left', True)
        self.assertTrue(monitor.yielding('keyboard', time.monotonic()))
        with self.assertRaises(PermissionError):
            access.read(owner, 'keyboard')
        self.p.enable_microphone()
        self.assertEqual(self.p.require(owner, 'python').count, 0)
        self.assertEqual(self.p.require(owner, 'keyboard_read').count, 0)
        with patch.object(monitor, 'display', Mock()), patch.object(
                monitor, 'sync', side_effect=lambda: monitor.record('keyboard', 'left', False)):
            self.tasks.update(owner, stream.task.revision, dict(action='resume'))
        self.assertEqual(access.read('agent', 'keyboard')['events'], [('left', True), ('left', False)])
        worker = engine.streams[owner].worker
        worker.submit.side_effect = None
        worker.submit.return_value = Future()
        engine.advance()
        engine.pending[0].result(timeout=2)
        engine.collect()
        self.assertEqual(worker.submit.call_args.args[-1]['keyboard']['events'], [('right', True)])
        self.assertEqual(self.p.require(owner, 'python').count, 1)
        self.assertEqual(self.p.require(owner, 'keyboard_read').count, 1)
        self.assertFalse(access.read(owner, 'keyboard')['events'])

    def test_takeover_during_resume_cannot_thaw_the_reader_mid_drain(self):
        stream = self.stream(True, dict(kind='keyboard_read', keys=['right', 'left']))
        bridge = self.desktop.control_bridge
        monitor = bridge.access.monitor
        task = stream.task
        with patch.object(monitor, 'clock', return_value=time.monotonic() - 2):
            monitor.record('keyboard', 'right', True)
            monitor.record('keyboard', 'right', False)
        self.tasks.live._failed(stream, RuntimeError('closed'))
        terms = [Terms('keyboard_read', keys=('left',)),
                 Terms.parse(dict(kind='keyboard_write', operations=['type'], keys=['*']))]
        self.p.decide(self.p.propose(terms), terms)
        self.desktop.type_text.return_value = {}
        typing = dict(done=Event(), expired=Event(), cancelled=bridge.cancelled, generation=bridge.generation,
                      request=dict(command='type', text='ab'))
        bridge.execute(typing)
        self.assertIs(bridge.typing, typing)
        pending = [True, False]

        def drain():
            while pending:
                monitor.record('keyboard', 'left', pending.pop(0))

        with patch.object(monitor, 'display', Mock()), patch.object(monitor, 'sync', side_effect=drain):
            self.tasks.update(task.id, task.revision, dict(action='resume'))
        self.assertTrue(typing['response']['cancelled'])
        self.assertNotIn(('agent', 'keyboard_write'), self.p.grants)
        self.assertEqual(bridge.access.read('agent', 'keyboard')['events'], [('left', True), ('left', False)])
        self.assertEqual(bridge.access.read(task.id, 'keyboard')['events'], [('right', True), ('right', False)])

    def test_stop_discards_undelivered_input_even_for_failed_tasks(self):
        stream = self.stream(True, dict(kind='keyboard_read', keys=['right']))
        bridge = self.desktop.control_bridge
        bridge.access.monitor.record('keyboard', 'right', True)
        self.tasks.live._failed(stream, RuntimeError('closed'))
        bridge.set_enabled(False)
        bridge.set_enabled(True)
        task = stream.task
        self.tasks.update(task.id, task.revision, dict(action='resume'))
        self.assertEqual(bridge.access.read(task.id, 'keyboard')['events'], [])

    def test_revoked_callback_alias_cannot_fall_back_to_another_approved_task_name(self):
        self.p.configure('custom', [Terms(k) for k in ('task', 'overlay', 'python')],
                         messaging=['to_tasks', 'between_tasks'])
        tasks = self.tasks
        sender = tasks.start(dict(kind='custom_python', hook='on_message', code='def on_message(ctx): return {}'))
        first = tasks.start(dict(kind='clock'))
        other = tasks.start(dict(kind='clock', name='note'))
        tasks.request_link(dict(sender=sender.id, recipient=first.id, alias='note'))
        alias, = tasks.links
        tasks.request_link(dict(sender=sender.id, recipient=other.id))
        tasks.execute('task_send', dict(id=sender.id, message={}))
        future = Future()
        with patch.object(tasks.pool, 'submit', return_value=future):
            tasks.schedule_callback(sender, time.monotonic())
        tasks.decide_link(alias, False)
        future.set_result(dict(outbox=[dict(id='note', message={'type': 'private'}),
                                       dict(id=other.id, message={'type': 'public'})]))
        tasks.collect_callbacks()
        self.assertEqual([m['type'] for m in tasks.read_mail(other.id)], ['public'])
        self.assertFalse(tasks.read_mail(first.id))
        self.assertEqual(tasks.bus.boxes[sender.id].counts['blocked'], 1)

    def test_final_on_message_reply_survives_unrelated_link_and_settles_before_sleep(self):
        task = self.tasks.start(dict(kind='custom_python', hook='on_message', code='def on_message(ctx): return {}'))
        req = self.tasks.request_access(task.id, [])
        self.p.decide(req, [replace(t, total=1) if t.kind == 'python' else t for t in req.terms])
        self.p.configure('custom', [], messaging=['to_agent', 'to_tasks', 'channels'])
        self.tasks.request_link(dict(sender='agent', recipient=task.id))
        reverse = dict(sender=task.id, recipient='agent', delivery='inbox')
        self.tasks.request_link(reverse)
        mid = self.tasks.execute('task_send', dict(id=task.id, message={}))['message_id']
        future = Future()
        with patch.object(self.tasks.pool, 'submit', return_value=future):
            self.tasks.schedule_callback(task, time.monotonic())
        self.tasks.request_link(dict(reverse, channel='stats'))
        future.set_result(dict(outbox=[dict(id='agent', reply_to=mid, message={'done': True})]))
        self.tasks.collect_callbacks()
        self.assertEqual(self.tasks.read_mail('agent')[0]['reply_to'], mid)
        self.assertTrue(task.waiting)
        self.assertNotIn((task.id, 'python'), self.p.grants)
        self.assertFalse(any(route.recipient == task.id for route in self.tasks.links))

    def test_last_callback_delivers_without_buying_another_frame(self):
        d = self.desktop
        d.overlay.winId.return_value = 99
        d.overlay.temporary_canvas = d.overlay.annotation_canvas = None
        worker = self.enterContext(patch('live_tasks.LiveWorker')).return_value
        callback = worker.submit.return_value = Future()
        spec = dict(kind='live', sources=[], monitor=0, output=[0, 0, 80, 60], fps=1, simulate=True,
                    delivery='immediate', code='def on_frame(ctx): pass')
        owner = self.tasks.execute('task_start', dict(spec=spec))['id']
        req = self.p.pending[owner]
        self.p.decide(req, [replace(t, total=1) if t.kind == 'python' else t for t in req.terms])
        for args in [dict(sender=owner, recipient='agent', delivery='inbox'),
                     dict(sender='agent', recipient=owner)]:
            self.tasks.request_link(args)
            self.tasks.decide_link(next(reversed(self.tasks.links)), True)
        engine = self.tasks.live
        engine.advance()
        engine.pending[0].result(timeout=2)
        engine.collect()
        callback.set_result(([], 'finished', [['tap', ['x']]], [dict(id='agent', message={'done': True})]))
        self.app.processEvents()
        self.assertEqual(self.tasks.tasks[owner].usage, {'simulated': 1})
        self.assertNotIn((owner, 'python'), self.p.grants)
        self.assertEqual([m['data'] for m in self.tasks.read_mail('agent')], [{'done': True}])
        with self.assertRaisesRegex(ValueError, 'authorized'):
            self.tasks.execute('task_send', dict(id=owner, message={}))
        self.assertEqual([e['event'] for e in self.tasks.events.take(time.monotonic())['events']],
                         ['permission_decision', 'finished'])
        worker.submit.assert_called_once()

    def test_unavailable_keyboard_retries_preserve_paid_callback_events_and_mail(self):
        from Xlib.error import DisplayConnectionError

        d = self.desktop
        d.overlay.winId.return_value = 99
        d.overlay.temporary_canvas = d.overlay.annotation_canvas = None
        access = d.control_bridge.access
        self.connect_input()
        worker = self.enterContext(patch('live_tasks.LiveWorker')).return_value
        callback = worker.submit.return_value = Future()
        key = Terms('keyboard_read', keys=('left',))
        mouse = Terms('mouse_read', operations=('scroll',))
        pid = os.getpid() + 1
        self.p.configure('custom', [Terms('task'), Terms('overlay'), Terms('python', total=1), mouse, key],
                         messaging=['to_agent', 'wake'])
        spec = dict(kind='live', sources=[], monitor=0, fps=1, delivery='immediate', code='def on_frame(ctx): pass',
                    inputs=[mouse.rule_data(), dict(key.rule_data(), window=0x400001, pid=pid)])
        with patch('input_monitor._pid', return_value=0):
            owner = self.tasks.execute('task_start', dict(spec=spec))['id']
        offer = self.p.pending[owner]
        self.tasks.request_link(dict(sender=owner, recipient='agent', delivery='inbox'))
        engine = self.tasks.live
        engine.advance()
        engine.pending[0].result(timeout=2)
        engine.collect()
        self.tasks.emit(self.tasks.tasks[owner], 'queued')
        access.monitor.record('mouse', 'scroll', 5)
        callback.set_result(([], 'finished', [], [dict(id='agent', message={'done': True})]))
        with patch('input_monitor._pid', return_value=pid), \
                patch('Xlib.display.Display', side_effect=DisplayConnectionError('secondary', 'refused')):
            self.p.apply_rules()
            self.assertIs(self.tasks.request_access(owner, offer.terms), offer)
        self.assertIsNone(self.p.get(owner, key.kind))
        self.assertEqual(access.read(owner, 'mouse')['events'], [('scroll', 5)])
        self.app.processEvents()
        self.assertEqual([e['event'] for e in self.tasks.events.take(time.monotonic())['events']],
                         ['queued', 'finished'])
        self.assertEqual([m['data'] for m in self.tasks.read_mail('agent')], [{'done': True}])
        self.assertEqual(self.p.budgets['python'].count, 1)
        worker.submit.assert_called_once()

    def test_automatic_write_renewal_keeps_last_callback_but_rejects_its_stale_tap(self):
        d = self.desktop
        d.overlay.winId.return_value = 99
        d.overlay.temporary_canvas = d.overlay.annotation_canvas = None
        access = d.control_bridge.access
        access.monitor.open = access.monitor.sync = Mock()
        worker = self.enterContext(patch('live_tasks.LiveWorker')).return_value
        callback = worker.submit.return_value = Future()
        tap = Terms.parse(dict(kind='keyboard_write', operations=['tap'], keys=['x']))
        self.p.configure('custom', [Terms('task'), Terms('overlay'), Terms('python', total=1),
                                    replace(tap, total=0, rate=0)], messaging=['to_agent', 'wake'])
        task = self.tasks.start(dict(kind='live', sources=[], monitor=0, fps=1, inputs=[tap.rule_data()],
                                     delivery='immediate', code='def on_frame(ctx): pass'))
        engine = self.tasks.live
        stream = engine.streams[task.id]
        first = self.p.require(task.id, tap.kind)
        self.p.charge(first)
        self.p.finish(first)
        engine.advance()
        engine.pending[0].result(timeout=2)
        engine.collect()
        reply = access.command('request_permissions', dict(recipient=task.id, permissions=[]))
        self.assertEqual(reply['activated'], [tap.kind])
        self.assertEqual([t.kind for t in self.p.pending[task.id].terms], ['python'])
        self.assertIs(engine.streams[task.id], stream)
        callback.set_result(([], 'finished', [['tap', ['x']]], []))
        self.app.processEvents()
        self.assertEqual([e['event'] for e in self.tasks.events.take(time.monotonic())['events']], ['finished'])
        self.assertEqual(task.usage['last_block'], 'stale operation')
        self.assertEqual(self.p.require(task.id, tap.kind).count, 0)
        d.press_keys.assert_not_called()
        worker.submit.assert_called_once()

    @unittest.skipUnless(os.path.exists('/usr/bin/bwrap'), 'needs Bubblewrap')
    def test_isolated_worker_observes_only_approved_keys_and_taps_after_start(self):
        d = self.desktop
        d.overlay.winId.return_value = 99
        d.overlay.temporary_canvas = d.overlay.annotation_canvas = None
        monitor = d.control_bridge.access.monitor
        monitor.open = monitor.sync = Mock()
        d.press_keys.return_value = {}
        spec = dict(kind='live', sources=[], monitor=0, output=[0, 0, 80, 60], fps=30, inputs=[
            dict(kind='keyboard_read', keys=['right']),
            dict(kind='keyboard_write', operations=['tap'], keys=['x'], total=4, rate=2, simultaneous=True)],
            code="""def on_frame(ctx):
    if ctx.keyboard.is_pressed('right') and not ctx.keyboard.is_pressed('a'):
        ctx.keyboard.tap('x')
""")
        owner = self.tasks.execute('task_start', dict(spec=spec))['id']
        req = self.p.pending[owner]
        self.p.decide(req, req.terms)
        g = self.p.grants[owner, 'keyboard_write']
        monitor.record('keyboard', 'a', True)
        monitor.record('keyboard', 'right', True)
        def wait(predicate):
            end = time.monotonic() + 3
            while not predicate() and time.monotonic() < end:
                self.app.processEvents()
                time.sleep(.002)
            self.assertTrue(predicate(), self.tasks.tasks[owner].error)
        wait(lambda: self.tasks.tasks[owner].usage.get('blocked'))
        d.press_keys.assert_not_called()
        self.p.manage(g, enabled=True)
        wait(lambda: g.count)
        self.assertEqual(d.press_keys.call_args.args[0], ['x'])
        self.p.invalidate(owner)
        self.assertFalse(self.tasks.live.streams)

    def wait_send(self, recipient, kind, timeout=1000):
        bridge = self.desktop.control_bridge
        request = dict(command='task_send', generation=bridge.generation, arguments=dict(
            id=recipient, message=dict(type=kind), wait_for_reply=True, timeout_ms=timeout))
        env = dict(request=request, done=Event(), expired=Event(), generation=bridge.generation,
                   cancelled=bridge.cancelled)
        bridge.execute(env)
        return env

    def test_native_wait_uses_reverse_consent_and_reports_actual_application(self):
        self.p.configure('custom', [Terms('task'), Terms('overlay')], messaging=['to_tasks'])
        timer = self.tasks.start(dict(kind='stopwatch', name='watch'))
        pending = self.wait_send('watch', 'reset')['response']
        self.assertTrue(pending['pending'])
        self.assertFalse(self.tasks.read_mail(timer.id))
        self.p.configure('custom', list(self.p.rules.values()), messaging=['to_tasks', 'to_agent'])
        self.tasks.native_messages()
        for kind, expected in [('reset', 'applied'), ('remove', 'unsupported'), ('ping', 'delivered')]:
            env = self.wait_send('watch', kind)
            self.assertFalse(env['done'].is_set())
            self.tasks.native_messages()
            self.assertEqual(env['response']['status'], expected)
            self.assertEqual(env['response']['reply']['reply_to'], env['response']['message_id'])
        self.assertEqual([m['type'] for m in self.tasks.read_mail('agent')], ['applied'])
        self.assertIn(timer.id, self.tasks.tasks)

    def test_withdrawing_forward_link_after_delivery_preserves_delivery_even_after_receipt_eviction(self):
        from task_messages import MAX_PENDING
        self.p.configure('custom', [Terms.unrestricted(k) for k in ('task', 'overlay', 'python')],
                         messaging=['to_tasks', 'to_agent'])
        tasks = self.tasks
        task = tasks.start(dict(kind='custom_python', hook='on_message', code='def on_message(ctx): return {}'))
        env = self.wait_send(task.id, 'trigger')
        future = Future()
        with patch.object(tasks.pool, 'submit', return_value=future):
            tasks.schedule_callback(task, tasks.clock())
        future.set_result({})
        tasks.collect_callbacks()
        for _ in range(MAX_PENDING):
            tasks.send_agent(dict(id=task.id, message={}))
            self.assertEqual(len(tasks.read_mail(task.id)), 1)
        tasks.decide_link(tasks.routes['agent', task.id, None], False)
        self.assertEqual(env['response']['status'], 'blocked')
        self.assertTrue(env['response']['delivered'])

    def test_revoking_reverse_link_before_delivery_cancels_only_dependent_requests(self):
        self.p.configure('custom', [Terms('task'), Terms('overlay')], messaging=['to_tasks', 'to_agent'])
        tasks = self.tasks
        timer = tasks.start(dict(kind='stopwatch'))
        timer.elapsed = 17
        env = self.wait_send(timer.id, 'reset')
        tasks.send_agent(dict(id=timer.id, message={'type': 'ping'}))
        tasks.decide_link(tasks.routes[timer.id, 'agent', None], False)
        self.assertEqual(env['response']['status'], 'blocked')
        self.assertFalse(env['response']['delivered'])
        tasks.native_messages()
        self.assertEqual(timer.elapsed, 17)
        self.assertEqual(tasks.bus.boxes[timer.id].counts['delivered'], 1)

    def test_script_wait_does_not_trust_claims_or_steal_mail_and_stop_finishes_wait(self):
        from PySide6.QtTest import QTest
        self.p.configure('custom', [Terms.unrestricted(k) for k in ('task', 'overlay', 'python')],
                         messaging=['to_tasks', 'to_agent'])
        owner = self.tasks.start(dict(kind='custom_python', hook='on_message', code='def on_message(ctx): return {}')).id
        env = self.wait_send(owner, 'trigger')
        request, = self.tasks.read_mail(owner)
        self.tasks.bus.send(owner, dict(id='agent', message={'type': 'unrelated'}))
        self.tasks.bus.send(owner, dict(id='agent', reply_to=request['id'], message={'type': 'applied'}))
        self.assertEqual(env['response']['status'], 'delivered')
        self.assertEqual([m['type'] for m in self.tasks.read_mail('agent')], ['unrelated'])
        env = self.wait_send(owner, 'trigger', 10)
        self.tasks.read_mail(owner)
        QTest.qWait(40)
        self.assertEqual(env['response']['status'], 'timeout')
        self.assertTrue(env['response']['delivered'])
        env = self.wait_send(owner, 'trigger')
        self.desktop.control_bridge.stop_tools()
        self.assertTrue(env['response']['cancelled'])

    def test_agent_bridge_never_accepts_an_inbox_selector_or_forged_sender(self):
        bridge = self.desktop.control_bridge
        task = self.stream(True).task

        def send(command, **args):
            request = dict(command=command, generation=bridge.generation, arguments=args)
            env = dict(request=request, done=Event(), expired=Event(), generation=bridge.generation,
                       cancelled=bridge.cancelled)
            bridge.execute(env)
            return env['response']

        self.assertTrue(send('task_link', sender='agent', recipient=task.id)['pending'])
        self.assertTrue(send('task_send', id=task.id, message={})['pending'])
        self.tasks.decide_link(next(iter(self.tasks.links)), True)
        self.assertEqual(self.tasks.read_mail(task.id)[0]['data'], {})
        self.assertFalse(send('task_send', id=task.id, message={}, sender='other')['ok'])
        self.assertEqual(send('task_send', id=task.id, message={'private': 'body'})['queued'], 1)
        self.assertFalse(send('task_receive', id=task.id)['ok'])
        self.assertEqual(send('task_receive')['messages'], [])
        self.assertNotIn('private', str(send('task_list')))
        self.assertEqual(self.tasks.read_mail(task.id)[0]['data'], {'private': 'body'})
        for delivery in ('inbox', 'immediate'):
            send('task_link', sender=task.id, recipient='agent', delivery=delivery, channel=delivery)
            self.tasks.decide_link(next(reversed(self.tasks.links)), True)
            self.tasks.bus.send(task.id, dict(channel=delivery, message={'type': delivery}))
        self.assertNotIn('messages', send('take_permission_events'))
        self.assertEqual([m['type'] for m in send('take_task_events')['messages']], ['immediate'])
        self.assertNotIn('messages', send('take_task_events'))
        self.assertEqual([m['type'] for m in send('task_receive')['messages']], ['inbox'])

    def test_automatic_routes_require_direction_plus_channel_and_wake_and_remain_revocable(self):
        task = self.stream(True).task
        silent = dict(sender=task.id, recipient='agent', delivery='inbox')
        wake = dict(silent, delivery='immediate', channel='events')
        self.p.configure('custom', [], messaging=['to_agent', 'channels'])
        self.assertTrue(self.tasks.request_link(silent)['active'])
        self.assertTrue(self.tasks.request_link(wake)['pending'])
        self.p.configure('custom', [], messaging=['to_agent', 'wake'])
        self.assertTrue(self.tasks.request_link(wake)['pending'])
        self.p.configure('custom', [], messaging=['to_agent', 'wake', 'channels'])
        self.assertTrue(self.tasks.request_link(wake)['active'])
        self.tasks.bus.send(task.id, dict(channel='events', message={}))
        self.p.configure('custom', [], messaging=['to_agent'])
        self.assertFalse(self.tasks.read_mail('agent'))
        route, = self.tasks.links
        self.tasks.decide_link(route, False)
        self.assertTrue(self.tasks.request_link(silent)['pending'])
        self.p.invalidate()
        self.assertFalse(self.tasks.links)

    def test_revoking_direct_link_preserves_approved_channel_and_mail_on_policy_refresh(self):
        tasks = self.tasks
        rules = [Terms('task'), Terms('overlay')]
        self.p.configure('custom', rules, messaging=['to_tasks', 'channels'])
        clock = tasks.start(dict(kind='clock'))
        direct = dict(sender='agent', recipient=clock.id)
        self.assertTrue(tasks.request_link(direct)['active'])
        route, = tasks.links
        self.assertTrue(tasks.request_link(dict(direct, channel='news'))['active'])
        tasks.send_agent(dict(channel='news', message={'type': 'update'}))
        tasks.decide_link(route, False)
        self.p.configure('custom', rules, messaging=['to_tasks', 'channels'])
        self.assertEqual([m['type'] for m in tasks.read_mail(clock.id)], ['update'])
        self.assertTrue(tasks.request_link(direct)['pending'])
        tasks.send_agent(dict(channel='news', message={}))
        self.p.configure('custom', rules, messaging=['to_tasks'])
        self.assertFalse(tasks.read_mail(clock.id))
        self.assertEqual(list(tasks.links.values()), [False])

    def test_interface_lookup_and_ambiguous_names_do_not_leak_source_or_guess(self):
        api = dict(accepts=dict(set_text=dict(purpose='Update label', params=dict(text='string'), reply='ok')),
                   emits=['changed'])
        spec = dict(kind='custom_python', hook='on_message', code='def on_message(ctx): return {}',
                    name='Paper Post', interface=api)
        self.p.configure('custom', [Terms.unrestricted(k) for k in ('task', 'overlay', 'python')], messaging=['to_tasks'])
        first = self.tasks.start(spec)
        self.tasks.start(dict(spec, name='Other'))
        self.tasks.request_link(dict(sender='agent', recipient='paper post', alias='note'))
        result = self.tasks.execute('task_list', dict(query='paper', include=['messages', 'status']))
        entry, = result['tasks']
        self.assertEqual(entry['untrusted_interface'], api)
        self.assertEqual(entry['message_types'], ['set_text'])
        self.assertNotIn('links', result)
        self.assertNotIn('permissions', entry)
        self.assertNotIn('on_message', str(result))
        second = self.tasks.start(spec)
        with self.assertRaisesRegex(ValueError, f'{first.id}.*{second.id}'):
            self.tasks.execute('task_send', dict(id='Paper Post', message={}))
        self.tasks.execute('task_send', dict(id='note', message={}))
        self.assertEqual(len(self.tasks.read_mail(first.id)), 1)
        self.assertFalse(self.tasks.read_mail(second.id))
        page = self.tasks.execute('task_list', dict(limit=1, offset=1, include=[]))
        self.assertEqual((page['next_offset'], page['total']), (2, 3))
        with self.assertRaises(ValueError):
            self.tasks.start(dict(spec, interface=dict(accepts={'fake': {'grant': 'python'}})))

    def test_first_send_binds_pending_body_to_exact_offer_and_active_retry_key(self):
        task = self.stream(True).task
        send = self.tasks.send_agent
        item = dict(id='live', key='first', message={'value': 1})
        self.assertTrue(send(item)['pending'])
        self.assertTrue(send(item)['duplicate'])
        item['message']['value'] = 2
        with self.assertRaisesRegex(ValueError, 'fresh key'):
            send(item)
        self.p.configure('custom', [], messaging=['to_tasks'])
        self.assertEqual([m['data'] for m in self.tasks.read_mail(task.id)], [{'value': 1}])
        self.p.configure('ask', [])
        self.assertTrue(send(dict(item, key='second'))['pending'])
        self.tasks.decide_link(next(iter(self.tasks.links)), False)
        self.assertFalse(self.tasks.deferred)
        self.p.configure('custom', [], messaging=['to_tasks'])
        self.assertTrue(send(dict(item, key='third'))['pending'])
        self.tasks.decide_link(next(iter(self.tasks.links)), True)
        self.assertEqual(len(self.tasks.read_mail(task.id)), 1)

    def test_no_name_fallback_for_removed_ids_or_retry_retargeting_during_approval(self):
        self.p.configure('custom', [Terms('task'), Terms('overlay')], messaging=['to_tasks'])
        old = self.tasks.start(dict(kind='clock'))
        self.tasks.update(old.id, 1, dict(action='remove'))
        replacement = self.tasks.start(dict(kind='clock', name=old.id))
        send = self.tasks.send_agent
        with self.assertRaisesRegex(ValueError, 'Unknown task ID'):
            send(dict(id=old.id, message={}))
        other = self.tasks.start(dict(kind='stopwatch'))
        self.assertTrue(send(dict(id=other.id, key='busy', message={}, wait_for_reply=True))['pending'])
        with self.assertRaisesRegex(ValueError, 'fresh key'):
            send(dict(id=replacement.id, key='busy', message={}))
        self.assertFalse(any(r.recipient == replacement.id for r in self.tasks.links))

    def test_links_need_native_approval_and_follow_security_contracts(self):
        task = self.stream(True).task
        args = dict(sender='agent', recipient=task.id)
        item = dict(id=task.id, message={'private': True})
        self.assertTrue(self.tasks.request_link(args)['pending'])
        route, = self.tasks.links
        with self.assertRaises(ValueError):
            self.tasks.bus.send('agent', item)
        self.tasks.decide_link(route, True)
        self.tasks.bus.send('agent', item)
        self.tasks.update(task.id, 1, dict(z_index=44))
        self.assertTrue(self.tasks.request_link(args)['active'])
        self.tasks.update(task.id, 2, dict(action='configure', code='def on_frame(ctx): return None'))
        self.assertFalse(self.tasks.bus.read(task.id))
        with self.assertRaises(ValueError):
            self.tasks.decide_link(route, True)

    def test_permission_revocation_and_stop_clear_agent_mail_and_link_offers(self):
        task = self.stream(True).task
        args = dict(sender=task.id, recipient='agent', delivery='inbox')
        self.tasks.request_link(args)
        route, = self.tasks.links
        self.tasks.decide_link(route, True)
        self.tasks.bus.send(task.id, dict(id='agent', message=dict(type='secret')))
        self.p.revoke(task.id, 'python')
        self.assertFalse(self.tasks.bus.read('agent'))
        self.assertFalse(self.tasks.links)
        req = self.tasks.request_access(task.id, [])
        self.p.decide(req, req.terms)
        self.tasks.request_link(args)
        route, = self.tasks.links
        self.tasks.decide_link(route, True)
        self.tasks.bus.send(task.id, dict(id='agent', message=dict(type='secret')))
        self.tasks.request_link(dict(sender='agent', recipient=task.id))
        self.desktop.control_bridge.stop_tools()
        self.assertFalse(self.tasks.links)
        self.assertFalse(self.tasks.read_mail('agent'))
        with self.assertRaises(ValueError):
            self.tasks.decide_link(route, True)

    def event_consumer(self, source):
        return self.tasks.start(dict(kind='custom_python', source_id=source.id, hook='on_event',
                                     delivery='immediate', code='def on_event(ctx): return {}'))

    def test_consumer_and_pending_request_bind_to_source_contract_not_placement(self):
        source = self.stream(True).task
        first, second = self.event_consumer(source), self.event_consumer(source)
        grant = self.tasks.request_access(first.id, [])
        self.p.decide(grant, grant.terms)
        pending = self.tasks.request_access(second.id, [])
        self.tasks.update(source.id, 1, dict(z_index=44))
        self.assertTrue(self.tasks.permitted(first))
        self.assertIs(self.p.pending[second.id], pending)
        self.tasks.update(source.id, 2, dict(action='configure', code='def on_frame(ctx): return None'))
        with self.assertRaises(ValueError):
            self.p.decide(pending, pending.terms)
        req = self.tasks.request_access(source.id, [])
        self.p.decide(req, req.terms)
        self.assertFalse(self.tasks.permitted(first))
        self.assertNotIn((first.id, 'python'), self.p.grants)
        renewal = self.tasks.request_access(first.id, [])
        self.assertNotEqual(renewal.terms, grant.terms)
        self.tasks.update(source.id, 3, dict(action='remove'))
        self.assertNotIn(first.id, self.p.pending)
        with self.assertRaises(ValueError):
            self.tasks.request_access(first.id, [])

    def test_automatic_task_grants_cannot_bypass_event_sharing_or_wake_choices(self):
        rules = [Terms('task'), Terms('overlay'), Terms('python')]
        self.p.configure('custom', rules, messaging=['to_agent'])
        timer = self.tasks.start(dict(kind='countdown', duration_ms=1, delivery='immediate'))
        consumer = self.event_consumer(timer)
        self.assertTrue(timer.waiting)
        self.p.configure('custom', rules, messaging=['to_agent', 'wake'])
        self.assertFalse(timer.waiting)
        self.assertTrue(consumer.waiting)
        self.p.configure('custom', rules, messaging=['to_agent', 'wake', 'between_tasks'])
        self.assertFalse(consumer.waiting)
        self.tasks.emit(timer, 'expired')
        self.p.configure('custom', rules, messaging=['to_agent', 'between_tasks'])
        self.assertTrue(timer.waiting)
        self.assertFalse(self.tasks.events.take(time.monotonic())['events'])

    def test_source_edit_prompts_for_only_uncovered_consumer_permissions(self):
        self.enterContext(patch('live_tasks.LiveWorker'))
        self.p.configure('custom', [Terms('task'), Terms('overlay')], messaging=['to_agent', 'wake', 'between_tasks'])
        source = self.tasks.start(dict(kind='live', sources=[], monitor=0, code='def on_frame(ctx): pass'))
        consumer = self.event_consumer(source)
        for task in (source, consumer):
            request = self.tasks.request_access(task.id, [])
            self.p.decide(request, request.terms)
        self.tasks.update(source.id, 1, dict(z_index=44))
        self.assertFalse(self.p.pending)
        self.tasks.execute('task_update', dict(id=source.id, revision=2, change=dict(
            action='configure', code='def on_frame(ctx): return None')))
        source_request = self.p.pending[source.id]
        self.p.decide(source_request, source_request.terms)
        self.assertTrue(consumer.waiting)
        renewal = self.p.pending[consumer.id]
        self.assertEqual([t.kind for t in renewal.terms], ['python'])
        self.p.decide(renewal, renewal.terms)
        self.assertTrue(self.tasks.permitted(consumer))
        self.assertFalse(consumer.waiting)
        self.tasks.update(source.id, 3, dict(action='remove'))
        self.assertFalse(self.p.pending)

    def test_agent_resume_does_not_repropose_a_consumers_narrowed_request(self):
        self.enterContext(patch('live_tasks.LiveWorker'))
        self.p.configure('custom', [Terms('task'), Terms('overlay')], messaging=['to_agent', 'wake', 'between_tasks'])
        source = self.tasks.start(dict(kind='live', sources=[], monitor=0, code='def on_frame(ctx): pass'))
        owner = self.event_consumer(source).id
        paused = self.tasks.update(owner, 1, dict(action='pause'))
        for revision in (1, 2):
            self.tasks.update(source.id, revision, dict(action='configure', code=f'def on_frame(ctx): return {revision}'))
        self.p.decide(self.p.pending[owner], [])
        narrow = self.tasks.request_access(owner, [Terms('python', total=2)])
        self.p.revoke(owner, 'overlay')

        result = self.tasks.execute('task_update', dict(id=owner, revision=paused.revision, change=dict(action='resume')))
        updated = self.p.pending[owner]
        self.assertEqual((result['revision'], result['status'], result['pending']), (3, 'waiting', updated.id))
        self.assertEqual(updated.terms, (*narrow.terms, Terms('overlay', monitor=0)))
        with self.assertRaises(ValueError):
            self.p.decide(narrow, narrow.terms)
        with self.assertRaisesRegex(ValueError, 'already pending'):
            self.tasks.request_access(owner, [Terms('overlay'), Terms('python', total=3)])
        self.assertIs(self.p.pending[owner], updated)

    def test_withdrawing_source_discards_pending_and_inflight_callback_output(self):
        source = self.stream(True).task
        consumer = self.event_consumer(source)
        req = self.tasks.request_access(consumer.id, [])
        self.p.decide(req, req.terms)
        future = Future()
        submit = self.enterContext(patch.object(self.tasks.pool, 'submit', return_value=future))
        self.tasks.emit(consumer, 'queued')
        self.tasks.emit(source, 'local')
        self.tasks.schedule_callback(consumer, time.monotonic())
        submit.assert_called_once()
        self.p.revoke(source.id, 'python')
        self.assertTrue(consumer.waiting)
        req = self.tasks.request_access(source.id, [])
        self.p.decide(req, req.terms)
        future.set_result(dict(event='late', state=dict(private=True)))
        self.tasks.collect_callbacks()
        self.tasks.schedule_callback(consumer, time.monotonic())
        submit.assert_called_once()
        self.assertFalse(consumer.state)
        self.assertFalse(any(e['task'] == consumer.id and e['event'] != 'permission_decision'
                             for e in self.tasks.events.take(time.monotonic())['events']))

    def test_paused_source_discards_outputs_and_resumes_with_fresh_events_only(self):
        source = self.stream(True).task
        consumer = self.event_consumer(source)
        req = self.tasks.request_access(consumer.id, [])
        self.p.decide(req, req.terms)
        self.tasks.events.take(time.monotonic())
        late, fresh = Future(), Future()
        submit = self.enterContext(patch.object(self.tasks.pool, 'submit', side_effect=[late, fresh]))
        self.tasks.emit(consumer, 'queued')
        self.tasks.emit(source, 'old')
        self.tasks.schedule_callback(consumer, time.monotonic())
        paused = self.tasks.update(source.id, source.revision, dict(action='pause'))
        self.assertTrue(consumer.waiting)
        self.assertFalse(self.tasks.events.take(time.monotonic())['events'])
        resumed = self.tasks.update(source.id, paused.revision, dict(action='resume'))
        self.assertFalse(consumer.waiting)
        late.set_result(dict(event='late', state=dict(private=True)))
        self.tasks.collect_callbacks()
        self.tasks.schedule_callback(consumer, time.monotonic())
        submit.assert_called_once()
        self.assertFalse(consumer.state)
        self.tasks.emit(resumed, 'new')
        self.tasks.schedule_callback(consumer, time.monotonic())
        fresh.set_result(dict(event='fresh'))
        self.tasks.collect_callbacks()
        self.assertEqual([e['event'] for e in self.tasks.events.take(time.monotonic())['events']], ['fresh'])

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
        self.assertFalse(self.p.pending)
        resumed = self.tasks.update(identity, 2, dict(action='resume'))
        self.assertEqual(resumed.display_status, 'waiting')
        req = self.p.pending[identity]
        self.p.decide(req, req.terms)
        self.assertIn(identity, self.tasks.layers)

    def test_local_events_and_script_errors_stay_out_of_agent_reports(self):
        s = self.stream(True)
        task = s.task
        self.tasks.fail(task, RuntimeError('private observation'))
        self.tasks.emit(task, 'private_event')
        native = task.describe(self.tasks.clock(), native=True)
        self.assertEqual(native['last_event']['event'], 'private_event')
        self.assertEqual(native['error'], 'private observation')
        listing, = self.tasks.execute('task_list', {})['tasks']
        self.assertCountEqual(listing['permissions'], ['task', 'overlay', 'python'])
        for report in listing, self.tasks.health(task.id):
            self.assertTrue(report['failed'])
            self.assertNotIn('private', str(report))
        self.assertNotIn('private', str(self.tasks.events.take(time.monotonic())))

    def test_start_retries_report_existing_approval_without_requesting_again(self):
        args = dict(key='timer', spec=dict(kind='clock'))
        original = self.tasks.execute('task_start', args)
        owner = original['id']
        request = self.p.pending[owner]
        self.assertEqual(self.tasks.execute('task_start', args)['pending'], request.id)
        self.p.decide(request, request.terms)
        self.tasks.update(owner, 1, dict(action='pause'))
        self.p.manage(self.p.grants[owner, 'overlay'], enabled=False)
        for state in ('disabled', 'revoked'):
            if state == 'revoked':
                self.p.revoke(owner, 'overlay')
            retry = self.tasks.execute('task_start', args)
            self.assertEqual((retry['id'], retry['revision'], retry['status']), (owner, 2, 'paused'))
            self.assertNotIn('pending', retry)
            self.assertNotIn(owner, self.p.pending)

    def test_paused_live_retarget_still_requests_approval_without_starting(self):
        spec = dict(kind='live', monitor=0, sources=[dict(name='pic', monitor=0)], views=[dict(source='pic')])
        owner = self.tasks.execute('task_start', dict(spec=spec))['id']
        original = self.p.pending[owner]
        self.p.decide(original, original.terms)
        self.tasks.update(owner, 1, dict(action='pause'))
        result = self.tasks.execute('task_update', dict(id=owner, revision=2,
                                    change=dict(action='configure', monitors=[0, 2])))
        self.assertEqual(result['status'], 'paused')
        self.assertEqual(result['pending'], self.p.pending[owner].id)
        self.assertNotEqual(result['pending'], original.id)
        self.assertNotIn(owner, self.tasks.live.streams)

    def test_retargeting_replaces_the_whole_drawing_scope_and_requires_fresh_approval(self):
        worker = self.enterContext(patch('live_tasks.LiveWorker'))
        spec = dict(kind='live', sources=[], monitor=0, output=[1, 2, 30, 40], code='def on_frame(ctx): pass')
        owner = self.tasks.execute('task_start', dict(spec=spec))['id']
        original = self.p.pending[owner]
        self.p.decide(original, original.terms)

        def configure(revision, **fields):
            return self.tasks.execute('task_update', dict(id=owner, revision=revision,
                                                         change=dict(action='configure', **fields)))

        selected = configure(1, monitors=[0, 2])
        self.assertNotIn('monitor', selected)
        self.assertIsNone(selected['output'])
        self.assertEqual(selected['status'], 'waiting')
        self.assertNotIn(owner, self.tasks.live.streams)
        worker.return_value.close.assert_called_once()
        request = self.p.pending[owner]
        self.assertEqual(selected['pending'], request.id)
        self.assertCountEqual([t.kind for t in request.terms], ['task', 'overlay', 'python'])
        overlay, = [t for t in request.terms if t.kind == 'overlay']
        self.assertEqual(overlay.monitors, (0, 2))
        self.assertIn('monitors 0, 2', overlay.describe())
        self.p.decide(request, request.terms)
        with self.assertRaises(ValueError):
            configure(2, monitors='all', monitor=0)
        self.assertIn(owner, self.tasks.live.streams)
        expanded = configure(2, monitors='all')
        self.assertEqual(expanded['status'], 'waiting')
        self.assertFalse(self.p.grants)
        stale = self.p.pending[owner]
        self.assertIn('desktop-wide', next(t.describe() for t in stale.terms if t.kind == 'overlay'))
        single = configure(3, monitor=1, output=[3, 4, 20, 10])
        self.assertNotIn('monitors', single)
        self.assertEqual(single['monitor'], 1)
        with self.assertRaises(ValueError):
            self.p.decide(stale, stale.terms)
        self.assertNotIn(owner, self.tasks.live.streams)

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
