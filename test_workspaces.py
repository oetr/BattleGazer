import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
import unittest
from unittest.mock import Mock

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
os.environ.setdefault('QTWEBENGINE_DISABLE_SANDBOX', '1')
from PySide6.QtCore import QEvent, QSettings
from PySide6.QtWidgets import QApplication, QCheckBox, QLabel, QLineEdit, QListWidget, QPlainTextEdit, QPushButton

from conversation_window import ConversationHistory, create_conversation_window
from desktop_control import CANVAS_Z, monitor_layout
from gaze_overlay import DesktopController, DesktopControlBridge, OverlayApplication, VoiceUpdateBridge, paint_annotation
from permissions import AGENT, Terms
from task_layers import LayerTasks, canvas
from workspaces import WorkspaceStore


class WorkspaceTests(unittest.TestCase):
    def setUp(self):
        self.desktop = d = OverlayApplication.__new__(OverlayApplication)
        d.application = QApplication.instance() or QApplication([])
        self.addCleanup(d.application.sendPostedEvents, None, QEvent.Type.DeferredDelete)
        d.monitor_layout = monitor_layout(d.application.screens())
        d.screen_geometries = [s[3] for s in d.monitor_layout]
        d.geometry = d.screen_geometries[0]
        d.protected_windows = []
        d.overlay = Mock(task_layers={}, canvas_z=CANVAS_Z.copy(), annotation_canvas=canvas(100, 100))
        d.control_bridge = self.bridge = DesktopControlBridge(DesktopController(d), python_mode='control')
        d.tasks = LayerTasks(d, paint_annotation)
        self.addCleanup(lambda: d.tasks.close())
        self.path = str(Path(self.enterContext(TemporaryDirectory())) / 'workspace.ini')
        d.conversation_settings = QSettings(self.path, QSettings.Format.IniFormat)
        self.store = d.workspaces = WorkspaceStore(d.conversation_settings, d)

    def prepare_session(self):
        d = self.desktop
        d.key_hold, d.mouse_hold, d.timed_scroller = Mock(), Mock(), Mock()
        d.pending_typed_ids, d.pending_typed_messages = [], []
        d.microphone = d.voice = None
        d.microphone_muted, d.microphone_available, d.microphone_pending = True, False, False
        d.microphone_request_generation, d.microphone_status = 0, 'Muted'
        d.voice_updates = VoiceUpdateBridge(d._apply_voice_update)
        d.conversation_metadata_state = {}
        d.conversation_history = ConversationHistory()
        d.conversation_window = Mock()
        d.active_devices = {}
        self.bridge.access.updated = d.permissions_changed
        self.bridge.load_permissions(d.conversation_settings)

    def send(self, command, **args):
        b = self.bridge
        env = dict(done=Event(), expired=Event(), generation=b.generation, cancelled=b.cancelled,
                   request=dict(command=command, **args))
        b.execute(env)
        return env['response']

    def test_switch_ends_authority_and_mail_without_erasing_launch_settings(self):
        self.prepare_session()
        b, d = self.bridge, self.desktop
        p = b.permissions
        p.configure('custom', [Terms('overlay'), Terms('task')], messaging=['to_tasks'])
        saved = d.conversation_settings.value(p.settings_key)
        clock = d.tasks.start(dict(kind='clock'))
        d.tasks.execute('task_send', dict(id=clock.id, message={'text': 'old message'}))
        self.assertTrue(d.tasks.links)
        self.assertIn(clock.id, d.overlay.task_layers)
        d.tasks.start(dict(kind='live', sources=[], monitor=0, code='def on_frame(ctx): pass'))
        p.propose([Terms('capture')])
        d.submit_typed_message('private')
        d.overlay.has_annotations = True
        d.overlay.temporary_canvas = canvas(10, 10)
        before = self.send('agent_state')
        self.store.save('Practice', 'Design a timer')
        d.switch_workspace('Practice')
        after = self.send('agent_state')
        self.assertNotEqual(before['session'], after['session'])
        self.assertNotEqual(before['generation'], after['generation'])
        self.assertEqual(after['workspace'], dict(name='Practice', brief='Design a timer'))
        self.assertIs(d.tasks, b.tasks)
        self.assertFalse(d.tasks.live.streams)
        self.assertFalse(d.tasks.links or d.tasks.read_mail(clock.id))
        self.assertFalse(d.overlay.task_layers or d.overlay.has_annotations or d.overlay.temporary_canvas)
        self.assertFalse(d.take_typed_messages())
        self.assertEqual(p.mode, 'ask')
        self.assertFalse(p.grants or p.rules or p.pending or p.messaging or p.history)
        for command in ('permission_status', 'conversation_event', 'take_typed_messages'):
            result = self.send(command, generation=before['generation'], event=dict(type='tool', id='old', status='completed'))
            self.assertTrue(result['cancelled'])
        d.tasks.update(clock.id, 1, dict(action='resume'))
        self.assertIn(clock.id, p.pending)
        self.assertFalse(d.overlay.task_layers)
        p.configure('custom', [Terms('overlay'), Terms('task')])
        self.assertIn(clock.id, d.overlay.task_layers)
        self.assertEqual(d.conversation_settings.value(p.settings_key), saved)

    def test_workers_are_proposals_until_native_start_and_only_definitions_reload(self):
        self.prepare_session()
        d, b = self.desktop, self.bridge
        spec = dict(name='Ideas', prompt='Offer a hint', backend='local', feeds=['mic', 'system'])
        self.assertFalse(self.send('worker_propose', arguments=spec, generation=b.generation)['ok'])
        d.switch_workspace('Live', new_brief='')
        self.assertTrue(self.send('worker_propose', arguments=spec, generation=b.generation)['ok'])
        worker = b.workers.items['Ideas']
        self.assertFalse(worker.active)
        self.assertFalse(self.send('worker_propose', arguments=dict(spec, prompt='Other'), generation=b.generation)['ok'])
        b.workers.start(worker)
        b.workers.broadcast('Private interview details', b.workers.review_briefing())
        self.store.save('Live', 'brief')
        self.assertNotIn('Private interview', str(self.store.read('Live')))
        d.switch_workspace('Live')
        self.assertFalse(worker.active)
        restored = b.workers.items['Ideas']
        self.assertEqual(restored.spec, worker.spec)
        self.assertFalse(restored.active or restored.history or restored.memory.brief)
        with self.assertRaises(ValueError):
            b.workers.start(worker)

    def test_worker_commands_guard_delegation_refresh_models_and_page_settings(self):
        self.prepare_session()
        d, b = self.desktop, self.bridge
        d.switch_workspace('Live', new_brief='')
        self.addCleanup(b.workers.reset)

        def call(command, **args):
            return self.send('worker_' + command, generation=b.generation, arguments={'name': 'A', **args})

        self.assertTrue(call('propose', prompt='old')['ok'])
        for op in ('get', 'start', 'stop', 'update', 'remove'):
            self.assertFalse(call(op, confirm=True)['ok'])
        b.workers.delegate(['codex'], ['mic'])
        self.assertFalse(call('start')['ok'])
        old = b.workers.items['A']
        prompt = 'p' * 3000
        self.assertTrue(call('update', change=dict(backend='codex', prompt=prompt))['ok'])
        with self.assertRaises(ValueError):
            b.workers.start(old)
        first = call('get')
        self.assertLess(len(first['spec']['prompt']), len(prompt))
        self.assertEqual(first['spec']['prompt'] + call('get', offset=first['next_offset'])['spec']['prompt'], prompt)
        self.assertTrue(call('start')['ok'])
        current = b.workers.items['A']
        current.briefing('old private context')
        self.assertFalse(call('update', change=dict(backend='local'))['ok'])
        self.assertTrue(current.active)
        self.assertTrue(call('update', change=dict(model='new'))['ok'])
        new = b.workers.items['A']
        self.assertFalse(current.active)
        self.assertTrue(new.active and new.delegated)
        self.assertEqual(new.messages(), [dict(role='system', content=prompt)])
        self.assertTrue(call('start', fresh=True)['ok'])
        self.assertFalse(new.active)
        self.assertTrue(call('stop')['ok'])
        self.assertTrue(call('propose', name='B', prompt='Test', backend='codex', start=True)['ok'])
        page = self.send('worker_status', generation=b.generation, arguments=dict(limit=1))
        self.assertEqual((page['total'], page['running'], page['next_offset']), (2, 1, 1))
        self.assertEqual(page['workers'][0]['last_stop']['reason'], 'Stopped by main agent')
        self.assertNotIn(prompt, str(page))
        self.assertFalse(call('remove')['ok'])
        self.assertTrue(call('remove', confirm=True)['ok'])
        self.assertEqual(list(b.workers.items), ['B'])

    def test_assignments_use_a_delegated_mailbox_without_audio_or_task_routes(self):
        self.prepare_session()
        d, b = self.desktop, self.bridge
        d.switch_workspace('Live', new_brief='')
        self.addCleanup(b.workers.reset)
        b.workers.delegate(['local'], [])
        worker = b.workers.configure(dict(name='agent', prompt='Summarize', feeds=[]))
        worker.send = Mock()

        def assign(text):
            return self.send('worker_send', generation=b.generation, arguments=dict(name='agent', text=text))

        b.workers.start(worker)
        self.assertFalse(assign('Not delegated')['ok'])
        b.workers.stop(worker)
        b.workers.start(worker, delegated=True)
        for text in [' ', 'x' * 2049, '😊' * 1500]:
            self.assertFalse(assign(text)['ok'])
        worker.receive('mic', dict(status='final', id='one', text='Ignored'))
        self.assertTrue(worker.can_probe())
        self.assertTrue(assign('Summarize these notes')['ok'])
        self.assertFalse(worker.can_probe())
        b.workers.tick()
        messages = worker.send.call_args.args[0]['messages']
        self.assertEqual([m['content'] for m in messages], ['Summarize', 'Main agent: Summarize these notes'])
        self.assertFalse(b.tasks.bus.routes or b.workers.system.voice or b.permissions.get(AGENT, 'microphone'))
        self.assertTrue(assign('Next')['ok'])
        worker.complete('First answer')
        self.assertEqual(worker.read_reply()['text'], 'First answer')
        b.workers.stop(worker)
        self.assertFalse(assign('Stopped')['ok'])
        b.workers.start(worker, delegated=True)
        b.workers.tick()
        worker.send.assert_called_once()

    def test_native_replies_and_briefing_do_not_transfer_to_matching_delegation(self):
        self.prepare_session()
        self.desktop.switch_workspace('Live', new_brief='')
        workers = self.bridge.workers
        self.addCleanup(workers.reset)
        worker = workers.configure(dict(name='A', prompt='Summarize'))
        workers.start(worker)
        worker.send = Mock()
        workers.broadcast('Native briefing', workers.review_briefing())
        worker.receive('mic', dict(status='final', id='one', text='Native question'))
        workers.tick()
        worker.complete('Native reply')
        workers.delegate(['local'], ['mic'])
        with self.assertRaises(PermissionError):
            worker.read_reply()
        with self.assertRaises(PermissionError):
            workers.command('worker_read', dict(name='A'))
        with self.assertRaises(PermissionError):
            workers.command('worker_start', dict(name='A'))
        self.assertTrue(worker.active and not worker.delegated)
        workers.stop(worker)
        workers.command('worker_start', dict(name='A'))
        self.assertIsNone(workers.command('worker_read', dict(name='A'))['reply'])
        workers.command('worker_send', dict(name='A', text='Continue'))
        workers.tick()
        self.assertNotIn('Native', str(worker.send.call_args))
        self.assertIn('Native reply', str(worker.history.latest()))

    def linked_workers(self, names):
        self.prepare_session()
        self.desktop.switch_workspace('Live', new_brief='')
        b = self.bridge
        self.addCleanup(b.workers.reset)
        b.workers.delegate(['local'], ['mic'])
        for name in names:
            worker = b.workers.configure(dict(name=name, prompt=name, feeds=['mic'] if name == 'A' else []))
            b.workers.start(worker, delegated=True)
            worker.send = Mock()

        def link(sender, recipient, enabled=True):
            return self.send('worker_link', generation=b.generation,
                             arguments=dict(sender=sender, recipient=recipient, enabled=enabled))

        return link, list(b.workers.items.values())

    def test_stop_preserves_paging_but_reapproval_drops_linked_context_and_old_ids(self):
        link, (a, b) = self.linked_workers('AB')
        workers = self.bridge.workers
        self.assertTrue(link('A', 'B')['ok'])
        a.receive('mic', dict(status='final', id='one', text='Question'))
        workers.tick()
        a.complete('From microphone')
        workers.tick()
        b.complete('Linked reply')
        workers.stop(b)
        reply = workers.command('worker_read', dict(name='B'))
        self.assertEqual(reply['text'], 'Linked reply')
        workers.revoke_delegation()
        workers.delegate(['local'], [])
        page = dict(name='B', reply=reply['reply'], offset=1)
        with self.assertRaises(PermissionError):
            workers.command('worker_read', page)
        workers.start(b, delegated=True)
        with self.assertRaises(ValueError):
            workers.command('worker_read', page)
        workers.command('worker_send', dict(name='B', text='Continue'))
        workers.tick()
        self.assertEqual([m['content'] for m in b.send.call_args.args[0]['messages']],
                         ['B', 'Main agent: Continue'])
        self.assertIn('Linked reply', str(b.history.latest()))

    def test_revoke_all_is_effective_even_if_worker_cleanup_never_runs(self):
        link, (a, b) = self.linked_workers('AB')
        bridge = self.bridge
        workers = bridge.workers
        native = workers.configure(dict(name='Local', prompt='Test', feeds=[]))
        workers.start(native)
        self.assertTrue(link('A', 'B')['ok'])
        workers.command('worker_send', dict(name='A', text='First'))
        workers.tick()
        a.complete('Before revocation')
        self.assertTrue(b.queued)
        page = a.read_reply()['reply']
        a.next_request = 0
        workers.command('worker_send', dict(name='A', text='Second'))
        a.tick()
        self.assertFalse(bridge.permissions.grants)
        old = bridge.generation
        with unittest.mock.patch.object(bridge.permissions, 'retire_workers', side_effect=RuntimeError('cleanup')):
            with self.assertRaisesRegex(RuntimeError, 'cleanup'):
                bridge.permissions.invalidate()
        self.assertIsNone(workers.delegation)
        self.assertFalse(any(w.active or w.can_probe() for w in (a, b, native)))
        with self.assertRaises(PermissionError):
            a.mail.assign('Old endpoint')
        with self.assertRaises(PermissionError):
            b.mail.receive()
        with self.assertRaises(PermissionError):
            a.read_reply(page)
        a.complete('Late answer')
        workers.tick()
        b.send.assert_not_called()
        self.assertNotIn('Late answer', str(a.history.latest()))
        with self.assertRaises(PermissionError):
            workers.command('worker_start', dict(name='A'))
        workers.delegate(['local'], ['mic'])
        self.assertTrue(self.send('worker_start', generation=old, arguments=dict(name='A'))['cancelled'])
        with self.assertRaises(PermissionError):
            workers.command('worker_read', dict(name='A'))
        workers.start(b, delegated=True)
        workers.tick()
        b.send.assert_not_called()

    def test_first_revoke_listener_sees_no_live_endpoints_and_cannot_end_focus(self):
        from task_messages import Route
        _, (worker,) = self.linked_workers('A')
        b = self.bridge
        b.set_focus(True)
        previous = b.tasks.bus
        route = Route('timer', 'layout')
        previous.connect(route)
        previous.send('timer', dict(id='layout', message=dict(text='queued')))
        dispatch = previous.dispatch('timer', [])
        restore = b.permissions.refresh_links

        def reenter(*, reset):
            self.assertTrue(b.focus)
            self.assertFalse(worker.active or b.workers.delegation)
            self.assertFalse(previous.read('layout'))
            with self.assertRaises(PermissionError):
                worker.mail.receive()
            restore(reset=reset)
            raise RuntimeError('listener failed')

        with unittest.mock.patch.object(b.permissions, 'refresh_links', reenter):
            with self.assertRaisesRegex(RuntimeError, 'listener failed'):
                b.permissions.invalidate()
        self.assertTrue(b.focus)
        self.assertTrue(self.send('take_task_events', generation=b.generation)['cancelled'])
        b.tasks.bus.connect(route)
        with self.assertRaises(ValueError):
            b.tasks.bus.send('timer', dict(id='layout', message=dict(text='late')), dispatch=dispatch)
        self.assertFalse(b.tasks.bus.read('layout'))
        b.set_focus(False)
        self.assertTrue(self.send('task_list', generation=b.generation, arguments={})['ok'])

    def test_interrupted_reconfiguration_cannot_restart_under_a_replacement_delegation(self):
        _, (worker,) = self.linked_workers('A')
        workers = self.bridge.workers

        def reapprove():
            workers.revoke_delegation()
            workers.delegate(['local'], ['mic'])

        worker.model = Mock()
        worker.model.close.side_effect = reapprove
        with self.assertRaises(PermissionError):
            workers.command('worker_update', dict(name='A', change=dict(prompt='Unconfirmed')))
        self.assertFalse(workers.items['A'].active)
        self.assertEqual(workers.command('worker_get', dict(name='A'))['spec']['prompt'], 'A')
        workers.command('worker_start', dict(name='A'))
        self.assertTrue(worker.active)

    def test_links_reject_cycles_and_do_not_retarget_inflight_or_queued_replies(self):
        link, (a, b, c) = self.linked_workers('ABC')
        workers = self.bridge.workers
        self.assertTrue(link('A', 'B')['ok'])
        self.assertTrue(link('B', 'C')['ok'])
        self.assertFalse(link('C', 'A')['ok'])
        self.assertFalse(link('C', 'C')['ok'])
        self.assertEqual(workers.command('worker_get', dict(name='A'))['forwards_to'], ['B'])
        workers.command('worker_send', dict(name='A', text='First'))
        workers.tick()
        self.assertTrue(link('A', 'B', False)['ok'])
        self.assertTrue(link('A', 'B')['ok'])
        a.complete('Before relinking')
        workers.tick()
        b.send.assert_not_called()
        a.next_request = 0
        workers.command('worker_send', dict(name='A', text='Second'))
        workers.tick()
        a.complete('😊' * 2000)
        workers.tick()
        self.assertEqual(b.send.call_args.args[0]['messages'][-1]['content'], 'Worker A: ' + '😊' * 599 + '…')
        b.complete('Queued')
        self.assertTrue(c.queued)
        b.stop('Model process stopped')
        workers.tick()
        c.send.assert_not_called()
        self.assertFalse(link('B', 'C')['ok'])
        self.assertEqual(workers.command('worker_get', dict(name='A'))['forwards_to'], [])

    def test_focus_links_forward_privately_without_replaying_mail_or_late_answers(self):
        link, (a, b, c) = self.linked_workers('ABC')
        bridge = self.bridge
        self.assertTrue(link('A', 'B')['ok'])
        self.assertTrue(link('B', 'C')['ok'])
        bridge.set_focus(True)
        self.assertTrue(link('A', 'C')['cancelled'])
        a.receive('mic', dict(id='one', status='final', text='Private question'))
        bridge.workers.tick()
        a.complete('Private observation')
        bridge.workers.tick()
        self.assertIn('Worker A: Private observation', str(b.send.call_args))
        b.complete('Private second hop')
        self.assertTrue(c.queued)
        a.next_request = 0
        a.receive('mic', dict(id='two', status='final', text='Private follow-up'))
        a.tick()
        bridge.set_focus(False)
        a.complete('Private late answer')
        for worker in (a, b, c):
            self.assertFalse(worker.queued)
            self.assertIsNone(worker.read_reply()['reply'])
            self.assertNotIn('Private', str(worker.messages()))
            worker.next_request = 0
        a.receive('mic', dict(id='three', status='final', text='Public question'))
        bridge.workers.tick()
        a.complete('Public answer')
        bridge.workers.tick()
        self.assertIn('Worker A: Public answer', str(b.send.call_args))
        self.assertNotIn('Private', str(b.send.call_args))
        b.complete(' ')
        self.assertFalse(c.queued)

    def test_focus_blocks_main_without_suspending_workers_or_layout(self):
        from voice_input import VoiceInput
        self.prepare_session()
        d, b = self.desktop, self.bridge
        d.switch_workspace('Live', new_brief='')
        worker = b.workers.configure(dict(name='Helper', prompt='Suggest'))
        b.workers.start(worker)
        d._refresh_voice_snapshot = Mock()
        d.voice = VoiceInput(on_transcription=d._apply_voice_update)
        d.microphone = Mock()
        b.permissions.enable_microphone()
        d.submit_typed_message('old')
        current = b.generation
        with unittest.mock.patch.object(d.tasks, 'suspend') as suspend:
            b.set_focus(True)
            self.assertTrue(self.send('agent_state')['stopped'])
            self.assertNotEqual(current, b.generation)
            for command in ('stop_all_tools', 'permission_status', 'speech_events', 'take_typed_messages'):
                self.assertTrue(self.send(command, generation=b.generation)['cancelled'])
            self.assertFalse(b.cancelled.is_set())
            d.voice._finalize('Only the helper hears this')
            self.assertIn('Only the helper hears this', worker.messages()[-1]['content'])
            self.assertEqual(len(d.conversation_history), 1)
            b.set_focus(False)
            suspend.assert_not_called()
        self.assertFalse(d.voice.events_since(0) or d.take_typed_messages())
        d.voice._finalize('Both hear this')
        d.voice.acknowledge(d.voice.revision)
        self.assertIn('Both hear this', worker.messages()[-1]['content'])
        self.assertFalse(self.send('agent_state')['stopped'])
        b.pause_permissions(True)
        self.assertFalse(worker.active)

    def test_worker_read_excludes_briefings_focus_late_results_and_delayed_audio(self):
        self.prepare_session()
        d, b = self.desktop, self.bridge
        d.switch_workspace('Live', new_brief='')
        b.workers.delegate(['codex'], ['mic', 'system'])
        w = b.workers.configure(dict(name='A', prompt='Test', backend='codex', feeds=['mic', 'system']))
        w.send = Mock()
        b.workers.start(w, delegated=True)
        feed = self.start_audio()

        def read(**args):
            return self.send('worker_read', arguments=dict(name='A', **args), generation=b.generation)

        def question(text):
            w.next_request = 0
            w.receive('mic', dict(id='one', status='final', text=text))
            b.workers.tick()
            self.assertIsNotNone(w.started)

        w.briefing('Shared context')
        self.assertIsNone(read()['reply'])
        question('Hello')
        w.complete('Hello' * 500)
        first = read()
        self.assertLess(len(first['text']), 2500)
        b.set_focus(True)
        self.assertTrue(read()['cancelled'])
        w.briefing('Private briefing')
        question('Private question')
        w.complete('Private reply')
        question('Private follow-up')
        feed.voice._finalize('Private system audio')
        d.voice._finalize('Private mic')
        b.set_focus(False)
        d.application.processEvents()
        w.complete('Private late reply')
        self.assertIn('Private late reply', str(w.history.latest()))
        self.assertEqual(read(), first)
        question('Public again')
        self.assertNotIn('Private', str(w.send.call_args))
        w.complete('Public reply')
        last = read()
        self.assertEqual(last['text'], 'Public reply')
        self.assertEqual(last['previous'], first['reply'])
        second = read(reply=first['reply'], offset=first['next_offset'])
        self.assertEqual(first['text'] + second['text'], 'Hello' * 500)
        b.workers.revoke_delegation()
        self.assertFalse(read()['ok'])
        b.workers.delegate(['codex'], ['mic', 'system'])
        self.assertFalse(read(reply=last['reply'])['ok'])

    def test_failed_focus_transitions_stay_closed_and_retry_without_replaying_work(self):
        from task_messages import Route
        from voice_input import VoiceInput
        _, (worker,) = self.linked_workers('A')
        d, b = self.desktop, self.bridge
        d.voice = VoiceInput(on_transcription=d._apply_voice_update)
        d._refresh_voice_snapshot = Mock()
        d.microphone = Mock()
        b.permissions.enable_microphone()
        b.tasks.bus.connect(Route('timer', AGENT, delivery='immediate'))

        def fail(*args, **kwargs):
            self.assertTrue(self.send('agent_state')['stopped'])
            self.assertTrue(self.send('take_task_events', generation=b.generation)['cancelled'])
            raise RuntimeError('interrupted')

        with unittest.mock.patch.object(d, 'take_typed_messages', side_effect=fail):
            with self.assertRaisesRegex(RuntimeError, 'interrupted'):
                b.set_focus(True)
        self.assertTrue(b.focus)
        for owner, method in [(d, 'take_typed_messages'), (b.access, 'refresh_inputs'),
                              (d.microphone, 'restart_capture'), (d.conversation_window, 'set_focus_mode')]:
            with self.subTest(stage=method):
                b.tasks.bus.send('timer', dict(id=AGENT, message=dict(text='Private mail')))
                with unittest.mock.patch.object(owner, method, side_effect=fail):
                    with self.assertRaisesRegex(RuntimeError, 'interrupted'):
                        b.set_focus(False)
                self.assertTrue(b.focus and worker.active)
                self.assertTrue(self.send('task_receive', arguments={}, generation=b.generation)['cancelled'])
                d.voice._finalize('Private audio')
                self.assertFalse(d.voice.events_since(0))
                self.assertIn('Private audio', str(worker.messages()))
                b.set_focus(False)
                self.assertFalse(b.focus)
                self.assertNotIn('Private', str(worker.messages()))
                self.assertFalse(self.send('take_task_events', generation=b.generation).get('messages'))
                b.set_focus(True)

    def test_focus_discards_all_main_mail_without_dropping_task_mail_or_routes(self):
        from task_messages import MAX_PENDING, Route
        self.prepare_session()
        self.desktop.switch_workspace('Live', new_brief='')
        b = self.bridge
        bus = b.tasks.bus
        bus.connect(Route('timer', AGENT, delivery='immediate'))
        bus.connect(Route('notes', AGENT, delivery='inbox'))
        bus.connect(Route('timer', 'layout'))
        b.set_focus(True)
        for i in range(MAX_PENDING):
            bus.send('timer' if i % 2 else 'notes', dict(id=AGENT, message=dict(private=i)))
        bus.send('timer', dict(id='layout', message=dict(text='Keep')))
        b.set_focus(False)

        bus.send('timer', dict(id=AGENT, message=dict(text='New')))
        events = self.send('take_task_events', generation=b.generation)
        self.assertEqual([m['data'] for m in events['messages']], [dict(text='New')])
        self.assertEqual(self.send('task_receive', generation=b.generation, arguments={})['messages'], [])
        self.assertEqual([m['data'] for m in b.tasks.read_mail('layout')], [dict(text='Keep')])

    def test_focus_fences_deferred_main_sends_and_native_decisions_without_a_queue_drain(self):
        self.prepare_session()
        self.desktop.switch_workspace('Live', new_brief='')
        b, tasks = self.bridge, self.desktop.tasks
        b.permissions.configure('custom', [Terms('task'), Terms('overlay')])
        clock = tasks.start(dict(kind='clock'))
        self.assertTrue(tasks.send_agent(dict(id=clock.id, message={'type': 'ping'}))['pending'])
        route, = tasks.links
        b.set_focus(True)
        tasks.events.decisions.append(dict(task=AGENT, event='private'))
        b.set_focus(False)
        tasks.decide_link(route, True)
        self.assertFalse(tasks.read_mail(clock.id))
        self.assertFalse(self.send('take_permission_events', generation=b.generation)['events'])

    def test_retained_script_state_stays_local_until_a_fresh_runtime(self):
        from concurrent.futures import Future
        self.prepare_session()
        d, b = self.desktop, self.bridge
        d.switch_workspace('Live', new_brief='')
        tasks = d.tasks
        spec = dict(kind='custom_python', hook='on_tick', delivery='immediate', code='def on_tick(ctx): return {}')
        task = tasks.start(spec, key='helper')
        clock = tasks.start(dict(kind='clock'))
        for owner in (task.id, clock.id):
            req = tasks.request_access(owner, [])
            b.permissions.decide(req, req.terms)
        for target in (clock.id, AGENT):
            tasks.request_link(dict(sender=task.id, recipient=target, delivery='inbox' if target == AGENT else 'local'))
            tasks.decide_link(next(reversed(tasks.links)), True)
        b.set_focus(True)
        late = Future()
        with unittest.mock.patch.object(tasks.pool, 'submit', return_value=late):
            tasks.schedule_callback(task, tasks.clock())
        b.set_focus(False)
        late.set_result(dict(state={'text': 'private'}, event='private'))
        tasks.collect_callbacks()
        self.assertEqual(task.state, {'text': 'private'})
        task = tasks.update(task.id, 1, dict(action='hide'))
        tasks.emit(task, 'derived')
        tasks.send_outbox(task, [dict(id=target, message=task.state) for target in (clock.id, AGENT)])
        self.assertEqual(tasks.read_mail(clock.id)[0]['data'], {'text': 'private'})
        self.assertFalse(tasks.read_mail(AGENT))
        self.assertFalse(self.send('take_task_events', generation=b.generation)['events'])
        self.assertFalse(self.send('permission_status', arguments=dict(recipient=task.id))['ok'])
        listing = tasks.execute('task_list', dict(query=task.id))
        self.assertFalse(listing['links'])
        entry, = listing['tasks']
        self.assertTrue(entry['local_only'])
        self.assertFalse({'status', 'metrics', 'permissions', 'mailbox', 'failed', 'last_update'} & entry.keys())
        self.assertEqual(tasks.execute('task_start', dict(spec=spec, key='helper')), entry)
        with self.assertRaisesRegex(ValueError, 'local only'):
            tasks.start(dict(spec, hook='on_event', source_id=clock.id, code='def on_event(ctx): return {}'))
        self.store.save('Live', '')
        d.switch_workspace('Live')
        fresh = d.tasks.tasks[task.id]
        self.assertFalse(fresh.state)
        self.assertEqual(d.tasks.execute('task_list', dict(query=task.id))['tasks'][0]['status'], 'suspended')

    def test_focus_does_not_replay_keyboard_or_mouse_events_to_main(self):
        self.prepare_session()
        self.desktop.switch_workspace('Live', new_brief='')
        b = self.bridge
        monitor = b.access.monitor
        monitor.open = monitor.sync = Mock()
        terms = [Terms('keyboard_read', keys=('left',)), Terms('mouse_read', operations=('scroll',))]
        b.permissions.decide(b.permissions.propose(terms), terms)
        b.set_focus(True)
        monitor.record('keyboard', 'left', True)
        monitor.record('keyboard', 'left', False)
        monitor.record('mouse', 'scroll', 3)

        def during_exit(enabled):
            self.assertTrue(b.focus)
            monitor.record('keyboard', 'left', True)
            monitor.record('keyboard', 'left', False)
            monitor.record('mouse', 'scroll', 4)

        with unittest.mock.patch.object(self.desktop.conversation_window, 'set_focus_mode', side_effect=during_exit):
            b.set_focus(False)
        monitor.record('mouse', 'scroll', 1)
        self.assertEqual(self.send('read_input', arguments=dict(device='keyboard'))['events'], [])
        self.assertEqual(self.send('read_input', arguments=dict(device='mouse'))['events'], [('scroll', 1)])

    def start_audio(self):
        from voice_input import VoiceInput
        d, b = self.desktop, self.bridge
        d._refresh_voice_snapshot = Mock()
        d.voice = VoiceInput(on_transcription=d.voice_updates.post)
        d.microphone = Mock()
        b.permissions.enable_microphone()
        self.enterContext(unittest.mock.patch('workspace_audio.shutil.which', return_value='parec'))
        self.enterContext(unittest.mock.patch('workspace_audio.QProcess', side_effect=lambda parent: Mock()))
        self.enterContext(unittest.mock.patch('workspace_audio.VoiceInput.start'))
        self.addCleanup(b.workers.reset)
        b.workers.system.start()
        return b.workers.system

    def test_worker_start_excludes_queued_and_overlapping_speech_on_both_feeds(self):
        self.prepare_session()
        d, workers = self.desktop, self.bridge.workers
        d.switch_workspace('Live', new_brief='')
        early, restarted, late = [workers.configure(dict(name=name, prompt=name, feeds=['mic', 'system']))
                                  for name in ('Early', 'Restarted', 'Late')]
        workers.start(early)
        workers.start(restarted)
        feed = self.start_audio()
        for voice in (d.voice, feed.voice):
            voice._finalize('Queued', event_id='one')
            voice._notify_transcription(dict(type='speech', id='two', status='draft', text='Earlier'))

        workers.stop(restarted)
        workers.start(restarted)
        workers.start(late)
        d.application.processEvents()
        for worker in (restarted, late):
            self.assertFalse(worker.memory.pending)
            self.assertEqual(len(worker.messages()), 1)

        for voice in (d.voice, feed.voice):
            voice._notify_transcription(dict(type='speech', id='three', status='draft', text='New'))
            voice._finalize('Earlier revised', event_id='two')
        d.application.processEvents()
        for worker in (early, restarted, late):
            worker.send = Mock()
            worker.tick()
            messages = worker.send.call_args.args[0]['messages']
            expected = ['mic (unfinished): New', 'system (unfinished): New']
            if worker is early:
                expected += ['mic: Queued', 'system: Queued', 'mic: Earlier revised', 'system: Earlier revised']
            self.assertCountEqual([m['content'] for m in messages[1:]], expected)
        self.assertEqual([e.text for e in d.voice.events_since(0)], ['Queued', 'Earlier revised'])

    def test_worker_join_waits_for_fresh_audio_even_without_an_asr_draft(self):
        self.prepare_session()
        d, workers = self.desktop, self.bridge.workers
        d.switch_workspace('Live', new_brief='')
        early = workers.configure(dict(name='Early', prompt='A', feeds=['mic', 'system']))
        workers.start(early)
        feed = self.start_audio()

        def result(item, text, kind='completed'):
            return json.dumps(dict(type='conversation.item.input_audio_transcription.' + kind,
                                   item_id=item, transcript=text))

        def replies(voice, joining=None):
            yield json.dumps(dict(type='session.updated'))
            voice._audio_generation = voice._generation
            if joining:
                yield result('a', 'Draft', 'delta')
                workers.start(joining)
                yield result('b', 'Already recorded')
                yield result('a', 'Draft finished')
            yield result('c', 'Fresh')
            yield None

        for source, voice in [('mic', d.voice), ('system', feed.voice)]:
            late = workers.configure(dict(name=source, prompt='B', feeds=[source]))
            socket = Mock()
            ws = Mock(WebSocket=Mock(return_value=socket), WebSocketTimeoutException=TimeoutError)
            with unittest.mock.patch.dict('sys.modules', websocket=ws), unittest.mock.patch.object(voice, '_send_audio'):
                socket.recv.side_effect = replies(voice, late)
                voice._listen_session()
                socket.recv.side_effect = replies(voice)
                voice._listen_session()
            d.application.processEvents()
            self.assertEqual([m['content'] for m in late.messages()], ['B', f'{source}: Fresh'])
            self.assertEqual([m['content'] for m in early.messages()[-3:]],
                             [f'{source}: Already recorded', f'{source}: Draft finished', f'{source}: Fresh'])

    def test_worker_start_excludes_delayed_capture_reads_from_fresh_asr(self):
        from PySide6.QtCore import QBuffer, QIODevice, QTimer
        from microphone import MicrophoneCapture

        def buffered(data):
            device = QBuffer()
            device.setData(data)
            device.open(QIODevice.OpenModeFlag.ReadOnly)
            return device

        self.prepare_session()
        d, workers = self.desktop, self.bridge.workers
        d.switch_workspace('Live', new_brief='')
        early, late = [workers.configure(dict(name=name, prompt=name, feeds=['mic', 'system']))
                       for name in ('Early', 'Late')]
        workers.start(early)
        feed = self.start_audio()
        mic = d.microphone = MicrophoneCapture()
        mic.audioData.connect(d.voice.enqueue_audio)
        old, fresh = (sample * d.voice.AUDIO_CHUNK_BYTES for sample in (b'x', b'y'))
        mic.io_device = buffered(old)
        mic.audio_source = Mock()
        mic.audio_source.format.return_value = mic.audio_format
        mic.audio_source.start.return_value = buffered(fresh)
        feed.process.readAllStandardOutput.return_value = old
        QTimer.singleShot(0, mic._on_ready_read)
        QTimer.singleShot(0, feed.process.readyReadStandardOutput.connect.call_args.args[0])

        workers.start(late)
        for voice in (d.voice, feed.voice):
            voice._session_ready.set()
        d.application.processEvents()
        mic._on_ready_read()
        feed.process.readAllStandardOutput.return_value = fresh
        feed.process.readyReadStandardOutput.connect.call_args.args[0]()
        for voice in (d.voice, feed.voice):
            self.assertEqual(voice._audio_queue.get_nowait()[0], fresh)
            self.assertTrue(voice._audio_queue.empty())

    def test_monitor_mute_finishes_accepted_turns_and_discards_delayed_audio(self):
        self.prepare_session()
        d, workers = self.desktop, self.bridge.workers
        d.switch_workspace('Live', new_brief='')
        worker = workers.configure(dict(name='Notes', prompt='Summarize', feeds=['system']))
        workers.start(worker)
        worker.send = Mock()
        feed = self.start_audio()
        process = feed.process
        feed.voice._notify_transcription(dict(id='a', status='draft', text='First'))
        d.application.processEvents()
        workers.tick()
        worker.send.assert_called_once()
        feed.voice._notify_transcription(dict(id='a', status='draft', text='First extended'))
        d.application.processEvents()
        feed.voice._finalize('Delayed')
        feed.set_muted(True)
        process.kill.assert_called_once()
        self.assertIsNone(feed.process)
        worker.complete('First answer')
        self.assertEqual(worker.history.latest()[0][-1]['text'], 'First answer')
        worker.next_request = 0
        workers.tick()
        self.assertIn('First extended', str(worker.send.call_args))
        worker.complete('Second answer')
        feed.set_muted(False)
        process.readAllStandardOutput.return_value = b'x' * 3200
        process.readyReadStandardOutput.connect.call_args.args[0]()
        process.readAllStandardOutput.assert_not_called()
        self.assertIsNot(feed.process, process)
        feed.voice._finalize('Live')
        d.application.processEvents()
        self.assertEqual([m['content'] for m in worker.messages()],
                         ['Summarize', 'First answer', 'Second answer', 'system: Live'])

    def test_global_mute_drops_old_audio_on_both_feeds_but_keeps_worker_mail_and_finals(self):
        self.prepare_session()
        d, b = self.desktop, self.bridge
        d.switch_workspace('Live', new_brief='')
        workers = b.workers
        workers.delegate(['local'], ['mic', 'system'])
        worker = workers.configure(dict(name='Notes', prompt='Summarize', feeds=['mic', 'system']))
        workers.start(worker, delegated=True)
        worker.send = Mock()
        feed = self.start_audio()
        d.voice._finalize('Accepted', event_id='first')
        d.application.processEvents()
        workers.command('worker_send', dict(name='Notes', text='Assignment'))
        for voice in (d.voice, feed.voice):
            voice._finalize('Queued before mute', event_id='delayed')
        self.assertTrue(self.send('mute_microphone', generation=b.generation)['ok'])
        self.assertTrue(worker.active and d.voice.muted and feed.muted)
        self.assertIsNone(feed.process)
        self.assertFalse(d.voice.events_since(0))
        for voice in (d.voice, feed.voice):
            self.assertFalse(voice._finalize('Muted'))
        workers.tick()
        self.assertEqual([m['content'] for m in worker.send.call_args.args[0]['messages']],
                         ['Summarize', 'mic: Accepted', 'Main agent: Assignment'])
        d.set_audio_muted(False, d.microphone_request_generation + 1)
        d.voice._finalize('Live mic', event_id='new')
        feed.voice._finalize('Live system')
        d.application.processEvents()
        self.assertEqual([e.text for e in d.voice.events_since(0)], ['Live mic'])
        self.assertEqual([m['text'] for m in d.conversation_history.latest()[0]], ['Accepted', 'Live mic'])
        self.assertEqual([m['content'] for m in worker.messages()[3:]], ['mic: Live mic', 'system: Live system'])

    def test_conversation_only_resume_keeps_workers_and_playback_stopped(self):
        panel = self.window().workspace_panel
        d, b = self.desktop, self.bridge
        d.switch_workspace('Live', new_brief='')
        worker = b.workers.configure(dict(name='Notes', prompt='Summarize', feeds=['system']))
        b.workers.start(worker)
        feed = self.start_audio()
        b.pause_permissions(True)
        panel.toggle.click()
        self.click('Workers')
        self.click('Audio and preflight')
        self.click('Mute all audio')
        self.assertTrue(d.voice.muted)
        self.click('Resume audio')
        self.assertFalse(d.voice.muted)
        self.assertTrue(b.permissions.paused and b.cancelled.is_set())
        self.assertFalse(worker.active or feed.voice or feed.process)
        d.voice._finalize('Still talking')
        self.assertEqual([e.text for e in d.voice.events_since(0)], ['Still talking'])

    def test_mute_and_focus_clear_public_drafts_without_publishing_private_updates(self):
        from voice_input import VoiceInput
        self.prepare_session()
        d, b = self.desktop, self.bridge
        d.switch_workspace('Live', new_brief='')
        d._refresh_voice_snapshot = Mock()
        d.voice = voice = VoiceInput(on_transcription=d.voice_updates.post)
        d.microphone = Mock()
        b.permissions.enable_microphone()
        voice._finalize('Final', event_id='accepted')
        voice._connection = object()
        voice._transcription_drafts['item'] = 'draft', 'Unfinished'
        voice._notify_transcription(dict(type='speech', id='draft', status='draft', text='Unfinished'))
        d.application.processEvents()
        self.assertEqual(len(d.conversation_history), 2)
        d.mute_microphone()
        d.application.processEvents()
        self.assertEqual([e['text'] for e in d.conversation_history.latest()[0]], ['Final'])
        d.set_audio_muted(False, d.microphone_request_generation + 1)
        voice._connection = None
        voice._restart_for_main.clear()
        for identifier in ('visible', 'queued'):
            voice._notify_transcription(dict(type='speech', id=identifier, status='draft', text=identifier))
            if identifier == 'visible':
                d.application.processEvents()
        b.set_focus(True)
        voice._notify_transcription(dict(type='speech', id='private', status='draft', text='Private'))
        b.set_focus(False)
        d.application.processEvents()
        self.assertEqual([e['text'] for e in d.conversation_history.latest()[0]], ['Final'])
        self.assertNotIn('private', str(d.conversation_window.publish.call_args_list))

    def test_header_resumes_only_system_audio_after_mic_revocation(self):
        window = self.window()
        d, b = self.desktop, self.bridge
        d.switch_workspace('Live', new_brief='')
        worker = b.workers.configure(dict(name='Notes', prompt='Summarize', feeds=['system']))
        b.workers.start(worker)
        feed = self.start_audio()
        window.microphone_button.click()
        self.assertTrue(d.voice.muted and feed.muted)
        b.permissions.revoke(AGENT, 'microphone')
        self.assertEqual(window.microphone_button.accessibleName(), 'Resume system audio')
        d.microphone.start.reset_mock()
        for _ in range(2):
            window.microphone_button.click()
            self.assertIsNotNone(feed.process)
            self.assertIsNone(b.permissions.get(AGENT, 'microphone'))
            self.assertTrue(d.voice.muted)
            self.assertEqual(window.microphone_button.accessibleName(), 'Mute all audio')
            window.microphone_button.click()
            self.assertIsNone(feed.process)
        d.microphone.start.assert_not_called()
        b.workers.stop(worker)
        self.assertFalse(b.workers.audio_paused)
        self.assertEqual(window.microphone_button.accessibleName(), 'Enable microphone')

    def test_monitor_disconnect_does_not_interrupt_mic_or_replay_old_output(self):
        self.prepare_session()
        d, b = self.desktop, self.bridge
        d.switch_workspace('Live', new_brief='')
        workers = b.workers
        a = workers.configure(dict(name='Mic', prompt='A'))
        b_worker = workers.configure(dict(name='Both', prompt='B', feeds=['mic', 'system']))
        workers.start(a)
        workers.start(b_worker)
        feed = self.start_audio()
        feed.voice._finalize('Call audio')
        d.application.processEvents()
        feed.voice._finalize('Stale')
        feed.process.finished.connect.call_args.args[0]()
        self.assertIn('disconnected', feed.health()['status'])
        feed.start()
        d.voice._finalize('My voice')
        d.application.processEvents()
        self.assertEqual([m['content'] for m in a.messages()], ['A', 'mic: My voice'])
        self.assertEqual([m['content'] for m in b_worker.messages()], ['B', 'system: Call audio', 'mic: My voice'])
        b.set_enabled(False)
        self.assertIsNone(feed.process)
        self.assertFalse(a.active or b_worker.active)

    def test_native_worker_capture_contract_is_fixed_and_revocable(self):
        self.prepare_session()
        d, b = self.desktop, self.bridge
        d.switch_workspace('Live', new_brief='')
        w = b.workers.configure(dict(name='Reader', prompt='Observe', capture=dict(monitor=0, region=[2, 4, 20, 10])))
        b.workers.start(w)
        d.capture_monitor = Mock(return_value=dict(image='sample'))
        self.assertEqual(b.workers.capture(w), 'data:image/png;base64,sample')
        monitor, request = d.capture_monitor.call_args.args
        self.assertEqual((monitor, request['x'], request['y'], request['width'], request['height']), (0, 2, 4, 20, 10))
        self.assertFalse(b.permissions.get(AGENT, 'capture'))
        b.permissions.revoke(w.owner, 'capture')
        self.assertFalse(w.active)
        self.assertTrue(w.error)

    def test_worker_capture_survives_focus_transition_but_not_revocation(self):
        self.prepare_session()
        self.desktop.switch_workspace('Live', new_brief='')
        b = self.bridge
        scope = dict(monitor=0, region=[2, 4, 20, 10])
        worker = b.workers.configure(dict(name='Reader', prompt='Observe', capture=scope))
        worker.send = Mock()
        b.workers.start(worker)

        def capture(monitor, request, *, raw=False):
            if not b.focus:
                b.set_focus(True)
            else:
                b.permissions.revoke(worker.owner, 'capture')
            return dict(image='sample')

        self.desktop.capture_monitor = capture
        worker.receive('mic', dict(id='one', status='final', text='First'))
        b.workers.tick()
        worker.send.assert_called_once()
        image = worker.send.call_args.args[0]['messages'][-1]['content'][0]
        self.assertEqual(image['image_url']['url'], 'data:image/png;base64,sample')
        worker.complete('Reply')
        worker.next_request = 0
        worker.receive('mic', dict(id='two', status='final', text='Second'))
        b.workers.tick()
        worker.send.assert_called_once()
        self.assertFalse(worker.active)
        self.assertIn('revoked', worker.status)

    def test_failed_worker_start_withdraws_its_capture_request(self):
        self.prepare_session()
        self.desktop.switch_workspace('Live', new_brief='')
        workers = self.bridge.workers
        scope = dict(monitor=len(self.desktop.screen_geometries), region=[0, 0, 40, 30])
        worker = workers.configure(dict(name='Reader', prompt='Observe', capture=scope))
        with self.assertRaisesRegex(ValueError, 'monitor'):
            workers.start(worker)
        self.assertFalse(worker.active)
        self.assertNotIn(worker.owner, self.bridge.permissions.pending)
        self.assertNotIn((worker.owner, 'capture'), self.bridge.permissions.grants)

    def test_workspace_rejects_launch_restore_without_consuming_key_or_revision(self):
        self.prepare_session()
        self.desktop.switch_workspace('Practice', new_brief='')
        tasks = self.desktop.tasks
        with self.assertRaisesRegex(ValueError, 'workspace'):
            tasks.execute('task_start', dict(key='timer', spec=dict(kind='clock', restore=True)))
        self.assertFalse(tasks.tasks or self.bridge.permissions.pending)
        clock = tasks.execute('task_start', dict(key='timer', spec=dict(kind='clock', restore=False)))
        with self.assertRaisesRegex(ValueError, 'workspace'):
            tasks.execute('task_update', dict(id=clock['id'], revision=clock['revision'], change=dict(restore=True)))
        saved, = tasks.execute('task_list', {})['tasks']
        self.assertEqual(saved['revision'], clock['revision'])
        self.assertFalse(saved['restore'])

    def test_interrupted_tool_batch_cannot_leave_new_workspace_blocked(self):
        self.prepare_session()
        self.store.save('Blank', '', blank=True)
        self.assertTrue(self.send('stop_all_tools')['ok'])
        self.desktop.switch_workspace('Blank')
        self.assertTrue(self.send('task_list', generation=self.bridge.generation, arguments={})['ok'])

    def test_focus_honors_a_pending_batch_stop_without_blocking_new_work(self):
        self.prepare_session()
        self.desktop.switch_workspace('Live', new_brief='')
        b = self.bridge
        worker = b.workers.configure(dict(name='Helper', prompt='Suggest'))
        b.workers.start(worker)
        old = b.generation
        b.cancelled.set()  # The socket signals Stop before dispatching it to Qt.
        b.set_focus(True)
        self.assertFalse(worker.active)
        self.assertTrue(self.send('resume_tools', generation=old)['cancelled'])
        b.workers.start(worker)
        self.assertTrue(self.send('stop_all_tools', generation=old)['cancelled'])
        b.set_focus(False)
        self.assertTrue(worker.active)
        self.assertTrue(self.send('task_list', generation=b.generation, arguments={})['ok'])

    def test_terminal_tool_events_survive_pause_and_stop_but_not_reopening(self):
        window = self.window()
        d = self.desktop
        d.switch_workspace('Practice', new_brief='')
        for action in ('pause', 'stop'):
            turn = dict(generation=self.bridge.generation, session=self.bridge.session)
            tool = dict(type='tool', id=action, name='run_python', description='Drawing')
            self.assertTrue(self.send('conversation_event', **turn, event=dict(tool, status='running'))['ok'])
            self.assertTrue(self.send('status', **turn, agent='working')['ok'])
            self.assertIn('Drawing', window.agent_status.accessibleName())
            if action == 'pause':
                self.bridge.pause_permissions(True)
                self.assertEqual(window.agent_status.accessibleName(), '● Ready')
                self.assertTrue(self.send('status', generation=self.bridge.generation, agent='thinking')['ok'])
            else:
                d.set_agent_enabled(False)
            self.assertTrue(self.send('conversation_event', **turn, event=dict(tool, status='running'))['cancelled'])
            end = dict(tool, status='cancelled')
            self.assertTrue(self.send('conversation_event', **turn, event=end)['ok'])
            self.assertEqual(d.conversation_history.latest()[0][-1]['status'], 'cancelled')
            if action == 'pause':
                self.assertEqual(window.agent_status.accessibleName(), '● Thinking…')
                self.bridge.pause_permissions(False)
                self.assertEqual(window.agent_status.accessibleName(), '● Ready')
            else:
                self.assertEqual(window.agent_status.accessibleName(), '■ Stopped')
        d.switch_workspace('Practice')
        self.assertTrue(self.send('conversation_event', **turn, event=end)['cancelled'])
        self.assertFalse(d.conversation_history)

    def test_switch_preserves_native_pause_and_stop(self):
        self.prepare_session()
        self.store.save('Blank', '', blank=True)
        self.bridge.pause_permissions(True)
        self.desktop.set_agent_enabled(False)
        self.desktop.switch_workspace('Blank')
        self.assertTrue(self.bridge.stopped)
        self.assertTrue(self.bridge.permissions.paused)
        self.assertTrue(self.bridge.cancelled.is_set())

    def test_failed_release_does_not_activate_workspace(self):
        self.prepare_session()
        self.store.save('Blank', '', blank=True)
        self.desktop.microphone = Mock(audio_source=None)
        self.desktop.filtered_point = None
        self.desktop.gaze_enabled = True
        self.desktop.set_gaze_active = Mock()
        p = self.bridge.permissions
        p.clock = lambda: 0
        gaze = Terms('gaze', seconds=1)
        p.decide(p.propose([gaze]), [gaze])
        p.enable_microphone()
        self.desktop.microphone.start.assert_called_once()
        self.desktop.submit_typed_message('pending')

        def fail_release():
            p.clock = lambda: 1  # Gaze expires during the failed switch, before microphone cleanup.
            return False

        self.desktop.key_hold.stop.side_effect = fail_release
        old = self.desktop.tasks
        with self.assertRaisesRegex(RuntimeError, 'release'):
            self.desktop.switch_workspace('Blank')
        self.assertNotIn((AGENT, 'gaze'), p.grants)
        self.desktop.microphone.stop.assert_called()
        self.assertTrue(self.desktop.microphone_requested_muted)
        self.assertIsNone(p.get(AGENT, 'microphone'))
        self.assertFalse(self.desktop.take_typed_messages())
        self.desktop.conversation_window.set_agent_enabled.assert_called_with(False)
        with self.assertRaisesRegex(RuntimeError, 'release'):
            self.desktop.switch_workspace('Practice', new_brief='Make a timer')
        self.assertIs(self.bridge.tasks, old)
        self.assertIsNone(self.bridge.workspace)
        self.assertTrue(self.bridge.stopped)
        self.assertEqual(self.store.names(), ['Blank'])
        self.desktop.key_hold.stop.side_effect = None
        self.desktop.key_hold.stop.return_value = True
        self.desktop.switch_workspace('Practice', new_brief='Make a timer')
        self.assertEqual(self.store.current, dict(name='Practice', brief='Make a timer'))

    def test_failed_write_does_not_appear_in_saved_workspaces(self):
        file = Path(self.path).with_name('not-a-directory')
        file.touch()
        store = WorkspaceStore(QSettings(str(file / 'settings.ini'), QSettings.Format.IniFormat), self.desktop)
        with self.assertRaises(OSError):
            store.save('Practice', '', blank=True)
        self.assertEqual(store.names(), [])

    def window(self):
        self.prepare_session()
        d = self.desktop
        d.conversation_window = window = create_conversation_window(
            d.conversation_history, d.conversation_settings, d.current_microphone_state,
            d.set_audio_muted, d.submit_typed_message, set_agent_enabled=d.set_agent_enabled)
        self.addCleanup(window.dispose)
        window.install_tasks(d.tasks)
        window.install_permissions(self.bridge)
        window.install_workspaces(self.store)
        window.show()
        return window

    def test_reflex_toggle_updates_agent_state_without_restarting_the_session(self):
        button = self.window().reflex_button
        button.toggled.connect(self.bridge.set_reflex_mode)
        self.assertTrue(button.isVisible())
        self.assertFalse(button.icon().isNull())
        self.assertEqual(button.accessibleName(), 'Reflex Mode')
        initial = self.send('agent_state')
        self.assertFalse(initial['reflex_mode'])
        for enabled, revision in ((True, 1), (False, 2)):
            button.click()
            self.assertEqual(button.isChecked(), enabled)
            self.assertEqual(self.send('agent_state'), dict(initial, reflex_mode=enabled, reflex_revision=revision))

    def test_worker_windows_keep_the_same_document_and_history_when_switched(self):
        from PySide6.QtCore import Qt
        main = self.window()
        d = self.desktop
        d.switch_workspace('Live', new_brief='')
        main.hide()
        workers = self.bridge.workers
        self.addCleanup(workers.reset)
        a = workers.configure(dict(name='A', prompt='Expand'))
        b = workers.configure(dict(name='B', prompt='Critique'))
        a.publish('First')
        rect = [20, 20, 680, 280]
        workers.arrange([('A', rect, True)], ['A'], [0])
        page = a.window.view.page()
        self.assertTrue(a.window.windowFlags() & Qt.WindowType.WindowDoesNotAcceptFocus)
        self.assertTrue(a.window.windowFlags() & Qt.WindowType.BypassWindowManagerHint)
        self.assertFalse(a.window.message_input.isVisible() or a.window.agent_toggle_button.isVisible())
        self.assertFalse(a.window.reflex_button.isVisible())
        self.assertFalse(a.window.context_tokens.isVisible())
        self.assertTrue(d.is_protected_point(50, 50))
        with self.assertRaises(ValueError):
            workers.arrange([('A', None, False), ('B', rect, True)], ['A'], [0])
        self.assertTrue(a.window.isVisible())
        workers.arrange([('A', None, False), ('B', rect, True)], ['A', 'B'], [0])
        self.assertTrue(b.window.isVisible() and not a.window.isVisible())
        a.publish('While hidden')
        workers.arrange([('A', rect, True), ('B', None, False)], ['A', 'B'], [0])
        self.assertIs(page, a.window.view.page())
        self.assertEqual([m['text'] for m in a.history.latest()[0]], ['First', 'While hidden'])
        self.assertFalse(b.history)
        workers.reset()
        self.assertFalse(d.protected_windows)

    def test_stopped_output_stays_visible_but_not_in_png_or_raw_capture(self):
        from base64 import b64decode
        from PySide6.QtGui import QColor, QImage

        self.prepare_session()
        d, b = self.desktop, self.bridge
        d.switch_workspace('Live', new_brief='')
        self.addCleanup(b.workers.reset)
        worker = b.workers.configure(dict(name='A', prompt='Summarize'))
        b.workers.start(worker)
        b.set_focus(True)
        worker.complete('Private reply')
        b.set_focus(False)
        b.workers.stop(worker)
        b.workers.show(worker)
        d.overlay.winId.return_value = 9001
        d.overlay.has_annotations = False
        d.overlay.temporary_canvas = d.overlay.gaze_point = d.overlay.flash_rect = None
        d.overlay.overlays_cover.return_value = False
        rect = (*worker.window.geometry().getRect()[:2], 2, 1)

        def capture(bounds, excluded):
            image = canvas(bounds.width(), bounds.height())
            image.fill(QColor('red' if int(worker.window.winId()) in excluded else 'blue'))
            return image

        with unittest.mock.patch('live_capture.XCapture') as backend:
            backend.return_value.desktop.side_effect = capture
            png = d._capture_screenshot(rect, {})
            self.assertEqual(QImage.fromData(b64decode(png['image'])).pixelColor(0, 0), QColor('red'))
            raw = d._capture_screenshot(rect, {}, raw=True)
            self.assertEqual(raw['pixels'], bytes(QColor('red').getRgb()) * 2)
            self.assertTrue(worker.window.isVisible())
            b.workers.remove(worker)
            backend.side_effect = RuntimeError('No compositor')
            with self.assertRaisesRegex(RuntimeError, 'No compositor'):
                d._capture_screenshot(rect, {}, raw=True)

    @unittest.skipUnless(Path('/usr/bin/bwrap').exists(), 'requires Bubblewrap')
    def test_hover_switches_worker_windows_in_focus_only_after_layout_approval(self):
        self.prepare_session()
        d, b = self.desktop, self.bridge
        d.switch_workspace('Live', new_brief='')
        self.addCleanup(b.workers.reset)
        a = b.workers.configure(dict(name='A', prompt='Expand'))
        other = b.workers.configure(dict(name='B', prompt='Critique'))
        d.overlay.winId.return_value = 99
        b.access.monitor.open = b.access.monitor.sync = Mock()
        b.access.monitor.read = Mock()
        p = b.permissions
        p.configure('custom', [Terms('task'), Terms('overlay'), Terms('python'), Terms.unrestricted('mouse_read')])
        spec = dict(kind='live', sources=[], monitor=0, worker_windows=['A', 'B'],
                    inputs=[dict(kind='mouse_read', operations=['position'])], code='''
def on_frame(ctx):
    x, y, w, h = ctx.work_areas[0]
    if ctx.mouse.position and ctx.mouse.position[1] < y + 20:
        left = ctx.mouse.position[0] < x + w // 2
        ctx.window('B' if left else 'A')
        ctx.window('A' if left else 'B', (x, y + 20, 400, 280))
''')
        owner = d.tasks.execute('task_start', dict(spec=spec))['id']
        engine = d.tasks.live
        self.assertNotIn(owner, engine.streams)
        req = p.pending[owner]
        self.assertEqual([(t.kind, t.worker_windows) for t in req.terms], [('python', ('A', 'B'))])
        p.decide(req, req.terms)
        b.set_focus(True)
        stream = engine.streams[owner]

        def hover(x):
            b.access.monitor.read.return_value = dict(position=[x, 5])
            stream.due = 0
            engine.advance()
            engine.pending[0].result(timeout=3)
            engine.collect()
            self.assertNotEqual(stream.task.status, 'failed', stream.task.error)
            stream.pending.result(timeout=3)
            engine.callbacks()
            self.assertNotEqual(stream.task.status, 'failed', stream.task.error)

        hover(5)
        self.assertTrue(a.window.isVisible())
        hover(d.geometry[2] - 5)
        self.assertTrue(other.window.isVisible() and not a.window.isVisible())
        self.assertNotIn((owner, 'mouse_write'), p.grants)
        d.tasks.execute('task_update', dict(id=owner, revision=1, change=dict(action='configure', worker_windows=['A'])))
        self.assertNotIn(owner, engine.streams)
        self.assertEqual(p.pending[owner].terms[0].worker_windows, ('A',))

    def click(self, text):
        panel = self.desktop.conversation_window.workspace_panel
        button = next(b for b in panel.scroll.widget().findChildren(QPushButton) if b.text() == text)
        self.assertTrue(button.isEnabled())
        button.click()
        self.desktop.application.processEvents()

    def test_session_delegation_scopes_starts_and_revocation_leaves_native_workers_running(self):
        panel = self.window().workspace_panel
        d, w = self.desktop, self.bridge.workers
        d.switch_workspace('Live', new_brief='')
        self.addCleanup(w.reset)
        native = w.configure(dict(name='Local', prompt='Test'))
        w.start(native)
        allowed = [w.configure(dict(name=name, prompt='Test', backend='codex')) for name in ('A', 'B')]
        with self.assertRaises(PermissionError):
            w.start(allowed[0], delegated=True)
        panel.toggle.click()
        self.click('Workers')
        self.click('Delegate workers…')
        for choice in panel.scroll.widget().findChildren(QCheckBox):
            if choice.text().startswith('codex') or choice.text() == 'Microphone':
                choice.setChecked(True)
        self.click('Delegate for session')
        for worker in allowed:
            w.start(worker, delegated=True)
            self.assertTrue(worker.active)
        w.link('A', 'B')
        panel.roster()
        self.assertTrue(any('forwards to: B' in label.text() for label in panel.scroll.widget().findChildren(QLabel)))
        self.assertFalse(w.system.voice or self.bridge.permissions.get(AGENT, 'microphone'))
        for name, changes in [('other', dict(backend='local')), ('call', dict(feeds=['system'])),
                              ('screen', dict(capture=dict(monitor=0, region=[1, 1, 8, 8])))]:
            worker = w.configure(dict(dict(name=name, prompt='Test', backend='codex'), **changes))
            with self.assertRaises(PermissionError):
                w.start(worker, delegated=True)
            self.assertFalse(worker.active or self.bridge.permissions.get(worker.owner, 'capture'))
        self.click('Revoke delegation')
        self.assertTrue(native.active)
        self.assertFalse(any(worker.active for worker in allowed))
        w.delegate(['codex'], ['mic'])
        self.store.save('Live', '')
        d.switch_workspace('Live')
        self.assertIsNone(w.delegation)
        self.assertFalse(any(worker.active for worker in w.items.values()))

    def test_native_review_cannot_restart_a_worker_after_revoke_all(self):
        panel = self.window().workspace_panel
        self.desktop.switch_workspace('Live', new_brief='')
        workers = self.bridge.workers
        self.addCleanup(workers.reset)
        worker = workers.configure(dict(name='Notes', prompt='Summarize'))
        panel.toggle.click()
        self.click('Workers')
        self.click('Review…')
        self.bridge.permissions.invalidate()
        self.click('Approve and start')
        self.assertIn('Review', panel.error.text())
        self.assertFalse(worker.active)

    def test_briefing_never_retargets_a_new_run_or_scope_during_publication(self):
        _, (a, b) = self.linked_workers('AB')
        bridge = self.bridge
        workers = bridge.workers
        bridge.set_focus(True)
        for change in (lambda: workers.start(b), lambda: bridge.set_focus(False)):
            review = workers.review_briefing()
            with unittest.mock.patch.object(a, 'publish', side_effect=lambda *_: change()):
                with self.assertRaisesRegex(ValueError, 'interrupted'):
                    workers.broadcast('Private notes', review)
            self.assertNotIn('Private notes', str(b.messages()))
            self.assertFalse(b.history)

    def test_briefing_review_is_bound_to_the_run_not_the_worker_name(self):
        panel = self.window().workspace_panel
        self.desktop.switch_workspace('Live', new_brief='')
        workers = self.bridge.workers
        self.addCleanup(workers.reset)
        a = workers.configure(dict(name='Notes', prompt='Summarize'))
        workers.start(a)
        panel.toggle.click()
        self.click('Workers')
        self.click('Shared briefing…')
        panel.scroll.findChild(QPlainTextEdit).setPlainText('Native only')
        workers.stop(a)
        workers.delegate(['local'], ['mic'])
        workers.start(a, delegated=True)
        self.click('Share briefing')
        self.assertIn('Review', panel.error.text())
        self.assertNotIn('Native only', str(a.messages()))

    def test_native_review_starts_only_selected_worker_and_limits_briefing_to_approved_recipients(self):
        window = self.window()
        window.resize(480, 400)
        panel = window.workspace_panel
        d, b = self.desktop, self.bridge
        d.switch_workspace('Live', new_brief='')
        self.addCleanup(b.workers.reset)
        a = b.workers.configure(dict(name='A', prompt='Summarize', model='example', feeds=['mic', 'system'],
                                     capture=dict(monitor=0, region=[10, 20, 100, 50])))
        other = b.workers.configure(dict(name='Other', prompt='Expand', backend='codex'))
        panel.toggle.click()
        self.click('Workers')
        self.click('Review…')
        self.assertFalse(a.active or other.active)
        self.assertEqual(panel.scroll.findChild(QPlainTextEdit).toPlainText(), 'Summarize')
        self.assertEqual(panel.scroll.horizontalScrollBar().maximum(), 0)
        self.click('Approve and start')
        self.assertTrue(a.active)
        self.assertFalse(other.active or b.workers.system.process)
        self.assertEqual(b.permissions.require(a.owner, 'capture').terms.region, (10, 20, 100, 50))
        self.click('Shared briefing…')
        panel.scroll.findChild(QPlainTextEdit).setPlainText('Private notes')
        self.click('Share briefing')
        self.assertIn('Private notes', [m['content'] for m in a.messages()])
        self.assertFalse(other.history or other.memory.brief or d.conversation_history)
        self.click('Show window')
        self.assertTrue(a.window.isVisible())
        self.click('Hide')
        self.assertFalse(a.window.isVisible())
        self.click('Stop worker')
        self.assertFalse(a.active or b.permissions.get(a.owner, 'capture'))
        self.click('Review…')
        self.click('Remove worker and history…')
        self.click('Remove')
        self.assertEqual(list(b.workers.items), ['Other'])
        self.assertFalse(d.protected_windows)

    def test_native_focus_audio_controls_and_manual_layout_recovery(self):
        from voice_input import VoiceInput
        window = self.window()
        window.resize(480, 400)
        d, b = self.desktop, self.bridge
        d.switch_workspace('Live', new_brief='')
        self.addCleanup(b.workers.reset)
        d._refresh_voice_snapshot = Mock()
        d.voice = VoiceInput(muted=True, on_transcription=d._apply_voice_update, on_state=d._apply_voice_update)
        d.microphone = Mock(audio_source=None)
        worker = b.workers.configure(dict(name='A', prompt='Expand', feeds=['mic', 'system']))
        b.workers.start(worker)
        task = d.tasks.start(dict(kind='live', sources=[], monitor=0, worker_windows=['A'], code='def on_frame(ctx): pass'))
        window.workspace_panel.toggle.click()
        self.click('Workers')
        self.click('Enter Focus')
        window.panels.dismiss()
        self.assertTrue(b.focus and not window.message_input.isEnabled())
        window.workspace_panel.toggle.click()
        self.click('Workers')
        self.click('Suspend layouts for manual control')
        self.assertEqual(d.tasks.tasks[task.id].status, 'suspended')
        self.assertTrue(worker.active)
        self.click('Audio and preflight')
        self.assertEqual(window.workspace_panel.scroll.horizontalScrollBar().maximum(), 0)
        self.click('Enable microphone')
        d.microphone.start.assert_called_once()
        self.assertFalse(d.voice.muted)
        with (unittest.mock.patch('workspace_audio.shutil.which', return_value='parec'),
              unittest.mock.patch('workspace_audio.QProcess'), unittest.mock.patch('workspace_audio.VoiceInput.start')):
            self.click('Start system audio')
            feed = b.workers.system
            feed.voice._finalize('From the call')
            d.voice._finalize('From me')
            d.application.processEvents()
            self.assertCountEqual([m['content'] for m in worker.messages()[1:]], ['system: From the call', 'mic: From me'])
            self.assertFalse(d.voice.events_since(0) or d.conversation_history)
            self.click('Mute all audio')
            self.assertTrue(d.voice.muted and feed.muted and worker.active and worker.memory.pending)
            self.assertIsNone(feed.process)
            self.click('Resume audio')
            self.assertFalse(d.voice.muted or feed.muted)
            self.assertIsNotNone(feed.process)
            self.click('Stop system audio')
            self.assertIsNone(feed.process)
        self.click('‹ Workers')
        self.click('Leave Focus')
        window.panels.dismiss()
        self.assertTrue(window.message_input.isEnabled() and worker.active)

    def test_native_create_save_and_reopen(self):
        window = self.window()
        panel = window.workspace_panel
        d = self.desktop
        window.resize(480, 400)
        panel.toggle.click()

        self.click('New workspace')
        panel.scroll.findChild(QLineEdit).setText('Practice')
        panel.scroll.findChild(QPlainTextEdit).setPlainText('Make a timer')
        self.click('Create and open')
        self.assertFalse(window.panels.isVisible())
        self.assertEqual(self.store.current, dict(name='Practice', brief='Make a timer'))
        self.assertFalse(d.tasks.tasks or d.take_typed_messages())
        d.submit_typed_message('Help me design it')
        timer = d.tasks.start(dict(kind='stopwatch'))
        panel.toggle.click()
        self.click('Save workspace…')
        panel.scroll.findChild(QPlainTextEdit).setPlainText('A stopwatch')
        self.click('Save')
        self.assertEqual(self.send('agent_state')['workspace']['brief'], 'A stopwatch')
        d.tasks.update(timer.id, timer.revision, dict(action='remove'))
        panel.scroll.findChild(QListWidget).setCurrentRow(0)
        self.click('Open workspace…')
        self.assertEqual(len(d.conversation_history), 1)
        self.click('Open')
        self.assertEqual(d.tasks.tasks[timer.id].status, 'suspended')
        self.assertFalse(d.conversation_history or d.take_typed_messages())
        self.assertEqual(window.width(), 480)

    def test_permission_prompt_preserves_workspace_edits_until_cancelled(self):
        window = self.window()
        panel = window.workspace_panel
        panel.toggle.click()
        for new in (True, False):
            panel.edit(new=new)
            panel.scroll.findChild(QLineEdit).setText('Unfinished')
            panel.scroll.findChild(QPlainTextEdit).setPlainText('Make a timer\nwith a graph')
            request = self.bridge.permissions.propose([Terms('capture')])
            window.permission_panel.refresh()
            self.assertIs(window.panels.active, window.permission_panel)
            self.bridge.permissions.decide(request, [])
            window.permission_panel.refresh()
            panel.toggle.click()
            self.assertIs(window.panels.active, panel)
            self.assertEqual(panel.scroll.findChild(QLineEdit).text(), 'Unfinished')
            self.assertEqual(panel.scroll.findChild(QPlainTextEdit).toPlainText(), 'Make a timer\nwith a graph')
            next(b for b in panel.scroll.findChildren(QPushButton) if b.text() == 'Cancel').click()
            self.assertIsNone(panel.scroll.findChild(QLineEdit))
        self.assertFalse(self.store.names())

    def test_switch_discards_web_channel_queues_and_composer(self):
        window = self.window()
        d = self.desktop
        d.submit_typed_message('old message')
        window.message_input.setPlainText('old draft')
        window.navigate_to_message(d.pending_typed_ids[0])
        d.conversation_metadata(dict(provider='Local', model='test', context_tokens=900))
        self.store.save('Blank', '', blank=True)
        d.switch_workspace('Blank')
        self.assertFalse(d.conversation_history)
        self.assertFalse(window.message_input.toPlainText())
        self.assertFalse(window.web_bridge.pending_navigations or window.web_bridge.pending_events)
        self.assertFalse(d.conversation_metadata_state)
        self.assertIs(window.task_panel.tasks, d.tasks)
        d.submit_typed_message('new message')
        self.assertEqual(d.conversation_history.latest()[0][0]['text'], 'new message')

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
        context, restored, workers = store.stage('Practice')
        self.assertEqual(workers, [])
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
