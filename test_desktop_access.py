import os
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
from threading import Event
import unittest
from unittest.mock import Mock

from PySide6.QtCore import QRect
from PySide6.QtWidgets import QApplication
from desktop_control import ToolProfile, monitor_layout
from gaze_overlay import DesktopController, DesktopControlBridge
from permissions import AGENT, Terms


def authorize(bridge, specs=None):
    p = bridge.permissions
    bridge.access.monitor.open = Mock()
    bridge.access.monitor.sync = Mock()
    if specs is None:
        specs = [dict(kind='overlay')]
        if bridge.profile is ToolProfile.DESKTOP:
            many = dict(total=1000000, rate=360)
            specs += [dict(kind='mouse_write', operations=['move', 'hold', 'scroll', 'click'], hold_ms=1000, **many),
                      dict(kind='keyboard_write', operations=['tap', 'hold', 'type', 'chord'], keys=['*'], hold_ms=1000, **many),
                      dict(kind='mouse_read', operations=['position']), dict(kind='capture', **many)]
            if bridge.python_mode:
                specs.append(dict(kind='python', **many))
    terms = [Terms.parse(t) for t in specs]
    p.decide(p.propose(terms), terms)
    for g in list(p.grants.values()):
        if not g.enabled:
            p.manage(g, enabled=True)


class Access(unittest.TestCase):
    def setUp(self):
        self.app = QApplication.instance() or QApplication([])
        self.desktop = Mock()
        screens = [Mock(geometry=lambda: QRect(0, 0, 640, 480), devicePixelRatio=lambda: 1) for _ in range(2)]
        self.desktop.application.screens.return_value = screens
        self.desktop.monitor_layout = monitor_layout(screens)
        self.desktop.desktop_state.return_value = dict(gaze='secret', mouse='secret', monitors=[])
        self.desktop.press_keys.return_value = {}
        self.b = DesktopControlBridge(DesktopController(self.desktop), python_mode='control')
        self.p = self.b.permissions

    def call(self, cmd, **fields):
        env = dict(done=Event(), expired=Event(), cancelled=self.b.cancelled, generation=self.b.generation,
                   request=dict(command=cmd, generation=self.b.generation, **fields))
        self.b.execute(env)
        return env['response']

    def test_denies_by_default_including_direct_socket_and_forged_authority(self):
        for cmd in ('keys', 'click', 'type', 'screenshot_monitor', 'draw_overlay', 'run_python'):
            self.assertFalse(self.call(cmd, owner='other', approved=True)['ok'])
        self.assertEqual(self.call('state'), dict(ok=True, gaze=None, mouse=None, monitors=[]))
        self.desktop.press_keys.assert_not_called()
        self.b.set_enabled(False)
        self.assertEqual(self.call('permission_status')['grants'], [])
        self.assertTrue(self.b.stopped)

    def test_conversation_pause_blocks_commands_and_keeps_voice_and_typed_chat(self):
        import time
        authorize(self.b, [dict(kind='microphone'), dict(kind='gaze'), dict(kind='mouse_read', operations=['position']),
                           dict(kind='mouse_write', operations=['click'], total=20)])
        self.desktop.take_typed_messages.return_value = [dict(text='Hello')]
        self.desktop.click.return_value = {}
        self.b.pause_permissions(True)
        paused_turn = time.monotonic_ns()
        self.assertTrue(self.call('agent_state')['permissions_paused'])
        self.assertFalse(self.b.stopped)
        self.assertTrue(self.p.get(AGENT, 'microphone'))
        self.assertIsNone(self.p.get(AGENT, 'gaze'))
        self.assertEqual(self.b.access.voice_snapshot(), dict(gaze=None, mouse=None))
        self.assertTrue(self.call('take_typed_messages')['ok'])
        for cmd in ('click', 'request_permissions', 'resume_tools', 'task_start', 'state', 'run_python'):
            self.assertIn('paused', self.call(cmd)['error'])
        self.b.pause_permissions(False)
        self.assertFalse(self.call('click', button='left', turn_start=paused_turn)['ok'])
        self.assertTrue(self.call('click', button='left')['ok'])
        self.desktop.click.assert_called_once()

    def test_only_requested_key_and_no_charge_for_failed_send(self):
        authorize(self.b, [dict(kind='keyboard_write', keys=['x'], operations=['tap'])])
        self.assertFalse(self.call('keys', keys=['y'])['ok'])
        self.desktop.press_keys.side_effect = ValueError('protected')
        self.assertFalse(self.call('keys', keys=['x'])['ok'])
        self.desktop.press_keys.side_effect = None
        self.assertTrue(self.call('keys', keys=['x'])['ok'])
        self.assertFalse(self.call('keys', keys=['x'])['ok'])
        self.assertEqual(self.p.history[-1]['usage']['total'], 1)

    def test_selected_overlay_grant_cannot_be_widened_or_draw_in_a_gap(self):
        selected = Terms('overlay', monitors=(0, 2))
        request = self.p.propose([selected])
        with self.assertRaises(ValueError):
            self.p.decide(request, [Terms('overlay')])
        self.p.decide(request, [selected])
        with self.assertRaisesRegex(PermissionError, 'outside approved monitor'):
            self.b.access.before(dict(request=dict(command='draw_overlay', monitor=1)))
        self.b.access.before(dict(request=dict(command='draw_overlay', monitor=2)))
        self.assertEqual(self.p.require(AGENT, 'overlay').count, 1)

    def test_crop_and_revocation_during_capture(self):
        authorize(self.b, [dict(kind='capture', monitor=0, region=[3, 4, 5, 6])])
        self.assertFalse(self.call('screenshot_monitor', monitor=0)['ok'])
        self.desktop.capture_monitor.assert_not_called()
        def capture(*args, **kwargs):
            self.p.invalidate()
            return dict(image='secret')
        self.desktop.capture_monitor.side_effect = capture
        result = self.call('screenshot_monitor', monitor=0, x=3, y=4, width=5, height=6)
        self.assertFalse(result['ok'])
        self.assertNotIn('image', result)

    def test_takeover_drops_holds_without_stopping_other_device(self):
        authorize(self.b)
        self.assertTrue(self.call('keys', keys=['x'], duration=1)['ok'])
        self.b.access.monitor.record('keyboard', 'z', True)
        self.desktop.key_hold.stop.assert_called_once()
        self.desktop.mouse_hold.stop.assert_not_called()
        self.assertFalse(self.call('keys', keys=['x'])['ok'])
        self.assertTrue(self.p.get(AGENT, 'mouse_write'))

    def test_click_and_scroll_during_mouse_motion_until_priority_is_restored(self):
        authorize(self.b, [dict(kind='mouse_write', operations=['click', 'scroll'], total=20, rate=5,
                                simultaneous=True)])
        self.desktop.click.return_value = self.desktop.scroll.return_value = {}
        mouse = self.p.require(AGENT, 'mouse_write')
        monitor = self.b.access.monitor
        monitor.clock = lambda: 10
        monitor.record('mouse', 'motion', (1, 0))
        self.assertTrue(self.call('click', button='left')['ok'])
        self.assertTrue(self.call('scroll', dy=120)['ok'])

        self.p.manage(mouse, priority=True)
        monitor.record('mouse', 'motion', (1, 0))
        self.assertFalse(self.call('click', button='left')['ok'])
        self.assertFalse(self.call('scroll', dy=120)['ok'])
        self.assertEqual(mouse.blocked['user priority'], 2)
        self.desktop.click.assert_called_once()
        self.desktop.scroll.assert_called_once()

    def test_priority_checks_both_plan_and_original_post_time(self):
        import time
        authorize(self.b)
        monitor = self.b.access.monitor
        now = int(time.monotonic()) + 2
        monitor.clock = lambda: now
        monitor.record('mouse', 'motion', (1, 0))
        def click(planned, posted):
            request = dict(command='click', button='left', turn_start=int(planned * 1e9))
            self.b.access.before(dict(request=request, posted=int(posted * 1e9)))
        now += 1
        with self.assertRaisesRegex(PermissionError, 'user priority'):
            click(now - 1.5, now)
        with self.assertRaisesRegex(PermissionError, 'user priority'):
            click(now - .5, now - .001)
        click(now - .5, now)

    def test_scoped_capture_refuses_reordered_or_replaced_screens(self):
        screens = self.desktop.application.screens.return_value
        term = Terms.parse(dict(kind='capture', monitor=0, region=[1, 2, 3, 4]))
        req = self.p.propose([term])
        screens.reverse()
        with self.assertRaises(PermissionError):
            self.p.decide(req, [term])
        screens.reverse()
        self.p.decide(req, [term])
        def capture():
            return self.call('screenshot_monitor', monitor=0, x=1, y=2, width=3, height=4)
        screens.reverse()
        self.assertFalse(capture()['ok'])
        self.desktop.capture_monitor.assert_not_called()
        screens.reverse()
        def swap_during_capture(*args, **kwargs):
            screens[0].serialNumber.return_value = 'replacement'
            return dict(image='private')
        self.desktop.capture_monitor.side_effect = swap_during_capture
        response = capture()
        self.assertFalse(response['ok'])
        self.assertNotIn('image', response)

    def test_screenshot_pointer_requires_uninterrupted_scope_from_sampling(self):
        authorize(self.b, [dict(kind='mouse_read', window=12, pid=34, operations=['position']),
                           dict(kind='capture', total=10, rate=10)])
        monitor = self.b.access.monitor
        monitor.focused = Mock(return_value=False)
        def capture(*args, **kwargs):
            monitor.focused.return_value = True
            return dict(image='pixels', pointer='outside')
        self.desktop.capture_monitor.side_effect = capture
        response = self.call('screenshot_monitor', monitor=0)
        self.assertEqual(response['image'], 'pixels')
        self.assertIsNone(response['pointer'])
        def crossing(*args, **kwargs):
            monitor.boundary(12, pointer=True)
            return dict(image='pixels', pointer='old')
        self.desktop.capture_monitor.side_effect = self.desktop.capture_crop.side_effect = crossing
        self.assertIsNone(self.call('screenshot_monitor', monitor=0)['pointer'])
        self.assertFalse(self.call('screenshot_pointer')['ok'])
        grant = self.p.require(AGENT, 'mouse_read')
        self.assertEqual(grant.count, 0)
        self.desktop.capture_crop.side_effect = None
        self.desktop.capture_crop.return_value = dict(pointer='inside')
        self.assertEqual(self.call('screenshot_pointer')['pointer'], 'inside')
        self.assertEqual(grant.count, 1)

    def test_reflex_ends_active_listen_without_consuming_new_speech(self):
        from pathlib import Path
        from unittest.mock import patch
        from qwen_agent import RemoteVoice
        from voice_input import VoiceInput

        authorize(self.b, [dict(kind='microphone')])
        self.desktop.voice = VoiceInput(muted=False)
        self.desktop.voice._available = True
        listening = []

        def send(request, *args, **kwargs):
            return self.call(request['command'], since=request['since'])

        def toggle(_):
            self.b.set_reflex_mode(True)
            self.desktop.voice._finalize('Next move')

        with patch('qwen_agent.send_command', side_effect=send), patch('qwen_agent.time.sleep', side_effect=toggle):
            voice = RemoteVoice(Path('unused.sock'), listening.append)
            self.assertEqual(voice.wait_for_events_since(0, 1000), ('disabled', []))
            self.assertEqual(listening, [True, False])
            self.assertEqual([e.text for e in voice.events_since(0)], ['Next move'])

    def test_reflex_ends_active_listen_without_a_voice_service(self):
        from pathlib import Path
        from unittest.mock import patch
        from qwen_agent import RemoteVoice

        self.desktop.voice = None

        def send(request, *args, **kwargs):
            return self.call(request['command'], since=request['since'])

        def toggle(_):
            self.assertFalse(self.b.reflex_mode, 'listen slept again after Reflex was enabled')
            self.b.set_reflex_mode(True)

        with (patch('qwen_agent.send_command', side_effect=send) as ipc,
              patch('qwen_agent.time.sleep', side_effect=toggle)):
            voice = RemoteVoice(Path('unused.sock'))
            self.assertEqual(voice.wait_for_events_since(0, 0), ('unavailable', []))
            self.assertEqual(voice.wait_for_events_since(0, 1000), ('disabled', []))
            ipc.side_effect = OSError('Bridge unavailable')
            self.assertEqual(voice.wait_for_events_since(0, 0), ('unavailable', []))

    def test_speech_checks_sample_and_turn_independently_for_each_device(self):
        import time
        from voice_input import VoiceInput
        authorize(self.b, [dict(kind='microphone'), dict(kind='gaze'),
                           dict(kind='mouse_read', window=12, pid=34, operations=['position'])])
        monitor = self.b.access.monitor
        monitor.focused = Mock(return_value=True)
        gaze, pointer = dict(monitor=0, x=1, y=2), dict(monitor=0, x=3, y=4)
        self.desktop.desktop_state.return_value = dict(gaze=gaze, mouse=pointer)
        sample = self.b.access.voice_snapshot()
        voice = self.desktop.voice = VoiceInput(snapshot=lambda: sample)
        mouse = self.p.require(AGENT, 'mouse_read')
        voice._finalize('open that')
        self.assertEqual(mouse.count, 0)
        def poll(since, **kwargs):
            event, = self.call('speech_events', since=since, **kwargs)['events']
            self.assertFalse(any(k.startswith('_') for k in event))
            return event['text'], event['gaze'], event['pointer']
        self.assertEqual(poll(0), ('open that', gaze, pointer))
        self.assertEqual(mouse.count, 1)
        monitor.boundary(12, pointer=True)
        self.assertEqual(poll(0), ('open that', gaze, None))
        self.assertEqual(mouse.count, 1)
        old_turn = time.monotonic_ns()
        sample = self.b.access.voice_snapshot()
        voice._finalize('queued')
        self.p.revoke(AGENT, 'gaze')
        authorize(self.b, [dict(kind='gaze')])
        self.assertEqual(poll(1), ('queued', None, pointer))
        voice._finalize('cached')
        self.assertEqual(poll(2), ('cached', None, pointer))
        sample = self.b.access.voice_snapshot()
        voice._finalize('new')
        self.assertEqual(poll(3, turn_start=old_turn), ('new', None, pointer))
        self.assertEqual(poll(3), ('new', gaze, pointer))
        self.p.manage(mouse, enabled=False)
        self.p.manage(mouse, enabled=True)
        self.assertEqual(poll(3), ('new', gaze, None))

    def test_late_pointer_denial_retires_spent_capture(self):
        authorize(self.b, [dict(kind='mouse_read', window=12, pid=34, operations=['position']),
                           dict(kind='capture')])
        monitor = self.b.access.monitor
        monitor.focused = Mock(return_value=True)
        def capture(*args, **kwargs):
            monitor.boundary(12, pointer=True)
            return dict(image='pixels')
        self.desktop.capture_crop.side_effect = capture
        response = self.call('screenshot_pointer')
        self.assertFalse(response['ok'])
        self.assertNotIn('image', response)
        self.assertNotIn((AGENT, 'capture'), self.p.grants)
        self.assertEqual(self.p.history[-1]['usage']['total'], 1)

    def test_old_turn_cannot_observe_or_center_on_replacement_gaze(self):
        import time
        authorize(self.b, [dict(kind='gaze'), dict(kind='capture', total=5, rate=5)])
        old = time.monotonic_ns()
        authorize(self.b, [dict(kind='gaze')])
        self.assertIsNone(self.call('state', turn_start=old)['gaze'])
        self.assertFalse(self.call('screenshot_gaze', turn_start=old)['ok'])
        self.desktop.capture_crop.assert_not_called()
        self.assertEqual(self.call('state')['gaze'], 'secret')
        def replace_gaze(*args, **kwargs):
            authorize(self.b, [dict(kind='gaze')])
            return dict(image='secret')
        self.desktop.capture_crop.side_effect = replace_gaze
        self.assertFalse(self.call('screenshot_gaze')['ok'])
        self.desktop.capture_crop.side_effect = None
        self.desktop.capture_crop.return_value = dict(image='fresh')
        self.assertEqual(self.call('screenshot_gaze')['image'], 'fresh')

    def test_saved_gaze_is_usable_only_after_the_requesting_batch_drains(self):
        import json
        from io import StringIO
        from unittest.mock import patch
        import qwen_agent

        self.p.configure('custom', [Terms('capture'), Terms('gaze')])
        gaze = dict(monitor=0, x=10, y=20)
        self.desktop.desktop_state.return_value = dict(gaze=gaze, mouse=None, monitors=[])
        self.desktop.capture_crop.return_value = dict(image='pixels', monitor=0, region=dict(x=0, y=0),
                                                     width=20, height=40)
        incoming = [dict(id='user', text='Look here')]
        results = []

        def send(request, *args, **kwargs):
            name = request['command']
            if name == 'agent_state':
                return self.call(name)
            if name == 'take_typed_messages':
                return dict(ok=True, messages=[incoming.pop()] if incoming else [])
            if name == 'speech_events':
                return dict(ok=True, instance_id='mic', revision=0, events=[], muted=True)
            if name in ('request_permissions', 'state', 'screenshot_gaze'):
                result = self.call(name, **{k: v for k, v in request.items() if k not in ('command', 'generation')})
                results.append(result)
                return result
            return dict(ok=True)

        def batch(identifier, calls):
            payload = json.dumps(dict(mode='sequential', calls=calls))
            return dict(tool_calls=[dict(id=identifier, function=dict(name='run_tools', arguments=payload))])

        request = dict(name='request_permissions', arguments=dict(permissions=[dict(kind='gaze')]))
        observe = [dict(name='desktop_state', arguments={}), dict(name='screenshot_gaze', arguments={})]
        replies = [batch('queued', [request, *observe]), batch('fresh', observe), dict(content='Done')]
        with (patch('agent_control.send_command', side_effect=send),
              patch.object(qwen_agent, 'send_command', side_effect=send),
              patch.object(qwen_agent.model_requests, 'check', None),
              patch.object(qwen_agent, 'estimate_tokens', return_value=100),
              patch.object(qwen_agent, 'chat', side_effect=replies),
              patch.object(qwen_agent.sys, 'argv', ['qwen_agent.py', '--model', 'test']),
              patch.object(qwen_agent.sys, 'stdin', StringIO()),
              patch.object(qwen_agent.select, 'select', return_value=([1], [], []))):
            qwen_agent.main()
        grant, stale_state, stale_image, fresh_state, fresh_image = results
        self.assertIsNone(grant['pending'])
        self.assertIsNone(stale_state['gaze'])
        self.assertFalse(stale_image['ok'])
        self.assertEqual(fresh_state['gaze'], gaze)
        self.assertEqual(fresh_image['image'], 'pixels')
        self.desktop.capture_crop.assert_called_once()

    def test_timed_click_appears_in_health_until_release(self):
        authorize(self.b)
        self.desktop.click.return_value = {}
        active = self.desktop.mouse_hold.timer.isActive
        active.return_value = True
        self.assertTrue(self.call('click', button='left', duration=.8)['ok'])
        self.assertEqual(self.call('permission_status')['held']['mouse'], ['left'])
        active.return_value = False
        self.assertEqual(self.call('permission_status')['held']['mouse'], [])

    def test_missing_delivery_support_denies_only_window_scoped_keyboard(self):
        monitor = self.b.access.monitor
        monitor.display = Mock(has_extension=Mock(return_value=False))
        monitor.close = Mock()
        with self.assertRaisesRegex(PermissionError, 'RECORD'):
            authorize(self.b, [dict(kind='keyboard_read', window=12, pid=34, keys=['x'])])
        self.assertNotIn((AGENT, 'keyboard_read'), self.p.grants)
        monitor.display = None
        self.p.invalidate()
        authorize(self.b, [dict(kind='keyboard_read', keys=['x'])])
        monitor.record('keyboard', 'x', True)
        self.assertEqual(self.call('read_input', arguments=dict(device='keyboard'))['pressed'], ['x'])

    def test_stale_read_leaves_replacement_events_for_a_fresh_turn(self):
        import time
        specs = [dict(kind='keyboard_read', keys=['x'])]
        authorize(self.b, specs)
        old = time.monotonic_ns()
        self.p.revoke(AGENT, 'keyboard_read')
        authorize(self.b, specs)
        self.b.access.monitor.record('keyboard', 'x', True)
        args = dict(device='keyboard')
        self.assertFalse(self.call('read_input', arguments=args, turn_start=old)['ok'])
        self.assertEqual(self.call('read_input', arguments=args)['events'], [('x', True)])
        self.assertEqual(self.p.get(AGENT, 'keyboard_read').count, 1)

    def test_stop_then_resume_does_not_revive_queued_input_read(self):
        authorize(self.b, [dict(kind='keyboard_read', keys=['x'])])
        args = dict(device='keyboard')
        queued = dict(done=Event(), expired=Event(), cancelled=self.b.cancelled, generation=self.b.generation,
                      request=dict(command='read_input', arguments=args))
        self.assertTrue(self.call('stop_all_tools')['ok'])
        self.assertTrue(self.call('resume_tools')['ok'])
        self.b.access.monitor.record('keyboard', 'x', True)
        self.b.execute(queued)
        self.assertEqual(queued['response'], dict(ok=False, cancelled=True))
        self.assertEqual(self.call('read_input', arguments=args)['events'], [('x', True)])
        self.assertEqual(self.p.get(AGENT, 'keyboard_read').count, 1)

    def test_position_usage_counts_deliveries_not_probes_or_cached_snapshots(self):
        self.p.clock = Mock(return_value=10.)
        authorize(self.b)
        self.b.access.filter(dict(mouse='cached'))
        self.assertIsNone(self.call('state', turn_start=1)['mouse'])
        for _ in range(3):
            self.assertEqual(self.call('state')['mouse'], 'secret')
        def usage():
            state = self.call('permission_status')
            grant = next(g for g in state['grants'] if g['kind'] == 'mouse_read')
            return grant['total'], grant['last_second']
        self.assertEqual(usage(), (3, 3))
        self.p.clock.return_value += 1
        self.assertEqual(usage(), (3, 0))

    def start_active_job(self):
        from python_sandbox import SandboxJob
        self.b.active_job = SandboxJob('pass')
        self.b.job_envelope = dict(request=dict(command='run_python'), done=Event())
        return self.b.active_job

    def test_revoke_all_cancels_job_without_leaving_other_authority(self):
        self.p.configure('custom', [Terms('overlay'), Terms('capture', total=3), Terms('python')])
        capture = self.p.require(AGENT, 'capture')
        self.p.enable_microphone()
        self.p.propose([Terms('gaze')])
        job = self.start_active_job()
        self.p.invalidate()
        self.assertTrue(job.cancelled.is_set())
        self.assertIsNone(self.b.active_job)
        self.assertFalse(self.p.grants or self.p.pending or self.p.rules or self.p.budgets)
        self.assertEqual(self.p.mode, 'ask')
        with self.assertRaises(PermissionError):
            self.p.charge(capture)

    def test_native_unmute_and_restart_leave_desktop_job_running(self):
        self.p.configure('custom', [Terms('python')])
        job = self.start_active_job()
        self.p.enable_microphone()
        self.assertFalse(job.cancelled.is_set())
        self.p.manage(self.p.require(AGENT, 'microphone'), enabled=False)
        self.assertTrue(job.cancelled.is_set())
        job = self.start_active_job()
        self.p.enable_microphone()
        self.assertFalse(job.cancelled.is_set())
        self.p.revoke(AGENT, 'python')
        self.assertTrue(job.cancelled.is_set())

    def test_paused_settings_reload_and_revoke_with_native_qsettings(self):
        from tempfile import TemporaryDirectory
        from PySide6.QtCore import QSettings
        path = self.enterContext(TemporaryDirectory()) + '/permissions.ini'
        def reopen():
            settings = QSettings(path, QSettings.Format.IniFormat)
            bridge = DesktopControlBridge(DesktopController(self.desktop), python_mode='control')
            bridge.load_permissions(settings)
            return bridge
        first = reopen()
        first.permissions.configure('custom', [Terms('capture', total=3)])
        first.permissions.charge(first.permissions.require(AGENT, 'capture'))
        first.pause_permissions(True)
        first.permissions.settings.sync()
        paused = reopen()
        self.assertTrue(paused.permissions.paused)
        self.assertFalse(paused.permissions.grants)
        paused.pause_permissions(False)
        self.assertTrue(paused.permissions.require(AGENT, 'capture').automatic)
        self.assertEqual(paused.permissions.health(AGENT)['shared_remaining'], {'capture': 2})
        paused.permissions.invalidate()
        paused.permissions.settings.sync()
        fresh = reopen()
        self.assertFalse(fresh.permissions.paused)
        self.assertEqual(fresh.permissions.mode, 'ask')
        self.assertFalse(fresh.permissions.grants)

    def test_saved_capture_accepts_explicit_window_but_manual_target_cannot_change(self):
        from unittest.mock import patch
        self.p.configure('custom', [Terms('capture')])
        target = dict(window=111, pid=222)
        reply = self.call('request_permissions', arguments=dict(permissions=[dict(kind='capture', **target)]))
        self.assertIsNone(reply['pending'])
        self.assertTrue(reply['active'])
        self.desktop._encode_pixmap.return_value = dict(image='pixels')
        with patch('live_capture.XCapture') as capture:
            self.assertTrue(self.call('screenshot_window', arguments=target)['ok'])
            capture.return_value.window.assert_called_once_with(111, 222)
            self.p.invalidate()
            authorize(self.b, [dict(kind='capture', window=111, pid=333)])
            self.assertFalse(self.call('screenshot_window', arguments=target)['ok'])
            capture.return_value.window.assert_called_once()

    def test_batch_from_before_regrant_cannot_use_replacement(self):
        import time
        authorize(self.b)
        old = time.monotonic_ns()
        self.p.revoke(AGENT, 'keyboard_write')
        authorize(self.b, [dict(kind='keyboard_write', operations=['tap'], keys=['x'])])
        self.assertFalse(self.call('keys', keys=['x'], turn_start=old)['ok'])
        self.desktop.press_keys.assert_not_called()
        self.assertTrue(self.call('keys', keys=['x'])['ok'])

    def test_physical_takeover_reports_only_delivered_characters_and_stops_typing(self):
        from qwen_agent import tool_details
        authorize(self.b, [dict(kind='keyboard_write', operations=['type'], keys=['*'], rate=8, total=16)])
        self.desktop.type_text.return_value = {}
        text = 'abcdefghijklmnop'
        env = dict(done=Event(), expired=Event(), cancelled=self.b.cancelled, generation=self.b.generation,
                   request=dict(command='type', text=text))
        self.b.execute(env)
        self.b.access.monitor.record('keyboard', 'z', True)
        self.assertTrue(env['done'].is_set())
        self.assertEqual(env['response'], dict(ok=False, cancelled=True, error='physical takeover', characters=8))
        self.assertEqual(tool_details('type_text', dict(text=text), env['response']),
                         'physical takeover — typed 8 of 16 characters')
        self.b.type_tick()
        self.desktop.type_text.assert_called_once_with('abcdefgh')
        grant = self.p.require(AGENT, 'keyboard_write')
        self.assertEqual((grant.count, grant.blocked['physical takeover']), (8, 1))

    def test_typing_waits_for_rolling_capacity_including_earlier_taps(self):
        self.p.clock = Mock(return_value=10.)
        authorize(self.b, [dict(kind='keyboard_write', operations=['type', 'tap'], keys=['*'], rate=10, total=20)])
        self.assertTrue(self.call('keys', keys=['x'])['ok'])
        self.desktop.type_text.return_value = {}
        env = dict(done=Event(), expired=Event(), cancelled=self.b.cancelled, generation=self.b.generation,
                   request=dict(command='type', text='abcdefghijklmnop'))
        self.b.execute(env)
        g = self.p.get(AGENT, 'keyboard_write')
        for now in (10.8, 10.9):
            self.p.clock.return_value = now
            self.b.type_tick()
            self.assertEqual(g.count, 10)
            self.assertFalse(env['done'].is_set())
        self.assertGreaterEqual(self.b.type_timer.interval(), 100)
        self.p.clock.return_value = 11.
        self.b.type_tick()
        self.assertEqual(env['response'], dict(ok=True, characters=16))
        self.assertEqual(''.join(c.args[0] for c in self.desktop.type_text.call_args_list), 'abcdefghijklmnop')
        self.assertFalse(g.blocked)
