import os
import time
import unittest
from concurrent.futures import Future
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock, patch

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
from PySide6.QtCore import QPoint, QRect, Qt
from PySide6.QtGui import QImage, QColor
from PySide6.QtWidgets import QApplication

from desktop_control import CANVAS_Z, ToolProfile, monitor_layout
from permissions import AGENT, Terms
from gaze_overlay import OverlayApplication, paint_annotation, screenshot_image
from task_layers import canvas
from task_messages import MAX_HOPS
from test_task_access import GrantedTasks as LayerTasks


class LiveTests(unittest.TestCase):
    def setUp(self):
        self.app = QApplication.instance() or QApplication([])
        desktop = self.desktop = object.__new__(OverlayApplication)
        desktop.geometry = (-100, 0, 400, 100)
        desktop.screen_geometries = [(-100, 0, 100, 100), (0, 0, 200, 100), (200, 20, 100, 80)]
        desktop.application = Mock()
        desktop.application.screens.return_value = [Mock(geometry=Mock(return_value=QRect(*rect)),
            devicePixelRatio=Mock(return_value=1), refreshRate=Mock(return_value=120)) for rect in desktop.screen_geometries]
        desktop.monitor_layout = monitor_layout(desktop.application.screens())
        desktop.overlay = SimpleNamespace(winId=lambda: 99, task_layers={}, annotation_canvas=canvas(400, 100),
                                          temporary_canvas=None, canvas_z=CANVAS_Z.copy(), update=Mock())
        desktop.control_bridge = SimpleNamespace(profile=ToolProfile.DESKTOP, python_mode='observe',
                                                 stopped=False, cancelled=Event())
        self.manager = LayerTasks(desktop, paint_annotation)
        self.backend = self.enterContext(patch('live_tasks.XCapture')).return_value
        self.backend.grab.side_effect = self.grab
        self.addCleanup(self.manager.close)
        self.spec = dict(kind='live', monitor=1, sources=[dict(name='work', monitor=0)],
                         views=[dict(source='work')], output=[20, 0, 100, 100], restore=True)

    def grab(self, requests, excluded):
        self.assertEqual(excluded, {99})
        images = {}
        for name, rect in requests.items():
            image = QImage(rect.size(), QImage.Format.Format_RGB32)
            image.fill(QColor('red'))
            images[name] = image
        return images

    def wait(self, condition):
        deadline = time.monotonic() + 4
        while time.monotonic() < deadline:
            self.app.processEvents()
            if condition():
                return
            for t in self.manager.tasks.values():
                self.assertNotEqual(t.status, 'failed', t.error)
            time.sleep(.002)
        self.fail('Live task did not publish')

    def displayed(self, task):
        return screenshot_image({f'task:{task.id}'}, None, self.desktop.overlay.annotation_canvas,
                                self.desktop.geometry, self.desktop.geometry, layers=self.manager.layers)

    def test_selected_outputs_skip_gaps_share_capture_and_use_fastest_selected_rate(self):
        for screen, hz in zip(self.desktop.application.screens(), (60, 240, 144)):
            screen.refreshRate.return_value = hz
        self.manager.clock = lambda: 10
        spec = dict(kind='live', monitors=[0, 2], sources=self.spec['sources'], views=[
            dict(source='work', fit='stretch'), dict(type='erase', monitor=2, x=0, y=0, width=5, height=5)])
        with patch('live_tasks.MAX_PIXELS', 18000):  # Count surfaces, not the empty space between them.
            task = self.manager.start(spec)
        engine = self.manager.live
        engine.advance()
        self.assertAlmostEqual(engine.streams[task.id].due, 10 + 1/144)
        engine.pending[0].result(timeout=2)
        engine.collect()
        self.backend.grab.assert_called_once()
        image = self.displayed(task)
        self.assertEqual(image.pixelColor(99, 50), QColor('red'))
        self.assertEqual(image.pixelColor(150, 50).alpha(), 0)
        self.assertEqual(image.pixelColor(301, 21).alpha(), 0)
        self.assertEqual(image.pixelColor(301, 30), QColor('red'))
        self.manager.permissions.revoke(task.id, 'overlay')
        self.assertNotIn(task.id, self.manager.layers)
        self.assertNotIn(task.id, engine.streams)

    @unittest.skipUnless(Path('/usr/bin/bwrap').exists(), 'requires Bubblewrap')
    def test_one_script_draws_across_the_pointer_seam_and_on_a_local_monitor_without_capture(self):
        self.desktop.control_bridge.access.read.return_value = dict(position=[0, 50])
        task = self.manager.start(dict(kind='live', monitors='all', sources=[], fps=30,
            inputs=[dict(kind='mouse_read', operations=['position'])], code='''
def on_frame(ctx):
    assert ctx.canvas.position == (-100, 0) and ctx.canvas.size == (400, 100)
    assert ctx.monitors[2].position == (200, 20)
    x, y = ctx.mouse.position
    ctx.canvas.draw(type='line', x1=x-5, y1=y, x2=x+5, y2=y, color='blue', stroke_width=4)
    ctx.monitors[2].draw(type='line', x1=0, y1=5, x2=10, y2=5, color='red', stroke_width=4)
'''))
        engine = self.manager.live
        engine.advance()
        stream = engine.streams[task.id]
        self.assertAlmostEqual(stream.due - stream.started, 1/30)
        engine.pending[0].result(timeout=2)
        engine.collect()
        self.assertEqual(self.manager.permissions.require(task.id, 'python').count, 1)
        self.wait(lambda: task.asset)
        image = self.displayed(task)
        for x in (98, 102):
            self.assertEqual(image.pixelColor(x, 50), QColor('blue'))
        self.assertEqual(image.pixelColor(305, 25), QColor('red'))
        self.backend.grab.assert_not_called()
        self.assertNotIn((task.id, 'capture'), self.manager.permissions.grants)

    def test_invalid_multi_monitor_targets_and_combined_budget_fail_before_capture(self):
        spec = dict(kind='live', monitors=[0, 2], sources=self.spec['sources'], views=self.spec['views'])
        for change in (dict(monitor=1), dict(output=[0, 0, 1, 1]), dict(monitors=[]), dict(monitors=[True]),
                       dict(monitors=[2, 2]), dict(monitors=[3]), dict(views=[dict(source='work', monitor=1)]),
                       dict(monitors='all', views=[dict(source='work', monitor=3)])):
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.manager.start(dict(spec, **change))
        with patch('live_tasks.MAX_PIXELS', 17999), self.assertRaisesRegex(ValueError, 'Combined live output'):
            self.manager.start(spec)
        self.assertFalse(self.manager.tasks)
        self.backend.grab.assert_not_called()

    def test_share_capture_without_sharing_selected_layers_and_reload(self):
        self.desktop.overlay.annotation_canvas.setPixelColor(2, 4, QColor('blue'))
        one = self.manager.start(self.spec)
        two = self.manager.start(dict(self.spec, sources=[dict(name='work', monitor=0, region=[2, 4, 1, 1],
                                                              layers=['desktop', 'annotations'])], output=[0, 1, 1, 1]))
        self.wait(lambda: one.asset and two.asset)
        self.assertEqual(self.backend.grab.call_args.args[0], {0: QRect(-100, 0, 100, 100)})
        self.assertEqual(one.asset.pixelColor(2, 4), QColor('red'))
        self.assertEqual(two.asset.pixelColor(0, 0), QColor('blue'))
        self.assertEqual(self.manager.layers[one.id].parts[0][1], QPoint(120, 0))
        saved = self.manager.snapshot()[0]
        self.manager.update(one.id, 1, {'action':'remove'})
        self.manager.restore(saved)
        self.assertEqual(self.manager.tasks[one.id].revision, 2)
        self.manager.update(one.id, 2, {'action':'resume'})
        self.wait(lambda: one.id in self.manager.layers)

    def test_live_monitor_excludes_even_hidden_outputs_that_can_reappear_mid_frame(self):
        self.desktop.protected_windows = [SimpleNamespace(winId=lambda: 123, isVisible=lambda: False)]

        def capture(requests, excluded):
            image = canvas(100, 100)
            image.fill(QColor('red' if {99, 123} <= excluded else 'blue'))
            return {0: image}

        self.backend.grab.side_effect = capture
        task = self.manager.start(self.spec)
        self.wait(lambda: task.asset)
        self.assertEqual(task.asset.pixelColor(0, 0), QColor('red'))

    def test_window_crops_share_a_bounded_read_with_client_local_coordinates(self):
        def capture(requests, excluded):
            self.assertEqual(requests, {(42, 80): QRect(17, 8, 6, 3)})
            image = canvas(6, 3)
            image.setPixelColor(0, 0, QColor('blue'))
            image.setPixelColor(5, 2, QColor('yellow'))
            return {(42, 80): image}

        self.backend.grab.side_effect = capture
        source = dict(window=42, pid=80)
        task = self.manager.start(dict(self.spec, output=[0, 0, 2, 1], sources=[
            dict(source, name='left', region=[17, 8, 1, 1]),
            dict(source, name='right', region=[22, 10, 1, 1])], views=[
                dict(source='left', rect=[0, 0, 1, 1]), dict(source='right', rect=[1, 0, 1, 1])]))
        self.wait(lambda: task.asset)
        self.assertEqual(task.asset.pixelColor(0, 0), QColor('blue'))
        self.assertEqual(task.asset.pixelColor(1, 0), QColor('yellow'))

    def test_hidden_drawing_contributes_no_pixels_until_shown(self):
        ink = self.manager.start(dict(kind='drawing', monitor=0, elements=[
            dict(type='line', x1=0, x2=20, y1=5, y2=5, stroke_width=6, color='blue')]))
        source = dict(name='work', monitor=0, layers=[f'task:{ink.id}'])
        task = self.manager.start(dict(self.spec, sources=[source]))
        self.wait(lambda: task.asset and task.asset.pixelColor(5, 5) == QColor('blue'))
        self.assertGreater(self.manager.permissions.require(task.id, 'capture').count, 0)
        self.manager.update(ink.id, 1, dict(action='hide'))
        self.wait(lambda: task.asset and task.asset.pixelColor(5, 5).alpha() == 0)
        self.manager.update(ink.id, 2, dict(action='show'))
        self.wait(lambda: task.asset and task.asset.pixelColor(5, 5) == QColor('blue'))
        self.assertFalse(self.backend.grab.called)
        self.manager.update(ink.id, 3, dict(action='remove'))
        self.wait(lambda: task.status == 'failed')
        self.assertIsNone(task.asset)

    def test_focus_layers_stay_visible_locally_but_not_in_public_crops_or_shared_frames(self):
        tasks = self.desktop.tasks = self.manager
        ink = tasks.start(dict(kind='drawing', monitor=0, elements=[
            dict(type='line', x1=0, x2=20, y1=5, y2=5, stroke_width=6, color='blue')]))
        spec = dict(self.spec, sources=[dict(name='work', monitor=0, layers=['tasks'])])
        local = tasks.start(spec)
        with tasks.privacy.transition(True):
            pass
        with tasks.privacy.transition(False):
            pass
        public = tasks.start(spec)
        self.wait(lambda: local.asset and public.asset)
        self.assertEqual(local.asset.pixelColor(5, 5), QColor('blue'))
        self.assertEqual(public.asset.pixelColor(5, 5).alpha(), 0)
        for layer in ('tasks', f'task:{ink.id}'):
            request = dict(layers=[layer], viewer=local.id)
            crop = self.desktop._capture_screenshot((-95, 5, 1, 1), request, raw=True)
            self.assertEqual(crop['pixels'], bytes(4))

    def test_late_frame_after_edit_and_stop_is_discarded(self):
        gate = Event()
        self.addCleanup(gate.set)
        def delayed(*args):
            gate.wait(2)
            return self.grab(*args)
        self.backend.grab.side_effect = delayed
        task = self.manager.start(self.spec)
        self.wait(lambda: self.backend.grab.called)
        info = self.manager.execute('task_update', dict(id=task.id, revision=1,
                                    change=dict(action='configure', output=[5, 6, 40, 20])))
        self.assertEqual(info['output'], [5, 6, 40, 20])
        self.manager.suspend()
        gate.set()
        self.wait(lambda: self.manager.live.pending is None)
        self.assertNotIn(task.id, self.manager.layers)
        current = self.manager.update(task.id, 3, {'action':'resume'})
        self.wait(lambda: current.asset)
        self.assertEqual(current.asset.width(), 40)
        self.desktop.overlay.update.assert_called_with(QRect(105, 6, 40, 20))
        paused = self.manager.update(task.id, 4, {'action':'pause'})
        self.assertIsNotNone(paused.asset)
        self.assertFalse(self.manager.live.streams)

    def test_restart_never_republishes_unvalidated_pixels(self):
        task = self.manager.start(self.spec)
        self.wait(lambda: task.asset)
        paused = self.manager.update(task.id, 1, dict(action='pause'))
        self.assertIn(task.id, self.manager.layers)
        resumed = self.manager.update(task.id, paused.revision, dict(action='resume'))
        self.assertNotIn(task.id, self.manager.layers)
        self.wait(lambda: resumed.asset)
        self.manager.suspend()
        self.backend.grab.side_effect = ValueError('source closed')
        restarted = self.manager.update(task.id, self.manager.tasks[task.id].revision, dict(action='resume'))
        self.assertNotIn(task.id, self.manager.layers)
        self.assertFalse(restarted.metrics)
        self.wait(lambda: restarted.status == 'failed')
        self.assertNotIn(task.id, self.manager.layers)

    def test_showing_a_paused_frame_requires_the_original_layout(self):
        task = self.manager.start(dict(kind='live', monitors=[0, 2], sources=self.spec['sources'],
                                       views=[dict(source='work', monitor=2, fit='stretch')]))
        self.wait(lambda: task.asset)
        for action in ('pause', 'hide', 'show'):
            task = self.manager.update(task.id, task.revision, dict(action=action))
        self.assertEqual(self.displayed(task).pixelColor(320, 50), QColor('red'))
        task = self.manager.update(task.id, task.revision, dict(action='hide'))
        _, excluded, selected = self.desktop.application.screens()
        excluded.geometry.return_value, selected.geometry.return_value = selected.geometry(), excluded.geometry()
        task = self.manager.update(task.id, task.revision, dict(action='show'))
        self.assertEqual(self.displayed(task).pixelColor(320, 50).alpha(), 0)
        self.assertNotIn(task.id, self.manager.layers)
        self.assertIsNone(task.asset)
        self.assertFalse(self.manager.live.streams)

    def test_visible_paused_frame_is_blocked_before_the_next_task_tick(self):
        task = self.manager.start(self.spec)
        self.wait(lambda: task.asset)
        task = self.manager.update(task.id, task.revision, dict(action='pause'))
        self.assertEqual(self.displayed(task).pixelColor(125, 5), QColor('red'))
        self.desktop.application.screens()[1].serialNumber.return_value = 'replacement'
        self.assertEqual(self.displayed(task).pixelColor(125, 5).alpha(), 0)
        self.desktop.overlay.update.reset_mock()
        self.manager.frame(None)
        self.assertNotIn(task.id, self.manager.layers)
        self.desktop.overlay.update.assert_called_once_with(QRect(120, 0, 100, 100))

    @unittest.skipUnless(Path('/usr/bin/bwrap').exists(), 'requires Bubblewrap')
    def test_live_messages_update_text_and_reply_without_losing_animation_state(self):
        manager = self.manager
        task = manager.start(dict(kind='live', sources=[], monitor=1, fps=30, code='''
frame = 0
text = 'original'
def on_frame(ctx):
    global frame, text
    frame += 1
    for m in ctx.messages:
        if m.type == 'set_text':
            text = m.data['text']
            ctx.reply(m, dict(type='displayed', frame=frame))
    ctx.canvas.text(5, 24, text)
'''))
        stream = manager.live.streams[task.id]
        self.wait(lambda: stream.callbacks >= 2)
        process = stream.worker.process
        for args in [dict(sender='agent', recipient=task.id),
                     dict(sender=task.id, recipient='agent', delivery='inbox')]:
            manager.request_link(args)
            manager.decide_link(next(reversed(manager.links)), True)
        sent = manager.bus.send('agent', dict(id=task.id, message=dict(type='set_text', text='updated')))
        self.wait(lambda: stream.drawings and stream.drawings[0]['text'] == 'updated')
        reply, = manager.read_mail('agent')
        self.assertEqual((reply['sender'], reply['reply_to']), (task.id, sent['message_id']))
        self.assertGreater(reply['data']['frame'], 2)
        self.assertIs(stream.worker.process, process)
        self.assertEqual(task.revision, 1)
        self.assertFalse(manager.events.take(manager.clock())['events'])
        self.backend.grab.assert_not_called()

    @unittest.skipUnless(Path('/usr/bin/bwrap').exists(), 'requires Bubblewrap')
    def test_countdown_notifies_live_overlay_once_without_agent_wake(self):
        manager = self.manager
        timer = manager.start(dict(kind='countdown', duration_ms=1000))
        paper = manager.start(dict(kind='live', sources=[], monitor=1, fps=30, code='''
text = 'waiting'
def on_frame(ctx):
    global text
    for msg in ctx.messages:
        if msg.type == 'expired':
            text = 'Time is up'
    ctx.canvas.text(10, 30, text)
'''))
        manager.request_link(dict(sender=timer.id, recipient=paper.id))
        manager.decide_link(next(iter(manager.links)), True)
        manager.tick(timer, timer.since + 1)
        stream = manager.live.streams[paper.id]
        self.wait(lambda: stream.drawings and stream.drawings[0]['text'] == 'Time is up')
        self.assertEqual(timer.status, 'finished')
        self.assertEqual(manager.bus.boxes[paper.id].counts['delivered'], 1)
        self.assertFalse(manager.events.take(manager.clock())['events'])
        self.assertFalse(manager.read_mail('agent'))

    def test_callback_cannot_send_through_replacement_link(self):
        worker = self.enterContext(patch('live_tasks.LiveWorker')).return_value
        future = worker.submit.return_value = Future()
        manager = self.manager
        task = manager.start(dict(self.spec, code='def on_frame(ctx): pass'))
        args = dict(sender=task.id, recipient='agent', delivery='immediate')
        manager.request_link(args)
        link, = manager.links
        manager.decide_link(link, True)
        self.wait(lambda: worker.submit.called)
        manager.decide_link(link, False)
        manager.request_link(args)
        manager.decide_link(next(iter(manager.links)), True)
        worker.submit.return_value = Future()
        future.set_result(([], None, [], [dict(id='agent', message={'private': True})]))
        self.wait(lambda: manager.live.streams[task.id].callbacks)
        self.assertFalse(manager.read_mail('agent'))

    def test_live_event_retains_its_own_forwarding_depth_across_frame_submission(self):
        worker = self.enterContext(patch('live_tasks.LiveWorker')).return_value
        manager = self.manager
        live = manager.start(dict(kind='live', sources=[], monitor=1, code='def on_frame(ctx): pass'))
        consumer = manager.start(dict(kind='custom_python', hook='on_event', source_id=live.id,
                                      code='def on_event(ctx): return {}'))
        manager.request_link(dict(sender=consumer.id, recipient=live.id))
        route, = manager.links
        manager.decide_link(route, True)
        message = dict(id=live.id, message=dict(type='echo'))
        engine = manager.live

        def frame():
            callback = worker.submit.return_value = Future()
            engine.streams[live.id].due = 0
            engine.advance()
            engine.pending[0].result(timeout=2)
            engine.collect()
            return callback

        def forward_event():
            reply = Future()
            with patch.object(manager.pool, 'submit', return_value=reply):
                manager.schedule_callback(consumer, manager.clock())
            reply.set_result(dict(outbox=[message]))
            manager.collect_callbacks()

        manager.bus.send(consumer.id, message, hops=MAX_HOPS - 1)
        frame().set_result(([], 'pulse', [], []))
        independent = frame()
        forward_event()
        self.assertEqual(live.event_hops, MAX_HOPS)
        self.assertEqual(manager.bus.boxes[consumer.id].counts['blocked'], 1)
        self.assertFalse(manager.read_mail(live.id))

        independent.set_result(([], 'pulse', [], []))
        frame()
        forward_event()
        self.assertEqual(live.event_hops, 0)
        self.assertEqual([m['type'] for m in manager.read_mail(live.id)], ['echo'])

    def test_completed_event_precedes_failure_of_next_capture(self):
        finished = Future()
        finished.set_result(([], 'finished', [], []))
        worker = self.enterContext(patch('live_tasks.LiveWorker')).return_value
        worker.submit.return_value = finished
        source = dict(name='work', window=42, pid=80)
        self.backend.grab.side_effect = [{(42, 80): canvas(10, 10)}, {(42, 80): ValueError('closed')}]
        task = self.manager.start(dict(self.spec, sources=[source], code='def on_frame(ctx): pass',
                                       sync=True, delivery='immediate'))
        self.wait(lambda: task.status == 'failed')
        events = self.manager.events.take(self.manager.clock())['events']
        self.assertEqual([(e['event'], e['count']) for e in events], [('finished', 1), ('failed', 1)])
        self.assertIsNone(task.asset)

    def test_slow_scripts_only_refresh_unsynchronized_source_views(self):
        def scripted(result):
            first = Future()
            first.set_result((result, None, [], []))
            return Mock(submit=Mock(side_effect=[first, Future()]))

        array = [{'array': canvas(10, 10)}]
        workers = [scripted(array), scripted(array), scripted([{'source': 'work'}])]
        self.enterContext(patch('live_tasks.LiveWorker', side_effect=workers))
        spec = dict(self.spec, code='def on_frame(ctx): pass')
        synced = self.manager.start(dict(spec, sync=True))
        processed = self.manager.start(dict(spec, views=[]))
        native = self.manager.start(dict(spec, views=[], sources=[dict(name='work', monitor=1)]))
        self.wait(lambda: native.metrics.get('frames', 0) >= 4)
        self.assertEqual(self.backend.grab.call_args.args[0], {1: QRect(0, 0, 200, 100)})
        self.assertEqual(synced.metrics['frames'], 1)
        self.assertEqual(processed.metrics['frames'], 1)
        self.assertEqual(native.metrics['callbacks'], 1)
        self.assertEqual(self.manager.permissions.grants[native.id, 'python'].count, 2)

    @unittest.skipUnless(Path('/usr/bin/bwrap').exists(), 'requires Bubblewrap')
    def test_processed_and_original_share_a_synchronized_capture_and_wake_agent(self):
        def changing(*args):
            frames = self.grab(*args)
            frames[0].fill(QColor(self.backend.grab.call_count % 255, 0, 0))
            return frames
        self.backend.grab.side_effect = changing
        task = self.manager.start(dict(self.spec, views=[dict(source='work', rect=[0,0,50,50])], delivery='immediate',
            sync=True, code='''
def on_frame(ctx):
    ctx.canvas.draw_image(ctx.sources['work'].rgba(), rect=[50,0,50,50])
    return 'processed'
'''))
        self.wait(lambda: task.last_event)
        self.assertGreater(self.backend.grab.call_count, 1)
        self.assertEqual(task.asset.pixelColor(5, 5), task.asset.pixelColor(55, 5))
        self.assertEqual(self.manager.events.take(self.manager.clock())['events'][0]['event'], 'processed')

    def test_combined_budget_counts_drawing_only_sources_and_resized_windows(self):
        self.enterContext(patch('live_tasks.MAX_SOURCE_PIXELS', 15000))
        ink = dict(name='work', monitor=0, layers=['annotations'])
        with self.assertRaisesRegex(ValueError, 'source budget'):
            self.manager.start(dict(self.spec, sources=[ink, dict(ink, name='other', layers=['tasks'])]))
        window = dict(name='other', window=42, pid=80)
        image = canvas(50, 100)
        self.backend.grab.side_effect = lambda requests, excluded: {(42, 80): image}
        task = self.manager.start(dict(self.spec, sources=[ink, window]))
        self.wait(lambda: task.asset)
        image = canvas(51, 100)
        self.wait(lambda: task.status == 'failed')
        self.assertIn('source budget', task.error)
        self.assertIsNone(task.asset)

    def test_invalid_static_drawings_cannot_replace_a_running_saved_task(self):
        task = self.manager.start(self.spec)
        self.wait(lambda: task.asset)
        count = task.metrics['frames']
        for invalid in [dict(type='text', text='missing position'),
                        dict(type='ellipse', x=0, y=0, width=0, height=2),
                        dict(type='line', x1=1, y1=1, x2=2, y2=2, color='invalid')]:
            change = dict(action='configure', views=[dict(source='work'), invalid])
            with self.subTest(view=invalid), self.assertRaises(ValueError):
                self.manager.execute('task_update', dict(id=task.id, revision=1, change=change))
        saved, = self.manager.snapshot()
        self.assertEqual(saved['revision'], 1)
        self.assertEqual(saved['spec'], self.spec)
        self.wait(lambda: task.metrics['frames'] > count)
        self.assertEqual(task.asset.pixelColor(5, 5), QColor('red'))

    def test_cancelled_queued_batch_preserves_other_streams_only_capture(self):
        first = self.manager.start(self.spec)
        engine, store = self.manager.live, self.manager.permissions
        gate = Event()
        self.addCleanup(gate.set)
        engine.pool.submit(gate.wait, 4)
        second = self.manager.start(self.spec)
        capture = store.require(second.id, 'capture')
        store.manage(capture, total=1)
        engine.advance()
        store.revoke(first.id, 'capture')
        gate.set()
        engine.pending[0].result(timeout=2)
        engine.collect()
        self.backend.grab.assert_not_called()
        self.assertEqual(capture.count, 0)
        engine.streams[second.id].due = 0
        engine.advance()
        engine.pending[0].result(timeout=2)
        engine.collect()
        self.backend.grab.assert_called_once()
        self.assertEqual(capture.count, 1)
        self.assertIsNotNone(second.asset)

    def test_inflight_frame_reserves_last_shared_capture_across_jobs_and_agent(self):
        store = self.manager.permissions
        store.configure('custom', [Terms('task'), Terms('overlay'), Terms('capture', total=1)])
        first = self.manager.start(self.spec)
        second = self.manager.start(self.spec)
        engine = self.manager.live
        engine.advance()
        with self.assertRaisesRegex(PermissionError, 'total limit'):
            store.charge(store.require(AGENT, 'capture'))
        self.assertIsNone(self.manager.request_access(second.id, []))
        engine.pending[0].result(timeout=2)
        engine.collect()
        self.assertIsNotNone(first.asset)
        self.assertIsNone(second.asset)
        self.assertEqual(store.health(AGENT)['shared_remaining'], {'capture': 0})
        self.assertEqual([t.kind for t in self.manager.request_access(second.id, []).terms], ['capture'])

    def test_shutdown_charges_acquired_frame_once_without_publishing(self):
        from tempfile import TemporaryDirectory
        from PySide6.QtCore import QSettings
        from permissions import Permissions
        path = self.enterContext(TemporaryDirectory()) + '/permissions.ini'
        store = self.manager.permissions
        store.load_rules(QSettings(path, QSettings.Format.IniFormat))
        store.configure('custom', [Terms('task'), Terms('overlay'), Terms('capture', total=1)])
        task = self.manager.start(self.spec)
        engine = self.manager.live
        engine.advance()
        engine.pending[0].result(timeout=2)
        engine.close()
        engine.collect()
        self.assertIsNone(task.asset)
        self.assertEqual(store.budgets['capture'].reserved, 0)
        store.settings.sync()
        fresh = Permissions(store.profile, store.python_mode)
        fresh.load_rules(QSettings(path, QSettings.Format.IniFormat))
        self.assertEqual(fresh.health(AGENT)['shared_remaining'], {'capture': 0})
        self.assertIsNone(fresh.get(AGENT, 'capture'))

    def test_shutdown_releases_queued_capture_without_charging(self):
        store = self.manager.permissions
        store.configure('custom', [Terms('task'), Terms('overlay'), Terms('capture', total=1)])
        self.manager.start(self.spec)
        engine = self.manager.live
        gate = Event()
        engine.pool.submit(gate.wait, 4)
        engine.advance()
        engine.pending[0].add_done_callback(lambda _: gate.set())
        engine.close()
        self.backend.grab.assert_not_called()
        self.assertEqual(store.budgets['capture'].reserved, 0)
        store.charge(store.require(AGENT, 'capture'))

    def test_late_acquisition_does_not_charge_replacement_grant(self):
        task = self.manager.start(self.spec)
        engine, store = self.manager.live, self.manager.permissions
        original = store.require(task.id, 'capture')
        engine.advance()
        engine.pending[0].result(timeout=2)
        request = self.manager.request_access(task.id, [original.terms])
        store.decide(request, request.terms)
        engine.collect()
        self.assertEqual(original.count, 1)
        self.assertEqual(store.require(task.id, 'capture').count, 0)
        self.assertIsNone(task.asset)

    def test_replacement_during_capture_never_reaches_script_or_layer(self):
        worker = self.enterContext(patch('live_tasks.LiveWorker')).return_value
        task = self.manager.start(dict(self.spec, code='def on_frame(ctx): pass',
                                       inputs=[dict(kind='keyboard_read', keys=['right'])]))
        engine = self.manager.live
        engine.advance()
        engine.pending[0].result(timeout=2)
        self.desktop.application.screens()[0].serialNumber.return_value = 'replacement'
        engine.collect()
        worker.submit.assert_not_called()
        self.desktop.control_bridge.access.read.assert_not_called()
        self.assertEqual(self.manager.permissions.require(task.id, 'capture').count, 1)
        self.assertEqual(self.manager.permissions.require(task.id, 'python').count, 0)
        self.assertIsNone(task.asset)
        self.assertEqual(task.status, 'failed')

    def test_invalid_layout_and_disabled_profile(self):
        with self.assertRaises(ValueError):
            self.manager.start(dict(self.spec, output=[150, 0, 100, 100]))
        self.manager.profile = ToolProfile.COMPANION
        with self.assertRaises(ValueError):
            self.manager.start(self.spec)
        with self.assertRaises(ValueError):
            self.manager.execute('task_list', {'windows':True})
