from pathlib import Path
import time
import unittest

from PySide6.QtGui import QImage, QColor

from live_worker import LiveWorker


@unittest.skipUnless(Path('/usr/bin/bwrap').exists(), 'needs Bubblewrap')
class WorkerTests(unittest.TestCase):
    def launch(self, code, timeout=2, **layout):
        worker = LiveWorker(code, timeout, **layout)
        self.addCleanup(worker.close, wait=True)
        return worker

    def test_persistent_globals_lazy_sources_and_binary_rgba(self):
        worker = self.launch('''
import cv2
number = 0
def on_frame(ctx):
    global number
    number += 1
    source = ctx.sources['video']
    ctx.canvas.draw_image(source, rect=(0, 0, *ctx.canvas.size))
    assert source.rgba() is source.rgba()
    ctx.canvas.draw_image(cv2.cvtColor(source.rgba(), cv2.COLOR_RGBA2BGRA))
    ctx.canvas.text(3, 5, str(number))
    if number == 2:
        return 'second'
''')
        frame = QImage(800, 600, QImage.Format.Format_RGB32)
        frame.fill(QColor('red'))
        for number in (1, 2):
            views, event, intents, outbox = worker.submit({'video': frame}, (800, 600), 0, 0).result(4)
            self.assertFalse(intents)
            self.assertFalse(outbox)
            self.assertEqual(views[0], {'source': 'video', 'rect': [0, 0, 800, 600]})
            self.assertEqual(views[1]['array'].pixelColor(799, 599), QColor('blue'))
            self.assertEqual(views[2]['text'], str(number))
            self.assertEqual(event, 'second' if number == 2 else None)

    def test_monitor_canvases_share_one_ordered_frame_and_binary_stream(self):
        worker = self.launch('''
import numpy as np
def on_frame(ctx):
    assert set(ctx.monitors) == {0, 2}
    assert ctx.canvas.position == (-40, -5) and ctx.canvas.size == (120, 45)
    assert ctx.monitors[2].position == (50, -5) and ctx.monitors[2].size == (30, 20)
    ctx.monitors[2].draw_image(np.array([[[255, 0, 0, 255]]], np.uint8))
    ctx.canvas.text(-20, 7, 'desktop')
    ctx.monitors[0].draw_image(ctx.sources['video'])
    ctx.canvas.draw_image(np.array([[[0, 0, 255, 255]]], np.uint8))
''', monitors={0: (-40, 0, 40, 40), 2: (50, -5, 30, 20)}, origin=(-40, -5))
        frame = QImage(1, 1, QImage.Format.Format_RGB32)
        views, _, _, _ = worker.submit({'video': frame}, (120, 45), 0, 0).result(4)
        self.assertEqual([v.get('monitor') for v in views], [2, None, 0, None])
        self.assertEqual(views[0]['array'].pixelColor(0, 0), QColor('red'))
        self.assertEqual(views[1]['x'], -20)
        self.assertEqual(views[2]['source'], 'video')
        self.assertEqual(views[3]['array'].pixelColor(0, 0), QColor('blue'))

    def test_worker_cannot_add_a_destination(self):
        worker = self.launch('''
def on_frame(ctx):
    ctx.canvas.draw(type='erase', monitor=1, x=0, y=0, width=1, height=1)
''', monitors={0: (0, 0, 5, 5)})
        with self.assertRaisesRegex(ValueError, 'outside live destinations'):
            worker.submit({}, (5, 5), 0, 0).result(3)

    def test_forged_source_and_desktop_requests_are_rejected(self):
        for code in ("import bg; bg._write({'read': 'private'})", "import bg; bg.call('desktop_state')"):
            worker = self.launch(code)
            with self.assertRaises(ValueError):
                worker.submit({}, (1, 1), 0, 0).result(3)

    def test_each_outgoing_message_captures_the_value_at_send_time(self):
        worker = self.launch('''
def on_frame(ctx):
    report = {'values': [1]}
    ctx.send('agent', report)
    report['values'].append(2)
    ctx.publish('meter', report)
    report['values'].clear()
''')
        _, _, _, outbox = worker.submit({}, (1, 1), 0, 0).result(3)
        self.assertEqual([item['message']['values'] for item in outbox], [[1], [1, 2]])

    def test_forged_sender_and_oversized_outbox_do_not_leave_sandbox(self):
        for outbox in ("[dict(id='x', sender='agent', message={})]", "[dict(id='x', message={})] * 17"):
            worker = self.launch('def on_frame(ctx): ctx._outbox = ' + outbox)
            with self.assertRaises(ValueError):
                worker.submit({}, (1, 1), 0, 0).result(3)

    def test_isolated_input_state_and_validated_actions(self):
        worker = self.launch('''
def on_frame(ctx):
    if ctx.keyboard.is_pressed('right') and ctx.mouse.position is None:
        ctx.keyboard.set_keys(['right'])
        ctx.keyboard.tap('x')
        ctx.mouse.move(2, 1)
''')
        _, _, actions, _ = worker.submit({}, (1, 1), 0, 0, {'keyboard': {'pressed': ['right']}}).result(3)
        self.assertEqual(actions, [['set_keys', ['right']], ['tap', ['x']], ['move', [2, 1]]])
        for forged in ("[['approve', 'task']]", "[['tap',['x']]] * 17", "[['move', [1, True]]]",
                       "[['window', ['A', [False, 0, 400, 300], True]]]", "[['window', ['A', None, 1]]]"):
            w = self.launch('def on_frame(ctx): ctx._intents = ' + forged)
            with self.assertRaises(ValueError):
                w.submit({}, (1, 1), 0, 0).result(3)

    def test_busy_script_is_bounded_and_stop_interrupts_a_read(self):
        worker = self.launch('while True: pass', timeout=0.25)
        with self.assertRaises(TimeoutError):
            worker.submit({}, (1, 1), 0, 0).result(2)
        worker = self.launch('while True: pass', timeout=10)
        future = worker.submit({}, (1, 1), 0, 0)
        time.sleep(0.1)
        worker.close()
        with self.assertRaises((InterruptedError, RuntimeError)):
            future.result(1)
