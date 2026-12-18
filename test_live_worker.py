from pathlib import Path
import time
import unittest

from PySide6.QtGui import QImage, QColor

from live_worker import LiveWorker


@unittest.skipUnless(Path('/usr/bin/bwrap').exists(), 'needs Bubblewrap')
class WorkerTests(unittest.TestCase):
    def launch(self, code, timeout=2):
        worker = LiveWorker(code, timeout)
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
            views, event, intents = worker.submit({'video': frame}, (800, 600), 0, 0).result(4)
            self.assertFalse(intents)
            self.assertEqual(views[0], {'source': 'video', 'rect': [0, 0, 800, 600]})
            self.assertEqual(views[1]['array'].pixelColor(799, 599), QColor('blue'))
            self.assertEqual(views[2]['text'], str(number))
            self.assertEqual(event, 'second' if number == 2 else None)

    def test_forged_source_and_desktop_requests_are_rejected(self):
        for code in ("import bg; bg._write({'read': 'private'})", "import bg; bg.call('desktop_state')"):
            worker = self.launch(code)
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
        _, _, actions = worker.submit({}, (1, 1), 0, 0, {'keyboard': {'pressed': ['right']}}).result(3)
        self.assertEqual(actions, [['set_keys', ['right']], ['tap', ['x']], ['move', [2, 1]]])
        for forged in ("[['approve', 'task']]", "[['tap',['x']]] * 17", "[['move', [1, True]]]"):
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
