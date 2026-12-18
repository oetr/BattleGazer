import os
import unittest
from unittest.mock import Mock, patch

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
from PySide6.QtCore import QRect
from PySide6.QtGui import QColor, QImage
from PySide6.QtWidgets import QApplication

from gaze_overlay import paint_annotation, screenshot_image
from live_canvas import GLCanvas, compose, compose_monitors
from live_spec import validate_live, validate_views
from task_layers import Layer, canvas


class CanvasTests(unittest.TestCase):
    def setUp(self):
        self.app = QApplication.instance() or QApplication([])
        self.frame = QImage(4, 2, QImage.Format.Format_RGB32)
        self.frame.fill(QColor('red'))
        self.frame.setPixelColor(0, 0, QColor('blue'))

    def test_native_reference_and_ordered_transparent_composition(self):
        frames = {'a': self.frame}
        self.assertIs(compose((4, 2), frames, [dict(source='a')], paint_annotation), self.frame)
        views = [dict(source='a', rect=[0, 0, 4, 2], flip_x=True),
                 dict(source='a', crop=[0, 0, 1, 1], rect=[1, 0, 2, 2], opacity=0.5),
                 dict(type='erase', x=0, y=1, width=1, height=1)]
        validate_views(views, frames)
        out = compose((6, 3), frames, views, paint_annotation)
        self.assertEqual(out.pixelColor(3, 0), QColor('blue'))
        self.assertEqual(out.pixelColor(0, 1).alpha(), 0)
        self.assertEqual(out.pixelColor(5, 1).alpha(), 0)
        self.assertAlmostEqual(out.pixelColor(1, 0).blue(), 128, delta=1)

    def test_desktop_and_local_views_share_draw_order_and_clip_at_screen_edges(self):
        monitors = {0: QRect(-4, -1, 4, 3), 2: QRect(0, -1, 4, 3)}
        views = [dict(source='a', rect=[-2, -1, 4, 2]),
                 dict(monitor=0, type='erase', x=3, y=0, width=3, height=2),
                 dict(monitor=2, source='a', rect=[1, 0, 4, 2]),
                 dict(type='erase', x=2, y=-1, width=1, height=1)]
        images = compose_monitors(monitors, QRect(-4, -1, 8, 3), {'a': self.frame}, views, paint_annotation)
        left, right = images[0], images[2]
        self.assertEqual(left.pixelColor(2, 0), QColor('blue'))
        self.assertEqual(left.pixelColor(3, 0).alpha(), 0)
        self.assertEqual(right.pixelColor(0, 0), QColor('red'))
        self.assertEqual(right.pixelColor(1, 0), QColor('blue'))
        self.assertEqual(right.pixelColor(2, 0).alpha(), 0)

    def test_shared_desktop_pixels_receive_global_and_local_commands_once_in_draw_order(self):
        left, right = QRect(-4, -1, 4, 4), QRect(-2, -1, 4, 4)
        desktop = left.united(right)
        frames = {'red': self.frame.copy(3, 0, 1, 1), 'blue': self.frame.copy(0, 0, 1, 1)}
        views = [dict(source='red', fit='stretch', opacity=0.5),
                 dict(monitor=0, source='red', rect=[0, 1, 4, 2], fit='stretch'),
                 dict(monitor=2, source='blue', rect=[0, 1, 4, 1], fit='stretch'),
                 dict(monitor=2, type='erase', x=-2, y=2, width=4, height=1)]
        for monitors in ({0: left, 2: right}, {2: right, 0: left}):
            images = compose_monitors(monitors, desktop, frames, views, paint_annotation)
            parts = [(image, monitors[i].topLeft() - desktop.topLeft(), None) for i, image in images.items()]
            out = screenshot_image({'tasks'}, None, canvas(6, 4), desktop.getRect(), desktop.getRect(),
                                   layers={'live': Layer(0, parts)})
            for x in (1, 2, 4):
                self.assertAlmostEqual(out.pixelColor(x, 0).alpha(), 128, delta=1)
            self.assertEqual(out.pixelColor(2, 1), QColor('blue'))
            self.assertEqual(out.pixelColor(1, 2), QColor('red'))
            self.assertEqual(out.pixelColor(2, 2).alpha(), 0)

    def test_default_image_fits_the_whole_desktop_even_on_raster_fallback(self):
        gpu = GLCanvas(None)
        gpu.enabled = True
        monitors = {0: QRect(-512, 0, 512, 512), 1: QRect(0, 0, 512, 512)}
        with patch.object(gpu, '_bind', return_value=False):
            images = compose_monitors(monitors, QRect(-512, 0, 1024, 512), {'a': self.frame},
                                      [dict(source='a')], paint_annotation, gpu)
        self.assertEqual(images[0].pixelColor(12, 12), QColor('blue'))
        self.assertEqual(images[1].pixelColor(12, 12), QColor('red'))

    def test_diagonal_fit_preserves_source_or_covers_destination(self):
        def render(fit):
            view = dict(source='a', fit=fit, rotate=45)
            return compose((100, 50), {'a': self.frame}, [view], paint_annotation)

        contained = render('contain')
        # At 45 degrees the rotated bounds form a square centered in the wide destination.
        self.assertEqual(contained.pixelColor(20, 10).alpha(), 0)
        self.assertGreater(contained.pixelColor(41, 8).blue(), 220)
        self.assertEqual(contained.pixelColor(73, 33), QColor('red'))
        covered = render('cover')
        for x in (0, 99):
            for y in (0, 49):
                self.assertEqual(covered.pixelColor(x, y).alpha(), 255)

    def mock_gl(self):
        self.enterContext(patch('live_canvas.QOpenGLContext'))
        device = self.enterContext(patch('PySide6.QtOpenGL.QOpenGLPaintDevice'))

        def allocate(size, attachment):
            image = QImage(size, QImage.Format.Format_ARGB32_Premultiplied)

            def bind():
                device.return_value = image
                return True

            return Mock(bind=bind, toImage=image.copy)

        buffers = self.enterContext(patch('PySide6.QtOpenGL.QOpenGLFramebufferObject', side_effect=allocate))
        gpu = GLCanvas(Mock())
        self.addCleanup(gpu.close)
        return gpu, buffers

    def test_gl_reuses_alternating_sizes_within_one_frame_budget_and_drops_them_on_close(self):
        gpu, buffers = self.mock_gl()
        self.enterContext(patch('live_canvas.MAX_PIXELS', (640 + 800) * 512))

        def render(width):
            image = compose((width, 512), {'a': self.frame}, [dict(source='a', fit='stretch')], paint_annotation, gpu)
            self.assertEqual(image.width(), width)
            self.assertEqual(image.pixelColor(width - 1, 0), QColor('red'))

        for width in (640, 800) * 3:
            render(width)
        self.assertEqual(buffers.call_count, 2)
        render(600)
        render(800)
        self.assertEqual(buffers.call_count, 3)
        render(640)
        self.assertEqual(buffers.call_count, 4)
        gpu.close()
        render(640)
        self.assertEqual(buffers.call_count, 5)

    def test_renderer_summary_covers_the_current_frame_in_either_tile_order(self):
        gpu, _ = self.mock_gl()
        large, small = QRect(-640, 0, 640, 512), QRect(0, 0, 320, 240)
        for first, last in ((large, small), (small, large)):
            compose_monitors({0: first, 1: last}, large.united(small), {'a': self.frame},
                             [dict(source='a')], paint_annotation, gpu)
            self.assertEqual(gpu.backend, 'OpenGL+raster')
        for screen, expected in ((large, 'OpenGL'), (small, 'raster')):
            compose_monitors({0: screen}, screen, {'a': self.frame}, [dict(source='a')], paint_annotation, gpu)
            self.assertEqual(gpu.backend, expected)

    def test_gl_failure_falls_back_to_the_same_operations(self):
        gpu = GLCanvas(None)
        gpu.enabled = True
        with patch.object(gpu, '_bind', return_value=False):
            out = compose((600, 600), {'a': self.frame}, [dict(source='a', rotate=90)], paint_annotation, gpu)
        self.assertFalse(gpu.enabled)
        self.assertEqual(out.pixelColor(300, 450), QColor('red'))
        self.assertEqual(out.pixelColor(10, 300).alpha(), 0)

    def test_declarations_and_worker_results_cannot_grant_new_sources(self):
        spec = dict(monitor=0, sources=[dict(name='a', window=42, pid=80)], views=[dict(source='a')])
        validate_live(spec, False)
        for change in (dict(code='pass'), dict(sources=[dict(name='a', monitor=0, window=42, pid=80)]),
                       dict(views=[dict(source='other')]), dict(views=[dict(array=[5, 5])])):
            with self.assertRaises(ValueError):
                validate_live(dict(spec, **change), False)
        for view in (dict(type='image', image='secret.png'), dict(source='a', opacity=float('nan')),
                     dict(array=[8192, 8192]), dict(source='a', rect=[0, 0, -1, 1])):
            with self.assertRaises(ValueError):
                validate_views([view], {'a'}, dynamic=True)
