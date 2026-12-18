import os
import unittest

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
from PySide6.QtGui import QColor, QImage
from PySide6.QtWidgets import QApplication

from gaze_overlay import paint_annotation
from live_canvas import GLCanvas, compose
from live_spec import validate_live, validate_views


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

    def test_gl_failure_falls_back_to_the_same_operations(self):
        from unittest.mock import patch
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
