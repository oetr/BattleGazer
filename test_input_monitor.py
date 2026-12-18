import struct
import unittest
from types import SimpleNamespace

from desktop_control import ToolProfile
from input_monitor import InputMonitor, motion, synthetic, key_name, XK
from permissions import Permissions, Terms


class PhysicalInput(unittest.TestCase):
    def setUp(self):
        self.now = 10
        self.stops = []
        self.m = InputMonitor(self.stops.append, self.fail, lambda: self.now)
        self.m.sync = lambda: None

    def test_device_priority_and_stale_submission(self):
        self.m.record('keyboard', 'x', True)
        self.now += 3
        self.assertTrue(self.m.yielding('keyboard', self.now))
        self.assertFalse(self.m.yielding('mouse', self.now))
        self.m.record('keyboard', 'x', False)
        self.m.record('mouse', 'motion', (2, 1))
        self.now += .8
        self.m.record('mouse', 'scroll', 4)
        self.now += .3
        self.assertFalse(self.m.yielding('keyboard', self.now))
        self.assertTrue(self.m.yielding('keyboard', 13.9))
        self.assertTrue(self.m.yielding('mouse', self.now))
        self.assertEqual(self.stops, ['keyboard', 'keyboard', 'mouse', 'mouse'])

    def test_no_unrequested_keys_or_mouse_data(self):
        p = Permissions(ToolProfile.DESKTOP)
        terms = [Terms.parse(dict(kind='keyboard_read', keys=['left', 'right'])),
                 Terms.parse(dict(kind='mouse_read', operations=['scroll']))]
        p.decide(p.propose(terms), terms)
        self.m.subscribe(p.grants.values())
        self.m.record('keyboard', 'a', True)
        self.m.record('keyboard', key_name(XK.XK_Left), True)
        self.m.record('mouse', 'left', True)
        self.m.record('mouse', 'scroll', 5)
        keyboard, mouse = p.grants.values()
        self.assertEqual(self.m.read(keyboard), dict(pressed=['left'], events=[('left', True)]))
        self.assertEqual(self.m.read(mouse), dict(pressed=[], events=[('scroll', 5)]))
        self.assertEqual(self.m.read(keyboard)['events'], [])

    def test_one_source_cannot_release_another_sources_hold(self):
        for device in ('keyboard', 'mouse'):
            self.m.record(device, 'left', True, 1)
            self.m.record(device, 'left', True, 2)
            self.m.record(device, 'left', False, 1)
            self.now += 2
            self.assertTrue(self.m.yielding(device, self.now))
            self.m.record(device, 'left', False, 2)
            self.assertTrue(self.m.yielding(device, self.now))
            self.now += 1
            self.assertFalse(self.m.yielding(device, self.now))

    def scoped_readers(self):
        p = Permissions(ToolProfile.DESKTOP)
        terms = [Terms('keyboard_read', window=5, pid=8, keys=('right',)),
                 Terms('mouse_read', window=5, pid=8, operations=('buttons',))]
        p.decide(p.propose(terms), terms)
        grants = list(p.grants.values())
        self.m.focused = lambda t, pointer: True
        self.m.subscribe(grants)
        self.m.delivery = SimpleNamespace(active=True, windows={5: 8})
        return grants

    def test_scoped_takeover_keeps_nested_release_and_focus_change_in_order(self):
        keyboard, mouse = self.scoped_readers()

        def release(device):
            self.m.takeover = self.stops.append
            self.m.record(device, 'right', False, (1, 2), delivered=5)

        self.m.takeover = release
        self.m.record('keyboard', 'right', True, (1, 2), delivered=5)
        self.m.subscribe([], frozen={keyboard.id, mouse.id})
        self.m.subscribe([keyboard, mouse])
        self.assertEqual(self.m.read(keyboard), dict(pressed=[], events=[('right', True), ('right', False)]))

        self.m.takeover = lambda device: self.m.boundary(5)
        self.m.record('mouse', 'left', True, (1, 3))
        self.assertEqual(self.m.read(mouse), dict(pressed=[], events=[]))

    def test_scoped_retry_preserves_only_uninterrupted_verified_holds(self):
        grants = self.scoped_readers()
        for g, device, key in zip(grants, ('keyboard', 'mouse'), ('right', 'left')):
            def edge(pressed):
                self.m.record(device, key, pressed, (1, 2), delivered=5)

            for interruption in ('none', 'repress', 'focus'):
                with self.subTest(device=device, interruption=interruption):
                    edge(True)
                    self.m.subscribe([], frozen={r.id for r in grants})
                    if interruption == 'repress':
                        edge(False)
                        edge(True)
                    elif interruption == 'focus':
                        self.m.boundary(5)
                    self.m.subscribe(grants)
                    held = interruption == 'none'
                    self.assertEqual(self.m.read(g), dict(pressed=[key] if held else [],
                                     events=[] if interruption == 'focus' else [(key, True)]))
                    edge(False)
                    self.assertEqual(self.m.read(g), dict(pressed=[], events=[(key, False)] if held else []))

    def test_tightening_filters_already_buffered_events(self):
        p = Permissions(ToolProfile.DESKTOP)
        both = Terms.parse(dict(kind='keyboard_read', keys=['left', 'right']))
        p.decide(p.propose([both]), [both])
        self.m.subscribe(p.grants.values())
        g, = p.grants.values()
        self.m.record('keyboard', 'left', True)
        self.m.record('keyboard', 'right', True)
        p.manage(g, terms=Terms.parse(dict(kind='keyboard_read', keys=['right'])))
        self.assertEqual(self.m.read(g), dict(pressed=['right'], events=[('right', True)]))
        with self.assertRaises(ValueError):
            p.manage(g, terms=both)

    def test_raw_motion_and_synthetic_sources(self):
        data = struct.pack('=12xH8xIiIiI', 1, 3, 10, 0, -4, 2**31)
        self.assertEqual(motion(data), (10, -3.5))
        for name in ('Virtual core XTEST keyboard', 'BattleGazer Smooth Scroll'):
            self.assertTrue(synthetic(SimpleNamespace(name=name)))
        self.assertFalse(synthetic(SimpleNamespace(name='USB keyboard')))
