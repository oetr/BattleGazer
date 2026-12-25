import os
import shutil
import subprocess
import unittest
from contextlib import closing

from PySide6.QtCore import QRect
from PySide6.QtGui import QColor

from live_capture import XCapture, list_windows


@unittest.skipUnless(shutil.which('Xvfb'), 'requires an isolated X server')
class CaptureTests(unittest.TestCase):
    def setUp(self):
        from Xlib import X, Xatom
        from Xlib.display import Display

        server = subprocess.Popen(['Xvfb', '-displayfd', '1', '-nolisten', 'tcp', '-screen', '0', '320x240x24'],
                                  stdout=subprocess.PIPE)
        self.addCleanup(server.stdout.close)
        self.addCleanup(server.wait, timeout=3)
        self.addCleanup(server.terminate)
        self.name = ':' + server.stdout.readline().decode().strip()
        self.display = d = self.enterContext(closing(Display(self.name)))
        root = d.screen().root
        self.app = root.create_window(10, 5, 80, 60, 0, X.CopyFromParent, background_pixel=0xff0000)
        self.app.set_wm_name('Movie')
        self.pid = os.getpid() + 1
        self.app.change_property(d.intern_atom('_NET_WM_PID'), Xatom.CARDINAL, 32, [self.pid])
        self.app.map()
        self.cover = root.create_window(15, 5, 120, 80, 0, X.CopyFromParent, background_pixel=0x0000ff)
        self.cover.map()
        d.sync()
        self.capture = self.enterContext(closing(XCapture(self.name)))

    def test_initial_holds_use_physical_sources_and_priority_starts_on_fresh_open(self):
        from unittest.mock import patch
        from PySide6.QtWidgets import QApplication
        from Xlib import X, XK
        from input_monitor import InputMonitor

        app = QApplication.instance() or QApplication([])
        self.enterContext(patch.dict(os.environ, DISPLAY=self.name, XDG_SESSION_TYPE='x11'))
        now = 10
        monitor = self.enterContext(closing(InputMonitor(lambda _: None, self.fail, lambda: now)))
        d = self.display
        key = d.keysym_to_keycode(XK.XK_Right)
        for physical in (False, True):
            d.xtest_fake_input(X.KeyPress, key)
            d.xtest_fake_input(X.ButtonPress, 1)
            d.sync()
            if physical:
                # Simulate physical slaves with Xvfb's only injectable devices.
                with patch('input_monitor.synthetic', return_value=False):
                    monitor.open()
            else:
                monitor.open()
            for device in ('keyboard', 'mouse'):
                self.assertTrue(monitor.yielding(device, now))
            now += 1
            monitor.open()
            for device in ('keyboard', 'mouse'):
                self.assertEqual(monitor.yielding(device, now), physical)
            d.xtest_fake_input(X.KeyRelease, key)
            d.xtest_fake_input(X.ButtonRelease, 1)
            d.sync()
            monitor.sync()
            now += 1
            self.assertFalse(any(monitor.yielding(device, now) for device in monitor.down))
            monitor.close()

    def test_raw_input_ignores_xtest_and_drains_real_xi_packets(self):
        from unittest.mock import patch
        from PySide6.QtWidgets import QApplication
        from Xlib import X, XK
        from input_monitor import InputMonitor

        app = QApplication.instance() or QApplication([])
        seen = []
        monitor = self.enterContext(closing(InputMonitor(seen.append, self.fail)))
        with patch.dict(os.environ, DISPLAY=self.name, XDG_SESSION_TYPE='x11'):
            monitor.open()
        d = self.display
        key = d.keysym_to_keycode(XK.XK_Right)
        def sequence():
            d.xtest_fake_input(X.KeyPress, key)
            d.xtest_fake_input(X.MotionNotify, x=20, y=15)
            d.xtest_fake_input(X.ButtonPress, 1)
            d.sync()
            monitor.sync()
        sequence()
        self.assertFalse(seen)
        d.xtest_fake_input(X.KeyRelease, key)
        d.xtest_fake_input(X.ButtonRelease, 1)
        d.sync()
        monitor.sync()
        # Xvfb has no physical source. Exercise the same packets through the physical branch.
        monitor.sources = dict.fromkeys(monitor.sources, False)
        sequence()
        self.assertEqual(monitor.down, {'keyboard': {'right'}, 'mouse': {'left'}})
        self.assertIn('keyboard', seen)
        self.assertGreaterEqual(seen.count('mouse'), 2)

    def test_keyboard_takeover_releases_original_focus_without_refocusing_or_repressing(self):
        from unittest.mock import patch, Mock
        from PySide6.QtWidgets import QApplication
        from Xlib import X, XK, Xatom
        from gaze_overlay import DesktopController, DesktopControlBridge, KeyHolds, OverlayApplication
        from test_desktop_access import authorize

        qt = QApplication.instance() or QApplication([])
        self.enterContext(patch.dict(os.environ, DISPLAY=self.name, XDG_SESSION_TYPE='x11'))
        d, w = self.display, self.app
        root = d.screen().root
        active = d.intern_atom('_NET_ACTIVE_WINDOW')
        child = w.create_window(1, 1, 30, 30, 0, X.CopyFromParent)
        child.map()
        for target in child, self.cover:
            target.change_attributes(event_mask=X.KeyPressMask | X.KeyReleaseMask)
        desktop = object.__new__(OverlayApplication)
        desktop.key_hold = KeyHolds(desktop.assert_focused_window_allowed)
        desktop.timed_scroller = desktop.mouse_hold = Mock()
        bridge = DesktopControlBridge(DesktopController(desktop))
        self.addCleanup(bridge.stop_tools)
        authorize(bridge)
        up = d.keysym_to_keycode(XK.XK_Up)
        a = d.keysym_to_keycode(XK.XK_a)
        for trigger in ('takeover', 'timer', 'stop', 'replaced', 'same'):
            with self.subTest(trigger=trigger):
                w.change_property(d.intern_atom('_NET_WM_PID'), Xatom.CARDINAL, 32, [self.pid])
                root.change_property(active, Xatom.WINDOW, 32, [w.id])
                child.set_input_focus(X.RevertToParent, X.CurrentTime)
                d.sync()
                desktop.press_keys(['up', 'a'], 1, 'hold')
                if trigger != 'same':
                    self.cover.set_input_focus(X.RevertToParent, X.CurrentTime)
                    root.change_property(active, Xatom.WINDOW, 32, [self.cover.id])
                if trigger == 'replaced':
                    w.change_property(d.intern_atom('_NET_WM_PID'), Xatom.CARDINAL, 32, [self.pid + 1])
                d.sync()
                if trigger == 'takeover':
                    bridge.access.holders['keyboard'] = bridge.permissions.require('agent', 'keyboard_write')
                    bridge.access.keys['up'] = 1
                    bridge.access.monitor.record('keyboard', 'z', True)
                    self.assertFalse(desktop.key_hold.deadlines)
                elif trigger == 'timer':
                    desktop.key_hold.tick()
                    self.assertFalse(desktop.key_hold.deadlines)
                self.assertTrue(bridge.stop_tools())
                self.assertEqual(d.get_input_focus().focus, child if trigger == 'same' else self.cover)
                self.assertFalse(d.query_keymap()[up // 8] & (1 << (up % 8)))
                edges = [e for e in (d.next_event() for _ in range(d.pending_events()))
                         if e.type in (X.KeyPress, X.KeyRelease)]
                expected = [(X.KeyPress, up), (X.KeyPress, a)]
                if trigger != 'replaced':
                    expected += [(X.KeyRelease, a), (X.KeyRelease, up)]
                self.assertEqual([(e.type, e.detail) for e in edges if e.window == child], expected)
                self.assertFalse(any(e.type == X.KeyPress and e.window == self.cover for e in edges))

    def test_failed_release_retries_only_if_xtest_still_holds_the_key(self):
        from itertools import product
        from unittest.mock import patch
        from PySide6.QtWidgets import QApplication
        from Xlib import X, XK, Xatom
        from gaze_overlay import KeyHolds, resolve_key

        qt = QApplication.instance() or QApplication([])
        self.enterContext(patch.dict(os.environ, DISPLAY=self.name, XDG_SESSION_TYPE='x11'))
        d = self.display
        windows = self.app, self.cover
        for window in windows:
            window.change_attributes(event_mask=X.KeyPressMask | X.KeyReleaseMask)

        def focus(window):
            d.screen().root.change_property(d.intern_atom('_NET_ACTIVE_WINDOW'), Xatom.WINDOW, 32, [window.id])
            window.set_input_focus(X.RevertToParent, X.CurrentTime)
            d.sync()

        up = d.keysym_to_keycode(XK.XK_Up)
        holds = KeyHolds(lambda _: None)
        self.addCleanup(holds.stop)
        failures = 'not sent', 'lost acknowledgement', 'error after refocus'
        for failure, first, retry in product(failures, windows, windows):
            with self.subTest(failure=failure, first=first, retry=retry):
                focus(self.app)
                holds.press([resolve_key('up')], 1, sandbox=True)
                focus(first)
                release = holds.keyboard.release

                def fail(key):
                    if failure != 'not sent':
                        release(key)
                    if failure == 'error after refocus':
                        focus(retry)
                    raise RuntimeError('connection failed')

                with patch.object(holds.keyboard, 'release', side_effect=fail), patch('sys.stderr'):
                    self.assertFalse(holds.stop())
                    focus(retry)
                    with patch.object(holds.display, 'xtest_fake_input', wraps=holds.display.xtest_fake_input) as send:
                        self.assertTrue(holds.stop())
                        self.assertEqual(send.call_count, 1 if failure == 'not sent' else 0)
                self.assertEqual(d.get_input_focus().focus, retry)
                self.assertFalse(d.query_keymap()[up // 8] & (1 << (up % 8)))
                edges = [e for e in (d.next_event() for _ in range(d.pending_events()))
                         if e.type in (X.KeyPress, X.KeyRelease) and e.detail == up]
                self.assertEqual([e.type for e in edges if e.window == self.app], [X.KeyPress, X.KeyRelease])
                self.assertFalse(any(e.type == X.KeyPress and e.window == self.cover for e in edges))

    def test_scoped_reads_drop_outside_edges_and_holds_without_stealing_client_input(self):
        from unittest.mock import patch
        from PySide6.QtWidgets import QApplication
        from Xlib import X, XK, Xatom
        from desktop_control import ToolProfile
        from input_monitor import InputMonitor
        from permissions import Permissions, Terms

        qt = QApplication.instance() or QApplication([])
        self.enterContext(patch.dict(os.environ, DISPLAY=self.name, XDG_SESSION_TYPE='x11'))
        d, w = self.display, self.app
        root = d.screen().root
        active = d.intern_atom('_NET_ACTIVE_WINDOW')
        root.change_property(active, Xatom.WINDOW, 32, [w.id])
        w.change_attributes(event_mask=X.KeyPressMask | X.KeyReleaseMask | X.ButtonPressMask | X.ButtonReleaseMask)
        w.raise_window()
        w.set_input_focus(X.RevertToParent, X.CurrentTime)
        d.xtest_fake_input(X.MotionNotify, x=25, y=15)
        d.sync()
        monitor = self.enterContext(closing(InputMonitor(lambda _: None, self.fail)))
        monitor.open()
        monitor.sources = dict.fromkeys(monitor.sources, False)
        scope = dict(window=w.id, pid=self.pid)
        store = Permissions(ToolProfile.DESKTOP)
        terms = [Terms.parse(dict(kind='keyboard_read', keys=['right'], **scope)),
                 Terms.parse(dict(kind='mouse_read', operations=['buttons', 'motion'], **scope))]
        store.decide(store.propose(terms), terms)
        keyboard, mouse = store.grants.values()
        monitor.subscribe([keyboard, mouse])
        key = d.keysym_to_keycode(XK.XK_Right)
        empty = dict(pressed=[], events=[])

        # Core keyboard focus moves even though the window manager property stays put.
        self.cover.set_input_focus(X.RevertToParent, X.CurrentTime)
        d.xtest_fake_input(X.KeyPress, key)
        d.xtest_fake_input(X.KeyRelease, key)
        d.xtest_fake_input(X.KeyPress, key)
        w.set_input_focus(X.RevertToParent, X.CurrentTime)
        d.sync()
        self.assertEqual(monitor.read(keyboard), empty)
        self.assertEqual(monitor.down['keyboard'], {'right'})
        d.xtest_fake_input(X.KeyRelease, key)
        d.sync()
        self.assertEqual(monitor.read(keyboard), empty)

        d.xtest_fake_input(X.MotionNotify, x=110, y=15)
        d.xtest_fake_input(X.ButtonPress, 1)
        d.xtest_fake_input(X.ButtonRelease, 1)
        d.xtest_fake_input(X.MotionNotify, x=25, y=15)
        d.sync()
        self.assertEqual(monitor.read(mouse), empty)

        while d.pending_events():
            d.next_event()
        d.xtest_fake_input(X.KeyPress, key)
        d.xtest_fake_input(X.ButtonPress, 1)
        d.xtest_fake_input(X.ButtonRelease, 1)
        d.sync()
        self.assertEqual(monitor.read(keyboard), dict(pressed=['right'], events=[('right', True)]))
        self.assertEqual(monitor.read(mouse)['events'], [('left', True), ('left', False)])
        self.assertIn(X.KeyPress, [d.next_event().type for _ in range(d.pending_events())])

        root.change_property(active, Xatom.WINDOW, 32, [self.cover.id])
        d.xtest_fake_input(X.KeyRelease, key)
        root.change_property(active, Xatom.WINDOW, 32, [w.id])
        d.sync()
        self.assertEqual(monitor.read(keyboard), empty)
        monitor.subscribe([])

    def test_scoped_keyboard_requires_delivery_even_if_grab_predates_subscription(self):
        from unittest.mock import patch
        from PySide6.QtWidgets import QApplication
        from Xlib import X, XK, Xatom
        from Xlib.display import Display
        from desktop_control import ToolProfile
        from input_monitor import InputMonitor
        from permissions import Permissions, Terms

        qt = QApplication.instance() or QApplication([])
        self.enterContext(patch.dict(os.environ, DISPLAY=self.name, XDG_SESSION_TYPE='x11'))
        d, w = self.display, self.app
        root = d.screen().root
        root.change_property(d.intern_atom('_NET_ACTIVE_WINDOW'), Xatom.WINDOW, 32, [w.id])
        w.set_input_focus(X.RevertToParent, X.CurrentTime)
        mask = X.KeyPressMask | X.KeyReleaseMask
        w.change_attributes(event_mask=mask)
        d.sync()
        other = self.enterContext(closing(Display(self.name)))
        status = other.screen().root.grab_keyboard(False, X.GrabModeAsync, X.GrabModeAsync, X.CurrentTime)
        self.assertEqual(status, X.GrabSuccess)
        monitor = self.enterContext(closing(InputMonitor(lambda _: None, self.fail)))
        monitor.open()
        monitor.sources = dict.fromkeys(monitor.sources, False)
        store = Permissions(ToolProfile.DESKTOP)
        scope = dict(window=w.id, pid=self.pid)
        terms = [Terms.parse(dict(kind='keyboard_read', keys=['right'], **scope)),
                 Terms.parse(dict(kind='mouse_read', operations=['buttons'], **scope))]
        store.decide(store.propose(terms), terms)
        keyboard, mouse = store.grants.values()
        monitor.subscribe([mouse])
        monitor.subscribe([mouse, keyboard])
        key = d.keysym_to_keycode(XK.XK_Right)
        for edge in (X.KeyPress, X.KeyRelease):
            d.xtest_fake_input(edge, key)
            d.sync()
            self.assertEqual(monitor.read(keyboard), dict(pressed=[], events=[]))
            self.assertEqual('right' in monitor.down['keyboard'], edge == X.KeyPress)
        other.sync()
        self.assertIn(X.KeyPress, [other.next_event().type for _ in range(other.pending_events())])
        other.ungrab_keyboard(X.CurrentTime)
        other.sync()
        d.xtest_fake_input(X.KeyPress, key)
        d.xtest_fake_input(X.KeyRelease, key)
        d.sync()
        self.assertEqual(monitor.read(keyboard)['events'], [('right', True), ('right', False)])
        self.assertIn(X.KeyPress, [d.next_event().type for _ in range(d.pending_events())])

        # Leave both subscriptions active. Changing the application's selection
        # back before polling must not manufacture a delivery receipt.
        w.change_attributes(event_mask=0)
        d.sync()
        listener = other.create_resource_object('window', w.id)
        listener.change_attributes(event_mask=mask)
        other.sync()
        d.xtest_fake_input(X.KeyPress, key)
        d.xtest_fake_input(X.KeyRelease, key)
        w.change_attributes(event_mask=mask)
        d.sync()
        other.sync()
        self.assertIn(X.KeyPress, [other.next_event().type for _ in range(other.pending_events())])
        self.assertEqual(monitor.read(keyboard), dict(pressed=[], events=[]))
        listener.change_attributes(event_mask=0)
        other.sync()
        w.change_attributes(event_mask=0)
        w.raise_window()
        root.change_attributes(event_mask=mask)
        root.set_input_focus(X.RevertToParent, X.CurrentTime)
        d.xtest_fake_input(X.MotionNotify, x=25, y=15)
        d.sync()
        d.xtest_fake_input(X.KeyPress, key)
        d.xtest_fake_input(X.KeyRelease, key)
        d.sync()
        with self.assertRaises(PermissionError):
            monitor.read(keyboard)
        received = [d.next_event() for _ in range(d.pending_events())]
        self.assertEqual([e.type for e in received if getattr(e, 'window', None) == root],
                         [X.KeyPress, X.KeyRelease])
        monitor.subscribe([mouse])

    def test_covered_client_follows_resize_and_rejects_retargeting(self):
        self.assertEqual(list_windows(self.name), [dict(window=self.app.id, pid=self.pid, title='Movie',
                                                       width=80, height=60)])
        with self.assertRaises(ValueError):
            self.capture.window(self.app.id, self.pid+1)
        for width in (80, 100):
            self.app.configure(x=25, width=width)
            self.app.clear_area()
            self.display.sync()
            image = self.capture.window(self.app.id, self.pid)
            self.assertEqual(image.width(), width)
            self.assertEqual(image.pixelColor(20, 20), QColor('red'))
        self.app.destroy()
        self.display.sync()
        with self.assertRaises(ValueError):
            self.capture.window(self.app.id, self.pid)

    def test_resize_back_between_frames_preserves_new_covered_pixels(self):
        client = self.app.id, self.pid
        requests = {0: QRect(20, 10, 4, 4), client: None}
        before = self.capture.grab(requests, {self.cover.id})
        self.assertEqual(before[0].pixelColor(0, 0), QColor('red'))
        self.app.configure(width=64)
        self.app.configure(width=80)
        gc = self.app.create_gc(foreground=0x00ff00)
        self.app.fill_rectangle(gc, 0, 0, 80, 60)
        gc.free()
        self.display.sync()
        after = self.capture.grab(requests, {self.cover.id})
        self.assertEqual(after[0].pixelColor(0, 0), QColor('lime'))
        self.assertEqual(after[client].pixelColor(10, 5), QColor('lime'))

    def test_window_crop_reads_only_requested_client_pixels(self):
        client = self.app.id, self.pid
        self.app.configure(border_width=2)
        self.display.sync()
        self.capture.window(*client)
        gc = self.app.create_gc(foreground=0x00ff00)
        self.app.fill_rectangle(gc, 25, 12, 5, 5)
        gc.free()
        self.display.sync()
        self.capture.read_budget = 25
        crop = self.capture.window(*client, region=QRect(25, 12, 5, 5))
        self.assertEqual(crop.rect(), QRect(0, 0, 5, 5))
        self.assertEqual(crop.pixelColor(0, 0), QColor('lime'))
        self.assertEqual(crop.pixelColor(4, 4), QColor('lime'))

    def test_frames_outlive_shared_buffer_reuse_growth_and_fallback(self):
        shared = self.capture.shm
        first = self.capture.desktop(QRect(20, 10, 4, 4), set())
        second = self.capture.desktop(QRect(20, 10, 40, 20), {self.cover.id})
        self.assertIs(self.capture.shm, shared)
        if self.capture.shm is not None:
            self.capture.shm.close()
            self.capture.shm = None
        fallback = self.capture.desktop(QRect(20, 10, 40, 20), set())
        self.assertEqual(first.pixelColor(1, 1), QColor('blue'))
        self.assertEqual(second.pixelColor(1, 1), QColor('red'))
        self.assertEqual(fallback.pixelColor(1, 1), QColor('blue'))

    def test_redirection_ends_only_after_last_source_drops_window(self):
        from Xlib import error

        self.display.composite_query_version()
        client = {(self.app.id, self.pid): None}
        monitor = {0: QRect(20, 10, 4, 4)}
        self.capture.grab(client, set())
        self.capture.grab(monitor, {self.cover.id})
        self.capture.retain(monitor)
        self.capture.display.sync()
        trap = error.CatchError()
        pixmap = self.app.composite_name_window_pixmap(onerror=trap)
        self.display.sync()
        self.assertIsNone(trap.get_error())
        pixmap.free()
        self.capture.grab(monitor, set())
        self.capture.display.sync()
        trap = error.CatchError()
        self.app.composite_name_window_pixmap(onerror=trap)
        self.display.sync()
        self.assertIsInstance(trap.get_error(), error.BadMatch)
        self.assertEqual(self.capture.grab(monitor, set())[0].pixelColor(0, 0), QColor('blue'))

    def wallpaper(self, width, height, pixels):
        from Xlib import Xatom

        root = self.display.screen().root
        tile = root.create_pixmap(width, height, self.display.screen().root_depth)
        gc = tile.create_gc()
        for x, y, color in pixels:
            gc.change(foreground=color)
            tile.fill_rectangle(gc, x, y, 1, 1)
        gc.free()
        root.change_property(self.display.intern_atom('_XROOTPMAP_ID'), Xatom.PIXMAP, 32, [tile.id])
        self.display.sync()

    def test_wallpaper_corner_reads_only_requested_pixels(self):
        self.wallpaper(160, 120, [(159, 119, 0xff0000), (0, 119, 0x00ff00),
                                  (159, 0, 0x0000ff), (0, 0, 0xffffff)])
        self.capture.read_budget = 4
        image = self.capture.desktop(QRect(159, 119, 2, 2), set())
        self.assertEqual([image.pixelColor(x, y).name() for y in range(2) for x in range(2)],
                         ['#ff0000', '#00ff00', '#0000ff', '#ffffff'])

    def test_wallpaper_repeats_only_the_requested_band(self):
        self.wallpaper(2, 5, [(0, 1, 0xff0000), (1, 1, 0x00ff00),
                              (0, 2, 0x0000ff), (1, 2, 0xffffff)])
        self.capture.read_budget = 4
        image = self.capture.desktop(QRect(151, 101, 5, 2), set())
        self.assertEqual([image.pixelColor(x, 0).name() for x in range(5)],
                         ['#00ff00', '#ff0000', '#00ff00', '#ff0000', '#00ff00'])
        self.assertEqual(image.pixelColor(4, 1), QColor('white'))

    def test_tiled_wallpaper_keeps_root_alignment_and_capture_transport(self):
        self.wallpaper(2, 1, [(0, 0, 0x00ff00), (1, 0, 0x0000ff)])
        shared = self.capture.shm
        image = self.capture.desktop(QRect(151, 100, 5, 3), set())
        self.assertEqual([image.pixelColor(x, 2).name() for x in range(5)],
                         ['#0000ff', '#00ff00', '#0000ff', '#00ff00', '#0000ff'])
        self.assertEqual(self.capture.window(self.app.id, self.pid).pixelColor(20, 20), QColor('red'))
        self.assertIs(self.capture.shm, shared)

    def test_clean_crop_excludes_only_the_output_without_unmapping(self):
        crop = QRect(10, 6, 40, 30)
        image = self.capture.desktop(crop, set())
        self.assertEqual(image.pixelColor(0, 0), QColor('red'))
        self.assertEqual(image.pixelColor(6, 0), QColor('blue'))
        clean = self.capture.desktop(crop, {self.cover.id})
        self.assertEqual(clean.pixelColor(6, 0), QColor('red'))
        self.assertEqual(self.cover.get_attributes().map_state, 2)

    def test_new_native_output_mapped_after_scene_snapshot_is_not_captured(self):
        from Xlib import Xatom

        pid = self.display.intern_atom('_NET_WM_PID')
        self.cover.change_attributes(override_redirect=True)
        for owner, color in [(self.pid, 'blue'), (os.getpid(), 'red')]:
            self.cover.change_property(pid, Xatom.CARDINAL, 32, [owner])
            self.display.sync()
            image = self.capture.desktop(QRect(20, 10, 4, 4), set())
            self.assertEqual(image.pixelColor(0, 0), QColor(color))
