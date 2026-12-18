import os
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
import unittest
from types import SimpleNamespace

from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QCheckBox, QHBoxLayout, QLineEdit, QPushButton, QSpinBox, QVBoxLayout, QWidget

from conversation_panel import PanelOverlay
from desktop_control import ToolProfile
from permissions import AGENT, Permissions, Terms
from permission_panel import PermissionPanel


class NativeConsent(unittest.TestCase):
    def setUp(self):
        self.app = QApplication.instance() or QApplication([])
        self.window = QWidget()
        self.window.resize(920, 600)
        self.addCleanup(self.window.close)
        layout = QVBoxLayout(self.window)
        header = QWidget()
        QHBoxLayout(header)
        layout.addWidget(header)
        self.p = Permissions(ToolProfile.DESKTOP)
        overlay = PanelOverlay(header)
        layout.addWidget(overlay, 1)
        self.panel = PermissionPanel(SimpleNamespace(stopped=False, permissions=self.p), overlay)
        self.window.show()
        self.tap = Terms.parse(dict(kind='keyboard_write', operations=['tap'], keys=['x'], total=100, rate=4,
                                    simultaneous=True))

    def button(self, text):
        return next(b for b in self.panel.findChildren(QPushButton) if b.text() == text)

    def test_partial_grant_tightening_start_and_revoke(self):
        self.p.propose([self.tap, Terms('overlay')])
        self.panel.refresh()
        body = self.panel.scroll.widget()
        next(c for c in body.findChildren(QCheckBox) if c.accessibleName() == 'Draw overlays').click()
        next(c for c in body.findChildren(QSpinBox) if c.accessibleName() == 'rate').setValue(2)
        self.button('Allow Press keys').click()
        self.assertIsNone(self.p.get(AGENT, 'keyboard_write'))
        self.button('Start keyboard control').click()
        grant, = self.p.grants.values()
        self.assertTrue(grant.enabled)
        self.assertFalse(grant.terms.simultaneous)
        self.assertEqual(grant.terms.rate, 2)
        self.panel.toggle.click()
        self.button('Manage').click()
        self.button('Pause').click()
        self.assertFalse(grant.enabled)
        self.button('Revoke all').click()
        self.assertFalse(self.p.grants)
        self.button('History').click()
        self.assertEqual(self.p.history[-1]['event'], 'Revoked')

    def test_overview_starts_and_pauses_with_live_quota_and_expiry(self):
        now = 0
        self.p.clock = lambda: now
        mouse = Terms.parse(dict(kind='mouse_write', operations=['move', 'click'], total=50, seconds=90))
        self.p.decide(self.p.propose([mouse]), [mouse])
        self.panel.toggle.click()
        self.assertIsNone(self.p.get(AGENT, 'mouse_write'))
        self.button('Start mouse control').click()
        grant = self.p.require(AGENT, 'mouse_write')
        stats, = self.panel.stats
        self.p.charge(grant)
        now = 7
        self.panel.refresh()
        self.assertIn('49 remaining', stats[0].text())
        self.assertIn('83s left', stats[0].text())
        self.button('Pause').click()
        self.assertFalse(grant.enabled)
        self.panel.toggle.click()
        self.panel.refresh(force=True)
        self.assertFalse(self.panel.isVisible())
        self.panel.toggle.click()
        self.assertFalse(grant.enabled)
        self.panel.bridge.stopped = True
        self.button('Start mouse control').click()
        self.assertFalse(grant.enabled)
        self.assertFalse(self.button('Start mouse control').isEnabled())

    def test_overview_press_cannot_start_a_replacement_grant(self):
        self.p.decide(self.p.propose([self.tap]), [self.tap])
        self.panel.toggle.click()
        start = self.button('Start keyboard control')
        QTest.mousePress(start, Qt.MouseButton.LeftButton)
        self.p.decide(self.p.propose([self.tap]), [self.tap])
        QTest.mouseRelease(start, Qt.MouseButton.LeftButton)
        replacement, = self.p.grants.values()
        self.assertFalse(replacement.enabled)

    def test_escape_from_limits_defers_only_existing_requests(self):
        first = self.p.propose([self.tap])
        self.panel.refresh()
        self.window.activateWindow()
        self.app.processEvents()
        keys = next(k for k in self.panel.findChildren(QLineEdit) if k.accessibleName() == 'Allowed keys')
        keys.setFocus()
        QTest.keyClick(keys, Qt.Key.Key_Escape)
        self.assertFalse(self.panel.isVisible())
        self.p.current = lambda request: True
        self.p.propose([Terms('overlay')], owner='second')
        self.panel.refresh()
        self.assertTrue(self.panel.isVisible())
        self.button('Reject').click()
        self.assertFalse(self.panel.isVisible())
        self.assertEqual(self.p.pending, {AGENT: first})
        self.assertFalse(self.p.grants)
        self.panel.toggle.click()
        self.assertTrue(self.button('Allow Press keys').isEnabled())

    def test_select_keys_and_actions_without_widening_the_offer(self):
        self.p.propose([Terms.parse(dict(kind='keyboard_write', operations=['hold', 'tap'],
                                         keys=['x', 'y'], hold_ms=500, total=10))])
        self.panel.refresh()
        body = self.panel.scroll.widget()
        next(c for c in body.findChildren(QCheckBox) if c.text() == 'hold').click()
        keys = next(k for k in body.findChildren(QLineEdit) if k.accessibleName() == 'Allowed keys')
        keys.setText('z')
        self.button('Allow Press keys').click()
        self.assertFalse(self.p.grants)
        keys.setText('y')
        self.button('Allow Press keys').click()
        grant, = self.p.grants.values()
        self.assertEqual((grant.terms.keys, grant.terms.operations, grant.terms.hold_ms), (('y',), ('tap',), 0))
        self.assertFalse(grant.enabled)

    def test_press_and_release_cannot_retarget(self):
        self.p.propose([self.tap])
        self.panel.refresh()
        button = self.button('Allow Press keys')
        QTest.mousePress(button, Qt.MouseButton.LeftButton)
        self.p.invalidate()
        fresh = self.p.propose([Terms('gaze')])
        self.panel.refresh()
        QTest.mouseRelease(button, Qt.MouseButton.LeftButton)
        self.assertIs(self.p.pending[AGENT], fresh)
        self.assertFalse(self.p.grants)
