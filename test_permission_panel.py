import os
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
import unittest
from types import SimpleNamespace

from PySide6.QtCore import QPoint, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import (QApplication, QCheckBox, QHBoxLayout, QLabel, QLineEdit,
                               QPushButton, QSpinBox, QVBoxLayout, QWidget)

from conversation_panel import PanelOverlay
from desktop_control import ToolProfile
from permissions import AGENT, NAMES, Permissions, Terms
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

    def editor(self, kind, name):
        return next(w for w in self.panel.findChildren(kind) if w.accessibleName() == name)

    def approval(self):
        return next(b for b in self.panel.findChildren(QPushButton) if b.text().startswith('Allow '))

    def expand(self, name='Press keys'):
        self.editor(QPushButton, 'Edit limits: ' + name).click()
        self.app.processEvents()

    def test_bulk_revoke_detaches_marked_grants_and_rejects_only_selected_requests(self):
        from conversation_panel import SelectionList
        p = self.p
        p.configure('custom', [Terms('overlay'), Terms('windows'), Terms('capture')])
        p.propose([Terms('gaze')])
        self.panel.open()
        self.button('Bulk revoke…').click()
        self.app.processEvents()
        rows = self.panel.findChild(SelectionList)
        for i, modifier in enumerate((Qt.KeyboardModifier.NoModifier, Qt.KeyboardModifier.ShiftModifier,
                                      Qt.KeyboardModifier.ControlModifier)):
            item = rows.item((0, 1, 3)[i])
            QTest.mouseClick(rows.viewport(), Qt.MouseButton.LeftButton, modifier, rows.visualItemRect(item).center())
        observed = []
        p.changed = lambda *args: observed.append(set(p.grants))
        self.button('Revoke selected · 3').click()
        self.assertEqual(observed[0], {(AGENT, 'capture')})
        self.assertFalse(p.pending)
        p.apply_rules()
        self.assertEqual(set(p.grants), {(AGENT, 'capture')})

    def test_selected_access_follows_edits_including_activation_and_deselection(self):
        self.p.propose([self.tap, Terms('microphone')])
        self.panel.refresh()
        self.app.processEvents()
        total = self.editor(QSpinBox, 'total')
        self.assertFalse(total.isVisible())
        self.expand()
        self.assertTrue(total.isVisible())

        def summary():
            return [l.text() for l in self.panel.scroll.widget().findChildren(QLabel) if l.isVisible()]

        self.assertTrue(any('Needs Start' in s for s in summary()))
        total.setValue(1)
        self.assertFalse(any('Needs Start' in s for s in summary()))
        keys = self.editor(QLineEdit, 'Allowed keys')
        keys.setText('not-requested')
        self.assertFalse(self.approval().isEnabled())
        QTest.mouseClick(self.editor(QCheckBox, 'Press keys'), Qt.MouseButton.LeftButton)
        self.assertFalse(keys.isVisible())
        self.assertTrue(self.approval().isEnabled())
        self.approval().click()
        self.assertEqual(list(self.p.grants), [(AGENT, 'microphone')])

    def test_native_pause_stays_visible_and_blocks_pending_decision_until_resume(self):
        from unittest.mock import Mock
        from gaze_overlay import DesktopController, DesktopControlBridge
        bridge = DesktopControlBridge(DesktopController(Mock()))
        self.panel.bridge = bridge
        self.panel.store = p = bridge.permissions
        p.enable_microphone()
        p.configure('custom', [Terms('overlay')])
        req = p.propose([Terms('gaze')])
        self.panel.refresh()
        old = self.approval()
        self.button('Pause all permissions').click()
        old.click()
        self.assertTrue(p.paused)
        self.assertIsNotNone(p.get(AGENT, 'microphone'))
        self.assertIsNone(p.get(AGENT, 'overlay'))
        self.assertIs(p.pending[AGENT], req)
        self.panel.toggle.click()
        self.panel.refresh(force=True)
        self.assertFalse(self.panel.isVisible())
        self.assertIn('Paused', self.panel.toggle.accessibleName())
        self.panel.toggle.click()
        self.button('Requests').click()
        self.assertFalse(any(b.text().startswith('Allow ') for b in self.panel.findChildren(QPushButton)))
        self.button('Resume permissions').click()
        self.assertFalse(p.paused)
        self.assertIsNotNone(p.get(AGENT, 'overlay'))
        self.button('Pause all permissions').click()
        self.button('Revoke all').click()
        self.assertTrue(p.paused)
        self.assertFalse(p.rules or p.pending or p.grants)

    def test_decisions_stay_reachable_and_cannot_follow_a_switch_to_another_request(self):
        self.window.resize(480, 400)
        self.p.current = lambda request: True
        first = self.p.propose([self.tap, Terms('overlay'), Terms('microphone')])
        second = self.p.propose([Terms('gaze')], owner='other', label='Watcher')
        self.panel.refresh()
        self.app.processEvents()
        bar = self.panel.scroll.verticalScrollBar()
        self.assertGreater(bar.maximum(), 0)
        for position in (bar.maximum(), 0):
            bar.setValue(position)
            for b in (self.approval(), self.button('Reject'), self.button('Later')):
                self.assertIs(self.window.childAt(b.mapTo(self.window, b.rect().center())), b)
        self.editor(QCheckBox, 'Draw overlays').click()
        held = self.approval()
        QTest.mousePress(held, Qt.MouseButton.LeftButton)
        self.button('Next request →').click()
        QTest.mouseRelease(held, Qt.MouseButton.LeftButton)
        self.assertFalse(self.p.grants)
        self.assertEqual(list(self.p.pending.values()), [first, second])
        self.button('Reject').click()
        self.assertEqual(list(self.p.pending.values()), [first])
        self.assertFalse(self.editor(QCheckBox, 'Draw overlays').isChecked())

    def test_reusable_shortcut_starts_empty_and_saves_only_chosen_actions(self):
        self.window.resize(480, 400)
        self.p.propose([Terms.parse(dict(kind='mouse_write', operations=['click'], window=2, pid=3)),
                        Terms('overlay')])
        self.panel.refresh()
        self.button('Configure reusable access…').click()
        self.assertFalse(self.button('Save custom access').isEnabled())
        self.editor(QCheckBox, 'Control mouse').click()
        self.editor(QCheckBox, 'Control mouse scroll').click()
        self.editor(QCheckBox, 'Control mouse alongside').click()
        self.editor(QSpinBox, 'Control mouse rate').setValue(0)
        self.editor(QSpinBox, 'Control mouse total').setValue(40)
        self.panel.refresh(force=True)
        self.app.processEvents()
        self.assertEqual(self.panel.scroll.horizontalScrollBar().maximum(), 0)
        self.assertEqual(self.editor(QSpinBox, 'Control mouse rate').text(), 'Unlimited')
        self.assertFalse(self.button('Save custom access').isEnabled())
        next(c for c in self.panel.findChildren(QCheckBox) if c.text() == 'Confirm broader saved controls').click()
        self.button('Save custom access').click()
        self.assertEqual(self.p.mode, 'custom')
        self.assertEqual(self.p.pending[AGENT].terms, (Terms('overlay'),))
        self.assertEqual(self.p.require(AGENT, 'mouse_write').terms, Terms('mouse_write',
                         operations=('click', 'scroll'), total=40, simultaneous=True))
        self.button('Overview').click()
        self.button('Custom access').click()
        self.editor(QSpinBox, 'Control mouse total').setValue(0)
        self.editor(QSpinBox, 'Control mouse rate').setValue(3)
        self.button('Save custom access').click()
        rule = self.p.rules['mouse_write']
        self.assertEqual((rule.rate, rule.total), (3, 0))

    def test_custom_duration_rate_and_total_can_be_unlimited_independently(self):
        self.panel.toggle.click()
        self.button('Custom access').click()
        self.editor(QCheckBox, 'Press keys').click()
        self.editor(QLineEdit, 'Press keys keys').setText('ctrl a')
        self.editor(QCheckBox, 'Press keys chord').click()
        self.editor(QCheckBox, 'Press keys rate unlimited').click()
        self.editor(QSpinBox, 'Press keys seconds').setValue(13)
        self.button('Save custom access').click()
        grant = self.p.require(AGENT, 'keyboard_write')
        self.assertEqual((grant.terms.seconds, grant.terms.rate, grant.terms.total), (13, 0, 0))
        self.button('Custom access').click()
        self.editor(QCheckBox, 'Press keys seconds unlimited').click()
        self.editor(QSpinBox, 'Press keys total').setValue(8)
        self.button('Save custom access').click()
        rule = self.p.rules['keyboard_write']
        self.assertEqual((rule.seconds, rule.rate, rule.total), (0, 0, 8))

    def test_messaging_only_custom_access_does_not_authorize_wakes(self):
        self.panel.toggle.click()
        self.button('Custom access').click()
        self.editor(QCheckBox, 'Tasks → main agent').click()
        self.panel.refresh(force=True)
        self.button('Save custom access').click()
        self.assertEqual(self.p.messaging, {'to_agent'})
        self.assertFalse(self.p.rules)

    def test_full_requires_native_confirmation_and_ask_removes_saved_grants(self):
        self.panel.toggle.click()
        self.button('Full access').click()
        old = self.button('Confirm full access')
        self.assertFalse(self.p.grants or self.p.rules)
        self.button('Cancel').click()
        old.click()
        self.assertFalse(self.p.grants or self.p.rules)
        self.button('Full access').click()
        self.button('Confirm full access').click()
        self.assertEqual(self.p.mode, 'full')
        self.assertIn('wake', self.p.messaging)
        self.assertNotIn('python', self.p.rules)
        mouse = self.p.require(AGENT, 'mouse_write')
        self.assertEqual((mouse.terms.rate, mouse.terms.total), (0, 0))
        self.button(f'Active permissions · {len(self.p.grants)}').click()
        self.assertTrue(self.button('Manage').isEnabled())
        self.button('← Overview').click()
        self.button('Ask as needed').click()
        self.button('Use ask as needed').click()
        self.assertFalse(self.p.grants or self.p.rules)

    def test_start_saved_controls_resumes_both_without_resetting_usage_or_unmuting(self):
        mouse = Terms('mouse_write', operations=('click',), total=2)
        rules = [mouse, self.tap, Terms('microphone')]
        self.p.configure('custom', rules)
        keyboard = self.p.require(AGENT, self.tap.kind)
        self.p.manage(keyboard, total=5)
        self.p.charge(keyboard)
        for grant in self.p.grants.values():
            self.p.manage(grant, enabled=False)
        self.p.configure('custom', rules)
        self.panel.show_page('Overview')
        self.assertIn('Mouse control · Paused', [w.text() for w in self.panel.findChildren(QLabel)])
        self.button('Start saved controls').click()
        self.assertIs(self.p.require(AGENT, self.tap.kind), keyboard)
        self.assertEqual((keyboard.terms.total, keyboard.count), (5, 1))
        self.assertTrue(self.p.require(AGENT, mouse.kind).automatic)
        self.assertIsNone(self.p.get(AGENT, 'microphone'))
        self.assertFalse(self.button('Start saved controls').isEnabled())

    def test_last_use_updates_active_count_and_cannot_be_restarted(self):
        self.p.configure('custom', [Terms('capture', total=1)])
        self.panel.toggle.click()
        self.assertTrue(self.button('Active permissions · 1').isEnabled())
        self.p.charge(self.p.require(AGENT, 'capture'))
        self.panel.refresh()
        self.button('Active permissions · 0').click()
        body = self.panel.scroll.widget()
        self.assertIn('Exhausted', [label.text() for label in body.findChildren(QLabel)])
        self.assertFalse(any(b.text().startswith('Start') for b in body.findChildren(QPushButton)))

    def test_expiry_during_approval_preserves_narrowed_contract(self):
        self.p.clock = lambda: 0
        old = Terms('gaze', seconds=1)
        self.p.decide(self.p.propose([old]), [old])
        keyboard = Terms.parse(dict(kind='keyboard_write', operations=['hold', 'tap'], keys=['*'],
                                    hold_ms=500, total=1000, simultaneous=True))
        self.p.propose([keyboard, Terms('overlay')])
        self.panel.refresh()
        self.editor(QLineEdit, 'Allowed keys').setText('x')
        self.editor(QSpinBox, 'total').setValue(3)
        self.editor(QCheckBox, 'Draw overlays').click()
        next(c for c in self.panel.findChildren(QCheckBox) if c.text() == 'hold').click()
        self.p.clock = lambda: 2
        self.p.expire()
        self.panel.refresh()
        self.approval().click()
        grant, = self.p.grants.values()
        self.assertEqual(grant.terms, Terms.parse(dict(kind='keyboard_write', operations=['tap'],
                                                     keys=['x'], total=3)))
        self.assertFalse(grant.enabled)

    def test_unfinished_request_edits_survive_another_recipient_but_not_replacement(self):
        self.window.resize(480, 400)
        self.p.current = lambda request: True
        self.p.propose([self.tap])
        self.panel.toggle.click()
        self.expand()
        self.editor(QLineEdit, 'Allowed keys').clear()
        self.editor(QSpinBox, 'total').setValue(2)
        self.p.propose([Terms('gaze')], owner='other')
        self.panel.refresh()
        self.approval().click()
        self.assertFalse(self.p.grants)
        self.assertEqual(self.editor(QLineEdit, 'Allowed keys').text(), '')
        self.app.processEvents()
        bar = self.panel.scroll.verticalScrollBar()
        bar.setValue(bar.maximum())
        self.assertGreater(bar.value(), 0)
        self.p.invalidate(AGENT)
        self.p.propose([self.tap])
        self.panel.refresh()
        self.assertEqual(bar.value(), 0)
        self.assertEqual(self.editor(QLineEdit, 'Allowed keys').text(), 'x')
        self.assertEqual(self.editor(QSpinBox, 'total').value(), self.tap.total)

    def test_manage_preserves_an_edit_only_while_the_grant_terms_match(self):
        self.p.decide(self.p.propose([self.tap]), [self.tap])
        grant, = self.p.grants.values()
        self.panel.toggle.click()
        self.button('Manage').click()
        self.assertFalse(self.button('Tighten limits').isEnabled())
        self.editor(QSpinBox, 'total').setValue(5)
        self.assertTrue(self.button('Tighten limits').isEnabled())
        self.p.propose([Terms('overlay')])
        self.panel.refresh()
        self.assertEqual(self.editor(QSpinBox, 'total').value(), 5)
        self.p.manage(grant, total=2)
        self.panel.refresh()
        self.assertEqual(self.editor(QSpinBox, 'total').value(), 2)

    def test_refresh_mid_keystroke_keeps_the_number_being_edited(self):
        capture = Terms.parse(dict(kind='capture', total=1000))
        self.p.propose([capture])
        self.panel.refresh()
        self.expand('Capture screen')
        self.window.activateWindow()
        self.app.processEvents()
        total = self.editor(QSpinBox, 'total')
        total.setFocus()
        total.selectAll()
        QTest.keyClick(total, Qt.Key.Key_Backspace)
        self.p.current = lambda request: True
        self.p.propose([Terms('gaze')], owner='other')
        self.panel.refresh()
        self.app.processEvents()
        self.assertTrue(self.editor(QSpinBox, 'total').hasFocus())
        QTest.keyClick(self.app.focusWidget(), Qt.Key.Key_1)
        self.approval().click()
        self.assertEqual(self.p.require(AGENT, 'capture').terms.total, 1)

    def test_refresh_preserves_backward_selections_when_narrowing_limits(self):
        keyboard = Terms.parse(dict(kind='keyboard_write', operations=['tap'], keys=['x', 'y', 'z'], total=1000))
        self.p.current = lambda request: True
        self.p.propose([keyboard])
        self.panel.refresh()
        self.expand()
        self.window.activateWindow()
        self.app.processEvents()
        for kind, name, end, steps in [(QSpinBox, 'total', 4, 2), (QLineEdit, 'Allowed keys', 5, 3)]:
            widget = self.editor(kind, name)
            widget.setFocus()
            edit = widget.lineEdit() if isinstance(widget, QSpinBox) else widget
            edit.setCursorPosition(end)
            for _ in range(steps):
                QTest.keyClick(widget, Qt.Key.Key_Left, Qt.KeyboardModifier.ShiftModifier)
            self.p.propose([Terms('gaze')], owner=name)
            self.panel.refresh()
            self.app.processEvents()
            widget = self.editor(kind, name)
            self.assertTrue(widget.hasFocus())
            QTest.keyClick(widget, Qt.Key.Key_Left, Qt.KeyboardModifier.ShiftModifier)
            QTest.keyClick(widget, Qt.Key.Key_Backspace)
        self.approval().click()
        grant, = self.p.grants.values()
        self.assertEqual((grant.terms.total, grant.terms.keys), (1, ('x',)))

    def test_wheel_scrolls_past_limits_without_changing_consent_or_focus(self):
        self.window.resize(480, 400)
        self.p.propose([self.tap, Terms('overlay')])
        self.panel.refresh()
        self.window.activateWindow()
        self.expand()
        QTest.qWait(30)
        seconds = self.editor(QSpinBox, 'seconds')
        seconds.setValue(1)
        bar = self.panel.scroll.verticalScrollBar()
        for focus in (self.panel.close_button, seconds):
            focus.setFocus()
            bar.setValue(0)
            self.panel.scroll.ensureWidgetVisible(seconds)
            before = bar.value()
            point = seconds.mapTo(self.window, seconds.rect().center())
            self.assertIn(self.window.childAt(point), (seconds, seconds.lineEdit()))
            QTest.wheelEvent(self.window.windowHandle(), point, QPoint(0, -120))
            self.assertEqual(seconds.value(), 1)
            self.assertGreater(bar.value(), before)
            self.assertTrue(focus.hasFocus())
        QTest.keyClick(seconds, Qt.Key.Key_Up)
        self.assertEqual(seconds.value(), 2)

    def test_expanding_requested_controls_needs_confirmation_of_the_exact_limits(self):
        self.window.resize(480, 400)
        mouse = Terms('mouse_write', operations=('click',), total=1, rate=3, seconds=12)
        self.p.propose([mouse])
        self.panel.refresh()
        self.expand('Control mouse')
        self.editor(QCheckBox, 'seconds unlimited').click()
        self.editor(QCheckBox, 'rate unlimited').click()
        self.assertEqual(self.editor(QSpinBox, 'total').value(), 1)
        self.assertFalse(self.approval().isEnabled())
        confirm = self.editor(QCheckBox, 'Confirm expansion: Control mouse')
        confirm.click()
        self.assertTrue(self.approval().isEnabled())
        self.editor(QCheckBox, 'total unlimited').click()
        self.assertFalse(confirm.isChecked())
        next(c for c in self.panel.findChildren(QCheckBox) if 'alongside you' in c.text()).click()
        self.assertFalse(self.button('Allow and Start').isEnabled())
        self.app.processEvents()
        self.assertEqual(self.panel.scroll.horizontalScrollBar().maximum(), 0)
        confirm.click()
        self.button('Allow and Start').click()
        self.assertEqual(self.p.require(AGENT, 'mouse_write').terms,
                         Terms('mouse_write', operations=('click',), simultaneous=True))

    def test_allow_and_start_enables_all_selected_controls_but_not_omitted_access(self):
        self.window.resize(480, 400)
        mouse = Terms('mouse_write', operations=('click',), total=4)
        self.p.propose([self.tap, mouse, Terms('overlay')])
        self.panel.refresh()
        self.editor(QCheckBox, 'Draw overlays').click()
        self.app.processEvents()
        button = self.button('Allow and Start')
        self.assertIs(self.window.childAt(button.mapTo(self.window, button.rect().center())), button)
        button.click()
        self.assertEqual(set(self.p.grants), {(AGENT, 'keyboard_write'), (AGENT, 'mouse_write')})
        self.assertTrue(all(g.enabled and not g.automatic for g in self.p.grants.values()))
        self.assertFalse(self.panel.isVisible())

    def test_partial_grant_tightening_start_and_revoke(self):
        self.p.propose([self.tap, Terms('overlay')])
        self.panel.refresh()
        body = self.panel.scroll.widget()
        next(c for c in body.findChildren(QCheckBox) if c.accessibleName() == 'Draw overlays').click()
        next(c for c in body.findChildren(QSpinBox) if c.accessibleName() == 'rate').setValue(2)
        self.approval().click()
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

    def test_mouse_alongside_is_visible_and_survives_approval_and_start(self):
        mouse = Terms.parse(dict(kind='mouse_write', operations=['click', 'scroll'], total=20, rate=5,
                                 simultaneous=True))
        self.p.propose([mouse])
        self.panel.refresh()
        self.app.processEvents()
        alongside = next(c for c in self.panel.findChildren(QCheckBox) if 'alongside you' in c.text())
        self.assertTrue(alongside.isVisible())
        self.assertTrue(alongside.isChecked())
        self.assertFalse(self.editor(QSpinBox, 'total').isVisible())
        self.button('Allow alongside you').click()
        self.assertIsNone(self.p.get(AGENT, 'mouse_write'))
        self.button('Start mouse control').click()
        self.assertEqual(self.p.require(AGENT, 'mouse_write').terms, mouse)
        self.assertIn('alongside you', self.p.health(AGENT)['grants'][0]['terms'])

    def test_narrowed_mouse_priority_survives_refresh_and_cannot_be_widened_in_manage(self):
        mouse = Terms.parse(dict(kind='mouse_write', operations=['click'], total=20, simultaneous=True))
        self.p.propose([mouse])
        self.panel.refresh()
        next(c for c in self.panel.findChildren(QCheckBox) if 'alongside you' in c.text()).click()
        self.panel.refresh(force=True)
        self.assertNotIn('alongside', self.approval().text())
        self.approval().click()
        self.button('Start mouse control').click()
        self.assertFalse(self.p.require(AGENT, 'mouse_write').terms.simultaneous)
        self.panel.toggle.click()
        self.button('Manage').click()
        self.assertFalse(any('alongside' in c.text() for c in self.panel.findChildren(QCheckBox)))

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

    def test_history_expands_the_matching_grant_not_a_neighbour_with_the_same_time(self):
        terms = [self.tap, Terms('microphone')]
        self.p.decide(self.p.propose(terms), terms)
        self.p.manage(self.p.grants[AGENT, 'keyboard_write'], total=3)
        self.panel.show_page('History')
        self.app.processEvents()
        self.assertNotIn('Revoke all', [b.text() for b in self.panel.findChildren(QPushButton)])
        def expanded():
            return [l.text() for l in self.panel.findChildren(QLabel) if l.isVisible() and 'Before:' in l.text()]
        self.assertFalse(expanded())
        self.button('Details').click()
        self.p.revoke(AGENT, 'microphone')
        self.panel.refresh()
        self.app.processEvents()
        change, = expanded()
        self.assertIn('100 total', change)
        self.assertIn('3 total', change)

    def test_start_identifies_its_permission_without_the_group_heading(self):
        self.window.resize(480, 400)
        terms = [Terms('microphone'), Terms('gaze')]
        self.p.decide(self.p.propose(terms), terms)
        for grant in self.p.grants.values():
            self.p.manage(grant, enabled=False)
        self.panel.toggle.click()
        self.button('Permission').click()
        self.app.processEvents()
        self.assertEqual(self.panel.scroll.horizontalScrollBar().maximum(), 0)
        starts = [b for b in self.panel.findChildren(QPushButton) if b.text().startswith('Start')]
        self.assertEqual(len(starts), 2)
        targets = {}
        for kind in ('microphone', 'gaze'):
            button, = [b for b in starts if kind in b.text().lower()]
            labels = button.parentWidget().findChildren(QLabel)
            self.assertTrue(any(NAMES[kind] in label.text() for label in labels))
            targets[kind] = button
        targets['microphone'].click()
        self.assertIsNotNone(self.p.get(AGENT, 'microphone'))
        self.assertIsNone(self.p.get(AGENT, 'gaze'))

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
        self.assertTrue(self.approval().isEnabled())

    def test_select_keys_and_actions_without_widening_the_offer(self):
        self.p.propose([Terms.parse(dict(kind='keyboard_write', operations=['hold', 'tap'],
                                         keys=['x', 'y'], hold_ms=500, total=10))])
        self.panel.refresh()
        body = self.panel.scroll.widget()
        next(c for c in body.findChildren(QCheckBox) if c.text() == 'hold').click()
        keys = next(k for k in body.findChildren(QLineEdit) if k.accessibleName() == 'Allowed keys')
        keys.setText('z')
        self.approval().click()
        self.assertFalse(self.p.grants)
        keys.setText('y')
        self.approval().click()
        grant, = self.p.grants.values()
        self.assertEqual((grant.terms.keys, grant.terms.operations, grant.terms.hold_ms), (('y',), ('tap',), 0))
        self.assertFalse(grant.enabled)

    def test_press_and_release_cannot_retarget(self):
        self.p.propose([self.tap])
        self.panel.refresh()
        button = self.approval()
        QTest.mousePress(button, Qt.MouseButton.LeftButton)
        self.p.invalidate()
        fresh = self.p.propose([Terms('gaze')])
        self.panel.refresh()
        QTest.mouseRelease(button, Qt.MouseButton.LeftButton)
        self.assertIs(self.p.pending[AGENT], fresh)
        self.assertFalse(self.p.grants)
