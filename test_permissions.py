import unittest

from desktop_control import ToolProfile
from permissions import AGENT, Permissions, Terms


class Contracts(unittest.TestCase):
    def setUp(self):
        self.now = 10
        self.p = Permissions(ToolProfile.DESKTOP, 'control', lambda: self.now)
        self.tap = Terms.parse(dict(kind='keyboard_write', operations=['tap'], keys=['x'], seconds=5, rate=2, total=3))

    def test_partial_decision_is_local_bound_and_not_inherited(self):
        read = Terms.parse(dict(kind='keyboard_read', keys=['left', 'right']))
        r = self.p.propose([self.tap, read])
        self.assertIsNone(self.p.get(AGENT, 'keyboard_read'))
        self.assertIs(self.p.propose([self.tap, read]), r)
        with self.assertRaises(ValueError):
            self.p.decide(r, [Terms('python')])
        self.p.decide(r, [read])
        self.assertEqual(self.p.require(AGENT, 'keyboard_read').terms.keys, ('left', 'right'))
        self.assertIsNone(self.p.get('other', 'keyboard_read'))
        self.assertIsNone(self.p.get(AGENT, 'keyboard_write'))
        with self.assertRaises(ValueError):
            self.p.decide(r, [self.tap])
        self.p.invalidate()
        self.assertFalse(self.p.health(AGENT)['grants'])

    def test_start_limits_window_and_expiry(self):
        self.p.decide(self.p.propose([self.tap]), [self.tap])
        with self.assertRaises(PermissionError):
            self.p.require(AGENT, 'keyboard_write')
        g = next(iter(self.p.grants.values()))
        self.p.manage(g, enabled=True)
        self.p.charge(g, 2)
        with self.assertRaisesRegex(PermissionError, 'rate limit'):
            self.p.charge(g)
        self.now += 1
        self.assertEqual(self.p.health(AGENT)['grants'][0]['last_second'], 0)
        with self.assertRaises(ValueError):
            self.p.manage(g, total=4)
        self.now += 4
        with self.assertRaises(PermissionError):
            self.p.charge(g)
        self.assertEqual(self.p.health(AGENT)['last_decision']['event'], 'Expired')

    def test_unlimited_rate_and_total_can_be_narrowed_independently(self):
        raw = dict(kind='mouse_write', operations=['click'], total=0, rate=0)
        terms = Terms.parse(raw)
        self.p.decide(self.p.propose([terms]), [terms])
        g = self.p.grants[AGENT, 'mouse_write']
        self.assertFalse(g.enabled)
        self.p.manage(g, enabled=True)
        self.p.charge(g, 500)
        self.p.finish(g)
        self.p.manage(g, rate=3)
        with self.assertRaisesRegex(PermissionError, 'rate limit'):
            self.p.charge(g)
        self.now += 1
        self.p.manage(g, total=501)
        with self.assertRaises(ValueError):
            self.p.manage(g, terms=terms)
        self.p.charge(g)
        self.p.finish(g)
        self.assertFalse(self.p.grants)

    def test_unknown_fields_and_profile_escalation_fail_closed(self):
        for spec in (dict(kind='overlay', approved=True), dict(kind='capture', window=12),
                     dict(kind='keyboard_read', keys=[]), dict(kind='mouse_write', operations=['click'], rate=True)):
            with self.assertRaises(ValueError):
                Terms.parse(spec)
        with self.assertRaises(ValueError):
            Permissions(ToolProfile.COMPANION).propose([self.tap])
