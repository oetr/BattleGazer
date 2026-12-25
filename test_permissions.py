import json
import unittest

from desktop_control import ToolProfile
from permissions import AGENT, Permissions, Terms


class Settings(dict):
    value = dict.get
    setValue = dict.__setitem__

    def remove(self, group):
        for key in list(self):
            if key.startswith(group + '/'):
                del self[key]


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

    def test_combined_approval_validates_all_devices_before_replacement(self):
        self.p.decide(self.p.propose([self.tap]), [self.tap], start=True)
        old = self.p.require(AGENT, 'keyboard_write')
        terms = [self.tap, Terms('mouse_write', operations=('click',))]
        req = self.p.propose(terms)
        prepared = []
        def prepare(t):
            prepared.append(t)
            return lambda: prepared[-1] == t
        self.p.prepare = prepare
        with self.assertRaisesRegex(PermissionError, 'unavailable'):
            self.p.decide(req, terms, start=True)
        self.assertIs(self.p.pending[AGENT], req)
        self.assertEqual(list(self.p.grants.values()), [old])
        self.p.prepare = lambda t: None
        def lose_mouse(owner, kind, event):
            if event == 'Granted':
                self.p.revoke(owner, 'mouse_write', 'Monitoring lost')
        self.p.changed = lose_mouse
        with self.assertRaisesRegex(PermissionError, 'Could not start'):
            self.p.decide(req, terms, start=True)
        self.assertFalse(self.p.grants)

    def test_revoke_all_during_approval_wins_over_the_interrupted_decision(self):
        terms = [Terms('overlay')]
        for stage in ('prepare', 'admit', 'replace', 'settings'):
            with self.subTest(stage=stage):
                p = Permissions(ToolProfile.DESKTOP)
                if stage in ('replace', 'settings'):
                    p.decide(p.propose(terms), terms)
                    p.changed = lambda owner, kind, event: p.invalidate() if event in ('Replaced', 'Policy changed') else None
                elif stage == 'prepare':
                    p.prepare = lambda term: p.invalidate()
                else:
                    p.admit = lambda grant: p.invalidate() or True
                with self.assertRaisesRegex(ValueError, 'Permissions changed'):
                    if stage == 'replace':
                        p.decide(p.propose(terms), terms)
                    else:
                        p.configure('custom', terms)
                self.assertEqual(p.mode, 'ask')
                self.assertFalse(p.grants or p.pending or p.rules or p.budgets)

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

    def test_native_confirmation_only_expands_write_limits_not_targets_keys_or_holds(self):
        from dataclasses import replace
        t = replace(self.tap, operations=('hold', 'tap'), hold_ms=500, window=2, pid=3)
        req = self.p.propose([t])
        expanded = replace(t, total=0, seconds=0, rate=4, simultaneous=True)
        with self.assertRaises(ValueError):
            self.p.decide(req, [expanded])
        for change in (dict(window=None, pid=None), dict(keys=('*',)), dict(operations=('chord', 'tap')),
                       dict(hold_ms=501), dict(rate=361)):
            invalid = replace(expanded, **change)
            with self.assertRaises(ValueError):
                self.p.decide(req, [invalid], confirmed=[invalid])
        self.p.decide(req, [expanded], confirmed=[expanded], start=True)
        grant = self.p.require(AGENT, t.kind)
        self.p.manage(grant, terms=t)
        with self.assertRaises(ValueError):
            self.p.manage(grant, terms=expanded)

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

    def test_conflicting_request_cannot_silently_activate_saved_gaze(self):
        gaze, mic, overlay = Terms('gaze'), Terms('microphone'), Terms('overlay')
        self.p.configure('custom', [gaze, mic])
        pending = self.p.propose([overlay])
        prepared = []

        def prepare(t):
            prepared.append(t)
            if t == mic:
                raise ConnectionError('unavailable')

        self.p.prepare = prepare
        before = self.p.version, list(self.p.history), self.p.cutoff.copy()
        for extra, expected in [(Terms('windows'), []), (mic, [gaze, mic])]:
            with self.assertRaisesRegex(ValueError, 'already pending'):
                self.p.propose([gaze, extra])
            self.assertEqual(prepared, expected)
            self.assertIs(self.p.pending[AGENT], pending)
            self.assertFalse(self.p.grants)
            self.assertEqual((self.p.version, list(self.p.history), self.p.cutoff), before)
        self.assertIsNone(self.p.propose([gaze]))
        self.assertTrue(self.p.require(AGENT, 'gaze').automatic)
        self.assertIs(self.p.propose([gaze, overlay]), pending)

    def test_late_activation_conflict_withdraws_only_new_grants(self):
        mic, gaze, windows = Terms('microphone'), Terms('gaze'), Terms('windows')
        self.p.configure('custom', [mic, gaze, windows])
        existing = self.p.require(AGENT, 'windows')
        offer = self.p.propose([Terms('overlay')])

        def changed(owner, kind, event):
            if event == 'Automatic':
                self.p.revoke(owner, 'microphone', 'Device unavailable')

        self.p.changed = changed
        with self.assertRaisesRegex(ValueError, 'already pending'):
            self.p.propose([windows, gaze, mic])
        self.assertIs(self.p.pending[AGENT], offer)
        self.assertIs(self.p.require(AGENT, 'windows'), existing)
        self.assertIsNone(self.p.get(AGENT, 'microphone'))
        self.assertIsNone(self.p.get(AGENT, 'gaze'))
        self.assertIsNone(self.p.propose([gaze]))
        self.assertTrue(self.p.require(AGENT, 'gaze').automatic)

    def test_activation_error_withdraws_entire_batch_even_if_cleanup_raises(self):
        devices = [Terms('microphone'), Terms('gaze')]
        self.p.configure('custom', devices)
        withdrawals = {}

        def changed(owner, kind, event):
            if event == 'Automatic':
                raise ConnectionError('activation failed')
            withdrawals[kind] = list(self.p.grants)
            raise RuntimeError('cleanup failed')

        self.p.changed = changed
        with self.assertRaisesRegex(ConnectionError, 'activation failed'):
            self.p.propose(devices)
        self.assertEqual(withdrawals, {'microphone': [], 'gaze': []})
        self.assertFalse(self.p.grants)

    def test_later_task_refresh_can_withdraw_an_earlier_recovery(self):
        read = Terms('keyboard_read', keys=('left',))
        offer = self.p.propose([read])
        decisions = []
        self.p.decision = lambda *args: decisions.append(args)
        self.p.refresh_tasks = lambda: self.p.revoke(AGENT, read.kind, 'Monitoring lost')
        self.p.configure('custom', [read])
        self.assertIs(self.p.pending[AGENT], offer)
        self.assertFalse(decisions)
        self.assertNotIn('Granted', [entry['event'] for entry in self.p.history])

    def test_offline_retry_preserves_history_until_saved_devices_recover(self):
        keyboard = Terms('keyboard_read', keys=('left',))
        mouse = Terms('mouse_read', operations=('scroll',))
        offline = {keyboard, mouse}

        def prepare(term):
            if term in offline:
                raise ConnectionError('offline')

        self.p.prepare = prepare
        self.p.configure('custom', [keyboard, mouse])
        offer = self.p.propose([mouse, keyboard])
        before = self.p.version, list(self.p.history), self.p.cutoff.copy()
        self.assertIs(self.p.propose([keyboard, mouse]), offer)
        self.assertEqual((self.p.version, list(self.p.history), self.p.cutoff), before)
        self.assertFalse(self.p.grants)

        offline.clear()
        with self.assertRaisesRegex(ValueError, 'already pending'):
            self.p.propose([Terms('keyboard_read', keys=('left',), seconds=10), mouse])
        self.assertFalse(self.p.grants)
        self.assertIsNone(self.p.propose([keyboard, mouse]))
        self.assertNotIn(AGENT, self.p.pending)
        for term in (keyboard, mouse):
            self.assertTrue(self.p.require(AGENT, term.kind).automatic)
        with self.assertRaises(ValueError):
            self.p.decide(offer, offer.terms)

    def test_partial_coverage_invalidates_old_decision_and_preserves_manual_fallback(self):
        overlay = Terms('overlay')
        pending = self.p.propose([self.tap, overlay])
        self.p.configure('custom', [overlay])
        self.assertEqual(self.p.pending[AGENT].terms, (self.tap,))
        self.assertIsNone(self.p.propose([overlay]))
        with self.assertRaises(ValueError):
            self.p.decide(pending, [self.tap])
        self.p.decide(self.p.pending[AGENT], [self.tap])
        self.assertFalse(self.p.get(AGENT, 'keyboard_write'))
        self.p.revoke(AGENT, 'overlay')
        self.p.apply_rules()
        self.assertIsNone(self.p.get(AGENT, 'overlay'))
        self.assertEqual(self.p.propose([overlay]).terms, (overlay,))

    def test_saved_input_duration_limits_each_activation_including_tasks_after_reload(self):
        settings = Settings()
        self.p.load_rules(settings)
        self.p.configure('custom', [self.tap])
        self.p.charge(self.p.require(AGENT, 'keyboard_write'))
        fresh = Permissions(ToolProfile.DESKTOP, 'control', lambda: self.now)
        fresh.load_rules(settings)
        fresh.current = lambda r: True
        self.assertEqual(fresh.require(AGENT, 'keyboard_write').terms.seconds, 5)
        task = Terms('keyboard_write', operations=('tap',), keys=('x',))
        self.assertIsNone(fresh.propose([task], 'task', 1))
        self.now += 5
        fresh.expire()
        self.assertFalse(fresh.grants)
        self.assertIsNone(fresh.propose([task]))
        self.assertEqual(fresh.health(AGENT)['shared_remaining'], {'keyboard_write': 2})

    def test_shared_rate_and_finite_total_survive_task_revisions_and_reload(self):
        settings = Settings()
        self.p.load_rules(settings)
        self.p.current = lambda r: True
        rule = Terms.parse(dict(kind='mouse_write', operations=['click'], rate=1, total=2))
        self.p.configure('custom', [rule])
        self.p.charge(self.p.require(AGENT, 'mouse_write'))
        click = Terms.parse(dict(kind='mouse_write', operations=['click'], window=12, pid=42, rate=0, total=0))
        self.assertIsNone(self.p.propose([click], 'task', 1))
        first = self.p.require('task', 'mouse_write')
        self.assertEqual(first.terms.window, 12)
        with self.assertRaisesRegex(PermissionError, 'rate limit'):
            self.p.charge(first)
        self.assertTrue(self.p.active(first))
        self.assertIsNone(self.p.propose([click], 'task', 1))
        self.p.invalidate('task')
        self.now += 1
        self.assertIsNone(self.p.propose([click], 'task', 2))
        with self.assertRaises(PermissionError):
            self.p.charge(first)
        self.p.charge(self.p.require('task', 'mouse_write'))
        self.assertEqual(self.p.health(AGENT)['shared_remaining'], {'mouse_write': 0})
        fresh = Permissions(ToolProfile.DESKTOP, 'control')
        fresh.load_rules(settings)
        self.assertEqual(fresh.rules, {'mouse_write': rule})
        self.assertFalse(fresh.grants)
        self.assertEqual(fresh.propose([click]).terms, (click,))
        fresh.invalidate()
        again = Permissions(ToolProfile.DESKTOP, 'control')
        again.load_rules(settings)
        self.assertEqual(again.mode, 'ask')
        self.assertFalse(again.rules)

    def test_late_capture_notifies_only_consumers_of_the_original_pool(self):
        self.p.current = lambda request: True
        for replace_rule in (True, False):
            with self.subTest(replace_rule=replace_rule):
                self.p.configure('custom', [Terms('capture', total=1)])
                self.p.cover([Terms('capture')], 'job', 1)
                old = self.p.require('job', 'capture')
                pool = self.p.reserve_capture(old)
                self.p.invalidate('job')
                if replace_rule:
                    self.p.configure('custom', [Terms('capture', total=2)])
                agent = self.p.require(AGENT, 'capture')
                self.assertTrue(self.p.active(agent))
                version = self.p.version
                self.p.settle_capture(old, pool, True)
                self.assertEqual((old.count, pool.count, pool.reserved, agent.count), (1, 1, 0, 0))
                self.assertEqual(self.p.active(agent), replace_rule)
                self.assertEqual(self.p.version, version if replace_rule else version + 1)

    def test_full_reload_honors_profile_and_defers_devices(self):
        settings = Settings()
        self.p.load_rules(settings)
        self.p.configure('full', [Terms.unrestricted(k) for k in self.p.available])
        fresh = Permissions(ToolProfile.DESKTOP, 'control')
        fresh.load_rules(settings)
        self.assertEqual(fresh.mode, 'full')
        self.assertTrue(fresh.require(AGENT, 'keyboard_write').terms.simultaneous)
        self.assertFalse(fresh.get(AGENT, 'microphone'))
        self.assertFalse(fresh.get(AGENT, 'gaze'))
        restricted = Permissions(ToolProfile.COMPANION)
        restricted.load_rules(settings)
        self.assertFalse(restricted.grants)
        with self.assertRaises(ValueError):
            restricted.configure('custom', [Terms.unrestricted('keyboard_read')])
        with self.assertRaises(ValueError):
            Permissions(ToolProfile.DESKTOP).configure('custom', [Terms('python')])

    def test_old_full_access_requires_confirmation_for_messaging(self):
        settings = Settings()
        self.p.load_rules(settings)
        self.p.configure('full', [Terms.unrestricted(k) for k in self.p.available])
        raw = json.loads(settings[self.p.settings_key])
        self.assertIn('wake', raw.pop('messaging'))
        settings[self.p.settings_key] = json.dumps(raw)
        fresh = Permissions(ToolProfile.DESKTOP, 'control')
        fresh.load_rules(settings)
        self.assertEqual(fresh.mode, 'custom')
        self.assertEqual(self.p.rules, fresh.rules)
        self.assertFalse(fresh.messaging)
        fresh.configure('custom', [], messaging=['to_tasks'])
        again = Permissions(ToolProfile.DESKTOP, 'control')
        again.load_rules(settings)
        self.assertEqual(again.messaging, {'to_tasks'})
        with self.assertRaises(ValueError):
            Permissions(ToolProfile.CHAT).configure('custom', [], messaging=['to_tasks'])

    def test_bad_persisted_rules_do_not_enable_access(self):
        for raw in ('not JSON', json.dumps(dict(mode='full', rules=[], used={})),
                    json.dumps(dict(mode='custom', rules=[dict(kind='capture', total=3)], used={}))):
            with self.assertRaises(ValueError):
                self.p.load_rules(Settings({self.p.settings_key: raw}))
            self.assertFalse(self.p.rules)
            self.assertFalse(self.p.grants)

    def test_paused_saved_control_renews_expired_duration_only_on_explicit_start(self):
        mouse = Terms('mouse_write', operations=('click',), seconds=3, total=5)
        self.p.configure('custom', [mouse])
        grant = self.p.require(AGENT, mouse.kind)
        self.p.charge(grant)
        self.p.manage(grant, enabled=False)
        self.now += 5
        self.p.expire()
        self.p.apply_rules()
        self.assertEqual(self.p.state(AGENT, mouse.kind), 'paused')
        self.assertIsNone(self.p.get(AGENT, mouse.kind))
        self.p.start_saved_controls()
        self.assertEqual(self.p.health(AGENT)['shared_remaining'], {mouse.kind: 4})
        self.assertEqual(self.p.require(AGENT, mouse.kind).info(self.now)['remaining_s'], 3)

        self.p.manage(grant, total=2, enabled=False)
        self.now += 5
        self.p.manage(grant, enabled=True)
        self.assertIs(self.p.require(AGENT, mouse.kind), grant)
        self.assertEqual((grant.terms.total, grant.count), (2, 1))
        self.now += 1
        self.p.manage(grant, enabled=False)
        self.p.start_saved_controls()
        self.assertEqual(grant.info(self.now)['remaining_s'], 2)
        self.p.revoke(AGENT, mouse.kind)
        self.p.start_saved_controls()
        self.assertEqual(self.p.state(AGENT, mouse.kind), 'revoked')

    def test_retry_saved_controls_recovers_offline_but_not_revoked_or_spent_grants(self):
        mouse = Terms('mouse_write', operations=('click',), total=1)
        def offline(t):
            if t == mouse:
                raise ConnectionError('offline')
        self.p.prepare = offline
        self.p.configure('custom', [mouse, self.tap])
        self.p.revoke(AGENT, self.tap.kind)
        self.p.propose([mouse])
        self.assertEqual(self.p.health(AGENT)['saved_status'],
                         {'mouse_write': 'unavailable', 'keyboard_write': 'revoked'})
        self.p.prepare = lambda t: None
        self.p.start_saved_controls()
        self.assertFalse(self.p.pending)
        grant = self.p.require(AGENT, mouse.kind)
        self.p.charge(grant)
        self.p.finish(grant)
        self.p.start_saved_controls()
        self.assertFalse(self.p.grants)
        self.assertEqual(self.p.health(AGENT)['saved_status']['mouse_write'], 'exhausted')

    def test_unavailable_device_does_not_block_reload_or_grant_input(self):
        settings = Settings()
        self.p.load_rules(settings)
        self.p.enable_microphone()
        mic = self.p.require(AGENT, 'microphone')
        self.p.configure('custom', [Terms('microphone'), Terms.unrestricted('mouse_write'), Terms('overlay')])
        self.assertIs(self.p.require(AGENT, 'microphone'), mic)
        def prepare(t):
            if t.kind == 'mouse_write':
                raise ConnectionError('display unavailable')
        fresh = Permissions(ToolProfile.DESKTOP, 'control')
        fresh.prepare = prepare
        fresh.load_rules(settings)
        self.assertEqual(list(fresh.grants), [(AGENT, 'overlay')])

    def test_native_unmute_notifies_waiting_agent_once_after_activation(self):
        decisions = []
        self.p.decision = lambda request, event: decisions.append(self.p.get(request.owner, 'microphone'))
        for _ in range(2):
            self.p.propose([Terms('microphone')])
            self.p.enable_microphone()
            mic = self.p.require(AGENT, 'microphone')
            self.assertEqual(decisions, [mic])
            decisions.clear()
            self.p.manage(mic, enabled=False)
