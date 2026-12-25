"""Desktop-thread authority. Only the native UI can approve or save access."""

from collections import Counter, deque
from dataclasses import dataclass, field, replace
import json
import time
import uuid

from desktop_control import ToolProfile, key_identity
from session_authority import Privacy, SessionAuthority


AGENT = 'agent'
POLICY_EDITS = frozenset({'Saved', 'Removed', 'Policy changed', 'Allowed', 'Paused', 'Restricted', 'Revoked'})
MESSAGING = dict(to_tasks='Main agent → tasks', between_tasks='Tasks → tasks', to_agent='Tasks → main agent',
                 channels='Publish and subscribe to channels', wake='Allow tasks to wake the main agent')
WRITES = {'keyboard_write', 'mouse_write'}
METERED = WRITES | {'capture', 'python'}
LIMITS = dict(rate=360, total=2**31 - 1, seconds=86400)
INPUT = WRITES | {'keyboard_read', 'mouse_read'}
NAMES = dict(keyboard_read='Read keyboard', keyboard_write='Press keys',
             mouse_read='Read mouse', mouse_write='Control mouse', capture='Capture screen',
             overlay='Draw overlays', windows='List window titles and IDs',
             python='Execute sandboxed Python', task='Run background task',
             microphone='Send microphone audio for transcription', gaze='Use cameras and share gaze position')
OPERATIONS = dict(keyboard_write={'tap', 'hold', 'type', 'chord'}, mouse_write={'move', 'click', 'hold', 'scroll'},
                  mouse_read={'position', 'motion', 'buttons', 'scroll'})


def number(value, name, minimum=1, maximum=2**31 - 1):
    if type(value) is not int or not minimum <= value <= maximum:
        raise ValueError(f'{name} must be an integer in {minimum}..{maximum}')
    return value


def choices(values, name, allowed=None):
    if not isinstance(values, list) or not 1 <= len(values) <= 64:
        raise ValueError(f'Specify a nonempty {name} list')
    if not all(isinstance(v, str) and v.isascii() and v.isprintable() and 0 < len(v) <= 40
               and (allowed is None or v in allowed) for v in values):
        raise ValueError(f'Invalid {name}')
    return tuple(sorted(set(values)))


def keyboard_keys(values):
    keys = choices(values, 'keys')
    if keys != ('*',) and any(k == '*' or k.strip() != k or key_identity(k) is None for k in keys):
        raise ValueError('Use named keys, characters or ["*"] for all keys')
    return keys


@dataclass(frozen=True)
class Terms:
    kind: str
    seconds: int = 0
    monitor: int | None = None
    region: tuple = ()
    window: int | None = None
    pid: int | None = None
    keys: tuple = ()
    operations: tuple = ()
    rate: int = 0
    total: int = 0
    hold_ms: int = 0
    simultaneous: bool = False
    detail: str = ''  # Computed locally for a fixed task revision, never request prose.
    messaging: frozenset[str] = frozenset()  # Event flows intrinsic to this task contract.
    monitors: tuple[int, ...] | None = None  # Derived from a live task, not a standalone grant request.
    worker_windows: tuple[str, ...] = ()  # Only an explicit decision on this Python revision can grant layout.

    @classmethod
    def parse(cls, raw):
        if not isinstance(raw, dict) or not isinstance(raw.get('kind'), str) or raw['kind'] not in NAMES:
            raise ValueError('Unknown permission')
        kind = raw['kind']
        fields = {'kind', 'seconds'}
        values = dict(kind=kind, seconds=number(raw.get('seconds', 0), 'seconds', 0, 86400))
        if kind in INPUT | {'capture'} and ('window' in raw or 'pid' in raw):
            fields.update(('window', 'pid'))
            values.update(window=number(raw.get('window'), 'window', 1, 0xffffffff), pid=number(raw.get('pid'), 'pid'))
        elif kind in ('overlay', 'capture') and 'monitor' in raw:
            fields.add('monitor')
            values['monitor'] = number(raw['monitor'], 'monitor', 0, 65535)
            if kind == 'capture' and 'region' in raw:
                fields.add('region')
                rect = raw['region']
                if not isinstance(rect, list) or len(rect) != 4:
                    raise ValueError('Expected [x,y,width,height]')
                values['region'] = tuple(number(v, 'coordinate', int(i >= 2)) for i, v in enumerate(rect))
        if kind.startswith('keyboard'):
            fields.add('keys')
            values['keys'] = keyboard_keys(raw.get('keys'))
        if kind in OPERATIONS:
            fields.add('operations')
            values['operations'] = choices(raw.get('operations'), 'operations', OPERATIONS[kind])
            if 'type' in values['operations'] and values['keys'] != ('*',):
                raise ValueError('Typing requires all keys')
        if kind in METERED:
            fields.update(('rate', 'total'))
            for name in ('rate', 'total'):
                values[name] = number(raw.get(name, 1), name, 0, LIMITS[name])
        if kind in WRITES:
            if 'hold' in values['operations']:
                fields.add('hold_ms')
                values['hold_ms'] = number(raw.get('hold_ms'), 'hold_ms', 1, 1000)
            fields.add('simultaneous')
            if type(raw.get('simultaneous', False)) is not bool:
                raise ValueError('Expected boolean simultaneous')
            values['simultaneous'] = raw.get('simultaneous', False)
        if set(raw) - fields:
            raise ValueError(f'Unexpected terms for {kind}: {sorted(set(raw) - fields)}')
        return cls(**values)

    @property
    def continuous(self):
        return self.kind in WRITES and (self.total != 1 or 'hold' in self.operations)

    @classmethod
    def unrestricted(cls, kind):
        return cls(kind, keys=('*',) if kind.startswith('keyboard') else (),
                   operations=tuple(sorted(OPERATIONS.get(kind, ()))),
                   hold_ms=1000 if kind in WRITES else 0, simultaneous=kind in WRITES)

    def rule_data(self):
        # A saved choice is by capability, never by a recycled PID, task ID or script digest.
        data = dict(kind=self.kind)
        if self.kind in INPUT and self.seconds:
            data['seconds'] = self.seconds
        if self.keys:
            data['keys'] = list(self.keys)
        if self.operations:
            data['operations'] = list(self.operations)
        if self.kind in METERED:
            data.update(rate=self.rate, total=self.total)
        if self.hold_ms:
            data['hold_ms'] = self.hold_ms
        if self.simultaneous:
            data['simultaneous'] = True
        return data

    def covers(self, t):
        return (self.kind == t.kind and (not t.simultaneous or self.simultaneous)
                and t.hold_ms <= self.hold_ms and set(t.operations) <= set(self.operations)
                and (self.keys == ('*',) or set(t.keys) <= set(self.keys)))

    def expands_limits(self, selected):
        return (selected.simultaneous and not self.simultaneous or any(
            getattr(self, field) and not 0 < getattr(selected, field) <= getattr(self, field)
            for field in LIMITS))

    def permits(self, selected, *, confirmed=False):
        if not isinstance(selected, Terms) or self.kind != selected.kind:
            return False
        if confirmed and self.kind in WRITES:
            # Only native approval may lift action budgets or change priority.
            return replace(self, rate=0, total=0, seconds=0, simultaneous=True).permits(selected)
        if self.keys != selected.keys:
            if not self.keys or keyboard_keys(list(selected.keys)) != selected.keys:
                return False
            if self.keys != ('*',) and not set(selected.keys) <= set(self.keys):
                return False
        if self.operations != selected.operations:
            if not selected.operations or not set(selected.operations) <= set(self.operations):
                return False
        if 'type' in selected.operations and selected.keys != ('*',):
            return False
        for field in ('rate', 'total', 'seconds', 'hold_ms'):
            if field == 'hold_ms' and 'hold' not in selected.operations and not selected.hold_ms:
                continue
            ceiling, value = getattr(self, field), getattr(selected, field)
            if value != ceiling:
                maximum = LIMITS.get(field, 0) if field == 'seconds' or self.kind in METERED else 0
                number(value, field, 1, ceiling or maximum)
        if type(selected.simultaneous) is not bool or selected.simultaneous and not self.simultaneous:
            return False
        return replace(selected, keys=self.keys, operations=self.operations,
                       rate=self.rate, total=self.total, seconds=self.seconds,
                       hold_ms=self.hold_ms, simultaneous=self.simultaneous) == self

    def scope(self):
        parts = []
        if self.keys:
            parts.append('ALL keys (including sensitive typing)' if self.keys == ('*',) else ', '.join(self.keys))
        if self.operations:
            parts.append(', '.join(self.operations))
        if self.window is not None:
            parts.append(f'window {self.window:#x} / PID {self.pid}' + (' while focused' if self.kind in INPUT else ''))
        elif self.monitor is not None:
            parts.append(f'monitor {self.monitor}' + (f' crop {self.region}' if self.region else ''))
        elif self.monitors is not None:
            parts.append('monitors ' + ', '.join(map(str, self.monitors)))
        elif self.kind in INPUT | {'capture', 'overlay'} and not self.detail:
            parts.append('desktop-wide')
        if self.detail:
            parts.append(self.detail)
        if self.worker_windows:
            parts.append('Show, hide and position worker windows: ' + ', '.join(self.worker_windows))
        return parts

    def describe(self, *, saved=False):
        parts = [NAMES[self.kind], *self.scope()]
        if self.hold_ms:
            parts.append(f'holds up to {self.hold_ms} ms')
        if self.kind in METERED:
            rate = f'{self.rate}/s' if self.rate else 'unlimited rate'
            total = f'{self.total} total' if self.total else 'unlimited uses'
            parts.append('once' if self.total == 1 else f'{rate}, {total}')
        if self.kind in WRITES:
            parts.append('alongside you' if self.simultaneous else 'yields to you + 1s')
        if saved and self.seconds:
            parts.append(f'{self.seconds}s per activation')
        parts.append('until revoked' if saved else f'{self.seconds}s or exit' if self.seconds else 'until exit')
        return ' · '.join(parts)


@dataclass(frozen=True)
class Request:
    authority: SessionAuthority
    id: str
    owner: str
    revision: int
    label: str
    terms: tuple[Terms, ...]


@dataclass(kw_only=True)
class Usage:
    count: int = 0
    recent: deque = field(default_factory=deque)
    reserved: int = 0

    def rate(self, now):
        while self.recent and self.recent[0] <= now - 1:
            self.recent.popleft()
        return len(self.recent)

    def add(self, now, amount):
        self.rate(now)
        self.count += amount
        self.recent.extend([now] * amount)


@dataclass
class Grant(Usage):
    id: str
    request: Request
    terms: Terms
    since: float
    enabled: bool
    automatic: bool = False
    restricted: bool = False
    blocked: Counter = field(default_factory=Counter)

    @property
    def paused_saved_control(self):
        return (self.automatic and not self.enabled and self.request.owner == AGENT
                and self.terms.kind in WRITES)

    def expired(self, now):
        return bool(self.terms.seconds and now >= self.since + self.terms.seconds)

    def info(self, now):
        t = self.terms
        return dict(id=self.id, owner=self.request.owner, kind=t.kind, terms=t.describe(),
                    enabled=self.enabled, automatic=self.automatic, total=self.count, last_second=self.rate(now),
                    remaining_s=max(0, round(self.since+t.seconds-now, 1)) if t.seconds else None,
                    blocked=dict(self.blocked))

    def deny(self, reason):
        self.blocked[reason] += 1
        raise PermissionError(reason)


class StaleGrantError(ValueError):
    """The selected grant has expired, been revoked or been replaced."""


class Permissions:
    def __init__(self, profile, python_mode=None, clock=time.monotonic):
        self.profile, self.python_mode, self.clock = profile, python_mode, clock
        self.authority = SessionAuthority(self)
        self.privacy = Privacy()
        self.workers_enabled = lambda: False
        self.retire_workers = lambda runs: None
        self.pending = {}
        self.grants = {}
        self.paused = False
        self.settings = None
        self.session_only = False
        self.mode = 'ask'
        self.rules = {}
        self.messaging = frozenset()
        self.refresh_links = lambda reset=False: None
        self.budgets = {}
        self.refresh_tasks = lambda: None
        self.excluded = set()
        self.unavailable = set()
        self.history = deque(maxlen=512)
        self.version = 0
        self.changed = lambda owner, kind, event: None
        self.decision = lambda request, event, **kwargs: None
        self.status_changed = lambda owner, revision, kind, event: None
        self.current = lambda request: request.owner == AGENT
        self.prepare = lambda terms: None
        self.admit = lambda grant: True
        self.discard_preparation = lambda: None
        self.cutoff = {}

    @property
    def available(self):
        if self.profile is ToolProfile.CHAT:
            return {'microphone'}
        if self.profile is ToolProfile.COMPANION:
            return {'microphone', 'task', 'overlay'}
        return set(NAMES) - (set() if self.python_mode else {'python'})

    def _check_authority(self, authority, rules=None):
        # Device preparation and withdrawal callbacks may run other native decisions.
        if self.authority is not authority or rules is not None and self.rules is not rules:
            raise StaleGrantError('Permissions changed during approval')

    @property
    def settings_key(self):
        return f'permissions/v1/{self.profile.value}/{self.python_mode or "off"}'

    def save_rules(self):
        if self.settings is not None and not self.session_only:
            data = dict(mode=self.mode, messaging=sorted(self.messaging), rules=[t.rule_data() for t in self.rules.values()],
                        used={k: self.budgets[k].count for k, t in self.rules.items() if t.total})
            self.settings.setValue(self.settings_key, json.dumps(data))

    def load_rules(self, settings):
        self.settings = settings
        raw = settings.value(self.settings_key)
        if not raw:
            return
        try:
            data = json.loads(raw)
            rules = [Terms.parse(t) for t in data['rules']]
            used = {k: number(v, 'used', 0) for k, v in data['used'].items()}
            if used.keys() != {t.kind for t in rules if t.total} or any(
                    t.total and used[t.kind] > t.total for t in rules):
                raise ValueError('Invalid quota usage')
            mode = data['mode']
            if mode == 'full' and 'messaging' not in data and 'task' in self.available:
                # Full before messaging consent covered only the original capabilities.
                if set(rules) != {Terms.unrestricted(k) for k in self.available}:
                    raise ValueError('Incomplete full access')
                mode = 'custom'
            messaging = data.get('messaging', [])
            if not isinstance(messaging, list):
                raise ValueError('Invalid messaging choices')
            self.configure(mode, rules, used=used, messaging=messaging)
        except (ValueError, KeyError, TypeError, AttributeError) as exc:
            raise ValueError(f'Cannot load saved permissions: {exc}') from exc

    def configure(self, mode, terms, *, used=None, messaging=None):
        """Apply native choices to the main agent, outstanding requests and current tasks."""
        rules = {t.kind: t for t in terms}
        available = frozenset(MESSAGING) if 'task' in self.available else frozenset()
        if messaging is None:
            messaging = available if mode == 'full' else ()
        choices = frozenset(messaging)
        if (mode not in ('ask', 'custom', 'full') or mode == 'ask' and (rules or choices)
                or not choices <= available or mode == 'full' and choices != available
                or not rules.keys() <= self.available or len(rules) != len(terms)
                or any(Terms.parse(t.rule_data()) != t for t in terms)):
            raise ValueError('Invalid saved permissions')
        if mode == 'full' and rules != {k: Terms.unrestricted(k) for k in self.available}:
            raise ValueError('Full access requires all available capabilities')
        authority, previous = self.authority, self.rules
        changed = {k for k in rules.keys() | self.rules.keys() if rules.get(k) != self.rules.get(k)}
        for (owner, kind), grant in list(self.grants.items()):
            if kind in changed or grant.automatic and not grant.terms.messaging <= choices:
                if kind == 'microphone' and kind not in self.rules:
                    # Saving access is neither a mute nor an unmute command.
                    continue
                self.revoke(owner, kind, 'Policy changed')
                self._check_authority(authority, previous)
        self.excluded = {key for key in self.excluded if key[1] not in changed}
        self.unavailable = {key for key in self.unavailable if key[1] not in changed}
        self.budgets = {k: Usage(count=(used or {}).get(k, 0)) if k in changed else self.budgets[k]
                        for k in rules}
        self.mode, self.rules, self.messaging = mode, rules, choices
        self.version += 1
        self.save_rules()
        self.refresh_links()
        self._check_authority(authority, rules)
        self.apply_rules()
        self._check_authority(authority, rules)
        if used is None:  # Reloading settings is not a new native decision.
            for kind in sorted(changed):
                self.status_changed(AGENT, 0, kind, 'Saved' if kind in rules else 'Removed')

    def apply_rules(self):
        if self.paused or not self.rules:
            return
        # Devices that record people stay off until requested, even after a restart.
        self.cover([t for k, t in self.rules.items() if k not in ('microphone', 'gaze', 'task')])
        requests = tuple(self.pending.values())
        try:
            for req in requests:
                if self.pending.get(req.owner) is req:
                    self.cover(req.terms, req.owner, req.revision, req.label)
            self.refresh_tasks()
        finally:
            # Later tasks can recover or lose a shared device, even if refresh fails.
            for req in requests:
                if self.pending.get(req.owner) is req:
                    grants, _ = self._coverage(req, native_watcher=False)
                    self._resolve_pending(req, {t for t in req.terms
                                                if t.kind in grants and self.active(grants[t.kind])})

    def restartable_controls(self):
        for kind in self.rules:
            if kind not in WRITES or self.state(AGENT, kind) in ('active', 'exhausted'):
                continue
            key = AGENT, kind
            grant = self.grants.get(key)
            if (grant and grant.automatic) or (not grant and key not in self.excluded):
                yield kind

    def start_saved_controls(self):
        """Native only. Resume main-agent writes without replacing narrowed grants or resetting usage."""
        if self.paused:
            raise PermissionError('Permissions paused')
        self.expire()
        started = []
        try:
            for kind in list(self.restartable_controls()):
                grant = self.grants.get((AGENT, kind))
                if grant:
                    try:
                        self.manage(grant, enabled=True, notify_start=False)
                    except (OSError, RuntimeError, ValueError):
                        if self.grants.get((AGENT, kind)) is not grant or grant.enabled:
                            raise
                        self._record(grant.request, 'Unavailable', grant)
                        continue
                else:
                    self.cover([self.rules[kind]])
                    grant = self.get(AGENT, kind)
                if grant:
                    started.append(grant)
        finally:
            # Preparing the second device may invalidate the first one.
            self._notify_started(AGENT, started)

    def _notify_started(self, owner, grants):
        started = {g.terms.kind: g for g in grants if self.active(g) and self.current(g.request)}
        pending = self.pending.get(owner)
        if pending and self.current(pending):
            covered, _ = self._coverage(pending, native_watcher=False)
            resolved = set()
            for term in pending.terms:
                grant = started.get(term.kind)
                if not grant or grant.request.revision != pending.revision:
                    continue
                # A tightened grant cannot auto-renew, but an explicit Start
                # still satisfies an exact offer without widening the binding.
                if grant.terms == term or covered.get(term.kind) is grant:
                    resolved.add(term)
                    del started[term.kind]
            self._resolve_pending(pending, resolved)
        for grant in started.values():
            self.decision(replace(grant.request, terms=(grant.terms,)), 'Started')

    def _resolve_pending(self, request, covered):
        # Preserve the native offer's order and identity unless its contents change.
        remaining = tuple(t for t in request.terms if t not in covered)
        if remaining == request.terms:
            return
        if remaining:
            self.pending[request.owner] = replace(request, terms=remaining)
            resolved = tuple(t for t in request.terms if t in covered)
            self.decision(replace(request, terms=resolved), 'Partially granted')
        else:
            del self.pending[request.owner]
            self._record(request, 'Granted')
            self.decision(request, 'Granted')
        self.version += 1

    def _coverage(self, req, native_watcher):
        if self.paused or not self.rules or not self.current(req):
            return {}, {}
        owner = req.owner
        covered = {}
        selected = {}
        for t in req.terms:
            key = owner, t.kind
            rule = self.rules.get(t.kind)
            existing = self.grants.get(key)
            if (t.worker_windows or not rule or not rule.covers(t) or not t.messaging <= self.messaging or key in self.excluded
                    or owner == AGENT and t.kind == 'task'
                    or owner != AGENT and t.kind in WRITES and self.python_mode != 'control' and not native_watcher
                    or rule.total and self.budgets[t.kind].count >= rule.total):
                continue
            if existing:
                if existing.terms.covers(t) and (existing.automatic or t.kind == 'microphone'):
                    covered[t.kind] = existing
                continue
            if owner == AGENT:
                selected[t.kind] = rule
            else:
                selected[t.kind] = replace(t, rate=self._cap(t.rate, rule.rate), total=self._cap(t.total, rule.total),
                                           seconds=self._cap(t.seconds, rule.seconds))
        return covered, selected

    def _check_pending(self, previous, requested, missing):
        if not previous:
            return
        if self.pending.get(previous.owner) is not previous:
            raise ValueError('Stale permission request')
        if not missing and {t.kind for t in previous.terms}.isdisjoint(t.kind for t in requested):
            return  # Unrelated saved access needs no change to the open offer.
        # A retry must include the complete offer. Some of it may be covered by
        # saved rules, but which devices are available is only known after preparation.
        if not set(missing) <= set(previous.terms) <= set(requested):
            raise ValueError('A request is already pending for this recipient')

    def cover(self, terms, owner=AGENT, revision=0, label='Main agent', *, native_watcher=False, pending=None):
        """Issue new revision-bound grants only for the parts covered by native rules."""
        rules = self.rules
        req = Request(self.authority, uuid.uuid4().hex, owner, revision, label, tuple(terms))
        covered, candidates = self._coverage(req, native_watcher)

        def missing(preparing=()):
            return tuple(t for t in req.terms if t.kind not in preparing
                         and (t.kind not in covered or not self.active(covered[t.kind])))

        self._check_pending(pending, req.terms, missing(candidates))
        checks = {}
        for kind, t in candidates.items():
            try:
                checks[kind] = self.prepare(t)
            except Exception:
                continue  # Unavailable devices still need a native decision.
        # A shared backend can invalidate both earlier preparations and existing grants.
        selected = {k for k, valid in checks.items() if valid is None or valid()}
        remaining = missing(selected)
        try:
            self._check_authority(req.authority, rules)
            self._check_pending(pending, req.terms, remaining)
        except ValueError:
            self.discard_preparation()
            raise
        if not candidates:
            return remaining
        try:
            activated = []
            for kind, t in candidates.items():
                if kind in selected and (grant := self._grant(req, t, automatic=True)):
                    covered[kind] = grant
                    activated.append(kind)
                elif not pending:
                    self._record(replace(req, terms=(t,)), 'Unavailable')
            if not activated:
                # No grant notification will reconcile a partially opened backend.
                self.discard_preparation()
            elif owner != AGENT and set(activated) <= WRITES:
                # Device-only changes leave the worker's observations valid.
                for kind in activated:
                    self.changed(owner, kind, 'Automatic')
            else:
                self.changed(owner, None, 'Automatic')
            # Native device activation can synchronously revoke a grant.
            self._check_authority(req.authority, rules)
            remaining = missing()
            self._check_pending(pending, req.terms, remaining)
        except Exception as exc:
            self.withdraw((g for g in covered.values() if g.request is req), 'Invalidated', error=exc)
            raise
        return remaining

    def withdraw(self, grants, reason, *, error=None):
        # Detach the entire failed batch before a listener can re-enter or fail again.
        withdrawn = []
        for grant in tuple(grants):
            key = grant.request.owner, grant.terms.kind
            if self.grants.get(key) is grant:
                del self.grants[key]
                if reason == 'Revoked' and key[1] in self.rules:
                    self.excluded.add(key)
                self._record(grant.request, reason, grant)
                withdrawn.append(key)
        failure = error
        for owner, kind in withdrawn:
            try:
                self.changed(owner, kind, reason)
            except Exception as cleanup:
                if failure is None:
                    failure = cleanup
                else:
                    failure.add_note(f'Failed to notify withdrawal of {kind}: {cleanup}')
        if failure is not None and error is None:
            raise failure

    @staticmethod
    def _cap(value, ceiling):
        return min(value, ceiling) if value and ceiling else value or ceiling

    def _record(self, request, event, grant=None):
        self.version += 1
        if event in ('Unavailable', 'Device unavailable', 'Monitoring lost'):
            for term in (grant.terms,) if grant else request.terms:
                self.unavailable.add((request.owner, term.kind))
        elif grant:
            self.unavailable.discard((request.owner, grant.terms.kind))
        if event in ('Paused', 'Restricted', 'Expired', 'Revoked', 'Invalidated', 'Consumed',
                     'Monitoring lost', 'Device unavailable', 'Unavailable', 'Policy changed'):
            for term in (grant.terms,) if grant else request.terms:
                self.status_changed(request.owner, request.revision, term.kind, event)
        if grant:
            self.cutoff[request.owner, grant.terms.kind] = time.monotonic_ns()
        self.history.append(dict(at=time.strftime('%H:%M:%S'), event=event, owner=request.owner,
                                 label=request.label, request=request.id,
                                 contracts=[grant.terms.describe()] if grant else [t.describe() for t in request.terms],
                                 usage=grant.info(self.clock()) if grant else None))

    def propose(self, terms, owner=AGENT, revision=0, label='Main agent', *, native_watcher=False, resume=False):
        if self.paused:
            raise PermissionError('Permissions paused')
        authority = self.authority
        self.expire()
        self._check_authority(authority)
        terms = tuple(terms)
        if not terms or len(terms) > len(NAMES) or len({t.kind for t in terms}) != len(terms):
            raise ValueError('Request each permission once')
        for t in terms:
            if t.kind not in self.available:
                raise ValueError('Permission unavailable in this profile')
            if owner == AGENT and t.kind == 'task':
                raise ValueError('Permission unavailable; tasks require a defined recipient')
            if owner != AGENT and t.kind in WRITES and self.python_mode != 'control' and not native_watcher:
                raise ValueError('Task control requires the control sandbox')
        previous = self.pending.get(owner)
        if previous and (previous.revision != revision or not self.current(previous)):
            raise ValueError('Stale permission request')
        if resume and previous:
            offered = {t.kind for t in previous.terms}
            additions = self.cover([t for t in terms if t.kind not in offered], owner, revision, label)
            if not additions:
                return previous
            # Keep the native editor's drafts, but reject decisions on the old form.
            return self._pend(replace(previous, terms=previous.terms + additions))
        if native_watcher:
            self._check_pending(previous, terms, terms)
        else:
            missing = self.cover(terms, owner, revision, label, pending=previous)
            if previous:
                self._resolve_pending(previous, set(terms) - set(missing))
            if not missing:
                return None
            terms = missing
        if previous:
            return self.pending[owner]
        return self._pend(Request(authority, uuid.uuid4().hex, owner, revision, label, terms))

    def _pend(self, request):
        self._check_authority(request.authority)
        if not self.current(request):
            raise ValueError('Stale permission request')
        self.pending[request.owner] = request
        self._record(request, 'Pending')
        self.changed(request.owner, None, 'Pending')
        return request

    def decide(self, request, selected, *, start=False, confirmed=()):
        if self.paused and selected:
            raise PermissionError('Permissions paused')
        if self.pending.get(request.owner) is not request or not self.current(request):
            raise ValueError('Request is no longer current')
        offered = {t.kind: t for t in request.terms}
        if len({t.kind for t in selected}) != len(selected) or not all(
                t.kind in offered and offered[t.kind].permits(t, confirmed=t in confirmed) for t in selected):
            raise ValueError('Not requested')
        version = self.version
        try:
            checks = [self.prepare(t) for t in selected if start or not t.continuous]
            if not all(valid is None or valid() for valid in checks):
                raise PermissionError('Device became unavailable during approval')
            if self.version != version or not self.current(request) or self.paused and selected:
                raise ValueError('Permissions changed during approval')
        except Exception:
            self.discard_preparation()
            raise
        del self.pending[request.owner]
        status = 'Rejected' if not selected else 'Granted' if len(selected) == len(request.terms) else 'Partially granted'
        self._record(request, status)
        rejected = offered.keys() - {t.kind for t in selected}
        issued = []
        try:
            for t in selected:
                issued.append(self._grant(request, t, start=start))
            self.changed(request.owner, None, status)
            if start and any(self.get(request.owner, g.terms.kind) is not g for g in issued):
                raise PermissionError('Could not start all selected permissions')
        except Exception as exc:
            self.withdraw(issued, 'Unavailable', error=exc)
            self.decision(request, 'Unavailable', rejected=rejected)
            raise
        if any(self.grants.get((request.owner, g.terms.kind)) is not g for g in issued):
            status = 'Unavailable'
        self.decision(request, status, rejected=rejected)

    def _grant(self, request, terms, *, automatic=False, start=False):
        key = request.owner, terms.kind
        enabled = automatic or start or not terms.continuous
        grant = Grant(uuid.uuid4().hex, request, terms, self.clock(), enabled, automatic)
        if automatic:
            # Admission can drain device events. Never displace a binding installed during that drain.
            rules = self.rules
            admitted = self.admit(grant)
            self._check_authority(request.authority, rules)
            if not admitted or key in self.grants or not self.current(request):
                return None
        else:
            self.revoke(*key, 'Replaced')
            self._check_authority(request.authority)
            if key in self.grants or not self.current(request):
                raise StaleGrantError('Permission recipient changed during approval')
        self.grants[key] = grant
        self._record(request, 'Automatic' if automatic else 'Allowed' if grant.enabled else 'Ready', grant)
        return grant

    def enable_microphone(self):
        """The native Unmute button consents to audio, never to the rest of a request."""
        authority = self.authority
        self.expire()
        self._check_authority(authority)
        pending = self.pending.get(AGENT)
        terms = next((t for t in pending.terms if t.kind == 'microphone'), None) if pending else None
        grant = self.grants.get((AGENT, 'microphone'))
        if grant:
            self.manage(grant, enabled=True)
        else:
            terms = terms or Terms('microphone')
            request = Request(authority, uuid.uuid4().hex, AGENT, 0, 'Main agent', (terms,))
            self._grant(request, terms)
            self.changed(AGENT, 'microphone', 'Allowed')
            if pending and self.pending.get(AGENT) is pending and self.get(AGENT, 'microphone'):
                self._resolve_pending(pending, {terms})
            if self.get(AGENT, 'microphone'):
                self.status_changed(AGENT, 0, 'microphone', 'Allowed')

    def enter_workspace(self):
        # Keep the global pause and explicit Revoke all, but never import or overwrite launch rules.
        self.session_only = True
        self.invalidate(clear_saved=False)
        self.privacy = Privacy()
        self.history.clear()
        self.cutoff.clear()

    def invalidate(self, owner=None, *, grant_reason='Invalidated', clear_saved=True):
        if owner is not None:
            if req := self.pending.pop(owner, None):
                self._record(req, 'Invalidated')
            for key in list(self.grants):
                if key[0] == owner:
                    self.revoke(*key, grant_reason)
            self.unavailable = {key for key in self.unavailable if key[0] != owner}
            return

        # Cancellation callbacks can synchronously finish other grants. Detach the
        # whole set before dropping its budgets or notifying the first listener.
        old, self.authority = self.authority, SessionAuthority(self)
        pending, self.pending = self.pending, {}
        revoked, self.grants = self.grants, {}
        self.mode = 'ask'
        self.rules.clear()
        self.messaging = frozenset()
        self.budgets.clear()
        self.excluded.clear()
        self.unavailable.clear()
        self.version += 1
        if clear_saved and self.settings is not None:
            self.settings.remove('permissions/v1')
        self.save_rules()
        # A listener can re-enter Qt or fail. No old authority is usable at this point.
        failures = []

        def notify(callback, *args, **kwargs):
            try:
                callback(*args, **kwargs)
            except Exception as exc:
                failures.append(exc)

        notify(self.refresh_links, reset=True)
        notify(self.retire_workers, old.end_runs())
        for req in pending.values():
            notify(self._record, req, 'Invalidated')
        for grant in revoked.values():
            notify(self._record, grant.request, 'Revoked', grant)
        for who, kind in revoked:
            notify(self.changed, who, kind, 'Revoked')
        if failures:
            for other in failures[1:]:
                failures[0].add_note(str(other))
            raise failures[0]

    def revoke_group(self, owner):
        self.excluded.update((owner, k) for k in self.rules)
        self.invalidate(owner, grant_reason='Revoked')

    def revoke(self, owner, kind, reason='Revoked'):
        if grant := self.grants.get((owner, kind)):
            self.withdraw([grant], reason)

    def expire(self):
        now = self.clock()
        for key, grant in list(self.grants.items()):
            # Keep paused saved controls dormant so an explicit restart can reuse
            # the narrowed binding and its usage, never the broader saved rule.
            if grant.expired(now) and not grant.paused_saved_control:
                self.revoke(*key, 'Expired')

    def manage(self, grant, *, enabled=None, rate=None, total=None, priority=False, terms=None, notify_start=True):
        self.expire()
        owner, t = grant.request.owner, grant.terms
        if self.paused and enabled and t.kind != 'microphone':
            raise PermissionError('Permissions paused')
        if self.grants.get((owner, t.kind)) is not grant:
            raise StaleGrantError('Stale grant')
        if enabled and self.consumed(grant):
            raise PermissionError('Permission exhausted; request new access')
        if terms is not None:
            if not t.permits(terms):
                raise ValueError('Cannot expand an existing grant')
            t = terms
        for field, value in (('rate', rate), ('total', total)):
            if value is not None:
                if t.kind not in METERED:
                    raise ValueError('This permission has no action limits')
                t = replace(t, **{field: number(value, field, 1, getattr(t, field) or LIMITS[field])})
        if priority:
            t = replace(t, simultaneous=False)
        if enabled:
            try:
                valid = self.prepare(t)
                if valid is not None and not valid():
                    raise PermissionError('Device became unavailable during Start')
                if self.grants.get((owner, t.kind)) is not grant or not self.current(grant.request):
                    raise StaleGrantError('Stale grant')
            except Exception:
                self.discard_preparation()
                raise
        if grant.automatic:
            # A revision-bound grant already differs from its saved rule before
            # any user edits. Only an actual tightening survives Pause / Start.
            grant.restricted |= t != grant.terms
            if grant.restricted or enabled is False:
                self.excluded.add((owner, t.kind))
            elif enabled:
                self.excluded.discard((owner, t.kind))
        grant.terms = t
        if enabled and grant.paused_saved_control:
            now = self.clock()
            if grant.expired(now):
                grant.since = now
        if enabled is not None:
            grant.enabled = enabled
        event = 'Restricted' if enabled is None else 'Started' if enabled else 'Paused'
        if t.total and grant.count >= t.total:
            # The last invocation may still be running. Only normal completion is Consumed.
            self.revoke(owner, t.kind, event)
        else:
            self._record(grant.request, event, grant)
            self.changed(owner, t.kind, event)
            if enabled and notify_start:
                self._notify_started(owner, [grant])

    def get(self, owner, kind):
        """Current binding, including the final use until its delivery is checked."""
        if self.paused and (owner, kind) != (AGENT, 'microphone'):
            return None
        g = self.grants.get((owner, kind))
        if g and g.enabled and not g.expired(self.clock()):
            return g

    def require(self, owner, kind):
        grant = self.get(owner, kind)
        if not grant:
            inactive = self.grants.get((owner, kind))
            if inactive and not inactive.enabled:
                inactive.deny('permission paused')
            raise PermissionError(f'{kind} permission required or paused for {owner}')
        return grant

    def limits(self, g):
        yield g.terms, g
        if g.automatic:
            kind = g.terms.kind
            yield self.rules[kind], self.budgets[kind]

    def capacity(self, g, field, now):
        """Remaining uses under both the recipient and shared limits, or None if unlimited."""
        return min((getattr(t, field) - u.reserved - (u.rate(now) if field == 'rate' else u.count)
                    for t, u in self.limits(g) if getattr(t, field)), default=None)

    def rate_ready(self, g, now):
        return max((u.recent[-t.rate] + 1 for t, u in self.limits(g)
                    if t.rate and u.rate(now) >= t.rate), default=now)

    def check(self, g, amount=1):
        if self.require(g.request.owner, g.terms.kind) is not g:
            raise PermissionError('Stale grant')
        now = self.clock()
        for field in ('total', 'rate'):
            available = self.capacity(g, field, now)
            if available is not None and amount > available:
                g.deny(field + ' limit')

    def charge(self, g, amount=1):
        self.check(g, amount)
        self.sent(g, amount)

    def reserve_capture(self, g):
        # A live frame can be in flight while another recipient requests the last use.
        if g.automatic:
            pool = self.budgets['capture']
            pool.reserved += 1
            return pool

    def settle_capture(self, g, pool, acquired):
        if pool is not None:
            pool.reserved -= 1
        if acquired:
            self.sent(g, pool=pool)

    def sent(self, g, amount=1, *, pool=None):
        now = self.clock()
        g.add(now, amount)
        kind = g.terms.kind
        if pool is None and g.automatic and self.grants.get((g.request.owner, kind)) is g:
            pool = self.budgets[kind]
        shared_exhausted = False
        if pool is not None:
            pool.add(now, amount)
            if pool is self.budgets.get(kind) and self.rules[kind].total:
                # A detached capture can still spend the last use for other recipients.
                shared_exhausted = pool.count >= self.rules[kind].total
                self.save_rules()
        if amount and (shared_exhausted or self.consumed(g)):
            self.version += 1

    def consumed(self, g):
        # Reservations and rate limits only block temporarily.
        return bool(g and self.grants.get((g.request.owner, g.terms.kind)) is g
                    and any(t.total and u.count >= t.total for t, u in self.limits(g)))

    def active(self, g):
        return self.get(g.request.owner, g.terms.kind) is g and not self.consumed(g)

    def finish(self, g):
        if self.consumed(g):
            self.revoke(g.request.owner, g.terms.kind, 'Consumed')

    def state(self, owner, kind):
        key = owner, kind
        grant = self.grants.get(key)
        if grant:
            if self.consumed(grant):
                return 'exhausted'
            if self.active(grant):
                return 'active'
            return 'unavailable' if key in self.unavailable else 'paused'
        rule = self.rules.get(kind)
        if rule and rule.total and self.budgets[kind].count >= rule.total:
            return 'exhausted'
        if key in self.excluded:
            return 'revoked'
        if key in self.unavailable:
            return 'unavailable'
        return 'saved' if rule else 'inactive'

    def health(self, owner):
        self.expire()
        now = self.clock()
        req = self.pending.get(owner)
        return dict(owner=owner, mode=self.mode, saved=[t.describe(saved=True) for t in self.rules.values()],
                    saved_status={k: self.state(owner, k) for k in self.rules},
                    messaging=sorted(self.messaging),
                    shared_remaining={k: t.total - self.budgets[k].count for k, t in self.rules.items() if t.total},
                    grants=[dict(g.info(now), enabled=self.active(g), exhausted=self.consumed(g))
                            for (who, _), g in self.grants.items() if who == owner],
                    pending=[t.describe() for t in req.terms] if req else [],
                    last_decision=next((e for e in reversed(self.history) if e['owner'] == owner), None))
