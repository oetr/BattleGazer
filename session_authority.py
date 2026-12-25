"""Non-persistent authority. Only the current Permissions root can issue live runs."""

from contextlib import contextmanager
from dataclasses import dataclass, field
from enum import Enum, auto
import time


class Phase(Enum):
    PUBLIC = auto()
    ENTERING = auto()
    FOCUS = auto()
    LEAVING = auto()


class Privacy:
    """Independent of grants: revoking permissions must never end Focus."""

    def __init__(self):
        self.phase = Phase.PUBLIC
        self.scope = object()
        self.public_since_ns = 0

    @property
    def private(self):
        return self.phase is not Phase.PUBLIC

    @property
    def changing(self):
        return self.phase in (Phase.ENTERING, Phase.LEAVING)

    @contextmanager
    def transition(self, entering):
        if self.changing:
            raise RuntimeError('Focus transition in progress')
        if entering:
            self.phase = Phase.ENTERING
            self.scope = object()
        else:
            self.phase = Phase.LEAVING
        try:
            yield
            if not entering:
                self.scope = object()
                self.public_since_ns = time.monotonic_ns()
                self.phase = Phase.PUBLIC
        finally:
            if self.changing:
                self.phase = Phase.FOCUS


@dataclass(frozen=True, eq=False)
class Delegation:
    backends: frozenset[str]
    feeds: frozenset[str]

    def check(self, spec):
        if 'capture' in spec:
            raise PermissionError('Worker capture requires individual native review')
        if spec['backend'] not in self.backends or not self.feeds.issuperset(spec['feeds']):
            raise PermissionError('Backend or feeds outside worker delegation')

    def describe(self):
        return dict(backends=sorted(self.backends), feeds=sorted(self.feeds))


class SessionAuthority:
    def __init__(self, store):
        self.store = store
        self.delegation = None
        self.runs = {}

    @property
    def enabled(self):
        return (self.store.authority is self and not self.store.paused
                and self.store.workers_enabled())

    def delegate(self, backends, feeds):
        if not self.enabled or self.delegation is not None:
            raise ValueError('Worker delegation unavailable')
        self.delegation = Delegation(frozenset(backends), frozenset(feeds))
        self.store.version += 1

    def require_delegation(self, spec=None):
        grant = self.delegation
        if not self.enabled or grant is None:
            raise PermissionError('Enable delegation in Workspaces → Workers')
        if spec is not None:
            grant.check(spec)
        return grant

    def end_runs(self, *, delegated_only=False):
        if delegated_only:
            self.delegation = None
        ended = [r for r in self.runs.values() if not delegated_only or r.delegation is not None]
        for run in ended:
            del self.runs[run.owner]
        self.store.version += 1
        return ended

    def start(self, owner, spec, delegation=None):
        if not self.enabled or owner in self.runs:
            raise PermissionError('Worker approval changed during start')
        if delegation is not None and self.require_delegation(spec) is not delegation:
            raise PermissionError('Worker delegation changed during start')
        capture = self.store.require(owner, 'capture') if 'capture' in spec else None
        run = WorkerRun(self, owner, delegation, spec['backend'], spec['model'], frozenset(spec['feeds']), capture)
        self.runs[owner] = run
        self.store.version += 1
        return run


@dataclass(frozen=True, eq=False)
class WorkerRun:
    root: SessionAuthority
    owner: str
    delegation: Delegation | None
    backend: str
    model: str
    feeds: frozenset[str]
    capture: object
    since_ns: int = field(default_factory=time.monotonic_ns)

    @property
    def live(self):
        root = self.root
        return (root.enabled and root.runs.get(self.owner) is self
                and (self.delegation is None or self.delegation is root.delegation)
                and (self.capture is None or root.store.get(self.owner, 'capture') is self.capture))

    def require(self):
        if not self.live:
            raise PermissionError('Worker approval expired')

    def close(self):
        if self.root.runs.get(self.owner) is self:
            del self.root.runs[self.owner]
            self.root.store.version += 1
