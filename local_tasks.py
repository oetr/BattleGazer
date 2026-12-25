"""Application-owned task state. All mutations run on the desktop thread."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field, replace
import json
import math
import time
import uuid

from desktop_control import CAPTURE_FIELDS, TASK_Z, ToolProfile, capture_options, validate_z_index
from screen_tools import TaskDetector, WATCHERS, validate_watcher
from live_spec import validate_live
from python_sandbox import validate_script
from session_authority import Privacy
from task_callbacks import HOOKS, validate_state
from task_messages import NATIVE_EVENTS, Route, address, encode, identifier, validate_send


VISUAL = ("clock", "countdown", "stopwatch", "drawing", "picture")
PLACEMENT = {"monitor", "anchor", "offset", "z_index"}
LIVE_CHANGE = {"monitor", "monitors", "output", "sources", "views", "code", "sync", "fps", "z_index", "inputs",
               "simulate", "interface", "worker_windows"}
LIST_SECTIONS = ('status', 'permissions', 'details', 'messages', 'links', 'assets')
ANCHORS = ("top_left", "top_right", "bottom_left", "bottom_right", "center", "pointer")
DELIVERY = ("local", "immediate", "batched")
MAX_EVENTS = 128
EVENT_TTL = 60


def integer(value, field, low, high):
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f"{field} must be an integer from {low} to {high}")


def label(value, field):
    if not address(value):
        raise ValueError(f"{field} must be 1..80 printable characters")


def validate_interface(value):
    if (not isinstance(value, dict) or set(value) - {'accepts', 'emits'} or len(encode(value)) > 4096
            or not isinstance(value.get('accepts', {}), dict) or not isinstance(value.get('emits', []), list)
            or not all(map(identifier, value.get('emits', [])))):
        raise ValueError('Expected interface with accepts object and emits list, up to 4096 bytes')
    for name, info in value.get('accepts', {}).items():
        if (not identifier(name) or not isinstance(info, dict) or set(info) - {'purpose', 'params', 'reply'}
                or not isinstance(info.get('params', {}), dict)
                or not all(identifier(k) and address(v) for k, v in info.get('params', {}).items())
                or not all(address(v) for k, v in info.items() if k != 'params')):
            raise ValueError('Describe each accepted type with optional purpose, params and reply')


def validate_spec(spec, profile, python_enabled=False):
    if not isinstance(spec, dict) or profile is ToolProfile.CHAT:
        raise ValueError("Tasks require an enabled profile and a spec object")
    kind = spec.get("kind")
    custom = kind == "custom_python" and python_enabled
    if kind not in VISUAL and not (profile is ToolProfile.DESKTOP and (kind in (*WATCHERS, "pointer_trail", "live") or custom)):
        raise ValueError("Unknown or disabled task kind")
    allowed = {"name", "kind", "delivery", "restore"}
    if kind in WATCHERS:
        allowed.update(validate_watcher(spec))
    else:
        allowed.add("z_index")
        validate_z_index(spec.get("z_index", TASK_Z))
    if kind == "live":
        allowed.update(validate_live(spec, python_enabled))
    if 'code' in spec and 'interface' in spec:
        allowed.add('interface')
        validate_interface(spec['interface'])
    if custom:
        allowed.update(("monitor", "code", "hook", "fps"))
        validate_script(spec.get("code"), 1)
        integer(spec.get("fps", 2), "fps", 1, 2)
        integer(spec.get("monitor", 0), "monitor", 0, 65535)
        if spec.get("hook") not in HOOKS:
            raise ValueError("Expected on_tick, on_frame, on_event or on_message")
        if spec["hook"] == "on_frame":
            validate_watcher({**spec, "kind": "region_watcher"})
            allowed.update(("region", *CAPTURE_FIELDS))
        if spec["hook"] == "on_event":
            allowed.add("source_id")
            label(spec.get("source_id"), "source_id")
    label(spec.get("name", kind), "name")
    if type(spec.get("restore", False)) is not bool or spec.get("delivery", "local") not in DELIVERY:
        raise ValueError("Expected boolean restore and local, immediate or batched delivery")
    if kind in VISUAL:
        allowed.update(PLACEMENT)
        integer(spec.get("monitor", 0), "monitor", 0, 65535)
        anchor = spec.get("anchor", "top_left")
        if anchor not in ANCHORS or anchor == "pointer" and profile is not ToolProfile.DESKTOP:
            raise ValueError("Unknown or disabled anchor")
        offset = spec.get("offset", [0, 0])
        if not isinstance(offset, list) or len(offset) != 2:
            raise ValueError("Expected [dx,dy] offset")
        for value in offset:
            integer(value, "offset", -32768, 32768)
    if kind == "countdown":
        allowed.add("duration_ms")
        integer(spec.get("duration_ms"), "duration_ms", 1, 365 * 86400000)
    if kind == "clock":
        allowed.add("format")
        label(spec.get("format", "%H:%M:%S"), "format")
    if kind in ("clock", "stopwatch", "countdown", "pointer_trail"):
        allowed.update(("color", "size"))
        label(spec.get("color", "white"), "color")
        integer(spec.get("size", 24), "size", 1, 128)
    if kind == "pointer_trail":
        allowed.add("delay_ms")
        integer(spec.get("delay_ms", 340), "delay_ms", 0, 3000)
    if kind == "drawing":
        allowed.add("elements")
        if not isinstance(spec.get("elements"), list) or not 1 <= len(spec["elements"]) <= 100:
            raise ValueError("Expected 1..100 drawing elements")
    if kind == "picture":
        allowed.add("image")
        label(spec.get("image"), "image")
    if set(spec) - allowed:
        raise ValueError(f"Unknown {kind} fields: {sorted(set(spec) - allowed)}")
    if len(json.dumps(spec, allow_nan=False)) > 65536:
        raise ValueError("Task definition is too large")


def validate_command(name, args, profile, python_enabled=False):
    if not isinstance(args, dict) or not profile.allows_action(name):
        raise ValueError("Invalid or disabled task command")
    if name == 'task_link':
        Route.parse(args)
        return
    if name == 'task_send':
        validate_send(args, agent=True)
        return
    if name == 'task_receive' and not args:
        return
    if name == 'task_list':
        include = args.get('include', [])
        if (set(args) - {'query', 'include', 'offset', 'limit', 'windows'} or not isinstance(include, list)
                or any(k not in LIST_SECTIONS for k in include)
                or 'windows' in args and (profile is not ToolProfile.DESKTOP or type(args['windows']) is not bool)):
            raise ValueError('Invalid task list fields')
        if 'query' in args:
            label(args['query'], 'query')
        integer(args.get('offset', 0), 'offset', 0, 2**53)
        integer(args.get('limit', 50), 'limit', 1, 100)
        return
    if name == "task_start" and set(args) in ({"spec"}, {"spec", "key"}):
        if "key" in args:
            label(args["key"], "key")
        validate_spec(args["spec"], profile, python_enabled)
        return
    if name == "task_update" and set(args) == {"id", "revision", "change"}:
        label(args["id"], "id")
        integer(args["revision"], "revision", 1, 2**53)
        change = args["change"]
        if isinstance(change, dict):
            if (profile is ToolProfile.DESKTOP and change.get("action") == "configure"
                    and set(change) - {"action"} and set(change) <= LIVE_CHANGE | {"action"}):
                return
            if set(change) == {"restore"} and type(change["restore"]) is bool:
                return
            if len(change) == 1 and change.get("action") in ("hide", "show", "pause", "resume", "remove"):
                return
            if (change.get("action", "move") == "move" and set(change) & PLACEMENT
                    and not set(change) - PLACEMENT - {"action"}):
                validate_spec({"kind": "clock", **{k: change[k] for k in PLACEMENT if k in change}}, profile)
                return
    raise ValueError("Invalid task command or arguments")


@dataclass
class Task:
    id: str
    spec: dict
    key: str | None
    since: float
    updated: float
    revision: int = 1
    status: str = "running"
    visible: bool = True
    elapsed: float = 0
    error: str = ""
    sequence: int = 0
    last_event: dict | None = None
    state: dict = field(default_factory=dict)
    next_tick: float = 0
    asset: object = None
    metrics: dict = field(default_factory=dict)
    detector: TaskDetector | None = None
    source_sequence: int = 0
    source_revision: int | None = None
    target: tuple | None = None
    approved_at: float | None = None
    probe_at: float = 0
    contract_revision: int = 1
    requirements: tuple = ()
    waiting: bool = False
    usage: dict = field(default_factory=dict)
    display_text: str | None = None
    event_hops: int = 0
    scope: object = None

    @property
    def kind(self):
        return self.spec["kind"]

    @property
    def z_index(self):
        return self.spec.get("z_index", TASK_Z)

    @property
    def capture(self):
        return capture_options(self.spec, "original")

    def seconds(self, now):
        return self.elapsed + (now - self.since if self.status == "running" and not self.waiting else 0)

    @property
    def display_status(self):
        return 'waiting' if self.waiting and self.status == 'running' else self.status

    @property
    def message_types(self):
        if 'code' in self.spec:
            return list(self.spec.get('interface', {}).get('accepts', {})) or ['script']
        operations = ['get_status', 'ping']
        if self.kind in ('stopwatch', 'countdown'):
            operations.append('reset')
        if self.kind == 'drawing' and any(e['type'] == 'text' for e in self.spec['elements']):
            operations.append('set_text')
        return operations

    def describe(self, now, *, native=False):
        spec = self.spec
        permissions = ["crop"] if self.detector else ["draw"]
        if self.kind == "live":
            if spec['sources']:
                permissions.append("capture")
            if "code" in spec:
                permissions.append("sandbox")
        if self.kind == "pointer_trail" or spec.get("anchor") == "pointer":
            permissions.append("pointer")
        delivery = spec.get("delivery", "local")
        if delivery != "local":
            permissions.append("wake")
        info = dict(id=self.id, revision=self.revision, name=spec.get("name", self.kind), kind=self.kind,
                    status=self.display_status, visible=self.visible, permissions=permissions, last_update=self.updated,
                    delivery=delivery, failed=bool(self.error), restore=spec.get("restore", False))
        if native:
            info.update(last_event=self.last_event, error=self.error)
        info.update({k: spec[k] for k in PLACEMENT if k in spec})
        if not self.detector:
            info["z_index"] = self.z_index
        if self.kind == "live":
            if 'monitors' in spec:
                info['monitors'] = spec['monitors']
            info.update(sources=spec["sources"], views=spec.get("views", []), output=spec.get("output"),
                        fps=spec.get("fps", "auto"), sync=spec.get("sync", False), metrics=self.metrics.copy())
        if "region" in spec:
            layers, color = self.capture
            info.update(region=spec["region"], layers=sorted(layers), color_mode=color)
        if self.detector and native:
            info.update(measurements=self.detector.measurements)
        if "press" in spec:
            info["requested_key"] = spec["press"]
            if self.approved_at is not None and now < self.approved_at + 30:
                permissions.append(f"one {spec['press']} tap")
        if self.kind == "custom_python":
            permissions.append("sandbox")
            if "region" in spec:
                permissions.append("crop")
            if "source_id" in spec:
                permissions.append("events")
                info["source_id"] = spec["source_id"]
        if self.kind == "countdown":
            info["remaining_ms"] = max(0, spec["duration_ms"] - int(self.seconds(now) * 1000))
        if self.kind == "stopwatch":
            info["elapsed_ms"] = int(self.seconds(now) * 1000)
        if self.waiting:
            info['permissions'] = ['waiting for permission']
        return info


class EventQueue:
    def __init__(self, scope=None):
        self.scope = scope
        self.pending = deque()
        # Native decisions must survive ordinary event coalescing, TTL and overflow.
        self.decisions = []
        self.permission_changes = {}
        self.dropped = 0

    def cancel(self, identifier, *, keep_contract=None):
        self.pending = deque(item for item in self.pending if item[2]["task"] != identifier)
        self.decisions = [d for d in self.decisions if d['task'] != identifier
                          or d['contract_revision'] == keep_contract]
        for key in list(self.permission_changes):
            if key[0] == identifier and key[1] != keep_contract:
                del self.permission_changes[key]

    def push(self, now, delivery, event):
        if delivery == "local":
            return
        if len(self.pending) == MAX_EVENTS:
            self.pending.popleft()
            self.dropped += 1
        self.pending.append((now, delivery, event))

    def take(self, now, *, permissions_only=False, active=False, reconcile=None):
        # A policy edit or expiry should inform an active plan, not wake an idle model.
        decisions = list(self.decisions)
        if active:
            for (owner, revision), changes in self.permission_changes.items():
                decisions.append(dict(task=owner, contract_revision=revision, event='permission_status', changes=changes))
        if reconcile:
            for decision in decisions:
                reconcile(decision)
        self.decisions = []
        if active:
            self.permission_changes.clear()
        if permissions_only:
            return {'events': decisions, 'dropped': 0}
        while self.pending and now - self.pending[0][0] >= EVENT_TTL:
            self.pending.popleft()
            self.dropped += 1
        batch = [entry for entry in self.pending if entry[1] == "batched"]
        ready = len(batch) >= 10 or batch and now - batch[0][0] >= 5
        merged = {}
        for _, delivery, event in self.pending:
            if delivery == "batched" and not ready:
                continue
            key = event["task"], event["event"]
            prior = merged.get(key, {})
            merged[key] = dict(event, count=prior.get("count", 0) + 1,
                               first=prior.get("first", event["at"]), last=event["at"])
        self.pending = deque() if ready else deque(batch)
        dropped, self.dropped = self.dropped, 0
        return {"events": [*decisions, *merged.values()], "dropped": dropped}


class TaskManager:
    def __init__(self, profile, *, clock=time.monotonic, wall=time.time, python_enabled=False):
        self.profile = profile
        self.python_enabled = python_enabled
        self.clock = clock
        self.wall = wall
        self.tasks = {}
        self.privacy = Privacy()
        self._events = EventQueue(self.privacy.scope)
        self.keys = {}
        self.retired_keys = deque(maxlen=128)

    @property
    def events(self):
        if self._events.scope is not self.privacy.scope:
            self._events = EventQueue(self.privacy.scope)
        return self._events

    def local_only(self, owner):
        # A task can retain arbitrary globals, detector history and other tasks' mail.
        # Only a fresh runtime, not a revision or a new grant, starts a new lifetime.
        task = self.tasks.get(owner)
        return task is not None and task.scope is not None and (
            self.privacy.private or task.scope is not self.privacy.scope)

    def prepare(self, task):
        validate_spec(task.spec, self.profile, self.python_enabled)
        if "press" in task.spec and any("press" in t.spec and t.id != task.id for t in self.tasks.values()):
            raise ValueError("Only one watcher may request input at a time")
        if task.kind == "custom_python" and task.spec["hook"] == "on_event":
            source = self.tasks.get(task.spec["source_id"])
            if source is None or source.kind == "custom_python":
                raise ValueError("Choose a built-in task as the event source")
            if not self.privacy.private and self.local_only(source.id) and not self.local_only(task.id):
                raise ValueError('Focus task events are local only')
            task.source_sequence = source.sequence
            task.source_revision = source.contract_revision
        if task.kind in WATCHERS and task.detector is None:
            task.detector = TaskDetector(task.spec)

    def changed(self, old, new):
        if old is not None:
            self.events.cancel(old.id, keep_contract=new.contract_revision if new else None)
            if new is None:
                del self.tasks[old.id]
                if old.key is not None:
                    del self.keys[old.key]
                    self.retired_keys.append(old.key)
        if new is not None:
            if old is None:
                new.scope = self.privacy.scope
            self.tasks[new.id] = new

    def start(self, spec, key=None):
        if key is not None:
            label(key, "key")
            if key in self.retired_keys:
                raise ValueError("Start key already used; choose a fresh key")
            if key in self.keys:
                identifier, original = self.keys[key]
                if spec != original:
                    raise ValueError("Start key already used; choose a fresh key")
                return self.tasks[identifier]
        task = Task(uuid.uuid4().hex, spec, key, self.clock(), self.wall())
        self.prepare(task)
        if key is not None:
            self.keys[key] = (task.id, spec)
        self.changed(None, task)
        return task

    def at_revision(self, identifier, revision):
        old = self.tasks.get(identifier)
        if old is None or type(revision) is not int or revision != old.revision:
            raise ValueError("Unknown task or stale revision; check task_list")
        return old

    def update(self, identifier, revision, change):
        old = self.at_revision(identifier, revision)
        if not isinstance(change, dict) or not change:
            raise ValueError("Expected a non-empty change")
        action = change.get("action", "move")
        if action == "remove" and len(change) == 1:
            self.changed(old, None)
            return None
        now = self.clock()
        task = replace(old, revision=revision + 1, updated=self.wall(), next_tick=0,
                       target=None, approved_at=None, probe_at=0)
        if set(change) == {"restore"} and type(change["restore"]) is bool:
            task.spec = {**old.spec, **change}
        elif (old.kind == "live" and action in ("configure", "move")
              and set(change) - {"action"} and set(change) <= LIVE_CHANGE | {"action"}):
            task.spec = old.spec.copy()
            if 'monitors' in change:
                task.spec.pop('monitor', None)
                task.spec.pop('output', None)
            elif 'monitor' in change:
                task.spec.pop('monitors', None)
            task.spec.update((k, v) for k, v in change.items() if k != 'action')
            if set(change) - {"action", "z_index"}:
                task.asset, task.metrics = None, {}
            self.prepare(task)
        elif action == "move" and not old.detector and set(change) - {"action"} == {"z_index"}:
            validate_z_index(change["z_index"])
            task.spec = {**old.spec, "z_index": change["z_index"]}
        elif action == "move" and old.kind in VISUAL and set(change) & PLACEMENT and not set(change) - PLACEMENT - {"action"}:
            task.spec = {**old.spec, **{k: change[k] for k in PLACEMENT if k in change}}
            self.prepare(task)
        elif len(change) == 1 and action in ("hide", "show") and not old.detector:
            task.visible = action == "show"
        elif len(change) == 1 and action in ("pause", "suspend") and old.status == "running":
            task.elapsed = old.seconds(now)
            task.status = "paused" if action == "pause" else "suspended"
        elif len(change) == 1 and action == "resume" and old.status in ("paused", "suspended", "failed"):
            self.prepare(task)
            task.since, task.status, task.error = now, "running", ""
        else:
            raise ValueError("Invalid change for this task or status")
        # A paused image is intentionally frozen. A restarted stream must publish fresh pixels.
        if task.kind == "live" and (action in ("suspend", "resume") or
                                    action == "hide" and task.status == "running"):
            task.asset, task.metrics = None, {}
        self.changed(old, task)
        return task

    def summary(self, task):
        item = dict(id=task.id, revision=task.revision, kind=task.kind, name=task.spec.get('name', task.kind))
        if self.local_only(task.id):
            item['local_only'] = True
        return item

    def list_tasks(self, args):
        query = args.get('query', '').casefold()
        include = args.get('include', LIST_SECTIONS)
        offset, limit = args.get('offset', 0), args.get('limit', 50)
        matches = [t for t in self.tasks.values() if not query or query in t.id or query in t.kind
                   or query in t.spec.get('name', '').casefold()]
        items = []
        now = self.clock()
        for task in matches[offset:offset + limit]:
            item = self.summary(task)
            items.append(item)
            if item.get('local_only'):
                continue
            if 'details' in include:
                item.update(task.describe(now))
                item.pop('permissions')
            elif 'status' in include:
                item.update(status=task.display_status, visible=task.visible, failed=bool(task.error))
                if task.metrics:
                    item['metrics'] = task.metrics.copy()
            if 'messages' in include:
                item['message_types'] = task.message_types
                if task.kind in NATIVE_EVENTS:
                    item['event_types'] = list(NATIVE_EVENTS[task.kind])
                if 'interface' in task.spec:
                    item['untrusted_interface'] = task.spec['interface']
        result = dict(tasks=items, total=len(matches), dropped=self.events.dropped)
        if offset + limit < len(matches):
            result['next_offset'] = offset + limit
        return result

    def execute(self, name, args):
        validate_command(name, args, self.profile, self.python_enabled)
        if name == "task_list":
            return self.list_tasks(args)
        if name == "task_start":
            task = self.start(**args)
        elif name == 'task_update':
            if self.local_only(args['id']) and args['change'].get('action') in ('pause', 'resume'):
                raise ValueError('Pause or resume Focus tasks in Tasks')
            task = self.update(args["id"], args["revision"], args["change"])
            if task is None:
                return dict(id=args["id"], removed=True)
        else:
            raise ValueError('Messaging requires the desktop task runtime')
        return self.summary(task) if self.local_only(task.id) else task.describe(self.clock())

    def suspend(self):
        self._events = EventQueue(self.privacy.scope)
        for task in list(self.tasks.values()):
            if task.status == "running":
                self.update(task.id, task.revision, {"action": "suspend"})

    def snapshot(self):
        # Live countdowns resume from elapsed time, excluding time while the app was closed.
        now = self.clock()
        return [dict(id=t.id, spec=t.spec, key=t.key, revision=t.revision, status=t.status,
                     elapsed=t.seconds(now), visible=t.visible, sequence=t.sequence,
                     state=t.detector.snapshot() if t.detector else t.state)
                for t in self.tasks.values() if t.spec.get("restore")]

    def restore(self, record):
        spec = record["spec"]
        if not isinstance(spec, dict) or spec.get("restore") is not True:
            raise ValueError("Invalid restore request")
        identifier = uuid.UUID(record["id"]).hex
        key = record["key"]
        if key is not None:
            label(key, "key")
        if identifier in self.tasks or key in self.keys or key in self.retired_keys:
            raise ValueError("Duplicate restored task")
        integer(record["revision"], "revision", 1, 2**53 - 1)
        integer(record["sequence"], "sequence", 0, 2**53 - 1)
        elapsed = record["elapsed"]
        if not math.isfinite(elapsed) or elapsed < 0 or type(record["visible"]) is not bool:
            raise ValueError("Invalid elapsed time or visibility")
        status = record["status"]
        if status not in ("running", "paused", "finished"):
            status = "suspended"
        task = Task(identifier, spec, key, self.clock(), self.wall(), revision=record["revision"] + 1,
                    status=status, elapsed=elapsed, visible=record["visible"], sequence=record["sequence"])
        if task.kind == "custom_python":
            validate_state(record["state"])
            task.state = record["state"]
        self.prepare(task)
        if task.detector:
            task.detector.restore(record["state"], elapsed)
        if key is not None:
            self.keys[key] = (identifier, spec)
        self.changed(None, task)

    def emit(self, task, event, **measurements):
        task.updated = self.wall()
        task.sequence += 1
        task.last_event = dict(task=task.id, revision=task.revision, sequence=task.sequence,
                               event=event, at=task.updated, **measurements)
        if not self.local_only(task.id):
            self.events.push(self.clock(), task.spec.get("delivery", "local"), task.last_event)

    def tick(self, task, now):
        if task.kind == "countdown" and task.seconds(now) >= task.spec["duration_ms"] / 1000:
            task.elapsed = task.spec["duration_ms"] / 1000
            task.status = "finished"
            self.emit(task, "expired")

    def fail(self, task, exc):
        if self.tasks.get(task.id) is task:
            task.elapsed = task.seconds(self.clock())
            task.status, task.error = "failed", str(exc)[:256]
            self.emit(task, "failed")

    def advance(self):
        now = self.clock()
        for task in sorted(self.tasks.values(), key=lambda t: t.next_tick):
            if self.tasks.get(task.id) is task and task.status == "running" and not task.waiting and task.next_tick <= now:
                try:
                    self.tick(task, now)
                except Exception as exc:
                    self.fail(task, exc)
