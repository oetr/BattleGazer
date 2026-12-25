"""Derive task contracts from validated definitions, not descriptions supplied by workers."""

from dataclasses import replace
import hashlib
import json
import math
import time
from threading import Event

from desktop_control import capture_options
from permissions import AGENT, WRITES, Terms
from task_messages import MAX_BYTES, MAX_PENDING, NATIVE_EVENTS, TTL, Deferred, MessageBus, Route, encode, reserved_address


def security_spec(spec):
    cosmetic = {'offset', 'output', 'z_index', 'restore', 'anchor'}
    return {k: v for k, v in spec.items() if k not in cosmetic}, spec.get('anchor') == 'pointer'


def source_scope(s):
    source = (f"window {s['window']:#x} / PID {s['pid']}" if 'window' in s else f"monitor {s['monitor']}")
    layers, color = capture_options(s, 'original')
    return f"{source} · {s.get('region', 'whole')} · {', '.join(sorted(layers))} · {color}"


def contracts(task):
    s = task.spec
    delivery = s.get('delivery', 'local')
    destination = 'local events unless separately linked' if delivery == 'local' else f'events and measurements to main agent: {delivery}'
    description = f'{task.kind} · {destination}'
    messaging = set() if delivery == 'local' else {'to_agent', 'wake'}
    if 'source_id' in s:
        messaging.add('between_tasks')
        description += f" · consumes events from {s['source_id']} · source contract {task.source_revision}"
    if s.get('simulate'):
        description += ' · simulated input only'
    if 'press' in s:
        description += f" · on match: tap {s['press']} in the focused target if permitted"
    yield Terms('task', detail=description, messaging=frozenset(messaging))
    follows = s.get('anchor') == 'pointer' or task.kind == 'pointer_trail'
    if 'monitors' in s:
        selection = s['monitors']
        yield Terms('overlay', monitors=None if selection == 'all' else tuple(selection))
    elif not task.detector:
        yield Terms('overlay', monitor=None if follows else s.get('monitor', 0))
    if follows:
        yield Terms('mouse_read', operations=('position',))
    sources = s.get('sources', [s] if 'region' in s else [])
    if sources:
        yield Terms('capture', detail='; '.join(map(source_scope, sources)))
    if 'code' in s:
        digest = hashlib.sha256(s['code'].encode()).hexdigest()[:12]
        windows = tuple(s.get('worker_windows', ()))
        detail = f"{s.get('hook', 'on_frame')} · script {digest}"
        if windows:
            detail += f" · destination monitors: {s.get('monitors', [s.get('monitor')])}"
        yield Terms('python', detail=detail, worker_windows=windows)
    for raw in s.get('inputs', []):
        term = Terms.parse(raw)
        if not (s.get('simulate') and term.kind in WRITES):
            yield term


class TaskAccess:
    def new_bus(self):
        return MessageBus(self.clock, self.mail_ready, authority=self.permissions.authority, local_only=self.local_only)

    def init_messaging(self):
        self.bus = self.new_bus()
        self.links = {}
        self.routes = {}
        self.deferred = []
        self.automatic_links = set()
        self.excluded_pairs = set()

    def bind_permissions(self):
        bridge = self.desktop.control_bridge
        self.permissions = bridge.permissions
        self.privacy = self.permissions.privacy
        for task in self.tasks.values():
            if task.scope is None:  # Staged definitions have never run.
                task.scope = self.privacy.scope
        self.init_messaging()
        self.permissions.refresh_links = self.refresh_links
        self.permissions.current = self.current_request
        self.permissions.refresh_tasks = self.apply_saved_access
        bridge.tasks = self

    def check_endpoints(self, route):
        bridge = self.desktop.control_bridge
        if self.permissions.paused or bridge.stopped or bridge.cancelled.is_set():
            raise ValueError('Messaging is stopped')
        for owner in (route.sender, route.recipient):
            if owner == AGENT:
                continue
            task = self.tasks.get(owner)
            if (not task or task.display_status != 'running' or not self.permitted(task)
                    or task.kind == 'live' and not task.visible):
                raise ValueError('Message links require running, authorized tasks')

    def link_covered(self, route):
        # A revocation prevents new automatic links, not existing approvals for the same pair.
        if route not in self.automatic_links and (route.sender, route.recipient) in self.excluded_pairs:
            return False
        choices = self.permissions.messaging
        direction = ('to_tasks' if route.sender == AGENT else
                     'to_agent' if route.recipient == AGENT else 'between_tasks')
        return (direction in choices and (not route.channel or 'channels' in choices)
                and (route.delivery not in ('immediate', 'batched') or 'wake' in choices))

    def refresh_links(self, reset=False):
        if reset:
            self.drop_links()
            self.excluded_pairs.clear()
            return
        for route, active in list(self.links.items()):
            if not self.link_covered(route):
                if route in self.automatic_links:
                    self.unlink(route)
            elif not active:
                try:
                    self.decide_link(route, True, automatic=True)
                except ValueError:
                    self.unlink(route)

    def resolve(self, name, sender=None, dispatch=None):
        if name == AGENT or name in self.tasks:
            return name
        if reserved_address(name):
            raise ValueError('Unknown task ID; check task_list')
        if target := self.bus.alias_target(sender, name, dispatch):
            return target
        matches = [t.id for t in self.tasks.values() if t.spec.get('name', t.kind).casefold() == name.casefold()]
        if len(matches) > 1:
            raise ValueError('Ambiguous task name; use an ID: ' + ', '.join(matches))
        if not matches:
            raise ValueError('Unknown task; check task_list')
        return matches[0]

    def request_link(self, args):
        sender = self.resolve(args['sender'])
        route = Route.parse(dict(args, sender=sender, recipient=self.resolve(args['recipient'], sender)))
        if self.local_only(sender) or self.local_only(route.recipient):
            raise ValueError('Focus task links are local only')
        if route.event and route.event not in NATIVE_EVENTS.get(self.tasks[sender].kind, ()):
            raise ValueError('Choose an event from the sending task’s event_types')
        route = self.ensure_route(route)
        return dict(active=self.links[route], pending=not self.links[route])

    def ensure_route(self, route, *, implicit=False):
        key = route.sender, route.recipient, route.channel
        other = self.routes.get(key)
        if implicit and other:
            return other
        self.check_endpoints(route)
        if other:
            if vars(other) != vars(route):
                raise ValueError('Revoke the existing link in Tasks first')
            return other
        self.bus.reserve_alias(route)
        self.routes[key] = route
        self.links[route] = False
        if self.link_covered(route):
            self.decide_link(route, True, automatic=True)
        return route

    def send_agent(self, args):
        if self.privacy.private:
            raise ValueError('Main agent unavailable in Focus')
        target = self.resolve(args['id'], AGENT) if 'id' in args else None
        if target == AGENT or self.local_only(target):
            raise ValueError('Choose a public task recipient')
        item = dict(args, id=target) if target else args
        key = item.get('key')
        self.expire_deferred()
        if key:
            for other in self.deferred:
                if key == other.key:
                    if other.body != encode(item, sort_keys=True):
                        raise ValueError('Message key already used; choose a fresh key')
                    return dict(pending=True, status='pending', queued=0, recipient=target, duplicate=True,
                                expires_in_s=other.at + TTL - self.clock())
        if not target:
            return self.bus.send(AGENT, item)
        if key and self.bus.has_retry(key):
            return dict(self.bus.send(AGENT, item), recipient=target)
        routes = (self.ensure_route(Route(AGENT, target), implicit=True),)
        if item.get('wait_for_reply'):
            routes += (self.ensure_route(Route(target, AGENT, delivery='inbox'), implicit=True),)
        if all(self.links[r] for r in routes):
            return dict(self.bus.send(AGENT, item), recipient=target)
        body = encode(item, sort_keys=True)
        if len(self.deferred) >= MAX_PENDING or sum(len(d.body) for d in self.deferred) + len(body) > MAX_BYTES:
            raise ValueError('Too many messages awaiting approval')
        self.deferred.append(Deferred(self.privacy.scope, routes, self.clock(), key, body))
        return dict(pending=True, status='pending', queued=0, recipient=target, expires_in_s=TTL)

    def expire_deferred(self):
        if self.deferred:
            now = self.clock()
            self.deferred = [d for d in self.deferred if d.scope is self.privacy.scope and now - d.at < TTL]

    def flush_deferred(self, route):
        self.expire_deferred()
        for operation in self.deferred.copy():
            if route not in operation.routes or not all(self.links.get(r) for r in operation.routes):
                continue
            self.deferred.remove(operation)
            try:
                for required in operation.routes:
                    self.check_endpoints(required)
                if operation.scope is self.privacy.scope:
                    self.bus.send(AGENT, json.loads(operation.body))
            except ValueError:
                self.bus.boxes[operation.routes[0].recipient].counts['blocked'] += 1

    def decide_link(self, route, allow, *, automatic=False):
        if route not in self.links:
            raise ValueError('Message link no longer current')
        if allow:
            self.check_endpoints(route)
            self.bus.connect(route)
            self.links[route] = True
            if automatic:
                self.automatic_links.add(route)
            self.flush_deferred(route)
        else:
            self.excluded_pairs.add((route.sender, route.recipient))
            self.unlink(route)

    def unlink(self, route):
        self.deferred = [d for d in self.deferred if route not in d.routes]
        del self.routes[route.sender, route.recipient, route.channel]
        self.bus.disconnect(route)
        self.automatic_links.discard(route)
        del self.links[route]

    def drop_links(self, owner=None):
        for route in list(self.links):
            if owner is None or owner in (route.sender, route.recipient):
                self.unlink(route)
        if owner is None:
            self.bus = self.new_bus()

    def apply_saved_access(self):
        for task in self.tasks.values():
            self.cover_task(task)

    def _implicit_terms(self, task):
        request = self.permissions.pending.get(task.id)
        if not request or request.revision != task.contract_revision:
            return task.requirements
        # A retry must not substitute the task maximum for a narrower open offer.
        offered = {t.kind: t for t in request.terms}
        return tuple(offered.get(t.kind, t) for t in task.requirements)

    def cover_task(self, task):
        if self.permissions.rules and task.requirements:
            self.permissions.cover(self._implicit_terms(task), task.id, task.contract_revision,
                                   task.spec.get('name', task.kind))

    def current_request(self, request):
        if request.owner.startswith('worker:'):
            return any(w.owner == request.owner for w in self.desktop.control_bridge.workers.items.values())
        task = self.tasks.get(request.owner)
        return request.owner == AGENT or bool(task and task.contract_revision == request.revision)

    def health(self, owner):
        task = self.tasks[owner]
        return dict(status=task.display_status, revision=task.revision,
                    contract_revision=task.contract_revision, metrics=task.metrics.copy(), failed=bool(task.error),
                    updated=task.updated, usage=task.usage.copy(), required=[t.describe() for t in task.requirements])

    def request_access(self, owner, terms, *, resume=False):
        task = self.tasks[owner]
        if 'source_id' in task.spec and task.source_revision is None:
            raise ValueError('Callback source was removed')
        if not terms:
            self.permissions.expire()
            requested = [t for t in self._implicit_terms(task)
                         if (g := self.permissions.grants.get((owner, t.kind))) is None or self.permissions.consumed(g)]
            if not requested:
                return None
        else:
            needed = {t.kind: t for t in task.requirements}
            requested = []
            for term in terms:
                ceiling = needed.get(term.kind)
                if not ceiling:
                    raise ValueError('Change the task definition before requesting different capabilities')
                if term != ceiling:
                    if term.kind not in ('task', 'capture', 'overlay', 'python') or term.window or term.monitor is not None:
                        raise ValueError('Request the exact task input terms')
                    term = replace(ceiling, seconds=term.seconds, rate=term.rate, total=term.total)
                requested.append(term)
        return self.permissions.propose(requested, owner, task.contract_revision, task.spec.get('name', task.kind),
                                        resume=resume)

    def permitted(self, task):
        if not task.requirements:
            return False
        if 'source_id' in task.spec:
            source = self.tasks.get(task.spec['source_id'])
            if (not source or source.status in ('paused', 'suspended')
                    or task.source_revision != source.contract_revision or not self.permitted(source)):
                return False
        for t in task.requirements:
            if t.kind in WRITES or task.kind == 'live' and t.kind.endswith('_read'):
                continue  # Scripts receive empty observations and blocked intents without these.
            grant = self.permissions.get(task.id, t.kind)
            if not grant or grant.request.revision != task.contract_revision:
                return False
        return True

    def reserve(self, task, *kinds, check_only=()):
        if task.waiting or not self.permitted(task):
            return False
        grants = [self.permissions.require(task.id, k) for k in kinds + check_only]
        try:
            for g in grants:
                self.permissions.check(g)
        except PermissionError:
            self.permissions.finish(g)
            return False
        for g in grants:
            if g.terms.kind in kinds:
                self.permissions.sent(g)
        return True

    def release_task(self, task):
        access = self.desktop.control_bridge.access
        for device, g in list(access.holders.items()):
            if g.request.owner == task.id:
                access.release(device)

    def read_mail(self, owner, on_delivery=None, *, waking=False):
        box = self.bus.boxes.get(owner)
        if not box or not box.pending:
            return []
        self.permissions.expire()
        return self.bus.read(owner, on_delivery=on_delivery, waking=waking)

    def send_outbox(self, task, items, *, dispatch=None, hops=0):
        if not items:
            return
        self.permissions.expire()
        bridge = self.desktop.control_bridge
        if (bridge.stopped or bridge.cancelled.is_set() or self.tasks.get(task.id) is not task
                or not self.permitted(task)):
            return
        counts = self.bus.boxes[task.id].counts
        for item in items:
            try:
                if 'id' in item and item['id'] not in self.tasks and item['id'] != AGENT:
                    item = dict(item, id=self.resolve(item['id'], task.id, dispatch))
                result = self.bus.send(task.id, item, hops=hops, dispatch=dispatch)
            except ValueError:
                # A full inbox or unavailable link must not stop animation or reveal other recipients.
                counts['blocked'] += 1
            else:
                counts['sent'] += result['queued']
                counts['blocked'] += result['rejected']

    def observations(self, task, on_delivery):
        result = dict(simulate=task.spec.get('simulate', False))
        for device in ('keyboard', 'mouse'):
            if self.permissions.get(task.id, device + '_read'):
                try:
                    result[device] = self.desktop.control_bridge.access.read(task.id, device, on_delivery=on_delivery)
                except PermissionError:
                    pass
        if messages := self.read_mail(task.id, on_delivery):
            result['messages'] = messages
        return result

    def deliver(self, stream):
        b, task = self.desktop.control_bridge, stream.task
        usage = task.usage
        windows = [value for op, value in stream.intents if op == 'window']
        if windows and not task.spec.get('simulate'):
            if stream.cancelled or b.stopped or b.cancelled.is_set() or not self.permitted(task):
                return
            grant = self.permissions.require(task.id, 'python')
            if not b.workspace or grant.automatic or not grant.terms.worker_windows:
                raise PermissionError('Worker layout needs explicit approval in a desktop workspace')
            b.workers.arrange(windows, grant.terms.worker_windows, stream.outputs)

        def send(command, amount=1, **fields):
            if task.spec.get('simulate'):
                usage['simulated'] = usage.get('simulated', 0) + amount
                return True
            if (stream.cancelled or b.stopped or b.cancelled.is_set() or not self.permitted(task)
                    or time.monotonic_ns() - stream.submitted > 250_000_000):
                reason = 'stale frame'
            else:
                env = dict(owner=task.id, posted=stream.submitted, done=Event(), expired=Event(),
                           request=dict(command=command, **fields), generation=b.generation, cancelled=b.cancelled)
                b.execute(env)
                result = env.get('response', {})
                if result.get('ok') or b.typing is env:
                    return True
                reason = result.get('error', 'cancelled')
            usage['blocked'] = usage.get('blocked', 0) + 1
            usage['last_block'] = reason[:128] if reason in (
                'stale frame', 'cancelled', 'user priority', 'outside approved focus', 'key outside allowlist',
                'operation not approved', 'rate limit', 'total limit', 'hold limit', 'permission paused',
                'stale operation', 'combination not approved', 'input owned by another recipient') else 'input unavailable'
            return False

        for op, value in stream.intents:
            if op == 'window' and task.spec.get('simulate'):
                usage['simulated'] = usage.get('simulated', 0) + 1
            elif op in ('set_keys', 'set_buttons'):
                previous = stream.requested[op]
                added = [v for v in dict.fromkeys(value) if v not in previous]
                removed = [v for v in previous if v not in value]
                kind = 'keyboard_write' if op == 'set_keys' else 'mouse_write'
                if stream.submitted >= self.permissions.cutoff.get((task.id, kind), 0):
                    stream.requested[op] = value
                if op == 'set_keys':
                    if removed:
                        send('keys', 0, keys=removed, action='release')
                    if added:
                        g = self.permissions.get(task.id, 'keyboard_write')
                        duration = (g.terms.hold_ms if g else 1000) / 1000
                        send('keys', len(added), keys=added, action='hold', duration=duration)
                else:
                    for button in removed:
                        send('mouse_up', 0, button=button)
                    for button in added:
                        send('mouse_down', button=button)
            elif op == 'tap':
                send('keys', len(value), keys=value)
            elif op == 'click':
                send('click', button=value)
            elif op == 'type':
                send('type', len(value), text=value)
            elif op in ('move', 'scroll'):
                send('move_delta' if op == 'move' else 'scroll', dx=value[0], dy=value[1], duration=0)

    def consumers(self, source):
        return (t for t in self.tasks.values() if t.spec.get('source_id') == source.id)

    def permissions_changed(self, owner, kind, event):
        task = self.tasks.get(owner)
        if not task or event == 'Pending' or event == 'Rejected':
            return
        if event == 'Consumed':
            # Like final events, outgoing mail was authorized before the last use settled.
            # A waiting task cannot accept new mail or produce another outbox.
            if not self.permitted(task):
                for route in list(self.links):
                    if route.recipient == owner:
                        self.unlink(route)
        elif event not in ('Granted', 'Partially granted', 'Started', 'Automatic', 'Allowed'):
            self.drop_links(owner)
        if task.detector and kind == 'keyboard_write':
            task.approved_at = None
            return
        if kind in WRITES and task.kind == 'live':
            # Writes are checked on dispatch. No observation was withdrawn from the worker.
            stream = self.live.streams.get(owner)
            if stream:
                stream.requested['set_keys' if kind == 'keyboard_write' else 'set_buttons'] = []
            return
        self.refresh_authority(task, event)
        self.refresh_consumers(task)

    def refresh_consumers(self, source):
        for consumer in self.consumers(source):
            self.drop_links(consumer.id)
            # Callback state, drawings and undelivered results belong to the old observation lifetime.
            consumer.state = {}
            consumer.asset = consumer.last_event = None
            self.refresh_authority(consumer, 'Source changed')

    def refresh_authority(self, task, event):
        owner = task.id
        source = self.tasks.get(task.spec.get('source_id'))
        if source:
            task.source_sequence = source.sequence
        self.release_task(task)
        if event != 'Consumed':
            self.events.cancel(owner, keep_contract=task.contract_revision)
        if owner in self.inflight:
            self.inflight[owner][1].cancelled.set()
        was_waiting = task.waiting
        if not self.permitted(task):
            task.elapsed = task.seconds(self.clock())
            task.waiting = True
            task.approved_at = task.last_event = None
        elif was_waiting:
            task.waiting = False
            task.since = self.clock()
            task.next_tick = math.inf if task.kind == 'live' else 0
        if task.kind == 'live':
            task.asset = None
            self.live.changed(task, task)
        self.refresh(task)

    def update_authority(self, old, new):
        if new:
            new.requirements = tuple(contracts(new))
        if old:
            self.release_task(old)
            if not new or security_spec(old.spec) != security_spec(new.spec):
                self.drop_links(old.id)
                if new:
                    new.contract_revision = new.revision
                    new.usage = {}
                    new.last_event = None
                self.permissions.invalidate(old.id)
                for consumer in self.consumers(old):
                    self.drop_links(consumer.id)
                    self.permissions.invalidate(consumer.id)
                    consumer.contract_revision += 1
                    consumer.source_revision = new.contract_revision if new else None
                    consumer.requirements = tuple(contracts(consumer)) if new else ()
                    consumer.usage = {}
                    self.refresh_authority(consumer, 'Source changed')
            elif old.approved_at is not None:
                self.permissions.revoke(old.id, 'keyboard_write', 'Invalidated')
        if new:
            if not old:
                new.contract_revision = new.revision
            new.waiting = not self.permitted(new)

    @staticmethod
    def watcher_tap(task, target):
        return Terms.parse(dict(kind='keyboard_write', window=target[0], pid=target[1], keys=[task.spec['press']],
                                operations=['tap'], seconds=30))

    def arm_saved_tap(self, task):
        p = self.permissions
        rule = p.rules.get('keyboard_write')
        if (not rule or task.approved_at is not None or self.tasks.get(task.id) is not task
                or task.status != 'running' or not self.permitted(task)):
            return
        grant = p.grants.get((task.id, 'keyboard_write'))
        if grant and (not grant.automatic or grant.request.revision != task.contract_revision or not p.active(grant)):
            return
        target = self.eligible_target(task)
        if not target:
            return
        # Pin the target before capture, just as for one-off consent in Tasks.
        tap = replace(self.watcher_tap(task, target), simultaneous=rule.simultaneous)
        if grant:
            # Start may reuse a narrower grant, never a different window or PID.
            if not tap.permits(grant.terms):
                return
        elif p.cover([tap], task.id, task.contract_revision, task.spec.get('name', task.kind), native_watcher=True):
            return
        task.target, task.approved_at = target, self.clock()

    def approve(self, identifier, revision, target):
        task = self.tasks.get(identifier)
        if (not task or not self.permitted(task) or task.revision != revision or task.target != target or not target
                or task.status != 'running' or self.desktop.control_bridge.cancelled.is_set()):
            return
        t = self.watcher_tap(task, target)
        try:
            r = self.permissions.propose([t], identifier, task.contract_revision, task.spec.get('name', task.kind),
                                         native_watcher=True)
            self.permissions.decide(r, [t])
            task.approved_at = self.clock()
        except (ValueError, RuntimeError, OSError) as exc:
            task.error = str(exc)[:160]

    def approved_tap(self, task, target, deadline):
        g = self.permissions.require(task.id, 'keyboard_write')
        try:
            if (g.terms.window, g.terms.pid) != target[:2] or g.terms.keys != (task.spec['press'],):
                g.deny('stale target')
            self.desktop.control_bridge.access.priority(g, time.monotonic_ns())
            self.permissions.check(g)
            self.desktop.task_tap(task.spec, target, min(deadline, g.since + g.terms.seconds))
            self.permissions.sent(g)
        finally:
            self.permissions.revoke(task.id, 'keyboard_write', 'Consumed')
