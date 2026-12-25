"""One trusted policy boundary for native commands and isolated worker intents."""

from functools import partial
import time

from desktop_control import CAPTURE_TOOLS, checked_screens, key_identity
from input_monitor import InputMonitor, KeyDelivery
from permissions import AGENT, INPUT, POLICY_EDITS, WRITES, Permissions, Terms, number


KEYBOARD = {'keys', 'type'}
MOUSE = {'move', 'move_delta', 'move_mouse_relative', 'mouse_down', 'mouse_up', 'click', 'scroll'}


class DesktopAccess:
    def __init__(self, bridge):
        self.bridge = bridge
        self.store = p = Permissions(bridge.profile, bridge.python_mode)
        self.monitor = InputMonitor(self.takeover, self.lost)
        self.holders = {}
        self.keys = {}
        self.timed_button = None
        self.scroll = None
        self.sandbox_timers = set()
        self.updated = lambda owner, kind, event: None
        p.prepare = self.prepare
        p.admit = self.admit
        p.discard_preparation = self.refresh_inputs
        p.changed = self.changed
        p.decision = self.decision
        p.status_changed = self.status_changed

    @property
    def desktop(self):
        return self.bridge.controller.desktop

    def prepare(self, t):
        if t.kind in INPUT:
            with self.monitor.connection(ensure_open=True) as display:
                if t.kind == 'keyboard_read' and t.window:
                    KeyDelivery.validate(display, t.window, t.pid)
            # Opening another input can drain a device change and close this connection.
            return lambda: self.monitor.display is display
        if t.kind == 'capture' and t.monitor is not None:
            if t.monitor >= len(checked_screens(self.desktop)):
                raise ValueError('Unknown monitor')
        if t.kind == 'gaze' and not getattr(self.desktop, 'gaze_enabled', False):
            raise ValueError('Gaze tracking is not configured')

    def admit(self, grant):
        if grant.terms.kind != 'keyboard_read' or not grant.terms.window:
            return True
        tasks = self.bridge.tasks
        task = tasks and tasks.tasks.get(grant.request.owner)
        if task and task.kind == 'live' and task.status == 'running' and task.visible and tasks.permitted(task):
            # Publishing an observation change cancels the worker's outstanding results.
            self.refresh_inputs(starting=grant)
            return grant.id in self.monitor.readers
        return True

    def lost(self, inputs=None):
        if inputs is None:
            inputs = (g for (_, kind), g in self.store.grants.items() if kind in INPUT)
        self.store.withdraw(inputs, 'Monitoring lost')

    def release(self, device, *, reason=None):
        b = self.bridge
        response = dict(ok=False, cancelled=True)
        if reason:
            response['error'] = reason
        self.holders.pop(device, None)
        if device == 'keyboard':
            b.finish_typing(response)
            self.desktop.key_hold.stop()
            self.keys.clear()
        else:
            self.scroll = None
            self.timed_button = None
            self.sandbox_timers.clear()
            b.finish_motion(response)
            b.buttons.stop()
            self.desktop.mouse_hold.stop()
            self.desktop.timed_scroller.stop()

    def takeover(self, device):
        g = self.holders.get(device)
        if g and not g.terms.simultaneous and self.busy(device):
            reason = 'physical takeover'
            g.blocked[reason] += 1
            self.release(device, reason=reason)

    def busy(self, device):
        if device == 'keyboard':
            return bool(self.keys or self.bridge.typing)
        return bool(self.bridge.buttons.held or self.bridge.motion or self.desktop.mouse_hold.timer.isActive()
                    or self.desktop.timed_scroller.timer.isActive())

    def changed(self, owner, kind, event):
        b, p = self.bridge, self.store
        if kind in WRITES:
            device = kind.split('_')[0]
            held = self.holders.get(device)
            if held and held.request.owner == owner:
                self.release(device)
        if owner == AGENT and kind:
            unmuting = kind == 'microphone' and event in ('Allowed', 'Started')
            if b.active_job and event != 'Consumed' and not unmuting:
                b.finish_job(b.active_job, dict(ok=False, cancelled=True))
            if kind == 'python' and event != 'Consumed':
                # Successful scripts may leave a turn-owned drag or a final timer tick.
                b.buttons.stop_sandbox()
                if 'click' in self.sandbox_timers:
                    self.desktop.mouse_hold.stop()
                    self.timed_button = None
                if 'scroll' in self.sandbox_timers:
                    self.desktop.timed_scroller.stop()
                    self.scroll = None
                self.sandbox_timers.clear()
            if kind == 'overlay':
                self.desktop.clear_overlays()
                self.desktop.clear_overlays(temporary=True)
        if owner.startswith('worker:') and kind == 'capture' and not p.get(owner, kind):
            for worker in b.workers.items.values():
                if worker.owner == owner and worker.run and worker.run.capture:
                    worker.stop('Capture revoked')
        if owner != AGENT and b.tasks:
            b.tasks.permissions_changed(owner, kind, event)
        self.refresh_inputs(replacing=event == 'Replaced')
        self.updated(owner, kind, event)

    def refresh_inputs(self, *, replacing=False, starting=None, restore_main=False):
        p, tasks = self.store, self.bridge.tasks
        if p.paused or starting is None and not any(k in INPUT and g.enabled for (_, k), g in p.grants.items()):
            if not replacing:
                self.monitor.close()
            return
        streams = tasks.live.streams if tasks and tasks.live else ()
        active, frozen = [], set()
        for (owner, kind), g in p.grants.items():
            if kind not in ('keyboard_read', 'mouse_read') or p.get(owner, kind) is not g:
                continue
            if owner == AGENT and self.bridge.focus and not restore_main:
                continue
            if owner == AGENT or owner in streams:
                active.append(g)
            elif tasks and not self.bridge.cancelled.is_set():
                task = tasks.tasks.get(owner)
                if task and task.status == 'failed' and task.visible and not task.waiting:
                    frozen.add(g.id)
        if starting is not None:
            active.append(starting)
        unavailable = self.monitor.subscribe(active, frozen=frozen)
        if unavailable:
            p.withdraw(unavailable, 'Unavailable')

    def event_queue(self, owner):
        b = self.bridge
        if (b.tasks and not self.store.paused and not b.stopped and not b.cancelled.is_set()
                and not b.focus and not b.tasks.local_only(owner)):
            return b.tasks.events

    def status_changed(self, owner, revision, kind, event):
        if queue := self.event_queue(owner):
            changes = queue.permission_changes.setdefault((owner, revision), {})
            # Keep the latest explicit edit even if the device expires before
            # delivery. Reconciliation supplies the current state separately.
            if event in POLICY_EDITS or changes.get(kind) not in POLICY_EDITS:
                changes[kind] = event

    def decision(self, request, event, *, rejected=()):
        if (queue := self.event_queue(request.owner)) and self.store.current(request):
            outcomes = {t.kind: 'rejected' if t.kind in rejected else self.store.state(request.owner, t.kind)
                        for t in request.terms}
            queue.decisions.append(dict(task=request.owner, event='permission_decision', request=request.id,
                                        contract_revision=request.revision, decision=event, permissions=outcomes,
                                        at=time.time()))

    def reconcile(self, decision):
        owner = decision['task']
        kinds = decision.get('permissions') or decision['changes']
        decision['current'] = {kind: self.store.state(owner, kind) for kind in kinds}
        pending = self.store.pending.get(owner)
        decision['pending'] = [t.kind for t in pending.terms] if pending else []

    def command(self, name, args):
        if not isinstance(args, dict):
            raise ValueError('Expected structured arguments')
        p = self.store
        owner = args.get('recipient', AGENT)
        if not isinstance(owner, str):
            raise ValueError('Expected recipient id')
        if owner != AGENT:
            tasks = self.bridge.tasks
            if not tasks or owner not in tasks.tasks or tasks.local_only(owner):
                raise PermissionError('Choose a current public task recipient')
        if name == 'permission_status':
            state = p.health(owner)
            state['held'] = self.held(owner)
            if owner != AGENT and self.bridge.tasks and owner in self.bridge.tasks.tasks:
                state['task'] = self.bridge.tasks.health(owner)
            return state
        if name == 'request_permissions':
            if set(args) - {'recipient', 'permissions'} or not isinstance(args.get('permissions'), list):
                raise ValueError('Specify permissions and optionally recipient')
            terms = [Terms.parse(t) for t in args['permissions']]
            previous = {g.id for (who, _), g in p.grants.items() if who == owner}
            if owner == AGENT:
                req = p.propose(terms)
            else:
                req = self.bridge.tasks.request_access(owner, terms)
            active = [g for (who, _), g in p.grants.items() if who == owner and p.active(g)]
            return dict(pending=req.id if req else None, recipient=owner,
                        contracts=[t.describe() for t in req.terms] if req else [],
                        active=[g.terms.describe() for g in active],
                        activated=[g.terms.kind for g in active if g.automatic and g.id not in previous])
        if name == 'restrict_permission':
            if set(args) - {'recipient', 'id', 'rate', 'total', 'priority'}:
                raise ValueError('May only lower limits or restore user priority')
            g = next((g for (who, _), g in p.grants.items() if who == owner and g.id == args.get('id')), None)
            if not g:
                raise ValueError('Unknown grant')
            p.manage(g, rate=args.get('rate'), total=args.get('total'), priority=args.get('priority') is True)
            return p.health(owner)
        raise ValueError('Invalid permission operation')

    def read(self, owner, device, submitted=None, *, on_delivery=None):
        g = self.store.require(owner, device + '_read')
        if submitted is not None:
            self.live(g, submitted)
        state = self.monitor.read(g, on_delivery=on_delivery)
        if on_delivery is None:
            self.store.charge(g)
        else:
            self.store.check(g)
            on_delivery.append(partial(self.store.sent, g))
        return state

    def held(self, owner):
        self.keys = {k: end for k, end in self.keys.items() if end > time.monotonic()}
        buttons = list(self.bridge.buttons.held)
        if self.timed_button and self.desktop.mouse_hold.timer.isActive():
            buttons.append(self.timed_button)
        return {device: list(self.keys) if device == 'keyboard' else buttons
                for device, g in self.holders.items() if g.request.owner == owner}

    def observation(self, kind, submitted):
        if submitted is None or submitted >= self.store.cutoff.get((AGENT, kind), 0):
            return self.store.get(AGENT, kind)

    def position(self, submitted):
        g = self.observation('mouse_read', submitted)
        if g and 'position' in g.terms.operations:
            epoch = self.monitor.pointer_epoch(g)
            if epoch is not None:
                return g, epoch

    def voice_snapshot(self):
        if self.bridge.focus or self.store.paused or not self.store.get(AGENT, 'microphone'):
            return dict(gaze=None, mouse=None)
        sampled = time.monotonic_ns()
        position = self.position(sampled)
        state = self.desktop.desktop_state()
        return dict(gaze=state['gaze'] if self.observation('gaze', sampled) else None,
                    mouse=state['mouse'] if position else None, _sampled_ns=sampled,
                    _pointer_epoch=position[1] if position else None)

    def filter_speech(self, events, submitted):
        for event in events:
            # Both the GUI sample and the requesting turn must postdate the grant.
            since = min(event.pop('_sampled_ns', 0), submitted or 0)
            epoch = event.pop('_pointer_epoch', None)
            if not self.observation('gaze', since):
                event['gaze'] = None
            if event.get('pointer') is not None:
                position = self.position(since)
                if position and position[1] == epoch:
                    self.store.charge(position[0])
                else:
                    event['pointer'] = None

    def filter(self, result, submitted=None, owner=AGENT, pointer_scope=None):
        if 'events' in result and 'instance_id' in result:
            if owner != AGENT or not self.store.get(AGENT, 'microphone'):
                result.update(events=[], muted=True, available=False)
            else:
                self.filter_speech(result['events'], submitted)
        if 'gaze' in result and (owner != AGENT or not self.observation('gaze', submitted)):
            result['gaze'] = None
        if 'mouse' in result or 'pointer' in result:
            # Task intents receive acknowledgments, not the main agent's observations.
            position = self.position(submitted) if owner == AGENT else None
            if not position or 'pointer' in result and position != pointer_scope:
                for name in ('mouse', 'pointer'):
                    if name in result:
                        result[name] = None
                if 'button' in result:
                    result.pop('monitor', None)
            elif submitted is not None and any(result.get(k) is not None for k in ('mouse', 'pointer')):
                self.store.charge(position[0])
        return result

    def live(self, g, submitted):
        key = g.request.owner, g.terms.kind
        if self.store.get(*key) is not g or submitted < self.store.cutoff[key]:
            g.deny('stale operation')
        if g.terms.kind == 'capture' and g.terms.monitor is not None:
            checked_screens(self.desktop)

    def priority(self, g, planned, posted=None):
        device = g.terms.kind.split('_')[0]
        self.monitor.sync()
        self.live(g, planned)
        if posted is None:
            posted = planned
        if not g.terms.simultaneous and self.monitor.yielding(device, posted / 1e9, planned / 1e9):
            g.deny('user priority')
        if not self.monitor.focused(g.terms, device == 'mouse'):
            g.deny('outside approved focus')

    def input(self, env, owner, cmd, r, submitted):
        device = 'keyboard' if cmd in KEYBOARD else 'mouse'
        g = self.store.require(owner, device + '_write')
        t = g.terms
        self.priority(g, submitted, env['posted'])
        held = self.holders.get(device)
        active = self.held(owner)
        if held and held is not g and self.busy(device):
            g.deny('input owned by another recipient')
        duration = r.get('duration', 0)
        amount = 1
        if cmd == 'keys':
            keys = r.get('keys')
            if not isinstance(keys, list) or not keys or not all(isinstance(k, str) for k in keys):
                raise ValueError('Specify keys')
            names = set(map(key_identity, keys))
            if None in names or t.keys != ('*',) and not names <= set(map(key_identity, t.keys)):
                g.deny('key outside allowlist')
            if r.get('action') == 'release':
                env['release_keys'] = names
                return
            if len(names | set(self.keys)) > 1 and 'chord' not in t.operations:
                g.deny('combination not approved')
            if names.intersection(active.get(device, [])):
                g.deny('key already held')
            amount = len(names)
            op = 'hold' if duration else 'tap'
            if duration:
                env['held_keys'] = names
        elif cmd == 'type':
            op = 'type'
            amount = 0  # Each scheduled chunk is checked and counted separately.
        elif cmd == 'click':
            op, amount = ('hold' if duration else 'click'), number(r.get('count', 1), 'count', 1, 3)
        elif cmd == 'mouse_down':
            op = 'hold'
        elif cmd == 'scroll':
            op = 'scroll'
        else:
            op = 'move'
            if t.window:
                g.deny('pointer movement requires desktop scope')
        if op not in t.operations:
            g.deny('operation not approved')
        if op == 'hold' and duration * 1000 > t.hold_ms:
            g.deny('hold limit')
        self.store.check(g, amount)
        self.holders[device] = g
        env.update(grant=g, amount=amount)
        if cmd == 'scroll':
            self.scroll = (g, submitted, env['posted'])

    def before(self, env):
        r = env['request']
        cmd = r.get('command')
        owner = env.get('owner', AGENT)  # Only native envelopes carry recipient identity.
        submitted = env.setdefault('posted', time.monotonic_ns())
        turn_start = r.get('turn_start', submitted)
        if type(turn_start) is not int or not 0 < turn_start <= submitted:
            raise ValueError('Invalid turn start')
        env['submitted'] = turn_start
        if cmd in (KEYBOARD | MOUSE) - {'mouse_up'}:
            self.input(env, owner, cmd, r, turn_start)
            return
        if cmd == 'mouse_up':
            held = self.holders.get('mouse')
            if held and held.request.owner != owner:
                raise PermissionError('Button belongs to another recipient')
            if held:
                self.live(held, turn_start)
        if cmd in CAPTURE_TOOLS or cmd == 'screenshot_window':
            g = self.store.require(owner, 'capture')
            t = g.terms
            if cmd == 'screenshot_window':
                target = r.get('arguments', {})
                if t.window and not target:
                    env['capture_target'] = t.window, t.pid
                elif isinstance(target, dict) and set(target) == {'window', 'pid'}:
                    window = number(target['window'], 'window', 1, 0xffffffff)
                    pid = number(target['pid'], 'pid')
                    if not (g.automatic or (t.window, t.pid) == (window, pid)):
                        g.deny('outside capture scope')
                    env['capture_target'] = window, pid
                else:
                    g.deny('request a specific window and PID')
            elif t.window or t.monitor is not None and (cmd != 'screenshot_monitor' or r.get('monitor') != t.monitor):
                g.deny('outside capture scope')
            if t.region and tuple(r.get(k) for k in ('x', 'y', 'width', 'height')) != t.region:
                g.deny('outside approved crop')
            # Capture can pump the GUI loop after sampling the cursor. Require the
            # same uninterrupted scope both before sampling and on delivery.
            pointer = env['pointer_scope'] = self.position(turn_start) if cmd in CAPTURE_TOOLS else None
            if cmd == 'screenshot_pointer' and not pointer:
                g.deny('pointer position required')
            gaze = self.store.require(owner, 'gaze') if cmd == 'screenshot_gaze' else None
            def recheck():
                self.live(g, turn_start)
                if gaze:
                    self.live(gaze, turn_start)
                if cmd == 'screenshot_pointer' and self.position(turn_start) != pointer:
                    g.deny('pointer scope changed')
            if gaze:
                self.live(gaze, turn_start)
            r['_check_access'] = recheck
        elif cmd == 'draw_overlay':
            g = self.store.require(owner, 'overlay')
            if (g.terms.monitor is not None and r.get('monitor') != g.terms.monitor or
                    g.terms.monitors is not None and r.get('monitor') not in g.terms.monitors):
                g.deny('outside approved monitor')
        elif cmd == 'run_python':
            g = self.store.require(owner, 'python')
        elif cmd == 'task_list' and (r.get('arguments') or {}).get('windows'):
            g = self.store.require(owner, 'windows')
        else:
            return
        self.live(g, turn_start)
        self.store.charge(g)
        env['grant'] = g

    def after(self, env, response):
        g = env.get('grant')
        if g and g.terms.kind == 'capture':
            # Clean capture pumps Qt. Focus invalidates the main turn, not the workspace.
            stale = (self.bridge.session != env['session'] if g.request.owner.startswith('worker:')
                     else self.bridge.generation != env['generation'])
            if stale or env['cancelled'].is_set() or env['expired'].is_set():
                response = dict(ok=False, cancelled=True)
        try:
            if response.get('ok'):
                self._delivered(env, g)
        finally:
            if g and not env.get('job'):
                if g.terms.kind not in WRITES or not self.busy(g.terms.kind.split('_')[0]):
                    self.store.finish(g)
        return self.filter(response, env.get('submitted'), env.get('owner', AGENT), env.get('pointer_scope'))

    def _delivered(self, env, g):
        for k in env.get('release_keys', ()):
            self.keys.pop(k, None)
        if not g:
            return
        r = env['request']
        if g.terms.kind == 'capture':
            r['_check_access']()
            return
        self.live(g, env['posted'])
        if 'amount' in env:
            self.sent(g, env['amount'])
            for k in env.get('held_keys', ()):
                self.keys[k] = time.monotonic() + r['duration']
        if r['command'] == 'mouse_down':
            self.bridge.buttons.timers[r['button']].start(g.terms.hold_ms)
        elif r['command'] in ('click', 'scroll'):
            if env.get('job'):
                self.sandbox_timers.add(r['command'])
            else:
                self.sandbox_timers.discard(r['command'])
            if r['command'] == 'click':
                self.timed_button = r['button'] if r.get('duration') else None

    def sent(self, g, amount):
        self.store.sent(g, amount)
        if g.request.owner != AGENT:
            usage = self.bridge.tasks.tasks[g.request.owner].usage
            usage[g.terms.kind] = usage.get(g.terms.kind, 0) + amount

    def tick(self):
        self.store.expire()
        self.held(AGENT)
        for device, g in list(self.holders.items()):
            # A focus query can synchronously release both devices on disconnect.
            if self.holders.get(device) is not g:
                continue
            if not self.busy(device):
                self.holders.pop(device)
                self.store.finish(g)
                continue
            try:
                focused = self.monitor.focused(g.terms, device == 'mouse')
            except Exception:
                focused = False
            if not focused and self.holders.get(device) is g:
                self.release(device)
