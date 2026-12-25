"""Native-owned worker sessions with scoped, text-only desktop agent access."""

from collections import deque
from itertools import chain
import json
import time
import uuid

from PySide6.QtCore import QRect

from conversation_window import ConversationHistory, create_conversation_window
from desktop_control import ToolProfile, checked_screens
from live_spec import worker_name
from permissions import AGENT, Terms, number
from worker_endpoints import ModelConnection, WorkerLinks, capture_image
from workspace_audio import SystemFeed


FEEDS = ('mic', 'system')
BACKENDS = ('local', 'codex', 'deepseek')
REQUEST_TIMEOUT = 60
PAGE_CHARS = 2048


def text_page(text, offset):
    offset = number(offset, 'offset', 0)
    end = offset + PAGE_CHARS
    return text[offset:end], end if end < len(text) else None


def worker_spec(raw):
    if not isinstance(raw, dict) or set(raw) - {
            'name', 'prompt', 'backend', 'model', 'feeds', 'drafts', 'interval_ms', 'capture'}:
        raise ValueError('Unexpected worker settings')
    name, prompt = worker_name(raw.get('name')), raw.get('prompt')
    if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > 16000:
        raise ValueError('Specify a role prompt of up to 16,000 characters')
    backend, model = raw.get('backend', 'local'), raw.get('model', '')
    if backend not in BACKENDS or not isinstance(model, str) or len(model) > 160 or not model.isprintable():
        raise ValueError('Invalid backend or model')
    feeds = raw.get('feeds', ['mic'])
    if (not isinstance(feeds, list) or not all(f in FEEDS for f in feeds)
            or len(set(feeds)) != len(feeds) or type(raw.get('drafts', True)) is not bool):
        raise ValueError('Choose mic, system, both or no feeds and a boolean drafts setting')
    spec = dict(name=name, prompt=prompt, backend=backend, model=model, feeds=feeds.copy(),
                drafts=raw.get('drafts', True), interval_ms=number(raw.get('interval_ms', 2000), 'interval_ms', 250, 60000))
    if 'capture' in raw:
        capture = raw['capture']
        if not isinstance(capture, dict) or set(capture) not in ({'monitor', 'region'}, {'window', 'pid'}):
            raise ValueError('Capture requires a monitor and crop or a window and PID')
        Terms.parse(dict(kind='capture', **capture))
        spec['capture'] = json.loads(json.dumps(capture))
    return spec


class WorkerMemory:
    """Only settled public turns and the public briefing can seed a new scope."""

    def __init__(self, scope, public=None):
        self.scope = scope
        self.brief = public.brief if public else ''
        self.context = public.context.copy() if public else deque(maxlen=128)
        self.drafts = {}
        self.interrupted = deque(maxlen=16)
        self.pending = self.pending_final = False


class Worker:
    def __init__(self, spec, *, clock=time.monotonic):
        self.spec = worker_spec(spec)
        self.owner = 'worker:' + uuid.uuid4().hex
        self.clock = clock
        self.history = ConversationHistory()
        self.window = None
        self.model = None
        self.run = None
        self.mail = None
        self.dispatch = None
        self.last_stop = None
        self.error = ''
        self.request_scope = None
        self.reset_context()
        self.received = self.published = self.started = None
        self.probing = self.probed = False
        self.next_request = 0
        self.obsolete = False
        self.inflight = {}

    def reset_context(self, run=None):
        # A linked reply may contain inputs not listed in this worker's own spec.
        # Keep the native scrollback, but never reuse model data across approvals.
        self.authority = run.root if run else None
        self.approval = run.delegation if run else None
        self.privacy = self.authority.store.privacy if self.authority else None
        self._public = self._memory = WorkerMemory(None)
        self._replies = deque(maxlen=32)

    @property
    def memory(self):
        if self.privacy and self._memory.scope is not self.privacy.scope:
            self._memory = WorkerMemory(self.privacy.scope, self._public)
            if not self.privacy.private:
                self._public = self._memory
        return self._memory

    @property
    def active(self):
        return self.run is not None and self.run.live

    @property
    def delegated(self):
        return self.active and self.run.delegation is not None

    @property
    def queued(self):
        return self.active and (self.memory.pending or bool(self.mail and self.mail.pending()))

    @property
    def status(self):
        if self.error:
            return self.error
        if not self.active:
            return 'Stopped'
        if self.probing:
            return 'Testing model'
        if self.started is not None:
            return 'Generating'
        if self.queued:
            return 'Queued'
        return 'Waiting for speech' if self.spec['feeds'] else 'Waiting for assignment'

    def health(self):
        now = self.clock()

        def age(t):
            return None if t is None else round((now - t) * 1000)

        return dict(name=self.spec['name'], status=self.status, feeds=self.spec['feeds'],
                    backend=self.spec['backend'], model=self.spec['model'], delegated=self.delegated,
                    last_stop=self.last_stop,
                    received_ms_ago=age(self.received), output_ms_ago=age(self.published))

    def stop(self, error='', *, reason='Stopped by user'):
        if self.run or error:
            self.last_stop = dict(reason=error or reason, time=int(time.time()))
        if self.run:
            self.run.close()
            self.run = None
        if self.mail:
            self.mail.close()
            self.mail = None
            self.dispatch = None
        memory = self.memory
        memory.pending = memory.pending_final = False
        self.probing = self.probed = False
        self.started = self.request_scope = None
        self.error = error
        memory.drafts.clear()
        memory.interrupted.clear()
        self.inflight.clear()
        if self.model:
            model, self.model = self.model, None
            model.close()

    def start(self, run, *, mail=None):
        run.require()
        if (run.owner != self.owner or self.run or (run.delegation is not None) != (mail is not None)
                or mail is not None and mail.run is not run):
            raise PermissionError('Invalid worker run')
        self.run = run
        if self.authority is not run.root or self.approval is not run.delegation:
            self.reset_context(run)
        self.mail = mail
        self.next_request = 0

    def publish(self, text, role='assistant'):
        event = self.history.apply(dict(type='message', role=role, text=text, id=uuid.uuid4().hex))
        if self.window is not None:
            self.window.publish(event)

    def read_reply(self, reply=None, offset=0):
        # Public pages outlive Stop, not the delegation or the definition that produced them.
        if self.approval is None or self.authority.require_delegation() is not self.approval:
            raise PermissionError('Read replies only from workers started under this delegation')
        if self.privacy.private:
            raise PermissionError('Replies unavailable in Focus')
        if not self._replies and reply is None:
            return dict(status=self.status, reply=None)
        for i in range(len(self._replies) - 1, -1, -1):
            identifier, text = self._replies[i]
            if reply is None or identifier == reply:
                page, more = text_page(text, offset)
                return dict(reply=identifier, text=page, next_offset=more,
                            previous=self._replies[i - 1][0] if i else None)
        raise ValueError('Unknown or expired worker reply')

    def briefing(self, text):
        self.run.require()
        self.memory.brief = text
        self.obsolete = True
        self.publish(text, 'user')

    def receive(self, source, event):
        if not self.active or source not in self.run.feeds:
            return
        key = (source, event['id'])
        memory = self.memory
        status, text = event['status'], event['text']
        if self.request_scope is memory.scope and key in self.inflight and not text.startswith(self.inflight[key]):
            self.obsolete = True
        if status == 'draft':
            if not self.spec['drafts'] or memory.drafts.get(key) == text:
                return
            memory.drafts[key] = text
        else:
            memory.drafts.pop(key, None)
            if status != 'final':
                return
            memory.context.append(dict(role='user', content=f'{source}: {text}'))
            memory.pending_final = True
        self.received = self.clock()
        memory.pending = True

    def cut_audio(self, source):
        # A mute isn't a correction. Finish accepted work, but never carry the
        # unfinished transcript into subsequent requests as a live draft.
        memory = self.memory
        for key in list(memory.drafts):
            if key[0] == source:
                text = memory.drafts.pop(key)
                if memory.pending and (self.request_scope is not memory.scope or self.inflight.get(key) != text):
                    memory.interrupted.append((key, text[-16000:]))

    def messages(self):
        memory = self.memory
        messages = [dict(role='system', content=self.spec['prompt'])]
        if memory.brief:
            messages.append(dict(role='user', content=memory.brief))
        # Bound model context separately from scrollback. Never retain captured images.
        tail, remaining = [], 48000
        for item in reversed(memory.context):
            tail.append(dict(item, content=item['content'][-remaining:]))
            remaining -= len(item['content'])
            if remaining <= 0:
                break
        messages.extend(reversed(tail))
        for (feed, _), text in chain(memory.interrupted, memory.drafts.items()):
            messages.append(dict(role='user', content=f'{feed} (unfinished): {text[-16000:]}'))
        return messages

    def can_probe(self):
        return self.active and self.started is None and not self.queued and self.clock() >= self.next_request

    def probe(self):
        if self.can_probe():
            self.probing, self.probed = True, False
            self.request([dict(role='user', content='Connection test. Reply with OK.')], None)

    def tick(self, capture=None):
        if not self.active:
            return
        now = self.clock()
        if self.started is not None:
            if now - self.started >= REQUEST_TIMEOUT:
                self.stop('Model timeout')
            return
        if now < self.next_request or not self.queued:
            return
        memory, run = self.memory, self.run
        memory.pending = False
        mail, self.dispatch = self.mail.receive() if self.mail else ([], None)
        if not (mail or memory.drafts or memory.interrupted or memory.pending_final):
            return
        for item in mail:
            source = 'Main agent' if item['sender'] == AGENT else 'Worker ' + item['data']['name']
            text = source + ': ' + item['data']['text']
            memory.context.append(dict(role='user', content=text))
            self.publish(text, 'user')
            if run is not self.run or not run.live or memory is not self.memory:
                return
            self.received = now
        memory.pending_final = False
        self.obsolete = False
        self.inflight = memory.drafts.copy()
        messages = self.messages()
        memory.interrupted.clear()
        self.request(messages, capture)

    def request(self, messages, capture):
        run = self.run
        run.require()
        now = self.clock()
        self.request_scope = self.privacy.scope
        self.started = now
        self.next_request = now + self.spec['interval_ms'] / 1000
        try:
            if not self.probing and 'capture' in self.spec:
                image = capture(self)
                if self.run is not run or not run.live or self.started != now:
                    return
                if self.request_scope is not self.privacy.scope:
                    if not self.privacy.private:
                        self.started = self.dispatch = None
                        return
                    self.request_scope = self.privacy.scope
                    self.dispatch = None
                messages.append(dict(role='user', content=[dict(type='image_url', image_url=dict(url=image))]))
            self.send(dict(backend=run.backend, model=run.model, messages=messages))
        except Exception as exc:
            if self.run is run and self.started == now:
                self.stop(f'Request failed: {type(exc).__name__}')

    def send(self, packet):
        if self.model and self.model.scope is not self.request_scope:
            self.model.close()
            self.model = None
        if self.model is None:
            self.model = ModelConnection(self.run, self.complete, self.stop)
        self.model.submit(packet['messages'])

    def complete(self, text):
        if not self.active:
            return
        if not isinstance(text, str):
            raise ValueError('Invalid worker reply')
        self.started = None
        dispatch, self.dispatch = self.dispatch, None
        self.inflight.clear()
        if self.probing:
            if not text.strip():
                self.stop('Empty model test response')
                return
            self.probing, self.probed = False, True
        elif text.strip() and not self.obsolete:
            memory = self.memory
            if self.request_scope is memory.scope:
                self.published = self.clock()
                if self.approval is not None and not self.privacy.private:
                    self._replies.append((uuid.uuid4().hex, text))
                memory.context.append(dict(role='assistant', content=text))
                if dispatch:
                    self.mail.forward(dispatch, self.spec['name'], text)
            self.publish(text)


def definitions(records):
    if not isinstance(records, list):
        raise ValueError('Expected worker definitions')
    workers = [worker_spec(raw) for raw in records]
    if len({s['name'].casefold() for s in workers}) != len(workers):
        raise ValueError('Duplicate worker names')
    return workers


class WorkspaceAgents:
    def __init__(self, bridge):
        self.bridge = bridge
        bridge.permissions.workers_enabled = self.enabled
        bridge.permissions.retire_workers = self.retire
        self.items = {}
        self.links = None
        self.system = SystemFeed(self)
        self.mic_since_ns = 0
        self.resume_mic = False

    @property
    def authority(self):
        return self.bridge.permissions.authority

    @property
    def delegation(self):
        return self.authority.delegation

    @property
    def review_context(self):
        b = self.bridge
        return self.authority, b.generation, b.permissions.privacy.scope, b.cancelled, self.authority.enabled

    def enabled(self):
        b = self.bridge
        return bool(b.workspace and b.profile is ToolProfile.DESKTOP and not b.stopped and not b.cancelled.is_set())

    def prepare_public_audio(self):
        desktop = self.bridge.controller.desktop
        if desktop.microphone is not None:
            desktop.microphone.restart_capture()
        if self.system.voice:
            self.system.restart_capture()
            self.system.voice.join_worker(time.monotonic_ns())

    def delegate(self, backends, feeds):
        """Native decision, valid for this workspace session only."""
        if not backends or not set(backends) <= set(BACKENDS) or not set(feeds) <= set(FEEDS):
            raise ValueError('Select at least one backend and only supported feeds')
        self.authority.delegate(backends, feeds)
        # A queued main-agent command must not acquire a replacement delegation.
        self.bridge.generation = uuid.uuid4().hex
        self.links = WorkerLinks(self.delegation, self.bridge.permissions.privacy)

    def revoke_delegation(self):
        self.retire(self.authority.end_runs(delegated_only=True), 'Delegation revoked')

    def retire(self, runs, reason='Permissions revoked'):
        # A stop may re-enter the event loop. Never tear down a replacement run.
        if self.bridge.workspace:
            self.bridge.generation = uuid.uuid4().hex
            self.bridge.permission_cutoff = time.monotonic_ns()
        expired = set(runs)
        failures = []
        for worker in list(self.items.values()):
            if worker.run in expired:
                try:
                    worker.stop(reason=reason)
                except Exception as exc:
                    failures.append(exc)
        if self.system.voice and not self.subscribed('system'):
            self.system.stop()
        if failures:
            raise failures[0]

    @property
    def audio_paused(self):
        return self.resume_mic or self.system.muted

    @property
    def can_resume_audio(self):
        b = self.bridge
        return self.authority.enabled or (b.permissions.paused and not b.stopped
                                          and b.permissions.get(AGENT, 'microphone') is not None)

    def subscribed(self, source):
        return any(w.active and source in w.spec['feeds'] for w in self.items.values())

    def cut_audio(self, source):
        for worker in self.items.values():
            worker.cut_audio(source)

    def clear_drafts(self, source):
        for w in self.items.values():
            for feed, key in list(w.memory.drafts):
                if feed == source:
                    w.receive(feed, dict(id=key, text='', status='clear'))

    def feeds(self):
        mic = self.bridge.controller.desktop.voice
        return dict(mic=mic.health() if mic else dict(status='Unavailable'), system=self.system.health())

    def configure(self, raw):
        if not self.bridge.workspace or self.bridge.profile is not ToolProfile.DESKTOP:
            raise ValueError('Open a desktop workspace first')
        spec = worker_spec(raw)
        name = spec['name']
        if name in self.items and self.items[name].spec == spec:
            return self.items[name]
        if any(n.casefold() == name.casefold() for n in self.items):
            raise ValueError('Choose a different worker name or remove the existing worker first')
        self.items[name] = Worker(spec)
        return self.items[name]

    def status(self, query='', offset=0, limit=8):
        if not isinstance(query, str) or len(query) > 48:
            raise ValueError('Specify a short worker name or substring')
        offset = number(offset, 'offset', 0)
        end = offset + number(limit, 'limit', 1, 20)
        matches = [w for n, w in self.items.items() if query.casefold() in n.casefold()]
        return dict(feeds=self.feeds(), delegation=self.delegation.describe() if self.delegation else None,
                    total=len(matches), running=sum(w.active for w in matches),
                    workers=[w.health() for w in matches[offset:end]], next_offset=end if end < len(matches) else None)

    def lookup(self, name):
        worker = self.items.get(worker_name(name))
        if not worker:
            raise ValueError('Unknown worker; use worker_status for exact names')
        return worker

    def replace(self, worker, change):
        if not isinstance(change, dict) or 'name' in change:
            raise ValueError('Specify worker settings without renaming')
        raw = {**worker.spec, **change}
        if raw.get('capture') is None:
            raw.pop('capture', None)
        replacement = Worker(raw)
        if replacement.spec == worker.spec and change:
            return worker
        active = worker.active
        if active:
            self.authority.require_delegation(replacement.spec)
        # A reviewed definition is immutable. Keep the native scrollback, never send
        # another model the old context or let a stale review authorize the new spec.
        self.stop(worker, reason='Reconfigured', keep_system=active and 'system' in replacement.spec['feeds'])
        worker.reset_context()
        replacement.window, worker.window = worker.window, None
        replacement.history = worker.history
        replacement.last_stop = worker.last_stop
        self.items[replacement.spec['name']] = replacement
        if active:
            self.start(replacement, delegated=True)
        return replacement

    def link(self, sender, recipient, enabled=True):
        source, target = self.lookup(sender), self.lookup(recipient)
        if type(enabled) is not bool or not source.delegated or not target.delegated:
            raise ValueError('Choose running delegated workers and a boolean enabled setting')
        self.links.link(source.run, target.run, enabled)
        return dict(sender=sender, recipient=recipient, enabled=enabled)

    def forwards_to(self, worker):
        if not worker.delegated or not (targets := self.links.targets(worker.owner)):
            return []
        return [name for name, other in self.items.items() if other.owner in targets and other.delegated]

    def command(self, command, args):
        if not self.authority.enabled or self.bridge.focus:
            raise PermissionError('Main agent unavailable')
        if not isinstance(args, dict):
            raise ValueError('Expected worker arguments')
        if command == 'worker_status':
            return self.status(**args)
        if command == 'worker_propose':
            spec = args.copy()
            start = spec.pop('start', False)
            if type(start) is not bool:
                raise ValueError('start must be a boolean')
            if start:
                self.authority.require_delegation(worker_spec(spec))
            worker = self.configure(spec)
            if start:
                self.start(worker, delegated=True)
            return dict(name=worker.spec['name'], status=worker.status)

        self.authority.require_delegation()
        if command == 'worker_link':
            return self.link(**args)
        worker = self.lookup(args.get('name'))
        name = worker.spec['name']
        extra = set(args) - {'name'}
        if command == 'worker_get' and extra <= {'offset'}:
            prompt, more = text_page(worker.spec['prompt'], args.get('offset', 0))
            return dict(spec=dict(worker.spec, prompt=prompt), next_offset=more,
                        forwards_to=self.forwards_to(worker))
        if command == 'worker_read' and extra <= {'reply', 'offset'}:
            return worker.read_reply(args.get('reply'), args.get('offset', 0))
        if command == 'worker_send' and extra == {'text'}:
            if not worker.delegated:
                raise PermissionError('Assignments require a running delegated worker')
            text = args['text']
            if not isinstance(text, str) or not text.strip() or len(text) > PAGE_CHARS:
                raise ValueError('Send a nonempty assignment of up to 2,048 characters')
            return worker.mail.assign(text)
        if command == 'worker_update' and extra == {'change'} and args['change']:
            worker = self.replace(worker, args['change'])
        elif command == 'worker_start' and extra <= {'fresh'} and type(args.get('fresh', False)) is bool:
            if args.get('fresh'):
                self.authority.require_delegation(worker.spec)
                worker = self.replace(worker, {})
            self.start(worker, delegated=True)
        elif command == 'worker_stop' and not extra:
            self.stop(worker, reason='Stopped by main agent')
        elif command == 'worker_remove' and extra == {'confirm'} and args['confirm'] is True:
            self.remove(worker)
            return dict(removed=name)
        else:
            raise ValueError('Invalid worker operation or arguments')
        return dict(name=name, status=worker.status)

    def start(self, worker, *, delegated=False):
        b = self.bridge
        root = self.authority
        if not root.enabled or self.items.get(worker.spec['name']) is not worker:
            raise ValueError('Worker unavailable; check the current workspace, Stop and permissions')
        grant = None
        if delegated:
            grant = self.authority.require_delegation(worker.spec)
            if worker.active:
                if not worker.delegated:
                    raise PermissionError('Already running under native approval; use fresh=true for a new context')
                return
        context = self.stop(worker, reason='Restarted', keep_system='system' in worker.spec['feeds'])
        desktop = b.controller.desktop
        run = None
        try:
            if scope := worker.spec.get('capture'):
                term = Terms.parse(dict(kind='capture', **scope, rate=4, total=0))
                # The protected Start button approves exactly the displayed contract, never a saved rule.
                request = b.permissions.propose([term], worker.owner, 1, worker.spec['name'], native_watcher=True)
                b.permissions.decide(request, [term], start=True)
            if 'mic' in worker.spec['feeds'] and desktop.microphone is not None:
                desktop.microphone.restart_capture()
            if 'system' in worker.spec['feeds']:
                self.system.restart_capture()
            self._check_stopped(worker, context)
            run = root.start(worker.owner, worker.spec, grant)
            worker.start(run, mail=self.links.open(run) if delegated else None)
            for source in run.feeds:
                voice = desktop.voice if source == 'mic' else self.system.voice
                if voice is not None:
                    voice.join_worker(run.since_ns)
            run.require()
        except Exception:
            if run is not None and worker.run is run:
                worker.stop(reason='Start failed')
            elif run is not None:
                run.close()
            if worker.run is None:
                b.permissions.invalidate(worker.owner)
            raise

    def _check_stopped(self, worker, context):
        if (context != self.review_context or worker.run is not None
                or self.items.get(worker.spec['name']) is not worker):
            raise PermissionError('Worker approval changed during operation')

    def stop(self, worker, *, reason='Stopped by user', keep_system=False):
        if self.items.get(worker.spec['name']) is not worker:
            raise ValueError('Worker no longer belongs to this workspace')
        context = self.review_context
        worker.stop(reason=reason)
        if worker.run is None:
            self.bridge.permissions.invalidate(worker.owner)
        if not keep_system and self.system.voice and not self.subscribed('system'):
            self.system.stop()
        # A caller may be about to replace, remove or restart this exact definition.
        self._check_stopped(worker, context)
        return context

    def remove(self, worker):
        self.stop(worker)
        del self.items[worker.spec['name']]
        worker.reset_context()
        if worker.window is not None:
            worker.window.dispose()
            self.bridge.controller.desktop.protected_windows.remove(worker.window)
            worker.window = None

    def show(self, worker, rect=None, *, front=True):
        desktop = self.bridge.controller.desktop
        if self.items.get(worker.spec['name']) is not worker:
            raise ValueError('Worker no longer belongs to this workspace')
        if rect is None:
            area = desktop.application.primaryScreen().availableGeometry()
            rect = QRect(0, 0, min(680, area.width()), min(560, area.height()))
            rect.moveCenter(area.center())
        if worker.window is None:
            worker.window = create_conversation_window(worker.history, None, None, None, None,
                                                       output_name=worker.spec['name'])
            desktop.protected_windows.append(worker.window)
            desktop.worker_windows_shown = True
        window = worker.window
        if window.geometry() != rect:
            window.setGeometry(rect)
        if not window.isVisible():
            window.show()
        if front:
            window.raise_()

    def arrange(self, changes, allowed, monitors):
        """Validate the entire frame before changing any visibility or geometry."""
        screens = checked_screens(self.bridge.controller.desktop)
        destinations = [s.availableGeometry() for i, s in enumerate(screens) if monitors == 'all' or i in monitors]
        plan = []
        for name, geometry, front in changes:
            if name not in allowed or name not in self.items:
                raise ValueError('Unknown or undeclared worker window')
            rect = None
            if geometry is not None:
                rect = QRect(*geometry)
                if rect.width() < 320 or rect.height() < 200 or not any(r.contains(rect) for r in destinations):
                    raise ValueError('Worker window needs at least 320×200 within a usable destination screen')
            plan.append((self.items[name], rect, front))
        for worker, rect, front in plan:
            if rect is not None:
                self.show(worker, rect, front=front)
            elif worker.window is not None:
                worker.window.hide()

    def suspend(self, reason='Stop all tools'):
        self.authority.end_runs()
        self.resume_mic = False
        self.system.stop()
        for worker in list(self.items.values()):
            self.stop(worker, reason=reason)

    def reset(self, records=()):
        self.authority.end_runs(delegated_only=True)
        self.mic_since_ns = 0
        self.resume_mic = False
        self.system.stop()
        for worker in list(self.items.values()):
            self.remove(worker)
        self.links = None
        self.items = {s['name']: Worker(s) for s in records}

    def review_briefing(self):
        return self.review_context, {w: w.run for w in self.items.values() if w.active}

    def broadcast(self, text, review):
        if not text.strip() or len(text) > 32000:
            raise ValueError('Enter a shared briefing of up to 32,000 characters')
        context, recipients = review
        if not recipients:
            raise ValueError('Approve and start a worker before sharing a briefing')
        if review != self.review_briefing():
            raise ValueError('Running workers changed. Review the recipients again before sharing.')
        for worker, run in recipients.items():
            # Publishing to an earlier window can run native actions before the next delivery.
            if context != self.review_context or worker.run is not run or not run.live:
                raise ValueError('Sharing interrupted. Review the recipients again before continuing.')
            worker.briefing(text)

    def receive(self, source, event):
        # Qt can deliver speech after a Start, including a restart of the same worker.
        utterance_ns = event.pop('_utterance_ns', 0)
        privacy = self.bridge.permissions.privacy
        if utterance_ns <= privacy.public_since_ns or (source == 'mic' and event.get('worker_only') and not privacy.private):
            return
        for worker in self.items.values():
            if worker.active and worker.run.since_ns < utterance_ns:
                worker.receive(source, event)

    def tick(self):
        if self.system.voice and not self.subscribed('system'):
            self.system.stop()
        for worker in list(self.items.values()):
            worker.tick(self.capture)
            if worker.error and (worker.owner, 'capture') in self.bridge.permissions.grants:
                self.bridge.permissions.invalidate(worker.owner)

    def capture(self, worker):
        return capture_image(self.bridge, worker.run)
