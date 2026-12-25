"""Run-bound model, screen and mail connections for text-only workers."""

from contextlib import closing
import json
from pathlib import Path
import sys
from threading import Event

from PySide6.QtCore import QProcess

from desktop_control import checked_screens
from permissions import AGENT
from task_messages import MessageBus, Route


MAX_LINKS = 8
FORWARD_CHARS = 600  # Fits the bus's 4096-byte JSON limit even with escaped control characters.


class ModelConnection:
    def __init__(self, run, complete, failed):
        run.require()
        self.run = run
        self.scope = run.root.store.privacy.scope
        self.process = process = QProcess()
        process.setStandardErrorFile(QProcess.nullDevice())

        def disconnected():
            if self.process is process and run.live:
                failed('Model process stopped')

        def read():
            if self.process is not process or not run.live or not process.canReadLine():
                return
            try:
                result = json.loads(bytes(process.readLine()))
                if 'error' in result:
                    failed(result['error'])
                else:
                    complete(result['text'])
            except (ValueError, KeyError, TypeError):
                failed('Invalid model response')

        process.readyReadStandardOutput.connect(read)
        process.errorOccurred.connect(disconnected)
        process.finished.connect(disconnected)
        process.start(sys.executable, [str(Path(__file__).with_name('worker_model.py'))])

    def submit(self, messages):
        self.run.require()
        if self.scope is not self.run.root.store.privacy.scope:
            raise PermissionError('Model connection belongs to another privacy scope')
        packet = dict(backend=self.run.backend, model=self.run.model, messages=messages)
        if self.process is None or self.process.write(json.dumps(packet).encode() + b'\n') < 0:
            raise OSError('Model pipe closed')

    def close(self):
        process, self.process = self.process, None
        if process is not None:
            process.kill()
            process.deleteLater()


def capture_image(bridge, run):
    run.require()
    if run.capture is None:
        raise PermissionError('Capture unavailable')
    desktop = bridge.controller.desktop
    checked_screens(desktop)
    scope = run.capture.terms
    if scope.window is not None:
        request = dict(command='screenshot_window', arguments=dict(window=scope.window, pid=scope.pid))
    else:
        x, y, width, height = scope.region
        request = dict(command='screenshot_monitor', monitor=scope.monitor, x=x, y=y,
                       width=width, height=height, mode='desktop', color_mode='original')
    env = dict(owner=run.owner, request=request, session=bridge.session, expired=Event(), cancelled=bridge.cancelled)
    run.require()
    bridge.access.before(env)
    response = dict(ok=False)
    try:
        run.require()
        if scope.window is not None:
            from live_capture import XCapture
            with closing(XCapture()) as capture:
                image = capture.window(*env['capture_target'])
            response = dict(ok=True, **desktop._encode_pixmap(image, None, 'window'))
        else:
            response = bridge.controller.dispatch(request)
    finally:
        response = bridge.access.after(env, response)
    run.require()
    if not response.get('ok'):
        raise PermissionError('Capture unavailable')
    return 'data:image/png;base64,' + response['image']


class WorkerLinks:
    """One graph per delegation. A run, not a reusable worker name, owns each route."""

    def __init__(self, delegation, privacy):
        self.delegation = delegation
        self.privacy = privacy
        self.scope = privacy.scope
        self._bus = MessageBus()
        self._runs = {}

    def connection(self, run):
        run.require()
        if self._runs.get(run.owner) is not run:
            raise PermissionError('Worker mailbox closed')
        if self.scope is not self.privacy.scope:
            # Preserve approved links, never the old inboxes or receipts.
            fresh = MessageBus()
            for route in self._bus.approved:
                fresh.connect(route)
            self._bus = fresh
            self.scope = self.privacy.scope
        return self._bus

    def open(self, run):
        run.require()
        if run.delegation is not self.delegation:
            raise PermissionError('Worker delegation changed')
        if old := self._runs.get(run.owner):
            self.close(old)
        self._runs[run.owner] = run
        self._bus.connect(Route(AGENT, run.owner))
        return Mailbox(self, run)

    def close(self, run):
        if self._runs.get(run.owner) is not run:
            return
        del self._runs[run.owner]
        for route in list(self._bus.approved):
            if run.owner in (route.sender, route.recipient):
                self._bus.disconnect(route)
        self._bus.forget(run.owner)

    def targets(self, owner):
        return self._bus.routes.get((owner, 'replies'), {})

    def link(self, source, target, enabled):
        for run in (source, target):
            run.require()
            if self._runs.get(run.owner) is not run:
                raise PermissionError('Worker run changed')
        outgoing = self.targets(source.owner)
        route = outgoing.get(target.owner)
        if enabled and not route:
            if len(outgoing) >= MAX_LINKS:
                raise ValueError('At most eight recipients per worker')
            pending, seen = [target.owner], set()
            while pending:
                node = pending.pop()
                if node == source.owner:
                    raise ValueError('Worker links cannot form a cycle')
                if node not in seen:
                    seen.add(node)
                    pending.extend(self.targets(node))
            self._bus.connect(Route(source.owner, target.owner, channel='replies'))
        elif not enabled and route:
            self._bus.disconnect(route)


class Mailbox:
    def __init__(self, links, run):
        self._links = links
        self.run = run

    def close(self):
        self._links.close(self.run)

    def assign(self, text):
        if self._links.privacy.private:
            raise PermissionError('Assignments unavailable in Focus')
        return self._links.connection(self.run).send(AGENT, dict(id=self.run.owner, message=dict(text=text)))

    def pending(self):
        box = self._links.connection(self.run).boxes.get(self.run.owner)
        return bool(box and box.pending)

    def receive(self):
        bus = self._links.connection(self.run)
        messages = bus.read(self.run.owner)
        return messages, bus.dispatch(self.run.owner, messages)

    def forward(self, dispatch, name, text):
        bus = self._links.connection(self.run)
        if not self._links.targets(self.run.owner):
            return
        excerpt = text if len(text) <= FORWARD_CHARS else text[:FORWARD_CHARS - 1] + '…'
        try:
            bus.send(self.run.owner, dict(channel='replies', message=dict(name=name, text=excerpt)), dispatch=dispatch)
        except ValueError:
            # A revoked route or full inbox must not cost the sender its own answer.
            pass
