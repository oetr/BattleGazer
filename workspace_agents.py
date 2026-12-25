"""Native-owned worker sessions. Only their text output reaches the conversation renderer."""

from collections import deque
import json
from pathlib import Path
import re
import sys
import time
import uuid

from PySide6.QtCore import QProcess

from conversation_window import ConversationHistory
from permissions import Terms, number


FEEDS = ('mic', 'system')
BACKENDS = ('local', 'codex', 'deepseek')
REQUEST_TIMEOUT = 60


def worker_spec(raw):
    if not isinstance(raw, dict) or set(raw) - {
            'name', 'prompt', 'backend', 'model', 'feeds', 'drafts', 'interval_ms', 'capture'}:
        raise ValueError('Unexpected worker settings')
    name, prompt = raw.get('name'), raw.get('prompt')
    if not isinstance(name, str) or not re.fullmatch(r'[\w -]{1,48}', name) or name.strip() != name:
        raise ValueError('Use 1–48 letters, digits, spaces, hyphens or underscores for the worker name')
    if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > 16000:
        raise ValueError('Specify a role prompt of up to 16,000 characters')
    backend, model = raw.get('backend', 'local'), raw.get('model', '')
    if backend not in BACKENDS or not isinstance(model, str) or len(model) > 160 or not model.isprintable():
        raise ValueError('Invalid backend or model')
    feeds = raw.get('feeds', ['mic'])
    if (not isinstance(feeds, list) or not feeds or not all(f in FEEDS for f in feeds)
            or len(set(feeds)) != len(feeds) or type(raw.get('drafts', True)) is not bool):
        raise ValueError('Choose mic, system or both and a boolean drafts setting')
    spec = dict(name=name, prompt=prompt, backend=backend, model=model, feeds=feeds.copy(),
                drafts=raw.get('drafts', True), interval_ms=number(raw.get('interval_ms', 2000), 'interval_ms', 250, 60000))
    if 'capture' in raw:
        capture = raw['capture']
        if not isinstance(capture, dict) or set(capture) not in ({'monitor', 'region'}, {'window', 'pid'}):
            raise ValueError('Capture requires a monitor and crop or a window and PID')
        Terms.parse(dict(kind='capture', **capture))
        spec['capture'] = json.loads(json.dumps(capture))
    return spec


class Worker:
    def __init__(self, spec, *, clock=time.monotonic):
        self.spec = worker_spec(spec)
        self.clock = clock
        self.history = ConversationHistory()
        self.window = None
        self.process = None
        self.active = False
        self.error = ''
        self.brief = ''
        self.context = deque(maxlen=128)
        self.drafts = {}
        self.received = self.published = self.started = None
        self.next_request = 0
        self.pending = self.pending_final = False
        self.obsolete = False
        self.inflight = {}

    @property
    def status(self):
        if self.error:
            return self.error
        if not self.active:
            return 'Stopped'
        if self.started is not None:
            return 'Generating'
        return 'Queued' if self.pending else 'Listening'

    def stop(self, error=''):
        self.active = self.pending = self.pending_final = False
        self.started = None
        self.error = error
        self.drafts.clear()
        self.inflight.clear()
        process, self.process = self.process, None
        if process is not None:
            process.kill()
            process.deleteLater()

    def start(self):
        self.stop()
        self.active = True
        self.next_request = 0

    def publish(self, text, role='assistant'):
        event = self.history.apply(dict(type='message', role=role, text=text, id=uuid.uuid4().hex))
        if self.window is not None:
            self.window.publish(event)

    def briefing(self, text):
        self.brief = text
        self.publish(text, 'user')
        self.obsolete = True

    def receive(self, source, event):
        if not self.active or source not in self.spec['feeds']:
            return
        key = (source, event['id'])
        status, text = event['status'], event['text']
        if key in self.inflight and not text.startswith(self.inflight[key]):
            self.obsolete = True
        if status == 'draft':
            if not self.spec['drafts'] or self.drafts.get(key) == text:
                return
            self.drafts[key] = text
        else:
            self.drafts.pop(key, None)
            if status != 'final':
                return
            self.context.append(dict(role='user', content=f'{source}: {text}'))
            self.pending_final = True
        self.received = self.clock()
        self.pending = True

    def messages(self):
        messages = [dict(role='system', content=self.spec['prompt'])]
        if self.brief:
            messages.append(dict(role='user', content=self.brief))
        # Bound model context separately from scrollback. Never retain captured images.
        tail, remaining = [], 48000
        for item in reversed(self.context):
            tail.append(dict(item, content=item['content'][-remaining:]))
            remaining -= len(item['content'])
            if remaining <= 0:
                break
        messages.extend(reversed(tail))
        for (feed, _), text in self.drafts.items():
            messages.append(dict(role='user', content=f'{feed} (unfinished): {text[-16000:]}'))
        return messages

    def tick(self, capture=None):
        if not self.active:
            return
        now = self.clock()
        if self.started is not None:
            if now - self.started >= REQUEST_TIMEOUT:
                self.stop('Model timeout')
            return
        if not self.pending or now < self.next_request:
            return
        self.pending = False
        if not self.drafts and not self.pending_final:
            return
        self.pending_final = False
        self.obsolete = False
        self.started = now
        self.next_request = now + self.spec['interval_ms'] / 1000
        self.inflight = self.drafts.copy()
        messages = self.messages()
        try:
            if 'capture' in self.spec:
                image = capture(self)
                if not self.active or self.started != now:
                    return
                messages.append(dict(role='user', content=[dict(type='image_url', image_url=dict(url=image))]))
            self.send(dict(backend=self.spec['backend'], model=self.spec['model'], messages=messages))
        except Exception as exc:
            self.stop(f'Request failed: {type(exc).__name__}')

    def send(self, packet):
        if self.process is None:
            process = self.process = QProcess()
            process.setStandardErrorFile(QProcess.nullDevice())
            process.readyReadStandardOutput.connect(lambda: self.read(process))
            process.errorOccurred.connect(lambda: self.failed(process))
            process.finished.connect(lambda: self.failed(process))
            process.start(sys.executable, [str(Path(__file__).with_name('worker_model.py'))])
        if self.process.write(json.dumps(packet).encode() + b'\n') < 0:
            raise OSError('Model pipe closed')

    def failed(self, process):
        if self.process is process:
            self.stop('Model process stopped')

    def read(self, process):
        if self.process is not process or not process.canReadLine():
            return
        try:
            result = json.loads(bytes(process.readLine()))
            if 'error' in result:
                self.stop(result['error'])
            else:
                self.complete(result['text'])
        except (ValueError, KeyError, TypeError):
            self.stop('Invalid model response')

    def complete(self, text):
        self.started = None
        self.inflight.clear()
        if not self.obsolete:
            self.published = self.clock()
            self.context.append(dict(role='assistant', content=text))
            self.publish(text)
