"""One supervised Python stream. No desktop RPC; read only the declared frame set."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import json
import os
import signal
import socket
import subprocess
from threading import Event
import time

from PySide6.QtGui import QImage

from live_spec import validate_views, validate_intents
from python_sandbox import isolated_process, validate_script
from task_callbacks import validate_result
from task_messages import validate_outbox


class LiveWorker:
    def __init__(self, code, timeout=2, *, monitors=None, origin=(0, 0)):
        validate_script(code, 1)
        self.code = code
        self.monitors = monitors or {}
        self.origin = origin
        self.timeout = timeout
        self.channel = None
        self.buffer = bytearray()
        self.resources = ExitStack()
        self.closed = Event()
        self.pool = ThreadPoolExecutor(1, thread_name_prefix='live-script')
        self.pending = None

    def close(self, wait=False):
        if not self.closed.is_set():
            self.closed.set()
            if self.channel is not None:
                try:
                    self.channel.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass
            self.pool.submit(self.resources.close)
        self.pool.shutdown(wait=wait)

    def submit(self, frames, size, elapsed_ms, captured_at, inputs=None):
        if self.closed.is_set() or self.pending and not self.pending.done():
            raise RuntimeError('Live worker closed or already processing a frame')
        self.pending = self.pool.submit(self._run, frames, size, elapsed_ms, captured_at, inputs or {})
        return self.pending

    def _deadline(self):
        if self.closed.is_set():
            raise InterruptedError('Live worker stopped')
        left = self.until - time.monotonic()
        if left <= 0:
            raise TimeoutError('Live callback timed out')
        self.channel.settimeout(left)

    def _send(self, packet):
        self._deadline()
        self.channel.sendall(json.dumps(packet).encode() + b'\n')

    def _request(self):
        while b'\n' not in self.buffer:
            self._deadline()
            chunk = self.channel.recv(16384)
            if not chunk:
                raise RuntimeError('Live Python process exited')
            self.buffer.extend(chunk)
            # Allow the bounded outbox in addition to the drawing request.
            if len(self.buffer) > 144 * 1024:
                raise ValueError('Oversized live canvas request')
        line, _, self.buffer = self.buffer.partition(b'\n')
        data = json.loads(line)
        if not isinstance(data, dict):
            raise ValueError('Invalid live canvas request')
        return data

    def _array(self, width, height):
        image = QImage(width, height, QImage.Format.Format_RGBA8888)
        if image.isNull():
            raise ValueError('Cannot allocate live image')
        target = image.bits()
        n = min(len(target), len(self.buffer))
        target[:n] = self.buffer[:n]
        del self.buffer[:n]
        while n < len(target):
            self._deadline()
            count = self.channel.recv_into(target[n:])
            if not count:
                raise RuntimeError('Incomplete RGBA frame')
            n += count
        return image

    def _run(self, frames, size, elapsed_ms, captured_at, inputs):
        try:
            self.until = time.monotonic() + self.timeout
            if self.channel is None:
                self.process, self.channel = self.resources.enter_context(isolated_process(0, output=subprocess.DEVNULL))
                self._send(self.code)
            else:
                os.killpg(self.process.pid, signal.SIGCONT)
            sources = {name: (frame.width(), frame.height()) for name, frame in frames.items()}
            self._send(dict(size=size, origin=self.origin, monitors=self.monitors, sources=sources,
                            elapsed_ms=elapsed_ms, captured_at=captured_at, inputs=inputs))
            unread = set(frames)
            while True:
                message = self._request()
                if 'error' in message:
                    raise RuntimeError(str(message['error'])[:512])
                if set(message) != {'read'}:
                    break
                name = message['read']
                if not isinstance(name, str) or name not in unread:
                    raise ValueError('Unknown or repeated live source request')
                unread.remove(name)
                rgba = frames[name].convertToFormat(QImage.Format.Format_RGBA8888)
                self._deadline()
                self.channel.sendall(rgba.constBits())
            outbox = message.pop('outbox', [])
            validate_outbox(outbox)
            if set(message) != {'views', 'event', 'intents'}:
                raise ValueError('Unexpected live callback result')
            validate_intents(message['intents'])
            event, views = message['event'], message['views']
            if event is not None:
                validate_result({'event': event})
            validate_views(views, sources, dynamic=True, monitors=self.monitors)
            for view in views:
                if 'type' not in view and 'array' in view:
                    view['array'] = self._array(*view['array'])
            self._deadline()
            # Even a malicious worker cannot keep computing between callbacks.
            os.killpg(self.process.pid, signal.SIGSTOP)
            return views, event, message['intents'], outbox
        except BaseException:
            self.resources.close()
            raise
