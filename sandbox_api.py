"""Python entry point mounted read-only inside the isolated runtime."""

from copy import deepcopy
import ctypes
import errno
import io
import json
import os
import resource
import sys
import time
from types import SimpleNamespace


def _restrict(seconds):
    for limit, value in ((resource.RLIMIT_AS, 1536 * 1024**2), (resource.RLIMIT_CPU, seconds),
                         (resource.RLIMIT_CORE, 0), (resource.RLIMIT_FSIZE, 0), (resource.RLIMIT_NOFILE, 64)):
        # Live workers have a host deadline per frame, not a cumulative lifetime CPU timeout.
        if limit != resource.RLIMIT_CPU or seconds:
            resource.setrlimit(limit, (value, value))

    # Install before reading any supplied source. The root is read-only; there is no
    # fork, exec, networking, namespace management, ptrace or new IPC endpoint.
    lib = ctypes.CDLL("libseccomp.so.2")
    lib.seccomp_init.restype = ctypes.c_void_p
    context = ctypes.c_void_p(lib.seccomp_init(0x00050000 | errno.EPERM))
    if not context:
        raise RuntimeError("Cannot create sandbox syscall filter")
    # This Python build requires /dev/urandom at startup. Even that device may
    # only be opened for reading once the script starts.
    class Comparison(ctypes.Structure):
        _fields_ = [("arg", ctypes.c_uint), ("op", ctypes.c_int),
                    ("mask", ctypes.c_uint64), ("value", ctypes.c_uint64)]

    allow = 0x7fff0000
    readonly = Comparison(2, 7, os.O_ACCMODE | os.O_CREAT | os.O_TRUNC, 0)  # SCMP_CMP_MASKED_EQ
    openat = lib.seccomp_syscall_resolve_name(b"openat")
    if lib.seccomp_rule_add_array(context, allow, openat, 1, ctypes.byref(readonly)) != 0:
        raise RuntimeError("Cannot restrict file opens")
    for name in b"""read write readv writev close fstat newfstatat stat lstat statx lseek pread64
            access faccessat getdents64 readlink readlinkat getcwd statfs fstatfs fcntl
            mmap munmap mprotect mremap madvise brk futex sched_yield sched_getaffinity
            clock_gettime clock_nanosleep nanosleep gettimeofday getrusage times getrandom uname
            rt_sigaction rt_sigprocmask rt_sigreturn sigaltstack restart_syscall
            getpid gettid getuid geteuid getgid getegid exit exit_group""".split():
        number = lib.seccomp_syscall_resolve_name(name)
        if number >= 0 and lib.seccomp_rule_add(context, allow, number, 0) != 0:
            raise RuntimeError(f"Cannot configure sandbox syscall {name!r}")
    if lib.seccomp_load(context) != 0:
        raise RuntimeError("Cannot install sandbox syscall filter")
    lib.seccomp_release(context)


def call(name, **arguments):
    """Call one permitted desktop tool with its normal keyword arguments."""
    _channel.write(json.dumps({"name": name, "arguments": arguments}, ensure_ascii=False,
                              separators=(',', ':')).encode() + b"\n")
    _channel.flush()
    result = json.loads(_channel.readline())
    if not result.get("ok"):
        raise RuntimeError(result.get("error", "Tool cancelled"))
    if result.get("pixel_format") == "RGBA":
        import numpy as np
        h, w = result["height"], result["width"]
        result["image"] = np.frombuffer(_channel.read(h * w * 4), dtype=np.uint8).reshape(h, w, 4)
    return result


def frames(monitor, region=None, fps=30, *, mode=None, layers=None, color_mode=None):
    """Yield RGB arrays for a monitor or (x, y, width, height) crop until stopped."""
    if not 0 < fps <= 60:
        raise ValueError("fps must be positive and at most 60")
    box = {} if region is None else dict(zip(("x", "y", "width", "height"), region, strict=True))
    options = dict(mode=mode, layers=layers, color_mode=color_mode)
    box.update({k: v for k, v in options.items() if v is not None})
    while True:
        start = time.monotonic()
        yield call("screenshot_monitor", monitor=monitor, **box)["image"][:, :, :3]
        time.sleep(max(0, start + 1 / fps - time.monotonic()))


class _Source:
    def __init__(self, name, size):
        self.name = name
        self.size = tuple(size)
        self._pixels = None

    def rgba(self):
        if self._pixels is None:
            import numpy as np
            w, h = self.size
            _write({'read': self.name})
            self._pixels = np.frombuffer(_channel.read(w*h*4), np.uint8).reshape(h, w, 4)
        return self._pixels


class _Canvas:
    def __init__(self, size, position, *, parent=None, monitor=None):
        self.size = tuple(size)
        self.position = tuple(position)
        self._monitor = monitor
        # The binary payloads follow the same order as the frame's drawing commands.
        self.views = [] if parent is None else parent.views
        self.arrays = [] if parent is None else parent.arrays

    def draw_image(self, image, rect=None, **options):
        if rect is not None:
            options['rect'] = rect
        if isinstance(image, _Source):
            options['source'] = image.name
        else:
            import numpy as np
            if image.ndim != 3 or image.shape[2] != 4 or image.dtype != np.uint8:
                raise ValueError('Expected uint8 HxWx4 RGBA pixels')
            options['array'] = [image.shape[1], image.shape[0]]
            self.arrays.append(np.ascontiguousarray(image))
        self.draw(**options)

    def draw(self, **element):
        if self._monitor is not None:
            element['monitor'] = self._monitor
        self.views.append(element)

    def text(self, x, y, text, **style):
        self.draw(type='text', x=x, y=y, text=text, **style)


class _Device:
    def __init__(self, state, intents):
        self.pressed = frozenset(state.get('pressed', ()))
        self.events = tuple(tuple(e) for e in state.get('events', ()))
        self.position = state.get('position')
        self._intents = intents

    def is_pressed(self, name):
        return name in self.pressed


class _Keyboard(_Device):
    def set_keys(self, keys):
        self._intents.append(['set_keys', list(keys)])

    def tap(self, *keys):
        self._intents.append(['tap', list(keys)])

    def type(self, text):
        self._intents.append(['type', text])


class _Mouse(_Device):
    def set_buttons(self, buttons):
        self._intents.append(['set_buttons', list(buttons)])

    def click(self, button='left'):
        self._intents.append(['click', button])

    def move(self, dx, dy):
        self._intents.append(['move', [dx, dy]])

    def scroll(self, dx, dy):
        self._intents.append(['scroll', [dx, dy]])


class _Messaging:
    def _receive(self, inputs):
        self.messages = tuple(SimpleNamespace(**m) for m in inputs.get('messages', ()))
        self._outbox = []

    def _queue(self, message, *, latest=None, **address):
        # The callback can reuse and mutate its data before the outbox is serialized.
        if latest is not None:
            address['latest'] = latest
        self._outbox.append(dict(address, message=deepcopy(message)))

    def send(self, recipient, message, *, latest=None):
        self._queue(message, id=recipient, latest=latest)

    def reply(self, request, message):
        self._queue(message, id=request.sender, reply_to=request.id)

    def publish(self, channel, message, *, latest=None):
        self._queue(message, channel=channel, latest=latest)


class _TaskContext(dict, _Messaging):
    def __init__(self, packet):
        super().__init__(packet)
        self._receive(packet)


class _Context(_Messaging):
    def __init__(self, packet):
        self.sources = {name: _Source(name, size) for name, size in packet['sources'].items()}
        self.canvas = _Canvas(packet['size'], packet['origin'])
        self.monitors = {int(i): _Canvas(rect[2:], rect[:2], parent=self.canvas, monitor=int(i))
                         for i, rect in packet['monitors'].items()}
        self.elapsed_ms = packet['elapsed_ms']
        self.captured_at = packet['captured_at']
        self._intents = []
        inputs = packet['inputs']
        self._receive(inputs)
        self.keyboard = _Keyboard(inputs.get('keyboard', {}), self._intents)
        self.mouse = _Mouse(inputs.get('mouse', {}), self._intents)
        self.simulating = inputs.get('simulate', False)
        self.work_areas = {int(i): tuple(rect) for i, rect in inputs.get('work_areas', {}).items()}

    def window(self, name, rect=None, *, front=True):
        self._intents.append(['window', [name, None if rect is None else list(rect), front]])


def _write(packet):
    _channel.write(json.dumps(packet, ensure_ascii=False, allow_nan=False, separators=(',', ':')).encode() + b'\n')
    _channel.flush()


def _live():
    try:
        scope = {'__name__': '__live__'}
        exec(compile(json.loads(_channel.readline()), '<live>', 'exec'), scope)
        callback = scope['on_frame']
        while line := _channel.readline():
            ctx = _Context(json.loads(line))
            event = callback(ctx)
            result = dict(views=ctx.canvas.views, event=event, intents=ctx._intents)
            if ctx._outbox:
                result['outbox'] = ctx._outbox
            _write(result)
            for array in ctx.canvas.arrays:
                _channel.write(memoryview(array).cast('B'))
            _channel.flush()
    except Exception as exc:
        _write({'error': (type(exc).__name__ + ': ' + str(exc))[:512]})


if __name__ == "__main__":
    _restrict(int(sys.argv[1]))
    sys.path.append("/packages")
    api = sys.modules[__name__]
    sys.modules["battlegazer"] = sys.modules["bg"] = api
    transport = io.FileIO(0, "r+", closefd=False)
    _channel = io.BufferedRWPair(transport, transport)
    if int(sys.argv[1]) == 0:
        _live()
    else:
        source = json.loads(_channel.readline())
        exec(compile(source, "<script>", "exec"), {"__name__": "__main__", "bg": api})
