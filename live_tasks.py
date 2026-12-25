"""Demand-driven live capture and composition. Only the GUI thread publishes task layers."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import math
import time

from PySide6.QtCore import QObject, QRect, Qt, QTimer, Signal, Slot
from PySide6.QtGui import QImage

from desktop_control import capture_options, checked_screens
from live_canvas import GLCanvas, compose, compose_monitors
from live_capture import XCapture
from live_spec import check_size, MAX_PIXELS
from live_worker import LiveWorker
from permissions import WRITES


MAX_SOURCE_PIXELS = 2 * MAX_PIXELS


def _region(src, screens):
    index = src['monitor']
    if index >= len(screens):
        raise ValueError('Unknown live monitor')
    screen = screens[index]
    if 'region' not in src:
        return screen
    region = QRect(*src['region']).translated(screen.topLeft())
    if not screen.contains(region):
        raise ValueError('Live region outside its monitor')
    return region


def _outputs(spec, screens):
    if 'monitors' not in spec:
        destination = dict(monitor=spec['monitor'])
        if 'output' in spec:
            destination['region'] = spec['output']
        return {spec['monitor']: _region(destination, screens)}
    selection = spec['monitors']
    indices = range(len(screens)) if selection == 'all' else selection
    return {i: _region(dict(monitor=i), screens) for i in indices}


def validate_geometry(spec, screens):
    outputs = _outputs(spec, screens)
    if not outputs or any('monitor' in v and v['monitor'] not in outputs for v in spec.get('views', [])):
        raise ValueError('Unknown live destination monitor')
    total = 0
    for rect in outputs.values():
        check_size(rect.width(), rect.height())
        total += rect.width() * rect.height()
        # A shared desktop pixel cannot be hidden on just one of two overlapping screens.
        if 'monitors' in spec and any(rect.intersects(s) for j, s in enumerate(screens) if j not in outputs):
            raise ValueError('Live destination overlaps an unselected monitor')
    if total > MAX_PIXELS:
        raise ValueError('Combined live output exceeds 32 megapixels')
    _check_sources(spec['sources'], screens)


def _check_sources(sources, screens, images=None):
    # Count named inputs, including layer-only variants, before allocating their images.
    total = 0
    for src in sources:
        if 'monitor' in src:
            region = _region(src, screens)
        elif 'region' in src:
            region = QRect(*src['region'])
        elif images is not None:
            image = images[src['window'], src['pid']]
            if isinstance(image, Exception):
                raise image
            region = image.rect()
        else:
            continue  # Whole windows can change size between captures.
        check_size(region.width(), region.height())
        total += region.width() * region.height()
    if total > MAX_SOURCE_PIXELS:
        raise ValueError('Live source budget exceeded: 256 MiB of RGBA inputs per task')


def _snapshot(image):
    return QImage(image) if image is not None else None


@dataclass
class Scene:
    annotations: QImage | None
    temporary: QImage | None
    drawing_ids: set
    layers: dict
    public_layers: dict
    local_viewers: set
    order: dict
    clown: bool
    excluded: set


class Stream:
    def __init__(self, task, screens, callback_ready):
        self.task = task
        self.callback_ready = callback_ready
        self.cancelled = False
        self.expires = math.inf
        self.outputs = _outputs(task.spec, screens)
        self.bounds = QRect()
        for rect in self.outputs.values():
            self.bounds = self.bounds.united(rect)
        x, y, width, height = self.bounds.getRect()
        self.size = width, height
        self.worker = None
        if 'code' in task.spec:
            monitors = {i: r.getRect() for i, r in self.outputs.items()} if 'monitors' in task.spec else {}
            self.worker = LiveWorker(task.spec['code'], monitors=monitors, origin=(x, y) if monitors else (0, 0))
        self.pending = None
        self.sync_frames = None
        self.drawings = []
        self.events = []
        self.intents = []
        self.requested = {'set_keys': [], 'set_buttons': []}
        self.due = 0
        self.started = None
        self.count = self.skipped = self.callbacks = 0

    def needs_frame(self):
        if self.pending is None:
            return True
        # A pending callback can only be bypassed by a view of current source pixels.
        spec = self.task.spec
        return not spec.get('sync') and any('source' in view and 'type' not in view
                                            for view in spec.get('views', []) + self.drawings)

    def finish_callback(self):
        if self.pending is None or not self.pending.done():
            return False
        future, self.pending = self.pending, None
        self.drawings, event, actions, self.outbox = future.result()
        self.intents = actions
        self.submitted = self.pending_at
        if self.task.spec.get('simulate') and actions:
            preview = '  '.join(f'{op} {value}' for op, value in actions)
            label = dict(type='text', x=8, y=22, size=16, color='#f7b955', text='Simulation: ' + preview[:220])
            if 'monitors' in self.task.spec:
                label['monitor'] = next(iter(self.outputs))
            self.drawings.append(label)
        self.callbacks += 1
        if event and self.dispatch is not None:
            # The next frame can replace the dispatch before this event is published.
            self.events.append((event, self.dispatch.hops))
        return True

    def submit(self, frames, elapsed, captured_at, inputs):
        self.pending_at = self.observed_at
        self.dispatch = None
        self.pending = self.worker.submit(frames, self.size, elapsed, captured_at, inputs)
        self.pending.add_done_callback(lambda _: self.callback_ready.emit())
        if self.task.spec.get('sync'):
            self.sync_frames = frames

    def render(self, frames, paint, gpu):
        spec = self.task.spec
        display = self.sync_frames if self.worker and spec.get('sync') else frames
        if display is None:
            return None
        views = spec.get('views', []) + self.drawings
        if not views and not self.callbacks:
            return None
        if 'monitors' in spec:
            return compose_monitors(self.outputs, self.bounds, display, views, paint, gpu)
        return compose(self.size, display, views, paint, gpu)


def _desktop_key(src):
    if 'window' in src:
        return src['window'], src['pid']
    if 'desktop' in capture_options(src)[0]:
        return src['monitor']


def _requests(streams, screens):
    requests = {}
    for stream in streams:
        for src in stream.task.spec['sources']:
            key = _desktop_key(src)
            if key is None:
                continue
            if 'window' in src:
                region = QRect(*src['region']) if 'region' in src else None
            else:
                region = _region(src, screens)
            # A whole client has no fixed size and subsumes any crops of that client.
            previous = requests.get(key, QRect())
            requests[key] = None if previous is None or region is None else previous.united(region)
    return requests


class FrameBatch:
    """Read the bounds of requested regions once per window or monitor, before layer selection."""
    def __init__(self, streams, screens, scene):
        self.streams = streams
        self.screens = screens
        self.scene = scene
        self.requests = _requests((s for s, _ in streams), screens)
        self.images = {}
        self.cache = {}
        self.acquired = set()

    def grab(self, capture):
        self.images = capture.grab(self.requests, self.scene.excluded)
        surfaces = {key for key, image in self.images.items() if not isinstance(image, Exception)}
        for stream, _ in self.streams:
            if any(_desktop_key(src) in surfaces for src in stream.task.spec['sources']):
                self.acquired.add(stream)

    def source(self, src, desktop, viewer):
        layers, color = capture_options(src, 'original')
        scene = self.scene
        clown = color == 'clown' or color == 'inherit' and scene.clown
        window = 'window' in src
        key = (src['window'], src['pid']) if window else src['monitor']
        local = viewer in scene.local_viewers and layers != {'desktop'}
        cache_key = key, tuple(src.get('region', ())), layers, clown, local
        if cache_key in self.cache:
            return self.cache[cache_key]
        image = None
        if 'desktop' in layers:
            image = self.images[key]
            if isinstance(image, Exception):
                raise image
            if window:
                crop = QRect(*src['region']) if 'region' in src else image.rect()
            else:
                crop = _region(src, self.screens)
            if self.requests[key] is not None:
                crop = crop.translated(-self.requests[key].topLeft())
            if not image.rect().contains(crop):
                raise ValueError('Live source crop no longer fits')
            if image.rect() != crop:
                image = image.copy(crop)
        if layers != {'desktop'}:
            for layer in layers:
                if layer.startswith('task:') and layer[5:] not in scene.drawing_ids:
                    raise ValueError('Expected a non-live drawing task; live feedback is disabled')
            rect = _region(src, self.screens).getRect()
            drawings = scene.layers if local else scene.public_layers
            image = desktop.compose_capture(layers, image, scene.annotations, rect, desktop.geometry,
                                            scene.temporary, drawings, scene.order)
        if clown:
            image = desktop.recolor_capture(image)
        self.cache[cache_key] = image
        return image


class LiveEngine(QObject):
    ready = Signal()
    callback_ready = Signal()

    def __init__(self, manager):
        super().__init__()
        self.manager = manager
        self.desktop = manager.desktop
        self.streams = {}
        self.pool = ThreadPoolExecutor(1, thread_name_prefix='live-capture')
        self.capture = None
        self.surface = GLCanvas.surface()
        self.gpu = GLCanvas(self.surface)
        self.pending = None
        self.closed = False
        self.timer = QTimer(self)
        self.timer.setTimerType(Qt.TimerType.PreciseTimer)
        self.timer.setSingleShot(True)
        self.timer.timeout.connect(self.advance)
        self.ready.connect(self.collect, Qt.ConnectionType.QueuedConnection)
        self.callback_ready.connect(self.callbacks, Qt.ConnectionType.QueuedConnection)

    def changed(self, old, new):
        if self.closed:
            return
        previous = self.streams.pop((old or new).id, None)
        if previous:
            previous.cancelled = True
            if previous.worker:
                previous.worker.close()
        if new and not new.waiting and new.visible and new.status == 'running':
            self.streams[new.id] = Stream(new, self.manager.screens, self.callback_ready)
        if not self.streams:
            self.timer.stop()
            self.pool.submit(self._release)
            return
        if previous:
            self.pool.submit(self._retain, _requests(self.streams.values(), self.manager.screens))
        if self.pending is None:
            self.timer.start(0)

    def _retain(self, requests):
        if not requests:
            self._release()
        elif self.capture is not None:
            self.capture.retain(requests)

    def _release(self):
        self.gpu.close()
        if self.capture is not None:
            self.capture.close()
            self.capture = None

    def close(self):
        if self.closed:
            return
        self.closed = True
        self.timer.stop()
        if self.pending is not None:
            self.pending[0].cancel()
        for stream in self.streams.values():
            stream.cancelled = True
            if stream.worker:
                stream.worker.close(wait=True)
        self.streams.clear()
        self.pool.submit(self._release)
        self.pool.shutdown(wait=True)
        # A grab already running at cancellation can still acquire pixels.
        self.collect()
        if self.surface is not None:
            self.surface.destroy()

    def _scene(self, streams):
        overlay = self.desktop.overlay
        # All live layers are excluded, including indirect cycles through other monitors.
        drawing_ids = {k for k, t in self.manager.tasks.items() if t.kind != 'live' and not t.detector}
        layers = {k: v for k, v in self.manager.layers.items() if k in drawing_ids}
        local = {s.task.id for s, _ in streams if self.manager.local_only(s.task.id)}
        inherit = any(src.get('color_mode') == 'inherit' for stream, _ in streams
                      for src in stream.task.spec['sources'])
        return Scene(_snapshot(overlay.annotation_canvas), _snapshot(overlay.temporary_canvas), drawing_ids, layers,
                     self.manager.public_layers(layers), local,
                     overlay.canvas_z.copy(), inherit and self.desktop.conversation_window.clown_vision_enabled(),
                     self.desktop.capture_exclusions())

    def _produce(self, batch):
        if any(s.cancelled or time.monotonic() >= s.expires for s, _ in batch.streams):
            return []
        if batch.requests:
            if self.capture is None:
                self.capture = XCapture()
            batch.grab(self.capture)
        captured_at = time.monotonic()
        results = []
        for stream, elapsed in batch.streams:
            submission = None
            try:
                if stream.cancelled or time.monotonic() >= stream.expires:
                    continue
                sources = stream.task.spec['sources']
                _check_sources(sources, batch.screens, batch.images)
                frames = {}
                for src in sources:
                    frames[src['name']] = batch.source(src, self.desktop, stream.task.id)
                    batch.acquired.add(stream)  # Includes layer-only sources without an X11 grab.
                result = stream.render(frames, self.manager.paint, self.gpu)
                if stream.worker and stream.pending is None:
                    submission = frames, elapsed, captured_at
                stream.renderer = self.gpu.backend
                stream.transport = ('layers' if not batch.requests else
                                    'shm' if self.capture.shm is not None else 'x11')
            except Exception as exc:
                result = exc
            results.append((stream, result, submission))
        return results

    def _schedule(self):
        if self.streams and not self.closed:
            delay = min(s.due for s in self.streams.values()) - self.manager.clock()
            self.timer.start(max(0, math.ceil(1000 * delay)))

    def _deliver_events(self, stream):
        for event, hops in stream.events:
            stream.task.event_hops = hops
            self.manager.emit(stream.task, event)
        stream.events.clear()

    def _failed(self, stream, exc, *, hops=0):
        task = stream.task
        self.manager.release_task(task)
        # A failed acquisition can bypass render even though the previous frame finished.
        future = stream.pending
        if future and future.done() and not future.cancelled() and future.exception() is None:
            stream.finish_callback()
        self._deliver_events(stream)
        task.event_hops = hops
        self.manager.fail(task, exc)
        task.asset = None
        self.manager.refresh(task)
        self.changed(task, None)
        self.desktop.control_bridge.access.refresh_inputs()

    def _layout(self):
        screens = checked_screens(self.desktop)
        if ([s.geometry() for s in screens] != self.manager.screens or
                any(s.devicePixelRatio() != 1 for s in screens)):
            raise RuntimeError('Live capture requires unchanged monitor layout and 1:1 Qt scaling')
        return screens

    def layout_current(self):
        try:
            self._layout()
        except (PermissionError, RuntimeError):
            return False
        return not self.closed

    @Slot()
    def callbacks(self):
        # Render owns the stream until collect. Actions must not wait for, or cost, another frame.
        bridge = self.desktop.control_bridge
        if self.closed or self.pending is not None or bridge.stopped or bridge.cancelled.is_set():
            return
        for stream in list(self.streams.values()):
            task = stream.task
            if (stream.cancelled or not stream.pending or not stream.pending.done()
                    or time.monotonic() >= stream.expires or not self.manager.permitted(task)):
                continue
            try:
                self._layout()
                stream.finish_callback()
                self.manager.send_outbox(task, stream.outbox, dispatch=stream.dispatch)
                stream.outbox = []
                if stream.intents:
                    self.manager.deliver(stream)
                    stream.intents = []
                if stream.cancelled:
                    continue
                for kind in ('python', 'capture'):
                    g = self.manager.permissions.get(task.id, kind)
                    if self.manager.permissions.consumed(g):
                        self._deliver_events(stream)
                        self.manager.permissions.finish(g)
            except Exception as exc:
                self._failed(stream, exc, hops=stream.dispatch.hops)

    @Slot()
    def advance(self):
        bridge = self.desktop.control_bridge
        if self.closed or self.pending is not None or bridge.stopped or bridge.cancelled.is_set():
            return
        self.callbacks()
        now = self.manager.clock()
        due = [(s, round(s.task.seconds(now)*1000)) for s in self.streams.values() if s.due <= now]
        if not due:
            self._schedule()
            return
        store = self.manager.permissions
        captures = {}
        try:
            screens = self._layout()
            active = []
            for stream, elapsed in due:
                spec = stream.task.spec
                rate = spec.get('fps', 'auto')
                if rate == 'auto':
                    fastest = max(screens[i].refreshRate() or 60 for i in stream.outputs)
                    rate = min(360, max(1, fastest))
                if stream.started is None:
                    stream.started = stream.due = now
                skipped = int((now - stream.due) * rate)
                stream.skipped += skipped
                stream.due += (skipped + 1) / rate
                submit = stream.worker and stream.pending is None
                kinds = ('capture',) if spec['sources'] else ()
                if stream.pending and spec['sources']:
                    capture = self.manager.permissions.get(stream.task.id, 'capture')
                    if not capture or store.consumed(capture):
                        stream.skipped += 1
                        continue
                preflight = kinds + (('python',) if submit else ())
                if stream.needs_frame() and self.manager.reserve(stream.task, check_only=preflight):
                    if spec['sources']:
                        grant = store.require(stream.task.id, 'capture')
                        captures[stream] = grant, store.reserve_capture(grant)
                    stream.observed_at = time.monotonic_ns()
                    stream.expires = min((g.since + g.terms.seconds
                                          for (owner, kind), g in self.manager.permissions.grants.items()
                                          if owner == stream.task.id and kind not in WRITES and g.terms.seconds
                                          and g.enabled), default=math.inf)
                    active.append((stream, elapsed))
                else:
                    stream.skipped += 1
            if not active:
                self._schedule()
                return
            batch = FrameBatch(active, self.manager.screens, self._scene(active))
            future = self.pool.submit(self._produce, batch)
            self.pending = future, batch, captures, bridge.cancelled, now
            future.add_done_callback(lambda _: self.ready.emit())
        except Exception as exc:
            for grant, pool in captures.values():
                store.settle_capture(grant, pool, False)
            for stream, _ in due:
                self._failed(stream, exc)
            self._schedule()

    @Slot()
    def collect(self):
        if self.pending is None:
            return
        future, batch, captures, token, start = self.pending
        if not future.done():
            return
        self.pending = None
        # A single batch is in flight. Settle its original grants before any
        # layout or delivery rejection, never against a replacement stream.
        store = self.manager.permissions
        for stream, (grant, pool) in captures.items():
            store.settle_capture(grant, pool, stream in batch.acquired)
        if self.closed:
            return
        try:
            screens = self._layout()
            results = future.result()
        except Exception as exc:
            results = [(s, exc, None) for s, _ in batch.streams]
        now = self.manager.clock()
        for stream, result, submission in results:
            task = stream.task
            if (token.is_set() or self.streams.get(task.id) is not stream or not self.manager.permitted(task)
                    or time.monotonic() >= stream.expires):
                continue
            if isinstance(result, Exception):
                self._failed(stream, result)
                continue
            # Only the GUI thread can validate the current QScreens before disclosing pixels.
            if submission:
                if not self.manager.reserve(task, check_only=('python',)):
                    stream.skipped += 1
                    continue
                try:
                    on_delivery = []
                    inputs = self.manager.observations(task, on_delivery)
                    if task.spec.get('worker_windows'):
                        inputs['work_areas'] = {i: screens[i].availableGeometry().getRect() for i in stream.outputs}
                    if stream.cancelled or token.is_set() or time.monotonic() >= stream.expires:
                        continue
                    python = store.require(task.id, 'python')
                    stream.submit(*submission, inputs)
                    store.sent(python)
                    for commit in on_delivery:
                        commit()
                    stream.dispatch = self.manager.bus.dispatch(task.id, inputs.get('messages'))
                except Exception as exc:
                    self._failed(stream, exc)
                    continue
            if result is None:
                continue
            stream.count += 1
            elapsed = max(0.001, now - stream.started)
            task.metrics = dict(frames=stream.count, fps=round((stream.count - 1)/elapsed, 1),
                                skipped=stream.skipped, render_ms=round((now - start)*1000, 1),
                                callbacks=stream.callbacks, renderer=stream.renderer, capture=stream.transport)
            task.asset = result
            task.updated = self.manager.wall()
            self.manager.refresh(task)
            self._deliver_events(stream)
        for stream in batch.acquired:
            if stream.cancelled or token.is_set() or time.monotonic() >= stream.expires:
                store.finish(captures[stream][0])
        self.callbacks()
        self._schedule()
