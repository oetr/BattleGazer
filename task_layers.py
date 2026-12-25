"""Small cached images positioned in desktop coordinates, independent of freehand annotations."""

from collections import deque
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime
import json
import math
from pathlib import Path
import re
import sys

import cv2
import numpy as np
from PySide6.QtCore import QPoint, QRect, Qt
from PySide6.QtGui import QColor, QFont, QFontMetrics, QImage, QImageReader, QPainter, QRegion

from desktop_control import CANVAS_Z, DRAWINGS, MESSAGE_TOOLS, checked_screens
from local_tasks import LIST_SECTIONS, Task, TaskManager, VISUAL, validate_command
from permissions import AGENT
from live_capture import list_windows
from live_tasks import LiveEngine, validate_geometry
from task_callbacks import TaskCallback


PICTURES = Path.home() / ".local" / "share" / "battlegazer" / "pictures"
MAX_LAYER_PIXELS = 4096 * 2160


def load_picture(name):
    if not isinstance(name, str) or not re.fullmatch(r"[\w .-]{1,76}\.png", name):
        raise ValueError("Use a PNG name from task_list")
    path = PICTURES / name
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 8 * 1024**2:
        raise ValueError("Choose a local task picture up to 8 MiB")
    reader = QImageReader(str(path), b"png")
    reader.setAutoDetectImageFormat(False)
    size = reader.size()
    if not size.isValid() or max(size.width(), size.height()) > 4096 or size.width() * size.height() > MAX_LAYER_PIXELS:
        raise ValueError("Invalid or oversized task picture")
    image = reader.read()
    if image.isNull():
        raise ValueError("Invalid task picture")
    return image


def canvas(width, height):
    if width * height > MAX_LAYER_PIXELS:
        raise ValueError("Task layer exceeds pixel limit")
    image = QImage(width, height, QImage.Format.Format_ARGB32_Premultiplied)
    if image.isNull():
        raise ValueError("Cannot allocate task layer")
    image.fill(Qt.GlobalColor.transparent)
    return image


@dataclass
class Layer:
    z_index: int
    parts: list[tuple[QImage, QPoint, QRect | None]]
    layout_current: Callable[[], bool] | None = None


def _restore_order(items, identifiers):
    # Equal z indices paint in task creation order, even for layers that appear late.
    for identifier in identifiers:
        if identifier in items:
            items[identifier] = items.pop(identifier)


def paint_layers(painter, annotations, temporary, layers, canvas_z, selected=DRAWINGS):
    stack = [Layer(canvas_z[name], [(image, QPoint(), None)])
             for name, image in (("annotations", annotations), ("temporary", temporary))
             if name in selected and isinstance(image, QImage)]
    stack.extend(layer for identifier, layer in layers.items()
                 if "tasks" in selected or f"task:{identifier}" in selected)
    for layer in sorted(stack, key=lambda item: item.z_index):
        if layer.layout_current and not layer.layout_current():
            continue
        for image, position, clip in layer.parts:
            painter.save()
            if clip is not None:
                painter.setClipRect(clip, Qt.ClipOperation.IntersectClip)
            painter.drawImage(position, image)
            painter.restore()


def time_text(task, now, wall):
    if task.kind == "clock":
        return datetime.fromtimestamp(wall).strftime(task.spec.get("format", "%H:%M:%S"))
    seconds = task.seconds(now)
    if task.kind == "countdown":
        seconds = max(0, math.ceil(task.spec["duration_ms"] / 1000 - seconds))
    hours, seconds = divmod(int(seconds), 3600)
    minutes, seconds = divmod(seconds, 60)
    return f"{hours:02}:{minutes:02}:{seconds:02}"


from task_access import TaskAccess, contracts


class LayerTasks(TaskAccess, TaskManager):
    def __init__(self, desktop, paint, *, detached=False, **options):
        enabled = getattr(desktop.control_bridge, "python_mode", None) in ("observe", "control")
        super().__init__(desktop.control_bridge.profile, python_enabled=enabled, **options)
        self.desktop = desktop
        self.paint = paint
        self.layers = desktop.overlay.task_layers
        self.screens = [QRect(*rect) for rect in desktop.screen_geometries]
        self.origin = QPoint(*desktop.geometry[:2])
        self.positions = deque(maxlen=150)
        self.pointer = None
        self.pointer_scope = None
        self.captures = None
        self.settings = None
        self.bulk_removal = False
        self.restore_errors = []
        self.pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="task-callback") if enabled else None
        self.inflight = {}
        self.native_ready = set()
        self.live = None
        if detached:
            self.permissions = desktop.control_bridge.permissions
            self.init_messaging()
        else:
            self.bind_permissions()

    def stage_workspace(self, definitions):
        """Prepare every asset and contract without publishing layers or requesting access."""
        staged = LayerTasks(self.desktop, self.paint, detached=True, clock=self.clock, wall=self.wall)
        try:
            for record in sorted(definitions, key=lambda r: 'source_id' in r['spec']):
                task = Task(record['id'], record['spec'], None, self.clock(), self.wall(),
                            visible=record['visible'], status='suspended', waiting=True)
                staged.prepare(task)
                task.requirements = tuple(contracts(task))
                staged.tasks[task.id] = task
            _restore_order(staged.tasks, (r['id'] for r in definitions))
            if any(t.kind == 'live' for t in staged.tasks.values()):
                staged.live = LiveEngine(staged)
            return staged
        except Exception:
            staged.close()
            raise

    def open_store(self, settings, layout):
        self.layout = layout
        self.store_key = f"tasks/{self.profile.value}"
        try:
            saved = settings.value(self.store_key)
            if saved:
                data = json.loads(saved)
                if data["version"] != 1 or data["layout"] != layout:
                    raise ValueError("Saved tasks skipped: layout or version changed")
                records = data["tasks"]
                for record in sorted(records, key=lambda r: "source_id" in r["spec"]):
                    try:
                        self.restore(record)
                    except Exception as exc:
                        self.restore_errors.append(str(exc)[:160])
                # Loading event sources first must not move callbacks above later drawings.
                _restore_order(self.tasks, (r["id"] for r in records if isinstance(r.get("id"), str)))
        except Exception as exc:
            self.restore_errors.append(str(exc)[:160])
        self.settings = settings
        self.next_save = self.clock() + 10

    def restore(self, record):
        # Access granted later must not start a restored job either.
        if record['status'] == 'running':
            record = dict(record, status='suspended')
        super().restore(record)

    def save(self, *, changed=False):
        if self.settings is None:
            return
        items = self.snapshot()
        if items or changed:
            data = dict(version=1, layout=self.layout, tasks=items)
            self.settings.setValue(self.store_key, json.dumps(data, allow_nan=False))
        self.next_save = self.clock() + 10

    def close(self):
        self.drop_links()
        self.native_ready.clear()
        if self.live is not None:
            self.live.close()
        for _, job, _, _, _ in self.inflight.values():
            job.cancelled.set()
        if self.pool:
            self.pool.shutdown(wait=True, cancel_futures=True)
        self.inflight.clear()
        self.save()
        # Shutdown also uses the Stop path; don't overwrite the user's running/paused choices.
        self.settings = None

    def label_image(self, task, text):
        elements = task.spec['elements']
        if text is not None:
            elements = elements.copy()
            index = next(i for i, element in enumerate(elements) if element['type'] == 'text')
            elements[index] = dict(elements[index], text=text)
        return self.drawing(task, elements)

    def drawing(self, task, elements):
        screen = self.screens[task.spec.get("monitor", 0)]
        image = canvas(screen.width(), screen.height())
        if any(isinstance(e, dict) and len(str(e.get("text", ""))) > 512 for e in elements):
            raise ValueError("Task labels must be at most 512 characters")
        self.paint(image, (0, 0), {"elements": elements})
        # Preserve the original coordinates for unanchored drawings, but align
        # the ink rather than an entire monitor when anchoring or following.
        pixels = np.frombuffer(image.constBits(), np.uint8).reshape(image.height(), image.width(), 4)
        alpha = cv2.extractChannel(pixels, 3 if sys.byteorder == "little" else 0)
        x, y, width, height = cv2.boundingRect(alpha)
        compact = image.copy(x, y, max(1, width), max(1, height))
        compact.setOffset(QPoint(x, y))
        return compact

    def execute(self, name, args):
        if name in MESSAGE_TOOLS:
            validate_command(name, args, self.profile, self.python_enabled)
            self.permissions.expire()
            if name == 'task_link':
                return self.request_link(args)
            if name == 'task_receive':
                return dict(messages=self.read_mail(AGENT))
            return self.send_agent(args)
        # A source edit can advance a consumer's contract independently of its task revision.
        previous = {key: t.contract_revision for key, t in self.tasks.items()} if name != 'task_list' else {}
        result = super().execute(name, args)
        include = args.get('include', LIST_SECTIONS)
        if 'permissions' in include:
            items = {item['id']: item for item in result.get('tasks', [result])
                     if not item.get('removed') and not item.get('local_only')}
            for item in items.values():
                item['permissions'] = []
            for (who, kind), grant in self.permissions.grants.items():
                if who in items and self.permissions.active(grant):
                    items[who]['permissions'].append(kind)
        retarget = (name == 'task_update' and result.get('kind') == 'live'
                    and {'monitor', 'monitors'}.intersection(args['change']))
        if name == 'task_start' or retarget or (name == 'task_update' and self.permissions.rules
                                               and not result.get('removed')):
            task = self.tasks[result['id']]
            if previous.get(task.id) != task.contract_revision:
                self.request_access(task.id, [])
        if name != 'task_list' and not result.get('local_only') and (request := self.permissions.pending.get(result['id'])):
            result['pending'] = request.id
        if name == "task_list":
            if 'links' in include:
                owners = {item['id'] for item in result['tasks'] if not item.get('local_only')}
                result['links'] = [r.describe(active) for r, active in self.links.items()
                                   if r.sender in owners or r.recipient in owners]
            if 'messages' in include:
                for item in result['tasks']:
                    if not item.get('local_only') and (box := self.bus.boxes.get(item['id'])):
                        item['mailbox'] = box.stats(self.clock())
            if args.get("windows"):
                result["windows"] = list_windows()
            if 'assets' not in include:
                return result
            result["restore_errors"] = self.restore_errors
            result["canvas_z"] = dict(getattr(self.desktop.overlay, "canvas_z", CANVAS_Z))
            result["pictures"] = sorted(p.name for p in PICTURES.glob("*.png")
                                        if not p.is_symlink() and p.is_file())[:100]
        return result

    def _check_restore(self, fields):
        if self.permissions.session_only and fields.get('restore') is True:
            raise ValueError('Restore on launch is unavailable in workspaces. Only the user can save changes in Workspaces.')

    def update(self, identifier, revision, change):
        # Restore-only changes skip task preparation.
        if isinstance(change, dict):
            self._check_restore(change)
        return super().update(identifier, revision, change)

    def prepare(self, task):
        super().prepare(task)
        spec = task.spec
        self._check_restore(spec)
        if spec.get("monitor", 0) >= len(self.screens):
            raise ValueError("Unknown monitor")
        if task.kind == "live":
            if (not spec.get('simulate') and self.permissions.python_mode != 'control' and
                    any(i['kind'].endswith('_write') for i in spec.get('inputs', []))):
                raise ValueError('Live input control requires the control sandbox')
            validate_geometry(spec, self.screens)
            primitives = [view for view in spec.get("views", []) if "type" in view]
            if primitives:
                self.paint(None, (0, 0), {"elements": primitives})
            task.next_tick = math.inf
            return
        if "region" in spec:
            x, y, w, h = spec["region"]
            monitor = self.screens[spec["monitor"]]
            if x + w > monitor.width() or y + h > monitor.height():
                raise ValueError("Task crop is outside its monitor")
            rates = [t.spec for t in self.tasks.values() if "region" in t.spec and t.id != task.id] + [spec]
            if (sum(s.get("fps", 2) for s in rates) > 20 or
                    sum(s["region"][2] * s["region"][3] * s.get("fps", 2) for s in rates) > 4000000):
                raise ValueError("Background sampling budget exhausted")
        if not QColor(spec.get("color", "white")).isValid():
            raise ValueError("Invalid task color")
        if task.kind == "picture":
            task.asset = load_picture(spec["image"])
        elif task.kind == "drawing":
            task.asset = self.label_image(task, task.display_text)
        elif task.kind == "pointer_trail":
            size = spec.get("size", 10)
            task.asset = canvas(size, size)
            self.paint(task.asset, (0, 0), {"elements": [
                dict(type="line", x1=x, x2=size-x, y1=y, y2=size-y,
                     stroke_width=max(1, size // 5), color=spec.get("color", "gold"))
                for x, y in ((size // 2, 0), (0, size // 2))]})
        elif task.kind in VISUAL:
            if task.kind == "clock" and re.search(r"%(?![%aAbBcdHIjmMpSUwWxXyYZz])", spec.get("format", "")):
                raise ValueError("Use simple strftime directives such as %H:%M:%S")
            self.render_time(task, self.clock())
        self.check_budget(task, task.asset)

    def check_budget(self, task, image):
        others = sum(t.asset.sizeInBytes() for t in self.tasks.values()
                     if t.id != task.id and t.asset is not None and t.kind != "live")
        if image is not None and others + image.sizeInBytes() > 128 * 1024**2:
            raise ValueError("Task image budget exhausted")

    def render_time(self, task, now):
        text = time_text(task, now, self.wall())
        if task.asset is not None and task.state.get("text") == text:
            return False
        font = QFont()
        font.setPixelSize(task.spec.get("size", 24))
        bounds = QFontMetrics(font).boundingRect(text).adjusted(-3, -3, 3, 3)
        if not text or bounds.width() > 4096:
            raise ValueError("Empty or oversized clock display")
        image = canvas(bounds.width(), bounds.height())
        self.check_budget(task, image)
        self.paint(image, (0, 0), {"elements": [dict(type="text", text=text, x=-bounds.x(), y=-bounds.y(),
                   size=font.pixelSize(), color=task.spec.get("color", "white"))]})
        task.asset = image
        task.state["text"] = text
        return True

    def public_layers(self, layers):
        return {owner: layer for owner, layer in layers.items() if owner in self.tasks and not self.local_only(owner)}

    def position(self, task):
        spec, image = task.spec, task.asset
        if 'monitors' in spec:
            return [(frame, self.screens[i].topLeft() - self.origin, self.screens[i].translated(-self.origin))
                    for i, frame in image.items()]
        anchor = spec.get("anchor", "top_left")
        screen = self.screens[spec.get("monitor", 0)]
        if task.kind == "live":
            point = screen.topLeft() + QPoint(*spec.get("output", [0, 0])[:2])
            return [(image, point - self.origin, screen.translated(-self.origin))]
        if anchor == "pointer":
            if self.pointer is None or self.pointer_scope is not self.privacy.scope:
                return []
            screen = next((s for s in self.screens if s.contains(self.pointer)), None)
            if screen is None:
                return []
            point = self.pointer
        else:
            dx, dy = screen.width() - image.width(), screen.height() - image.height()
            point = screen.topLeft() + QPoint(dx if anchor.endswith("right") else 0,
                                             dy if anchor.startswith("bottom") else 0)
            if anchor == "center":
                point += QPoint(dx // 2, dy // 2)
            elif "anchor" not in spec and task.kind in ("drawing", "custom_python"):
                point += image.offset()
        return [(image, point + QPoint(*spec.get("offset", [0, 0])) - self.origin, screen.translated(-self.origin))]

    def trail(self, task, now):
        cutoff = now - task.spec.get("delay_ms", 340) / 1000
        parts = []
        for at, point in reversed(self.positions):
            if at < task.since or cutoff - at > .45:
                break
            if at > cutoff:
                continue
            screen = next((s for s in self.screens if s.contains(point)), None)
            if screen is not None:
                age = (cutoff - at) / .45
                size = max(1, round(task.asset.width() * (1 - age)))
                drift = QPoint(round(8 * math.sin(at * 92) * age), round(20 * age))
                parts.append((task.asset.scaled(size, size), point - self.origin + drift, screen.translated(-self.origin)))
        return parts

    def check_live_layout(self):
        # A paused task keeps its pixels but has no stream to notice a changed layout.
        if self.live is not None and not self.live.layout_current():
            for task in self.tasks.values():
                if task.kind == 'live' and task.asset is not None:
                    self.refresh(task)

    def refresh(self, task):
        old = self.layers.get(task.id)
        layout_current = self.live.layout_current if task.kind == 'live' else None
        if task.asset is not None and layout_current and not layout_current():
            task.asset, task.metrics = None, {}
        if task.waiting or task.asset is None or not task.visible or task.status == "suspended":
            self.layers.pop(task.id, None)
        elif task.kind == "pointer_trail" and task.status == "paused" and task.id in self.layers:
            # The live pointer history no longer represents the frozen trail.
            self.layers[task.id].z_index = task.z_index
        else:
            parts = self.trail(task, self.clock()) if task.kind == "pointer_trail" else self.position(task)
            inserted = task.id not in self.layers
            self.layers[task.id] = Layer(task.z_index, parts, layout_current)
            if inserted:
                _restore_order(self.layers, self.tasks)
        if task.kind == 'live':
            dirty = QRegion() if 'monitors' in task.spec else QRect()
            for layer in (old, self.layers.get(task.id)):
                if layer:
                    for image, point, clip in layer.parts:
                        dirty = dirty.united(QRect(point, image.size()).intersected(clip))
            if not dirty.isEmpty():
                self.desktop.overlay.update(dirty)
        else:
            self.desktop.overlay.update()

    def suspend(self):
        self.drop_links()
        self.native_ready.clear()
        super().suspend()

    def fail(self, task, exc):
        if self.tasks.get(task.id) is task:
            self.drop_links(task.id)
        super().fail(task, exc)

    def remove_selected(self, targets):
        # Check the whole selection before the first removal. Save one snapshot, even for an empty store.
        selected = [self.at_revision(*target) for target in targets]
        self.bulk_removal = True
        try:
            for task in selected:
                self.changed(task, None)
        finally:
            self.bulk_removal = False
            if any(task.spec.get('restore') for task in selected):
                self.save(changed=True)

    def changed(self, old, new):
        self.update_authority(old, new)
        if old and (not new or new.status != 'running' or new.kind == 'live' and not new.visible):
            self.drop_links(old.id)
            if not new:
                self.bus.forget(old.id)
                self.native_ready.discard(old.id)
        if old is not None and old.id in self.inflight:
            self.inflight[old.id][1].cancelled.set()
        super().changed(old, new)
        if old and new and old.status != new.status and {old.status, new.status} & {'paused', 'suspended'}:
            self.refresh_consumers(new)
        if (new or old).kind == "live":
            if self.live is None:
                self.live = LiveEngine(self)
            self.live.changed(old, new)
            self.desktop.control_bridge.access.refresh_inputs()
        if new is not None:
            # Only bind new authority once both the revision and its stream manager are current.
            if not old or new.contract_revision != old.contract_revision:
                self.cover_task(new)
                if old and not self.permissions.paused:
                    # The source edit also replaced each consumer's contract.
                    # Request only what saved access cannot cover for that revision.
                    for consumer in self.consumers(new):
                        self.request_access(consumer.id, [])
            elif old.status != 'running' and new.status == 'running' and not self.permissions.paused:
                self.request_access(new.id, [], resume=True)
            self.refresh(new)
        else:
            self.layers.pop(old.id, None)
            self.desktop.overlay.update()
        if not self.bulk_removal and any(t and t.spec.get("restore") for t in (old, new)):
            self.save(changed=True)

    def frame(self, point):
        if self.captures is not None:
            return  # A clean capture can pump the Qt event loop.
        self.expire_deferred()
        if not self.tasks and not self.inflight:
            self.positions.clear()
            return
        if any(t.kind == 'live' and t.status == 'paused' and t.asset is not None for t in self.tasks.values()):
            self.check_live_layout()
        if self.pointer_scope is not self.privacy.scope:
            self.positions.clear()
            self.pointer = None
            self.pointer_scope = self.privacy.scope
        self.pointer_moved = point != self.pointer
        self.pointer = point
        if any(t.kind == "pointer_trail" and t.visible and not t.waiting and t.status == "running" for t in self.tasks.values()):
            self.positions.append((self.clock(), point))
        else:
            self.positions.clear()
        self.captures = {}
        try:
            self.collect_callbacks()
            if self.native_ready:
                self.native_messages()
            self.advance()
            if self.settings is not None and self.clock() >= self.next_save:
                self.save()
        finally:
            self.captures = None

    def sample(self, task):
        desktop = self.desktop
        monitor = task.spec["monitor"]
        x, y, w, h = task.spec["region"]
        layers, color = task.capture
        # A shared observation has no proof of focus at the instant of capture.
        key = (monitor, x, y, w, h, layers, color, self.privacy.scope, self.local_only(task.id),
               task.id if "press" in task.spec else None)
        grant = None
        bridge = desktop.control_bridge
        stopped = bridge.cancelled

        def cancelled():
            return (stopped.is_set() or bridge.stopped or self.tasks.get(task.id) is not task
                    or not self.permitted(task))

        def check_task():
            nonlocal grant
            checked_screens(desktop)
            if not cancelled() and task.approved_at is not None and self.eligible_target(task) == task.target:
                grant = task.target, task.approved_at
            if cancelled():
                raise InterruptedError("Task capture stopped")

        if cancelled() or not self.reserve(task, 'capture'):
            return None
        if 'press' in task.spec:
            self.arm_saved_tap(task)
        checked_screens(desktop)
        if key not in self.captures:
            request = dict(generation=bridge.generation, x=x, y=y, width=w, height=h,
                           layers=sorted(layers), color_mode=color)
            try:
                result = desktop.capture_monitor(monitor, request=request, raw=True, check_task=check_task, viewer=task.id)
            except InterruptedError:
                if cancelled():
                    return None
                raise
            checked_screens(desktop)
            if (result["pixel_format"] != "RGBA" or (result["width"], result["height"]) != (w, h)
                    or (result["monitor"], result["region"]["x"], result["region"]["y"]) != (monitor, x, y)):
                raise ValueError("Unexpected task frame format or region")
            if grant is not None:
                result["tap_grant"] = grant
            self.captures[key] = result
        return None if cancelled() else self.captures[key]

    def mail_ready(self, owner):
        task = self.tasks.get(owner)
        if task and 'code' not in task.spec:
            self.native_ready.add(owner)
        elif task and task.spec.get('hook') == 'on_message' and task.next_tick == math.inf:
            task.next_tick = 0

    def emit(self, task, event, **measurements):
        super().emit(task, event, **measurements)
        if not (task.detector or task.kind == 'countdown') or event == 'failed' or not self.links:
            return
        payload = dict(type=event, **task.last_event)
        items = []
        for (sender, channel), targets in self.bus.routes.items():
            if sender == task.id:
                if channel:
                    items.append(dict(channel=channel, message=payload))
                else:
                    items.extend(dict(id=target, message=payload) for target, route in targets.items()
                                 if not route.event or route.event == event)
        self.send_outbox(task, items, hops=task.event_hops)

    def native_messages(self):
        # Never call another handler from send(). Limit redraws to one per batch.
        ready, self.native_ready = self.native_ready, set()
        for owner in ready:
            task = self.tasks.get(owner)
            if not task or not self.permitted(task) or task.status not in ('running', 'finished'):
                continue
            messages = self.read_mail(owner)
            if not messages:
                continue
            box = self.bus.boxes[owner]
            if box.pending:
                self.native_ready.add(owner)
            operations = task.message_types
            replies = []
            def acknowledge(request, status):
                if request.get('reply_requested'):
                    replies.append(dict(id=request['sender'], reply_to=request['id'], message=dict(type=status)))
            label_request = None
            for msg in messages:
                kind, data = msg['type'], msg['data']
                if kind == 'ping' and not data:
                    replies.append(dict(id=msg['sender'], reply_to=msg['id'], message=dict(type='pong')))
                elif kind == 'get_status' and not data:
                    status = dict(type='status', status=task.display_status, elapsed_ms=round(task.seconds(self.clock()) * 1000))
                    replies.append(dict(id=msg['sender'], reply_to=msg['id'], message=status))
                elif kind == 'reset' and kind in operations and not data:
                    task.event_hops = box.receipts[msg['id']][1] + 1
                    task.since, task.elapsed, task.next_tick = self.clock(), 0, 0
                    task.status, task.updated = 'running', self.wall()
                    acknowledge(msg, 'applied')
                elif (kind == 'set_text' and kind in operations and set(data) == {'text'}
                      and isinstance(data['text'], str) and 0 < len(data['text']) <= 512):
                    if label_request:
                        acknowledge(label_request, 'blocked')
                    label_request = msg
                else:
                    box.counts['unsupported'] += 1
                    acknowledge(msg, 'unsupported')
            if label_request:
                text = label_request['data']['text']
                try:
                    image = self.label_image(task, text)
                    self.check_budget(task, image)
                except (ValueError, OSError):
                    box.counts['blocked'] += 1
                    acknowledge(label_request, 'blocked')
                else:
                    task.display_text = text
                    task.asset, task.updated = image, self.wall()
                    self.refresh(task)
                    acknowledge(label_request, 'applied')
            self.send_outbox(task, replies)

    def schedule_callback(self, task, now):
        if task.id in self.inflight or len(self.inflight) >= 2:
            return
        bridge = self.desktop.control_bridge
        token = bridge.cancelled
        if token.is_set() or bridge.stopped:
            return
        spec = task.spec
        task.next_tick = now + 1 / spec.get("fps", 2)
        context = dict(elapsed_ms=round(task.seconds(now) * 1000), state=task.state)
        frame = source = None
        if spec["hook"] == "on_frame":
            if not self.reserve(task, check_only=('python',)):
                return
            frame = self.sample(task)
            if frame is None:
                return
            context["region"] = spec["region"]
        elif spec["hook"] == "on_event":
            source = self.tasks.get(spec["source_id"])
            if source is None:
                raise ValueError("Callback source was removed")
            if (not self.permitted(task) or source.sequence == task.source_sequence or source.last_event is None
                    or source.last_event["revision"] != source.revision):
                return
            context["event"] = source.last_event
        on_delivery = []
        if mail := self.read_mail(task.id, on_delivery):
            context['messages'] = mail
        elif spec['hook'] == 'on_message':
            task.next_tick = math.inf
            return
        if not self.reserve(task, 'python'):
            return
        if source:
            task.source_sequence = source.sequence
        job = TaskCallback(spec["code"], spec["hook"], context, frame)
        job.grants = [self.permissions.get(task.id, k) for k in ('python', 'capture')]
        self.inflight[task.id] = task, job, self.pool.submit(job.invoke), token, source
        for commit in on_delivery:
            commit()
        job.dispatch = self.bus.dispatch(task.id, mail)
        job.source_hops = source.event_hops + 1 if source else 0

    def collect_callbacks(self):
        for identifier, (task, job, future, token, source) in list(self.inflight.items()):
            if not future.done():
                continue
            del self.inflight[identifier]
            try:
                if (job.cancelled.is_set() or token.is_set() or self.tasks.get(identifier) is not task
                        or not self.permitted(task) or source is not None and self.tasks.get(source.id) is not source):
                    continue
                result = future.result()
                image = task.asset
                if "elements" in result:
                    image = self.drawing(task, result["elements"]) if result["elements"] else None
                    self.check_budget(task, image)
                if token.is_set():
                    continue
                task.asset = image
                task.state = result.get("state", task.state)
                task.updated = self.wall()
                if "elements" in result:
                    self.refresh(task)
                if "event" in result:
                    self.emit(task, result["event"])
                self.send_outbox(task, result.get('outbox'), dispatch=job.dispatch, hops=job.source_hops)
            except Exception as exc:
                self.fail(task, exc)
            finally:
                for grant in job.grants:
                    self.permissions.finish(grant)

    def eligible_target(self, task):
        try:
            return self.desktop.task_target(task.spec)
        except Exception:
            return None  # Observation remains available without an eligible X11 window.

    def react(self, task, event, frame):
        now = self.clock()
        if task.approved_at is not None and now >= task.approved_at + 30:
            task.approved_at = task.target = None
        if task.approved_at is None and now >= task.probe_at:
            task.probe_at = now + 1
            task.target = self.eligible_target(task)
        captured_at = frame["captured_at"]
        if event != "matched" or task.approved_at is None or captured_at < task.approved_at:
            return {}
        # Consume the grant even on failure. Never retry a possibly delivered key.
        target, approved_at = task.target, task.approved_at
        task.approved_at = task.target = None
        if frame.get("tap_grant") != (target, approved_at):
            self.permissions.revoke(task.id, 'keyboard_write', 'Invalidated')
            return {"tap": "stopped", "reason": "Approved target not verified at capture"}
        try:
            self.approved_tap(task, target, min(approved_at + 30, captured_at + .25))
            return {"tap": "sent"}
        except Exception as exc:
            return {"tap": "stopped", "reason": str(exc)[:120]}

    def tick(self, task, now):
        if not self.permitted(task):
            return
        super().tick(task, now)
        if task.kind == "custom_python":
            self.schedule_callback(task, now)
            return
        if task.detector:
            task.next_tick = now + 1 / task.spec.get("fps", 2)
            result = self.sample(task)
            if result is not None:
                frame = np.frombuffer(result["pixels"], np.uint8).reshape(result["height"], result["width"], 4)
                event = task.detector.sample(task.seconds(result["captured_at"]), frame)
                task.updated = self.wall()
                action = self.react(task, event, result) if "press" in task.spec else {}
                if event:
                    self.emit(task, event, monitor=task.spec["monitor"], region=task.spec["region"],
                              **task.detector.measurements, **action)
            return
        if task.kind == "pointer_trail":
            if task.visible:
                self.refresh(task)
            else:
                task.next_tick = math.inf  # Show resets the deadline.
            return
        follows = task.spec.get("anchor") == "pointer"
        redraw = follows and self.pointer_moved
        if task.kind in ("clock", "countdown", "stopwatch"):
            if self.render_time(task, now):
                redraw = True
                task.updated = self.wall()
            if not follows:
                if task.kind == "countdown":
                    remaining = task.spec["duration_ms"] / 1000 - task.seconds(now)
                    task.next_tick = now + (remaining % 1 or 1)
                else:
                    seconds = self.wall() if task.kind == "clock" else task.seconds(now)
                    task.next_tick = now + (1 - seconds % 1)
        elif not follows:
            task.next_tick = math.inf
        if redraw and task.visible:
            self.refresh(task)
