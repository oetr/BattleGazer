"""Clean X11 monitor crops and covered client windows. One connection per capture thread."""

import os
import sys
from contextlib import closing

import numpy as np
from PySide6.QtCore import QRect, Qt
from PySide6.QtGui import QBrush, QImage, QPainter, QRegion


from live_spec import check_size, MAX_PIXELS
from live_shm import SharedPixels


def _connect(name=None):
    from Xlib.display import Display
    from Xlib.ext import composite

    if name is None and os.getenv("XDG_SESSION_TYPE", "").lower() == "wayland":
        raise RuntimeError("Live capture requires an X11 session, not XWayland")
    display = Display(name)
    if not display.has_extension(composite.extname):
        display.close()
        raise RuntimeError("Live capture needs XComposite")
    display.composite_query_version()
    return display


def _clients(display):
    from Xlib import Xatom

    root = display.screen().root
    listing = root.get_full_property(display.intern_atom("_NET_CLIENT_LIST"), Xatom.WINDOW)
    if listing is None:
        return root.query_tree().children
    return [display.create_resource_object("window", int(x)) for x in listing.value[:1024]]


def _pid(display, window):
    from Xlib import Xatom

    prop = window.get_full_property(display.intern_atom("_NET_WM_PID"), Xatom.CARDINAL)
    return int(prop.value[0]) if prop and len(prop.value) else 0


def list_windows(name=None):
    from Xlib import X, error

    entries = []
    with closing(_connect(name)) as display:
        title = display.intern_atom("_NET_WM_NAME")
        for window in _clients(display):
            try:
                pid = _pid(display, window)
                if pid in (0, os.getpid()) or window.get_attributes().map_state != X.IsViewable:
                    continue
                prop = window.get_property(title, X.AnyPropertyType, 0, 100)
                text = (prop.value.decode(errors="replace") if prop and prop.format == 8
                        else window.get_wm_name() or "")
                g = window.get_geometry()
                entries.append(dict(window=window.id, pid=pid, title=str(text)[:160], width=g.width, height=g.height))
                if len(entries) >= 100:
                    break
            except error.XError:
                continue  # Closed while enumerating.
    return entries


def _rectangles(window, bounds):
    from Xlib.ext import shape

    region = QRegion()
    for r in window.shape_get_rectangles(shape.SK.Bounding).rectangles:
        region |= QRect(r.x, r.y, r.width, r.height).translated(bounds.topLeft())
    return region


def _tile_spans(start, length, period):
    """Return (root start, length, tile offset) spans. None repeats the full tile axis."""
    offset = start % period
    available = period - offset
    if length <= available:
        return [(start, length, offset)]
    if length >= period:
        return [(start, length, None)]
    return [(start, available, offset), (start + available, length - available, 0)]


class XCapture:
    def __init__(self, name=None):
        from Xlib import X

        self.display = d = _connect(name)
        self.root = d.screen().root
        self.pixmaps = {}
        self.monitor_windows = {}
        self.clients = set()
        self.lost = set()
        self.visuals = {v.visual_id for depth in d.screen().allowed_depths for v in depth.visuals
                        if (v.red_mask, v.green_mask, v.blue_mask) == (0xff0000, 0xff00, 0xff)}
        self.depths = {f.depth for f in d.display.info.pixmap_formats if f.bits_per_pixel == 32}
        if sys.byteorder != "little" or d.display.info.image_byte_order != X.LSBFirst:
            self.close()
            raise RuntimeError("Live capture requires little-endian X11 pixels")
        self.opacity = d.intern_atom("_NET_WM_WINDOW_OPACITY")
        self.wallpaper = d.intern_atom("_XROOTPMAP_ID")
        self.shape = d.has_extension("SHAPE")
        self.root.change_attributes(event_mask=X.SubstructureNotifyMask)
        self.shm = None
        if d.query_extension('MIT-SHM').present:
            try:
                self.shm = SharedPixels(name)
            except (OSError, AttributeError):
                pass
        self.read_budget = None

    def close(self):
        # Disconnect also releases automatic redirections and named pixmaps.
        self.display.close()
        if getattr(self, 'shm', None) is not None:
            self.shm.close()

    def _release(self, xid):
        from Xlib import error
        from Xlib.ext import composite

        if xid in self.pixmaps:
            window, pixmap, _ = self.pixmaps.pop(xid)
            pixmap.free(onerror=error.CatchError())
            window.composite_unredirect_window(composite.RedirectAutomatic, onerror=error.CatchError())

    def _prune(self):
        # A slower monitor or client stream may not have been due in this batch.
        active = self.clients.union(*self.monitor_windows.values())
        for xid in self.pixmaps.keys() - active:
            self._release(xid)

    def retain(self, requests):
        from Xlib import error

        clients = {key[0] for key in requests if isinstance(key, tuple)}
        for xid in self.clients - clients:
            window = self.display.create_resource_object('window', xid)
            window.change_attributes(event_mask=0, onerror=error.CatchError())
        self.clients &= clients
        self.lost &= clients
        for monitor in self.monitor_windows.keys() - requests.keys():
            del self.monitor_windows[monitor]
        self._prune()
        self.display.flush()

    def _events(self):
        from Xlib import X

        while self.display.pending_events():
            event = self.display.next_event()
            if event.type == X.ConfigureNotify:
                # Even a transient resize replaces the backing storage. Moves do not.
                cached = self.pixmaps.get(event.window.id)
                if cached and cached[2] != (event.width, event.height, event.border_width):
                    self.pixmaps[event.window.id] = cached[0], cached[1], None
            elif event.type in (X.UnmapNotify, X.DestroyNotify, X.MapNotify):
                xid = event.window.id
                self._release(xid)
                if event.type == X.DestroyNotify and xid in self.clients:
                    self.lost.add(xid)

    def _pixmap(self, window, g):
        from Xlib import error
        from Xlib.ext import composite

        size = g.width, g.height, g.border_width
        current = self.pixmaps.get(window.id)
        if current and current[2] == size:
            return current[1]
        trap = error.CatchError()
        if current:
            # Unredirecting here would discard the client's covered pixels.
            current[1].free(onerror=error.CatchError())
        else:
            window.composite_redirect_window(composite.RedirectAutomatic, onerror=trap)
        pixmap = window.composite_name_window_pixmap(onerror=trap)
        self.pixmaps[window.id] = window, pixmap, size
        self.display.sync()
        if trap.get_error():
            self._release(window.id)
            raise trap.get_error()
        return pixmap

    def _read(self, pixmap, rect):
        from Xlib import X

        x, y, w, h = rect.getRect()
        check_size(w, h)
        if self.read_budget is not None:
            self.read_budget -= w*h
            if self.read_budget < 0:
                raise ValueError('Live source read budget exceeded')
        data = None
        if self.shm is not None:
            try:
                depth, data = self.shm.read(pixmap.id, x, y, w, h)
            except OSError:
                pass  # Only retire SHM if the same drawable can be read via Xlib.
        if data is None:
            # Avoid python-xlib repeatedly growing one very large reply.
            rows = max(1, 1024**2 // w)
            parts = []
            for i in range(0, h, rows):
                reply = pixmap.get_image(x, y+i, w, min(rows, h-i), X.ZPixmap, 0xffffffff)
                depth = reply.depth
                parts.append(reply.data)
            data = b''.join(parts)
            if self.shm is not None:
                self.shm.close()
                self.shm = None
        if depth not in (24, 32) or depth not in self.depths or len(data) != 4*w*h:
            raise RuntimeError("Unsupported X11 live image layout")
        fmt = QImage.Format.Format_RGB32 if depth == 24 else QImage.Format.Format_ARGB32_Premultiplied
        image = QImage(data, w, h, 4*w, fmt).copy()
        if depth == 24:
            np.frombuffer(image.bits(), np.uint8)[3::4] = 255
        return image

    def window(self, xid, pid, region=None):
        from Xlib import X

        self._events()
        window = next((w for w in _clients(self.display) if w.id == xid), None)
        if (window is None or xid in self.lost or pid in (0, os.getpid()) or _pid(self.display, window) != pid):
            raise ValueError("Live window closed or identity changed; select it again with task_list")
        if xid not in self.clients:
            window.change_attributes(event_mask=X.StructureNotifyMask)
            self.clients.add(xid)
        attrs = window.get_attributes()
        if attrs.map_state != X.IsViewable or attrs.visual not in self.visuals:
            raise ValueError("Live window is minimized or has an unsupported visual")
        g = window.get_geometry()
        bounds = QRect(0, 0, g.width, g.height)
        # A resize can invalidate one crop without invalidating others in the batch.
        crop = bounds if region is None else bounds.intersected(region)
        if crop.isEmpty():
            raise ValueError('Live source crop no longer fits')
        return self._read(self._pixmap(window, g), crop.translated(g.border_width, g.border_width))

    def _paint_wallpaper(self, painter, rect, wallpaper):
        tile = wallpaper.get_geometry()
        columns = _tile_spans(rect.x(), rect.width(), tile.width)
        rows = _tile_spans(rect.y(), rect.height(), tile.height)
        for x, w, sx in columns:
            for y, h, sy in rows:
                crop = QRect(sx or 0, sy or 0, min(w, tile.width), min(h, tile.height))
                image = self._read(wallpaper, crop)
                if sx is None or sy is None:
                    # Repeated axes align to the root; cropped axes start at this piece.
                    painter.setBrushOrigin(0 if sx is None else x, 0 if sy is None else y)
                    painter.fillRect(x, y, w, h, QBrush(image))
                else:
                    painter.drawImage(x, y, image)

    def desktop(self, rect, excluded, *, used=None):
        """Recompose the stack without the overlay. Never sample our own presented pixels."""
        from Xlib import X, Xatom, error

        check_size(rect.width(), rect.height())
        self._events()
        remaining = QRegion(rect)
        stack = []
        for window in reversed(self.root.query_tree().children):
            if window.id in excluded:
                continue
            attrs = window.get_attributes()
            if attrs.map_state != X.IsViewable or attrs.win_class != X.InputOutput:
                continue
            # A worker output can be created after the GUI took its exclusion snapshot.
            if attrs.override_redirect and _pid(self.display, window) == os.getpid():
                continue
            g = window.get_geometry()
            b = g.border_width
            bounds = QRect(g.x, g.y, g.width + 2*b, g.height + 2*b)
            if not remaining.intersects(bounds):
                continue
            if attrs.visual not in self.visuals:
                raise RuntimeError("Unsupported X11 live visual")
            area = remaining.intersected(bounds)
            if self.shape:
                area &= _rectangles(window, bounds.translated(b, b))
            if area.isEmpty():
                continue
            prop = window.get_property(self.opacity, Xatom.CARDINAL, 0, 1)
            opacity = int(prop.value[0]) / 0xffffffff if prop and len(prop.value) else 1
            crop = area.boundingRect()
            if used is not None:
                used.add(window.id)
            image = self._read(self._pixmap(window, g), crop.translated(-bounds.topLeft()))
            if g.depth == 24 and opacity == 1:
                if not stack and area == QRegion(rect):
                    return image
                remaining -= area
            stack.append((area, opacity, image))
            if remaining.isEmpty():
                break
        result = QImage(rect.size(), QImage.Format.Format_RGB32)
        result.fill(Qt.GlobalColor.black)
        painter = QPainter(result)
        try:
            painter.translate(-rect.topLeft())
            if not remaining.isEmpty():
                prop = self.root.get_property(self.wallpaper, Xatom.PIXMAP, 0, 1)
                if prop and len(prop.value):
                    wallpaper = self.display.create_resource_object("pixmap", int(prop.value[0]))
                    try:
                        self._paint_wallpaper(painter, rect, wallpaper)
                    except error.XError:
                        # Discard partial tiles if the wallpaper disappeared between reads.
                        painter.fillRect(rect, Qt.GlobalColor.black)
            for area, opacity, image in reversed(stack):
                painter.setClipRegion(area)
                painter.setOpacity(opacity)
                painter.drawImage(area.boundingRect().topLeft(), image)
        finally:
            painter.end()
        return result

    def grab(self, requests, excluded):
        """Capture each requested surface once. Isolate disappeared windows from other feeds."""
        from Xlib import error

        result = {}
        self.read_budget = 4 * MAX_PIXELS
        for key, rect in requests.items():
            for attempt in range(2):
                try:
                    if isinstance(key, tuple):
                        result[key] = self.window(*key, region=rect)
                    else:
                        self.monitor_windows[key] = set()
                        result[key] = self.desktop(rect, excluded, used=self.monitor_windows[key])
                    break
                except error.XError as exc:
                    if attempt:
                        result[key] = RuntimeError(f"X11 surface unavailable: {exc}")
                except Exception as exc:
                    result[key] = exc
                    break
        self._prune()
        return result
