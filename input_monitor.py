"""Desktop-thread input state. Raw events never leave the process unfiltered."""

from collections import deque
from contextlib import contextmanager, suppress
from dataclasses import dataclass, field
from functools import partial
import os
import select
import struct
import time

from PySide6.QtCore import QObject, QSocketNotifier
from Xlib import X, XK, error
from Xlib.ext import ge, record, xinput as xi
from Xlib.protocol import rq

from desktop_control import key_identity
from live_capture import _pid
from mouse_buttons import pointer_sources, MOUSE_BUTTONS
from permissions import AGENT, Grant


TRANSPORT_ERRORS = (error.ConnectionClosedError, error.DisplayConnectionError, OSError)


def key_name(symbol):
    common = {XK.XK_Return: 'enter', XK.XK_Escape: 'esc', XK.XK_space: 'space',
              XK.XK_Shift_L: 'shift', XK.XK_Shift_R: 'shift_r', XK.XK_Control_L: 'ctrl',
              XK.XK_Control_R: 'ctrl_r', XK.XK_Alt_L: 'alt', XK.XK_Alt_R: 'alt_r',
              XK.XK_Super_L: 'cmd', XK.XK_Super_R: 'cmd_r', XK.XK_Print: 'print_screen'}
    if symbol in common:
        return common[symbol]
    if 33 <= symbol < 127:
        return chr(symbol).lower()
    for name in ('Left', 'Right', 'Down', 'Up', 'BackSpace', 'Tab', 'End', 'Home', 'Delete',
                 'Page_Up', 'Page_Down', 'Insert', 'Pause', 'Caps_Lock', 'Num_Lock', 'Scroll_Lock',
                 'Menu', *(f'F{i}' for i in range(1, 21))):
        if XK.string_to_keysym(name) == symbol:
            return name.lower()
    return f'keysym:{symbol}'


def synthetic(device):
    # XTEST is shared by clients. XI2 distinguishes devices, not sending processes.
    return device.name.startswith('Virtual core XTEST ') or device.name == 'BattleGazer Smooth Scroll'


def within_window(display, window, focus):
    for _ in range(16):
        if not focus or focus == X.PointerRoot or focus == display.screen().root:
            return False
        if focus == window:
            return True
        focus = focus.query_tree().parent
    return False


class QueryDeviceState(rq.ReplyRequest):
    # XI2 lists supported keys, not held keys. XI1 exposes the per-slave down bitmaps.
    _request = rq.Struct(rq.Card8('opcode'), rq.Opcode(30), rq.RequestLength(), rq.Card8('deviceid'), rq.Pad(3))
    _reply = rq.Struct(rq.ReplyCode(), rq.Pad(1), rq.Card16('sequence_number'), rq.ReplyLength(),
                       rq.Card8('classes'), rq.Pad(23), rq.Binary('state'))

    def held(self):
        data = self.state
        for _ in range(self.classes):
            kind, size = data[:2]
            if not 4 <= size <= len(data) or kind in (0, 1) and size != 36:
                raise RuntimeError('Invalid XInput device state')
            if kind in (0, 1):
                for code in range(1, 256):
                    if data[4 + code // 8] & (1 << (code % 8)):
                        yield kind, code
            data = data[size:]


def button_name(code):
    return MOUSE_BUTTONS[code-1] if 1 <= code <= 3 else f'button{code}'


def motion(data):
    # xXIRawEvent: variable valuator mask followed by two FP3232 arrays.
    words, = struct.unpack_from('=H', data, 12)
    offset = 22 + 4 * words
    mask = int.from_bytes(data[22:offset], 'little')
    deltas = []
    for bit in (1, 2):
        value = 0
        if mask & bit:
            whole, fraction = struct.unpack_from('=iI', data, offset)
            offset += 8
            value = whole + fraction / 2**32
        deltas.append(round(value, 3))
    return tuple(deltas)


def _delivered(first, last):
    # No client requests, replies, device events or client lifecycle traffic.
    return [dict(core_requests=(0, 0), core_replies=(0, 0), ext_requests=(0, 0, 0, 0),
                 ext_replies=(0, 0, 0, 0), delivered_events=(first, last), device_events=(0, 0),
                 errors=(0, 0), client_started=False, client_died=False)]


def _key_tag(event, previous):
    # Several raw edges can share both the server time and request sequence.
    master, timestamp, code, source = struct.unpack_from('=HIIH', event.data)
    group = event.sequence_number, timestamp
    index = previous[1] + 1 if previous and previous[0] == group else 0
    return group, index, master, source, code, event.evtype


class KeyDelivery:
    """Verify routing without selecting keys on another application's window."""

    @staticmethod
    def validate(display, window, pid):
        if not display.has_extension(record.extname):
            raise PermissionError('Window-scoped keyboard reads require X11 RECORD')
        # Never pass RECORD's special client selectors or a server resource as a client.
        info = display.display.info
        client = window & ~info.resource_id_mask
        if window <= record.AllClients or client in (0, info.resource_id_base) or pid == os.getpid():
            raise PermissionError('Cannot verify keyboard window and PID')
        try:
            if _pid(display, display.create_resource_object('window', window)) != pid:
                raise PermissionError('Keyboard window PID changed')
        except error.XError as exc:
            raise PermissionError('Keyboard window unavailable') from exc

    def __init__(self, display, windows):
        for window, pid in windows.items():
            self.validate(display, window, pid)
        self.windows = windows
        self.control = display
        self.client_mask = ~display.display.info.resource_id_mask
        self.opcode = display.display.get_extension_major(xi.extname)
        self.active = False
        self.raw = self.mirrored = self.pending = None
        self.confirmed = deque(maxlen=64)
        self.stream = self.context = None
        try:
            # Only the approved client connections, never an all-clients context.
            self.context = display.record_create_context(0, list(windows), _delivered(X.KeyPress, X.KeyRelease))
            # Put our own XI2 headers in the same server order as the receipts.
            display.record_register_clients(self.context, 0, [display.display.info.resource_id_base],
                                            _delivered(ge.GenericEventCode, ge.GenericEventCode))
            display.sync()
            self._start_stream(display.get_display_name())
        except Exception:
            self.close()
            raise

    def _start_stream(self, name):
        from Xlib.display import Display

        # A separate RECORD client can be refused while the shared display is healthy.
        try:
            self.stream = Display(name)
            data = self.stream.display
            record.EnableContext(self.receive, display=data, opcode=data.get_extension_major(record.extname),
                                 context=self.context, defer=True)
            self.stream.flush()
            if select.select([self.stream], [], [], .25)[0]:
                self.stream.pending_events()
        except TRANSPORT_ERRORS as exc:
            raise PermissionError('Keyboard delivery verification unavailable') from exc
        if not self.active:
            raise PermissionError('Keyboard delivery verification unavailable')

    def close(self):
        try:
            if self.context is not None:
                self.control.record_free_context(self.context)
                self.control.flush()
        finally:
            if self.stream is not None:
                with suppress(*TRANSPORT_ERRORS):
                    self.stream.close()

    def receive(self, packet):
        if packet.category != record.FromServer:
            self.active = packet.category == record.StartOfData
            return
        if packet.client_swapped or len(packet.data) % 32:
            self.active = False
            return
        for offset in range(0, len(packet.data), 32):
            data = packet.data[offset:offset + 32]
            if data[0] == ge.GenericEventCode and data[1] == self.opcode:
                event = ge.GenericEvent(binarydata=data)
                if event.evtype in (xi.RawKeyPress, xi.RawKeyRelease):
                    # Every raw key, including synthetic input, replaces the candidate.
                    self.pending = _key_tag(event, self.mirrored)
                    self.mirrored = self.pending[:2]
            elif data[0] in (X.KeyPress, X.KeyRelease) and self.pending:
                window, = struct.unpack_from('=I', data, 12)
                if window not in self.windows or window & self.client_mask != packet.id_base:
                    continue
                group, _, _, _, code, edge = self.pending
                timestamp, = struct.unpack_from('=I', data, 4)
                if (timestamp, data[1], data[0] == X.KeyPress) == (group[1], code, edge == xi.RawKeyPress):
                    self.confirmed.append((self.pending, window))
                    self.pending = None

    def poll(self):
        if self.active:
            try:
                self.stream.pending_events()
            except TRANSPORT_ERRORS:
                self.active = False

    def window_for(self, event):
        current = _key_tag(event, self.raw)
        self.raw = current[:2]
        self.poll()
        if self.pending == current:
            self.pending = None
        if self.active:
            for index, (tag, window) in enumerate(self.confirmed):
                if tag == current:
                    del self.confirmed[index]
                    return window


@dataclass
class Subscription:
    grant: Grant
    events: deque = field(default_factory=lambda: deque(maxlen=64))
    contacts: dict = field(default_factory=dict)
    epoch: int = 0
    grabbed: bool = False
    frozen: bool = False

    def boundary(self):
        self.events.clear()
        self.contacts.clear()
        self.epoch += 1

    def consume_through(self, last):
        # A later focus check may enqueue new events, including identical key edges.
        for index, event in enumerate(self.events):
            if event is last:
                for _ in range(index + 1):
                    self.events.popleft()
                break


class InputMonitor(QObject):
    def __init__(self, takeover, failed, clock=time.monotonic):
        super().__init__()
        self.takeover, self.failed, self.clock = takeover, failed, clock
        self.display = self.reader = None
        self.down = {'keyboard': set(), 'mouse': set()}
        self.contacts = {}
        self.last_input = dict(keyboard=-1, mouse=-1)
        self.readers = {}
        self._pending_subscriptions = None
        self.windows = set()
        self.delivery = None
        self.destroyed = set()

    def open(self):
        from Xlib.display import Display

        if self.display:
            self.sync()
            return
        if os.getenv('XDG_SESSION_TYPE', '').lower() == 'wayland':
            raise RuntimeError('Input permissions require X11')
        self.display = d = Display()
        try:
            self.errors = error.CatchError()
            d.set_error_handler(self.errors)
            self.opcode, self.pointer, _ = pointer_sources(d)
            devices = d.xinput_query_device(xi.AllDevices).devices
            self.keyboard, = [v.deviceid for v in devices if v.use == xi.MasterKeyboard and v.enabled]
            self.sources = {v.deviceid: synthetic(v) for v in devices if v.enabled and
                            v.attachment in (self.keyboard, self.pointer) and v.use in (xi.SlavePointer, xi.SlaveKeyboard)}
            for master in self.keyboard, self.pointer:
                if not any(self.sources.get(v.deviceid) is False and v.attachment == master for v in devices):
                    raise RuntimeError('Missing physical input source')
            root = d.screen().root
            self.active_atom = d.intern_atom('_NET_ACTIVE_WINDOW')
            self.pid_atom = d.intern_atom('_NET_WM_PID')
            root.xinput_select_events([(xi.AllMasterDevices, xi.RawKeyPressMask | xi.RawKeyReleaseMask |
                                        xi.RawButtonPressMask | xi.RawButtonReleaseMask | xi.RawMotionMask),
                                       (xi.AllDevices, xi.HierarchyChangedMask)])
            self.names = {i: key_name(d.keycode_to_keysym(i, 0)) for i in range(8, 256)}
            for source, virtual in self.sources.items():
                if virtual:
                    continue
                state = QueryDeviceState(display=d.display, opcode=self.opcode, deviceid=source)
                for kind, code in state.held():
                    if kind == 0:
                        self.contact('keyboard', self.names[code], True, (source, code))
                    elif not 4 <= code <= 7:
                        self.contact('mouse', button_name(code), True, (source, code))
            self.sync()
            self.last_input = dict.fromkeys(self.down, self.clock())
            self.reader = QSocketNotifier(d.fileno(), QSocketNotifier.Type.Read, self)
            self.reader.activated.connect(self.drain)
        except Exception:
            self.close()
            raise

    def close(self):
        if self.reader:
            self.reader.setEnabled(False)
            self.reader.deleteLater()
            self.reader = None
        d, self.display = self.display, None
        delivery, self.delivery = self.delivery, None
        self._pending_subscriptions = None
        self.readers.clear()
        self.windows.clear()
        self.destroyed.clear()
        self.contacts.clear()
        for held in self.down.values():
            held.clear()
        try:
            if delivery:
                delivery.close()
        finally:
            if d:
                d.close()

    def _fail(self):
        try:
            with suppress(*TRANSPORT_ERRORS):
                self.close()
        finally:
            self.failed()

    @contextmanager
    def connection(self, *, ensure_open=False):
        """Only transport loss on an established connection invalidates other devices."""
        display = None
        try:
            if ensure_open:
                self.open()
            display = self.display
            yield display
        except PermissionError:
            raise  # A rejected window or PID does not invalidate other devices.
        except TRANSPORT_ERRORS as exc:
            if display is not None and self.display is display:
                self._fail()
            raise PermissionError('Input monitoring failed; approve again') from exc

    def sync(self):
        if not self.display:
            raise PermissionError('Input monitoring is unavailable')
        self.drain(sync=True)
        if not self.display:
            raise PermissionError('Input monitoring failed; approve again')

    def drain(self, *args, sync=False):
        d = self.display
        if not d:
            return
        lost = []
        try:
            if sync:
                d.sync()
            if self.errors.get_error():
                raise self.errors.get_error()
            if self.delivery:
                self.delivery.poll()
            while self.display and d.pending_events():
                e = d.next_event()
                if e.type == X.MappingNotify and not e.send_event:
                    if e.request == X.MappingKeyboard:
                        d.refresh_keyboard_mapping(e)
                        if any(key_name(d.keycode_to_keysym(i, 0)) != name for i, name in self.names.items()):
                            raise RuntimeError('Keyboard mapping changed')
                    elif e.request == X.MappingPointer and tuple(d.get_pointer_mapping()[:3]) != (1, 2, 3):
                        raise RuntimeError('Pointer mapping changed')
                if e.send_event:
                    continue
                if e.type != ge.GenericEventCode:
                    if self.windows:
                        self.window_event(e)
                    continue
                if e.extension != self.opcode:
                    continue
                if e.evtype == xi.HierarchyChanged:
                    raise RuntimeError('Input devices changed')
                if e.evtype in (xi.Enter, xi.Leave):
                    # xXIEnterEvent.event, including crossings during a core grab.
                    window, = struct.unpack_from('=I', e.data, 14)
                    self.boundary(window, pointer=True)
                    continue
                master, _, code, source = struct.unpack_from('=HIIH', e.data)
                delivered = self.delivery.window_for(e) if master == self.keyboard and self.delivery else None
                if e.evtype == xi.RawMotion and self.down['mouse']:
                    # Some implicit grabs suppress crossings entirely during a drag.
                    self.boundary(pointer=True)
                if self.sources[source]:
                    continue
                if master == self.keyboard:
                    flags, = struct.unpack_from('=I', e.data, 14)
                    self.record('keyboard', self.names[code], e.evtype == xi.RawKeyPress, (source, code),
                                repeat=bool(flags & xi.KeyRepeat), delivered=delivered)
                elif master == self.pointer:
                    if e.evtype == xi.RawMotion:
                        self.record('mouse', 'motion', motion(e.data))
                    elif 4 <= code <= 7:
                        if e.evtype == xi.RawButtonPress:
                            self.record('mouse', 'scroll', code)
                    else:
                        self.record('mouse', button_name(code), e.evtype == xi.RawButtonPress, (source, code))
            # A subscription in progress can still fall back to its previous verifier.
            if self.delivery and not self.delivery.active and self._pending_subscriptions is None:
                delivery, self.delivery = self.delivery, None
                delivery.close()
                lost = [r.grant for r in self.readers.values() if not self._verified(r.grant.terms)]
        except Exception:
            self._fail()
        if lost:
            self.failed(lost)

    def boundary(self, window=None, *, pointer=False, mode=None):
        for reader in self.readers.values():
            t = reader.grant.terms
            if not t.window or window is not None and t.window != window:
                continue
            if pointer and t.kind != 'mouse_read':
                continue
            reader.boundary()
            if mode in (X.NotifyGrab, X.NotifyUngrab):
                reader.grabbed = mode == X.NotifyGrab

    def window_event(self, event):
        if event.type == X.PropertyNotify:
            if event.atom == self.active_atom and event.window == self.display.screen().root:
                self.boundary()
            elif event.atom == self.pid_atom:
                self.boundary(event.window.id)
        elif event.type in (X.FocusIn, X.FocusOut):
            self.boundary(event.window.id, mode=event.mode)
        elif event.type in (X.EnterNotify, X.LeaveNotify):
            self.boundary(event.window.id, pointer=True, mode=event.mode)
        elif event.type in (X.DestroyNotify, X.UnmapNotify, X.MapNotify, X.ReparentNotify, X.ConfigureNotify):
            if event.type == X.DestroyNotify:
                self.destroyed.add(event.window.id)
            self.boundary(event.window.id)

    def focused(self, t, pointer=False):
        if not t.window:
            return True
        if not self.display or t.window in self.destroyed:
            return False
        with self.connection() as d:
            return self._focused(d, t, pointer)

    @staticmethod
    def _focused(d, t, pointer):
        from gaze_overlay import active_x11_window_id

        w = d.create_resource_object('window', t.window)
        if active_x11_window_id(d) != t.window or t.pid == os.getpid() or _pid(d, w) != t.pid:
            return False
        if not within_window(d, w, d.get_input_focus().focus):
            return False
        if pointer:
            point, size = w.query_pointer(), w.get_geometry()
            if not (0 <= point.win_x < size.width and 0 <= point.win_y < size.height):
                return False
            child = d.screen().root.query_pointer().child
            for _ in range(16):
                if child == w:
                    return True
                if not child:
                    break
                child = child.query_pointer().child
            return False
        return True

    def subscribe(self, grants, *, frozen=()):
        """Return automatic grants that cannot start a verified reader."""
        active = {g.id: g for g in grants if g.enabled and g.terms.kind in ('keyboard_read', 'mouse_read')}
        for key in frozen:
            if reader := self.readers.get(key):
                reader.frozen = True
                active[key] = reader.grant
        for key in self.readers.keys() - active.keys():
            del self.readers[key]

        # A physical takeover can finish a grant and call subscribe again inside
        # sync(). Withdraw immediately, but never start or thaw a reader mid-drain.
        nested = self._pending_subscriptions is not None
        self._pending_subscriptions = active, frozen
        if nested:
            return []
        unavailable = []
        try:
            while self._pending_subscriptions is not None:
                active, frozen = self._pending_subscriptions
                with self.connection(), self._sync_subscriptions(active, frozen):
                    if self._pending_subscriptions != (active, frozen):
                        continue
                    admitted = {}
                    for key, g in active.items():
                        starting = key not in self.readers or self.readers[key].frozen
                        if g.automatic and key not in frozen and not self._verified(g.terms, starting=starting):
                            self.readers.pop(key, None)
                            unavailable.append(g)
                        else:
                            admitted[key] = g
                    if len(admitted) != len(active):
                        self._pending_subscriptions = admitted, frozen
                        continue
                    for key, g in active.items():
                        if key not in self.readers:
                            self.readers[key] = Subscription(g)
                        self.readers[key].frozen = key in frozen
                    self._pending_subscriptions = None
        finally:
            self._pending_subscriptions = None
        return unavailable

    def _verified(self, t, *, starting=False):
        if t.kind != 'keyboard_read' or not t.window:
            return True
        if (t.window in self.destroyed or not self.delivery or not self.delivery.active
                or self.delivery.windows.get(t.window) != t.pid):
            return False
        if starting:
            # A shared RECORD context can predate a PID change drained during sync.
            try:
                KeyDelivery.validate(self.display, t.window, t.pid)
            except PermissionError:
                return False
        return True

    @contextmanager
    def _sync_subscriptions(self, active, frozen):
        resuming = any(r.frozen and key not in frozen for key, r in self.readers.items())
        windows = {g.terms.window for g in active.values() if g.terms.window}
        keys = {g.terms.window: g.terms.pid for g in active.values()
                if g.terms.window and g.terms.window not in self.destroyed and g.terms.kind == 'keyboard_read'}
        d = self.display
        changed = windows ^ self.windows
        # Keep a working subset on extension failure, never a withdrawn scope.
        if self.delivery and (not self.delivery.active or not self.delivery.windows.items() <= keys.items()):
            self.delivery.close()
            self.delivery = None
        if d and changed:
            # Passive boundaries share the raw stream's server ordering. Selecting routed XI2
            # keys/buttons on a client window can steal its normal core input delivery.
            root = d.screen().root
            root.change_attributes(event_mask=X.PropertyChangeMask if windows else 0)
            mask = X.PropertyChangeMask | X.FocusChangeMask | X.EnterWindowMask | X.LeaveWindowMask | X.StructureNotifyMask
            for identifier in changed - self.destroyed:
                w = d.create_resource_object('window', identifier)
                enabled = identifier in windows
                w.change_attributes(event_mask=mask if enabled else 0)
                w.xinput_select_events([(xi.AllMasterDevices, xi.EnterMask | xi.LeaveMask if enabled else 0)])
            self.windows = windows
            self.destroyed.intersection_update(windows)
        previous = None
        if d and keys and (not self.delivery or self.delivery.windows != keys):
            try:
                delivery = KeyDelivery(d, keys)
            except (PermissionError, error.XError):
                pass  # Only scoped keyboard reads require this verification.
            else:
                previous, self.delivery = self.delivery, delivery
        try:
            if d and (changed or resuming or active.keys() - self.readers.keys()):
                self.sync()
            if previous and self.delivery and not self.delivery.active:
                self.delivery, previous = previous, self.delivery
            yield
        finally:
            if previous:
                # A nested update or rejected PID needs a different scope. Keep the
                # working subset until the next pass checks it against that scope.
                if self.delivery and previous.active and self._pending_subscriptions is not None:
                    self.delivery, previous = previous, self.delivery
                previous.close()

    @staticmethod
    def allowed(t, name):
        if t.kind == 'keyboard_read':
            return t.keys == ('*',) or any((key_name(k) if isinstance(k, int) else k) == name
                                           for k in map(key_identity, t.keys))
        return (name if name in ('motion', 'scroll') else 'buttons') in t.operations

    def contact(self, device, name, pressed, source):
        contacts = self.contacts.setdefault((device, name), set())
        if pressed:
            contacts.add(source)
            self.down[device].add(name)
        else:
            contacts.discard(source)
            if not contacts:
                del self.contacts[device, name]
                self.down[device].discard(name)

    def record(self, device, name, value, source=None, *, repeat=False, delivered=None):
        if isinstance(value, bool):
            repeat = repeat or value and source in self.contacts.get((device, name), ())
            self.contact(device, name, value, source)
        self.last_input[device] = self.clock()
        for reader in self.readers.values():
            t = reader.grant.terms
            if t.kind != device + '_read':
                continue
            # Main readers can be prepared before Leave Focus commits.
            request = reader.grant.request
            if request.owner == AGENT and request.authority.store.privacy.private:
                continue
            # A frozen reader may lose a verified hold, never acquire a new one.
            if t.window and value is False and reader.contacts.pop(source, None) != name:
                continue
            if reader.frozen or not self.allowed(t, name):
                continue
            if t.window:
                if reader.grabbed or repeat or name == 'motion' and self.down['mouse']:
                    continue
                if device == 'keyboard' and delivered != t.window:
                    continue
                if value is True:
                    reader.contacts[source] = name
            reader.events.append((name, value))
        # Cancelling a writer can synchronously drain later edges or focus changes.
        self.takeover(device)

    def yielding(self, device, submitted, planned=None):
        last = self.last_input[device]
        # A fresh plan may start during cooldown, but old plans and commands
        # submitted during cooldown must not become executable by waiting.
        return (bool(self.down[device]) or min(self.clock(), submitted) < last + 1
                or planned is not None and planned < last)

    def in_scope(self, reader, epoch, pointer):
        g = reader.grant
        try:
            valid = not reader.grabbed and self.focused(g.terms, pointer)
        except (RuntimeError, error.XError):
            valid = False
        # A boundary can arrive while the X server answers the focus queries.
        self.sync()
        return valid and epoch == reader.epoch and self.readers.get(g.id) is reader

    def pointer_epoch(self, g):
        if not g.terms.window:
            return 0
        self.sync()
        reader = self.readers.get(g.id)
        if reader and not reader.frozen and self.in_scope(reader, reader.epoch, True):
            return reader.epoch

    def read(self, g, *, on_delivery=None):
        self.sync()
        t = g.terms
        device = t.kind.split('_')[0]
        reader = self.readers.get(g.id)
        if reader is None or reader.frozen:
            g.deny('input subscription inactive')
        if not self._verified(t):
            g.deny('cannot verify keyboard delivery to approved window')
        epoch = reader.epoch
        held = set(reader.contacts.values()) if t.window else self.down[device]
        result = dict(pressed=sorted(k for k in held if self.allowed(t, k)),
                      events=[event for event in reader.events if self.allowed(t, event[0])])
        last = reader.events[-1] if reader.events else None
        if 'position' in t.operations:
            with self.connection() as d:
                p = d.screen().root.query_pointer()
            result['position'] = [p.root_x, p.root_y]
        if t.window and not self.in_scope(reader, epoch, device == 'mouse'):
            reader.boundary()
            g.deny('outside approved focus')
        if last is not None:
            if on_delivery is None:
                reader.consume_through(last)
            else:
                on_delivery.append(partial(reader.consume_through, last))
        return result
