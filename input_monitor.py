"""Desktop-thread input state. Raw events never leave the process unfiltered."""

from collections import deque
from dataclasses import dataclass, field
from functools import partial
import os
import struct
import time

from PySide6.QtCore import QObject, QSocketNotifier
from Xlib import X, XK, error
from Xlib.ext import ge, xinput as xi
from Xlib.protocol import rq

from desktop_control import key_identity
from live_capture import _pid
from mouse_buttons import pointer_sources, MOUSE_BUTTONS
from permissions import Grant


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


@dataclass
class Subscription:
    grant: Grant
    events: deque = field(default_factory=lambda: deque(maxlen=64))
    contacts: dict = field(default_factory=dict)
    epoch: int = 0
    grabbed: bool = False
    pending_key: tuple | None = None

    def boundary(self):
        self.events.clear()
        self.contacts.clear()
        self.pending_key = None
        self.epoch += 1

    def confirm_key(self, event):
        if not self.pending_key:
            return
        timestamp, source, name, pressed = self.pending_key
        if (event.time, event.detail, event.type == X.KeyPress) != (timestamp, source[1], pressed):
            return
        self.pending_key = None
        if pressed:
            self.contacts[source] = name
        self.events.append((name, pressed))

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
        self.until = dict(keyboard=0, mouse=0)
        self.readers = {}
        self.windows = set()
        self.key_windows = set()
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
            self.until = dict.fromkeys(self.down, self.clock() + 1)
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
        self.readers.clear()
        self.windows.clear()
        self.key_windows.clear()
        self.destroyed.clear()
        self.contacts.clear()
        for held in self.down.values():
            held.clear()
        if d:
            d.close()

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
        try:
            if sync:
                d.sync()
            if self.errors.get_error():
                raise self.errors.get_error()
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
                master, timestamp, code, source = struct.unpack_from('=HIIH', e.data)
                if master == self.keyboard:
                    # Server timestamps are not unique, even across physical and synthetic keys.
                    for reader in self.readers.values():
                        reader.pending_key = None
                if e.evtype == xi.RawMotion and self.down['mouse']:
                    # Some implicit grabs suppress crossings entirely during a drag.
                    self.boundary(pointer=True)
                if self.sources[source]:
                    continue
                if master == self.keyboard:
                    flags, = struct.unpack_from('=I', e.data, 14)
                    self.record('keyboard', self.names[code], e.evtype == xi.RawKeyPress, (source, code),
                                repeat=bool(flags & xi.KeyRepeat), timestamp=timestamp)
                elif master == self.pointer:
                    if e.evtype == xi.RawMotion:
                        self.record('mouse', 'motion', motion(e.data))
                    elif 4 <= code <= 7:
                        if e.evtype == xi.RawButtonPress:
                            self.record('mouse', 'scroll', code)
                    else:
                        self.record('mouse', button_name(code), e.evtype == xi.RawButtonPress, (source, code))
        except Exception:
            try:
                self.close()
            finally:
                self.failed()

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
        if event.type in (X.KeyPress, X.KeyRelease):
            for reader in self.readers.values():
                if reader.grant.terms.window == event.window.id:
                    reader.confirm_key(event)
        elif event.type == X.PropertyNotify:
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
        from gaze_overlay import active_x11_window_id

        d = self.display
        if not d or t.window in self.destroyed:
            return False
        w = d.create_resource_object('window', t.window)
        if active_x11_window_id(d) != t.window or t.pid == os.getpid() or _pid(d, w) != t.pid:
            return False
        focus = d.get_input_focus().focus
        for _ in range(16):
            if focus == w:
                break
            if not focus or focus == X.PointerRoot or focus == d.screen().root:
                return False
            focus = focus.query_tree().parent
        else:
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

    def subscribe(self, grants):
        active = {g.id: g for g in grants if g.enabled and g.terms.kind in ('keyboard_read', 'mouse_read')}
        windows = {g.terms.window for g in active.values() if g.terms.window}
        keys = {g.terms.window for g in active.values() if g.terms.window and g.terms.kind == 'keyboard_read'}
        d = self.display
        changed = (windows ^ self.windows) | (keys ^ self.key_windows)
        if d and changed:
            # Passive boundaries share the raw stream's server ordering. Selecting routed XI2
            # keys/buttons on a client window can steal its normal core input delivery.
            root = d.screen().root
            root.change_attributes(event_mask=X.PropertyChangeMask if windows else 0)
            mask = X.PropertyChangeMask | X.FocusChangeMask | X.EnterWindowMask | X.LeaveWindowMask | X.StructureNotifyMask
            key_mask = X.KeyPressMask | X.KeyReleaseMask
            for identifier in changed - self.destroyed:
                w = d.create_resource_object('window', identifier)
                enabled = identifier in windows
                # Never introduce a key selection that would stop propagation to a parent.
                if identifier in keys:
                    try:
                        if w.get_attributes().all_event_masks & key_mask != key_mask:
                            keys.remove(identifier)
                    except error.BadWindow:
                        self.destroyed.add(identifier)
                        continue
                selected = mask | key_mask if identifier in keys else mask
                w.change_attributes(event_mask=selected if enabled else 0)
                w.xinput_select_events([(xi.AllMasterDevices, xi.EnterMask | xi.LeaveMask if enabled else 0)])
            self.windows = windows
            self.key_windows = keys - self.destroyed
            self.destroyed.intersection_update(windows)
            self.sync()
        elif d and active.keys() - self.readers.keys():
            self.sync()
        self.readers = {key: self.readers.get(key) or Subscription(g) for key, g in active.items()}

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

    def record(self, device, name, value, source=None, *, repeat=False, timestamp=None):
        if isinstance(value, bool):
            repeat = repeat or value and source in self.contacts.get((device, name), ())
            self.contact(device, name, value, source)
        self.until[device] = self.clock() + 1
        self.takeover(device)
        for reader in self.readers.values():
            t = reader.grant.terms
            if t.kind != device + '_read' or not self.allowed(t, name):
                continue
            if t.window:
                if reader.grabbed or repeat or name == 'motion' and self.down['mouse']:
                    continue
                if value is False and reader.contacts.pop(source, None) != name:
                    continue
                if device == 'keyboard':
                    # A grab predating subscription is invisible to focus checks. Require
                    # both physical provenance and server delivery to the approved window.
                    if t.window in self.key_windows:
                        reader.pending_key = timestamp, source, name, value
                    continue
                if value is True:
                    reader.contacts[source] = name
            reader.events.append((name, value))

    def yielding(self, device, submitted):
        return bool(self.down[device]) or min(self.clock(), submitted) < self.until[device]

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
        if reader and self.in_scope(reader, reader.epoch, True):
            return reader.epoch

    def read(self, g, *, on_delivery=None):
        self.sync()
        t = g.terms
        device = t.kind.split('_')[0]
        reader = self.readers[g.id]
        if t.window and device == 'keyboard' and t.window not in self.key_windows:
            g.deny('cannot verify keyboard delivery to approved window')
        epoch = reader.epoch
        held = set(reader.contacts.values()) if t.window else self.down[device]
        result = dict(pressed=sorted(k for k in held if self.allowed(t, k)),
                      events=[event for event in reader.events if self.allowed(t, event[0])])
        last = reader.events[-1] if reader.events else None
        if 'position' in t.operations:
            p = self.display.screen().root.query_pointer()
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
