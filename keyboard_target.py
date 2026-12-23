"""Remember where a timed X11 key press must be released."""

import os

from Xlib import X, error
from Xlib.ext import xinput as xi
from Xlib.protocol import event

from input_monitor import QueryDeviceState, synthetic, within_window
from live_capture import _pid


class KeyboardTarget:
    def __init__(self, display, active):
        self.display = display
        self.window = display.create_resource_object('window', active)
        self.focus = display.get_input_focus().focus
        if not within_window(display, self.window, self.focus):
            raise ValueError('Keyboard focus is outside the active window')
        # This connection belongs to the hold. Watch for XID reuse without
        # selecting any keyboard input from the application.
        self.window.change_attributes(event_mask=X.StructureNotifyMask)
        if self.focus != self.window:
            self.focus.change_attributes(event_mask=X.StructureNotifyMask)
        self.pid = _pid(display, self.window)
        self.destroyed = False
        self.codes = {}
        self.released_away = {}

    def focused(self):
        return self.display.get_input_focus().focus == self.focus

    def remember(self, key):
        symbol = ord(key) if isinstance(key, str) else getattr(getattr(key, 'value', key), 'vk', None)
        if symbol and (code := self.display.keysym_to_keycode(symbol)):
            self.codes[key] = code

    def _live(self):
        if self.destroyed or self.pid == os.getpid() or _pid(self.display, self.window) != self.pid:
            return False
        if not within_window(self.display, self.window, self.focus):
            return False
        while self.display.pending_events():
            notification = self.display.next_event()
            if notification.type == X.DestroyNotify and not notification.send_event:
                self.destroyed = True
                return False
        return True

    def _xtest_down(self, code):
        # A lost acknowledgement doesn't mean the key is still down. The
        # master keymap includes the user's physical keyboard, so don't use it.
        d = self.display
        devices = d.xinput_query_device(xi.AllDevices).devices
        keyboards = [v for v in devices if v.use == xi.SlaveKeyboard and v.enabled and synthetic(v)]
        if len(keyboards) != 1:
            raise RuntimeError('Cannot identify the XTEST keyboard for release')
        state = QueryDeviceState(display=d.display, opcode=d.display.get_extension_major(xi.extname),
                                 deviceid=keyboards[0].deviceid)
        return (0, code) in state.held()

    def _release_named(self, keyboard, key, code, retry):
        if not retry or self._xtest_down(code):
            # Focus can return before acknowledgement. Sample it at dispatch,
            # but never let a failed focus query prevent the actual key-up.
            try:
                self.released_away[key] = not self.focused()
            finally:
                if retry:
                    self.display.xtest_fake_input(X.KeyRelease, code)
                    self.display.sync()
                else:
                    keyboard.release(key)
        if self.released_away.get(key):
            self._notify_original(code)
        self.released_away.pop(key, None)

    def _notify_original(self, code):
        try:
            if not self._live():
                return
            up = event.KeyRelease(time=X.CurrentTime, root=self.display.screen().root,
                                  window=self.focus, child=X.NONE, same_screen=True,
                                  root_x=0, root_y=0, event_x=0, event_y=0, state=0, detail=code)
            self.focus.send_event(up, event_mask=X.KeyReleaseMask, onerror=error.CatchError(error.BadWindow))
            self.display.sync()
        except error.BadWindow:
            self.destroyed = True

    def release(self, keyboard, key, *, retry):
        code = self.codes.get(key)
        if not code:
            keyboard.release(key)
            return
        if isinstance(key, str):
            # pynput sends characters as window events; don't send them to a new focus.
            if self.focused():
                keyboard.release(key)
            else:
                self._notify_original(code)
        else:
            self._release_named(keyboard, key, code, retry)
        del self.codes[key]
