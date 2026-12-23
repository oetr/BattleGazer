"""Remember where a timed X11 key press must be released."""

import os

from Xlib import X, error
from Xlib.protocol import event

from input_monitor import within_window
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

    def release(self, keyboard, key):
        code = self.codes.get(key)
        # pynput uses XTEST for named keys. Always clear the server's down bit,
        # even if focus has already moved. Characters are window events only.
        if not code or not isinstance(key, str):
            keyboard.release(key)
        elif self.focused():
            keyboard.release(key)
            self.codes.pop(key)
            return
        if not code:
            return
        try:
            if not self.focused() and self._live():
                # XTEST follows focus, not the original press. Send only the
                # missing up edge, without moving focus or replaying a press.
                up = event.KeyRelease(time=X.CurrentTime, root=self.display.screen().root,
                                      window=self.focus, child=X.NONE, same_screen=True,
                                      root_x=0, root_y=0, event_x=0, event_y=0, state=0, detail=code)
                self.focus.send_event(up, event_mask=X.KeyReleaseMask, onerror=error.CatchError(error.BadWindow))
                self.display.sync()
        except error.BadWindow:
            self.destroyed = True
        self.codes.pop(key)
