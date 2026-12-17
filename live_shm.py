"""Optional MIT-SHM transport for XComposite pixmaps on local Linux displays."""

import ctypes as c
import mmap
import os


class _Reply(c.Structure):
    _fields_ = [('type', c.c_uint8), ('depth', c.c_uint8), ('sequence', c.c_uint16),
                ('length', c.c_uint32), ('visual', c.c_uint32), ('size', c.c_uint32)]


def _bindings():
    lib = c.CDLL('libxcb-shm.so.0')
    ptr, xid, cookie = c.c_void_p, c.c_uint32, c.c_uint
    # The checked requests and GetImage cookie both carry one unsigned sequence number.
    def bind(name, result, *args):
        fn = getattr(lib, name)
        fn.restype = result
        fn.argtypes = args

    bind('xcb_connect', ptr, c.c_char_p, ptr)
    bind('xcb_connection_has_error', c.c_int, ptr)
    bind('xcb_disconnect', None, ptr)
    bind('xcb_generate_id', xid, ptr)
    bind('xcb_shm_attach_fd_checked', cookie, ptr, xid, c.c_int, c.c_uint8)
    bind('xcb_shm_detach', cookie, ptr, xid)
    bind('xcb_request_check', ptr, ptr, cookie)
    bind('xcb_shm_get_image', cookie, ptr, xid, c.c_int16, c.c_int16, c.c_uint16, c.c_uint16,
         c.c_uint32, c.c_uint8, xid, c.c_uint32)
    bind('xcb_shm_get_image_reply', c.POINTER(_Reply), ptr, cookie, ptr)
    bind('free', None, ptr)
    bind('memfd_create', c.c_int, c.c_char_p, c.c_uint)
    return lib


class SharedPixels:
    """Use a separate connection so python-xlib remains the sole reader of its event stream."""
    def __init__(self, display):
        self.lib = lib = _bindings()
        self.conn = lib.xcb_connect(display.encode() if display else None, None)
        self.buffer = None
        if not self.conn or lib.xcb_connection_has_error(self.conn):
            self.close()
            raise OSError('MIT-SHM connection unavailable')

    def close(self):
        if self.conn:
            self.lib.xcb_disconnect(self.conn)
            self.conn = None
        if self.buffer is not None:
            self.buffer.close()
            self.buffer = None

    def _allocate(self, size):
        if self.buffer is not None:
            self.lib.xcb_shm_detach(self.conn, self.segment)
            self.buffer.close()
            self.buffer = None
        self.segment = self.lib.xcb_generate_id(self.conn)
        fd = self.lib.memfd_create(b'live-capture', 1)  # MFD_CLOEXEC
        if fd < 0:
            raise OSError('Cannot allocate MIT-SHM segment')
        try:
            os.ftruncate(fd, size)
            self.buffer = mmap.mmap(fd, size)
            # XCB takes ownership of the descriptor passed to attach_fd.
            cookie = self.lib.xcb_shm_attach_fd_checked(self.conn, self.segment, os.dup(fd), 0)
        finally:
            os.close(fd)
        error = self.lib.xcb_request_check(self.conn, cookie)
        if error:
            self.lib.free(error)
            raise OSError('X server rejected shared memory')

    def read(self, drawable, x, y, width, height):
        size = width * height * 4
        if self.buffer is None or len(self.buffer) < size:
            self._allocate(size)
        cookie = self.lib.xcb_shm_get_image(self.conn, drawable, x, y, width, height,
                                            0xffffffff, 2, self.segment, 0)
        reply = self.lib.xcb_shm_get_image_reply(self.conn, cookie, None)
        if not reply:
            raise OSError('MIT-SHM read unavailable')
        try:
            if reply.contents.size != size:
                raise OSError('Unexpected MIT-SHM stride')
            return reply.contents.depth, memoryview(self.buffer)[:size]
        finally:
            self.lib.free(reply)
