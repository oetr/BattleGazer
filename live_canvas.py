"""Ordered operations on a live task's own surface, shared by raster and GL painters."""

from dataclasses import dataclass

from PySide6.QtCore import QRect, QRectF, QSize, Qt
from PySide6.QtGui import QGuiApplication, QImage, QOffscreenSurface, QOpenGLContext, QPainter, QRegion, QTransform

from live_spec import check_size


@dataclass(frozen=True)
class _Tile:
    screen: QRect
    region: QRegion
    desktop: QRect
    monitors: dict[int, QRect]


def _draw(painter, canvas, frames, view, paint):
    if 'type' in view:
        paint(painter, (0, 0), {'elements': [view]})
        return
    image = view['array'] if 'array' in view else frames[view['source']]
    crop = QRect(*view['crop']) if 'crop' in view else image.rect()
    if not image.rect().contains(crop):
        raise ValueError("View crop outside the source image")
    dest = QRectF(*view['rect']) if 'rect' in view else QRectF(canvas)
    w, h = dest.width(), dest.height()
    angle = view.get('rotate', 0)
    fit = view.get('fit', 'contain')
    if fit == 'stretch':
        if angle % 180 == 90:
            w, h = h, w
    else:
        if fit == 'contain':
            bounds = QTransform().rotate(angle).mapRect(QRectF(crop))
            scale = min(w / bounds.width(), h / bounds.height())
        else:
            # Cover all four destination corners in the source's coordinate system.
            bounds = QTransform().rotate(-angle).mapRect(dest)
            scale = max(bounds.width() / crop.width(), bounds.height() / crop.height())
        w, h = crop.width() * scale, crop.height() * scale
    painter.save()
    try:
        painter.setClipRect(dest, Qt.ClipOperation.IntersectClip)
        painter.setOpacity(view.get('opacity', 1))
        painter.translate(dest.center())
        painter.rotate(angle)
        painter.scale(-1 if view.get('flip_x') else 1, -1 if view.get('flip_y') else 1)
        painter.drawImage(QRectF(-w/2, -h/2, w, h), image, QRectF(crop))
    finally:
        painter.restore()


def paint_scene(device, size, frames, views, paint, tile=None):
    painter = QPainter(device)
    if not painter.isActive():
        raise RuntimeError("Cannot paint live surface")
    try:
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        canvas = QRect(0, 0, *size)
        painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_Source)
        painter.fillRect(canvas, Qt.GlobalColor.transparent)
        painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_SourceOver)
        if tile is not None:
            canvas = tile.desktop
            painter.translate(-tile.screen.topLeft())
            painter.setClipRegion(tile.region)
        for view in views:
            if tile is None or 'monitor' not in view:
                _draw(painter, canvas, frames, view, paint)
                continue
            local = tile.monitors[view['monitor']]
            if not tile.region.intersects(local):
                continue
            painter.save()
            try:
                painter.setClipRect(local, Qt.ClipOperation.IntersectClip)
                painter.translate(local.topLeft())
                _draw(painter, QRect(0, 0, local.width(), local.height()), frames, view, paint)
            finally:
                painter.restore()
    finally:
        painter.end()


class GLCanvas:
    """The GUI thread owns the offscreen surface; only the rendering thread touches GL objects."""

    @staticmethod
    def surface():
        if QGuiApplication.platformName() != 'xcb' or not QOpenGLContext.supportsThreadedOpenGL():
            return None
        surface = QOffscreenSurface()
        surface.create()
        return surface if surface.isValid() else None

    def __init__(self, surface):
        self.surface = surface
        self.context = None
        self.buffer = None
        self.backend = 'raster'
        self.enabled = surface is not None

    def _bind(self, size):
        from PySide6.QtOpenGL import QOpenGLFramebufferObject as FBO

        if self.context is None:
            self.context = QOpenGLContext()
            self.context.setFormat(self.surface.format())
            if not self.context.create():
                return False
        if not self.context.makeCurrent(self.surface):
            return False
        if self.buffer is None:
            renderer = str(self.context.functions().glGetString(0x1F01)).lower()  # GL_RENDERER
            if any(name in renderer for name in ('llvmpipe', 'softpipe', 'software rasterizer')):
                return False
        if self.buffer is None or self.buffer.size() != QSize(*size):
            self.buffer = FBO(QSize(*size), FBO.Attachment.CombinedDepthStencil)
        return self.buffer.isValid() and self.buffer.bind()

    def close(self):
        if self.context is not None:
            self.context.makeCurrent(self.surface)
            self.buffer = None
            self.context.doneCurrent()
            self.context = None

    def render(self, size, frames, views, paint, tile=None):
        # Avoid upload/readback on small surfaces. The QWidget compositor consumes QImages.
        self.backend = 'raster'
        if self.enabled and size[0] * size[1] >= 512**2 and max(size) <= 8192:
            try:
                bound = self._bind(size)
            except (ImportError, RuntimeError):
                bound = False
            if bound:
                from PySide6.QtOpenGL import QOpenGLPaintDevice
                try:
                    paint_scene(QOpenGLPaintDevice(QSize(*size)), size, frames, views, paint, tile)
                    image = self.buffer.toImage()
                    if not image.isNull():
                        self.backend = 'OpenGL'
                        return image
                finally:
                    self.buffer.release()
                    self.context.doneCurrent()
            self.close()
            self.enabled = False
        return compose(size, frames, views, paint, tile=tile)


def compose(size, frames, views, paint, gpu=None, *, tile=None):
    check_size(*size)
    if tile is None and len(views) == 1 and set(views[0]) == {'source'}:
        source = frames[views[0]['source']]
        if size == (source.width(), source.height()):
            if gpu is not None:
                gpu.backend = 'direct'
            return source
    if gpu is not None:
        return gpu.render(size, frames, views, paint, tile)
    image = QImage(*size, QImage.Format.Format_ARGB32_Premultiplied)
    paint_scene(image, size, frames, views, paint, tile)
    return image


def compose_monitors(monitors, desktop, frames, views, paint, gpu=None):
    # Shared desktop pixels belong to one surface, but receive commands from every covering screen.
    covered = QRegion()
    images = {}
    for i, screen in sorted(monitors.items()):
        region = QRegion(screen).subtracted(covered)
        if region.isEmpty():
            continue
        covered = covered.united(screen)
        tile = _Tile(screen, region, desktop, monitors)
        images[i] = compose((screen.width(), screen.height()), frames, views, paint, gpu, tile=tile)
    return images
