"""Ordered operations on a live task's own surface, shared by raster and GL painters."""

from PySide6.QtCore import QRect, QRectF, Qt
from PySide6.QtGui import QImage, QPainter

from live_spec import check_size


def _draw(painter, canvas, image, view):
    crop = QRect(*view['crop']) if 'crop' in view else image.rect()
    if not image.rect().contains(crop):
        raise ValueError("View crop outside the source image")
    dest = QRectF(*view['rect']) if 'rect' in view else QRectF(canvas)
    w, h = dest.width(), dest.height()
    angle = view.get('rotate', 0)
    if angle % 180 == 90:
        w, h = h, w
    fit = view.get('fit', 'contain')
    if fit != 'stretch':
        scale = (min if fit == 'contain' else max)(w/crop.width(), h/crop.height())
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


def paint_scene(device, size, frames, views, paint):
    painter = QPainter(device)
    if not painter.isActive():
        raise RuntimeError("Cannot paint live surface")
    try:
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        canvas = QRect(0, 0, *size)
        painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_Source)
        painter.fillRect(canvas, Qt.GlobalColor.transparent)
        painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_SourceOver)
        for view in views:
            if 'type' in view:
                paint(painter, (0, 0), {'elements': [view]})
            else:
                image = view['array'] if 'array' in view else frames[view['source']]
                _draw(painter, canvas, image, view)
    finally:
        painter.end()


def compose(size, frames, views, paint, gpu=None):
    check_size(*size)
    if len(views) == 1 and set(views[0]) == {'source'}:
        source = frames[views[0]['source']]
        if size == (source.width(), source.height()):
            return source
    if gpu is not None:
        return gpu.render(size, frames, views, paint)
    image = QImage(*size, QImage.Format.Format_ARGB32_Premultiplied)
    paint_scene(image, size, frames, views, paint)
    return image
