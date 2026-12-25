"""Exclusive native panels over the conversation, below its always-available header."""

import re
from pathlib import Path

from PySide6.QtCore import QEvent, QSize, Qt, Signal
from PySide6.QtGui import QShortcut
from PySide6.QtWidgets import (QCheckBox, QFrame, QHBoxLayout, QLabel, QListWidget, QPushButton, QScrollArea, QSizePolicy,
                               QVBoxLayout)


SCROLL_STYLE = '''
QScrollBar:vertical { width:10px; background:transparent; margin:2px; }
QScrollBar::handle:vertical { background:#56697b; border-radius:3px; min-height:28px; }
QScrollBar::handle:vertical:hover { background:#8499ac; }
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height:0; }
QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical { background:transparent; }
'''

STYLE = SCROLL_STYLE + '''
QWidget { background:#131b25; color:#e7edf5; }
QFrame[role="card"] { background:#1c2734; border:1px solid #354555; border-radius:10px; }
QFrame[role="actions"] { background:#192431; border-top:1px solid #354555; }
QWidget[role="content"], QLabel, QCheckBox { background:transparent; }
QCheckBox { spacing:8px; padding:4px 2px; border:1px solid transparent; border-radius:5px; }
QCheckBox::indicator { width:18px; height:18px; }
QCheckBox::indicator:unchecked { width:16px; height:16px; background:#111923; border:1px solid #8499ad; border-radius:4px; }
QCheckBox::indicator:checked { image:url("CHECK_ICON"); }
QCheckBox[role="permission"] { font-weight:600; }
QScrollArea { border:0; }
QListWidget { background:#111923; border:1px solid #354555; border-radius:8px; }
QListWidget::item { padding:8px 12px; border-left:3px solid transparent; }
QListWidget::item:selected { background:#223b43; border-left-color:#85dfcc; color:white; }
QPushButton, QSpinBox, QLineEdit, QPlainTextEdit { background:#293848; border:1px solid #45586b; padding:6px 8px; border-radius:6px; }
QSpinBox, QLineEdit, QPlainTextEdit { background:#111923; border-color:#72889e; selection-background-color:#296f65; }
QPushButton[role="approve"] { background:#81dfca; color:#092c28; border-color:#81dfca; font-weight:600; }
QPushButton[role="approve"]:hover { background:#a1eddb; }
QPushButton[role="tab"] { background:transparent; padding:6px; border-color:transparent; color:#b6c4d4; }
QPushButton[role="tab"]:checked { background:#26394b; color:white; border-bottom:2px solid #85dfcc; }
QPushButton[role="disclosure"] { background:transparent; color:#9ce3d6; border-color:transparent; padding:4px 6px; }
QPushButton[role="pause"] { background:#4a3925; color:#ffd089; }
QPushButton[role="danger"] { background:#352633; border-color:#794453; color:#ffb6bf; }
QPushButton[role]:hover, QPushButton:hover, QCheckBox:hover { border-color:#83b8bd; }
QPushButton[role]:focus, QPushButton:focus, QCheckBox:focus, QLineEdit:focus, QSpinBox:focus,
QListWidget:focus, QPlainTextEdit:focus { border-color:#9ce3d6; }
QPushButton[role="approve"]:focus { border:2px solid white; padding:5px 7px; }
QPushButton:disabled, QPushButton[role]:disabled { background:#272e38; border-color:#394653; color:#9caab9; }
QLabel[role="title"], QLabel[role="heading"] { color:#f3f7fc; font-weight:600; }
QLabel[role="accent"] { color:#91e2d2; font-weight:600; }
QLabel[role="active"] { color:#85e6af; font-weight:600; }
QLabel[role="warning"] { color:#ffc579; font-weight:600; }
QLabel[role="muted"] { color:#afc0d3; }
'''.replace('CHECK_ICON', Path(__file__).with_name('assets').joinpath('check.svg').as_posix())


class SelectionList(QListWidget):
    hint = 'Drag or Shift-click for a range. Ctrl-click to add or remove individual rows.'

    def __init__(self):
        super().__init__()
        self.setSelectionMode(self.SelectionMode.ExtendedSelection)
        self.setToolTip(self.hint)
        self.setAccessibleDescription(self.hint)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.setSizeAdjustPolicy(self.SizeAdjustPolicy.AdjustToContents)

    def sizeHint(self):
        size = super().sizeHint()
        size.setHeight(min(size.height(), 640))
        return size

    def minimumSizeHint(self):
        return self.sizeHint()


class CheckBox(QCheckBox):
    def hitButton(self, pos):
        return self.rect().contains(pos)


def scale_type(widget, factor):
    font = widget.font()
    if font.pointSizeF() > 0:
        font.setPointSizeF(font.pointSizeF() * factor)
    else:
        font.setPixelSize(round(font.pixelSize() * factor))
    widget.setFont(font)


def line(layout):
    row = QHBoxLayout()
    row.setSpacing(8)
    layout.addLayout(row)
    return row


def card(layout):
    frame = QFrame()
    frame.setProperty('role', 'card')
    layout.addWidget(frame)
    box = QVBoxLayout(frame)
    box.setContentsMargins(16, 12, 16, 12)
    box.setSpacing(8)
    return box


class PanelLabel(QLabel):
    def setText(self, text):
        # QLabel's word wrap otherwise makes a single long task name widen the entire panel.
        self.setAccessibleName(text)
        super().setText(re.sub(r'\S{16}(?=\S)', lambda m: m[0] + '\u200b', text))


def label(layout, text, role=''):
    widget = PanelLabel()
    widget.setTextFormat(Qt.TextFormat.PlainText)
    widget.setWordWrap(True)
    widget.setText(text)
    widget.setProperty('role', role)
    if role in ('title', 'heading'):
        scale_type(widget, 1.4 if role == 'title' else 1.15)
    layout.addWidget(widget)
    return widget


class PanelOverlay(QFrame):
    covered = Signal(bool)
    compact_changed = Signal(bool)

    def __init__(self, header):
        super().__init__()
        self.header = header
        self.compact = False
        self.active = None
        self.setObjectName('panelOverlay')
        self.setStyleSheet('#panelOverlay { background:rgba(5, 9, 15, 175); }')
        # The overlay shares the chat's grid cells but must never contribute to their size.
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addStretch(1)
        QShortcut(Qt.Key.Key_Escape, self, self.dismiss)
        self.hide()

    def set_compact(self, compact):
        if compact != self.compact:
            self.compact = compact
            self.compact_changed.emit(compact)

    def present(self, panel):
        if self.active is panel:
            return
        if self.active is None:
            self.return_focus = self.window().focusWidget()
            self.covered.emit(True)
        else:
            self.active.deactivate()
        self.active = panel
        panel.toggle.setChecked(True)
        panel.setEnabled(True)
        panel.show()
        self.show()
        self.raise_()
        panel.close_button.setFocus()

    def dismiss(self):
        if self.active is None:
            return
        panel = self.active
        self.active = None
        panel.deactivate()
        self.hide()
        self.covered.emit(False)
        focus = self.return_focus
        (focus if focus and focus.isEnabled() and focus.isVisible() else panel.toggle).setFocus()


class PanelScroll(QScrollArea):
    """Pass the body's wrapped height up to the layout instead of Qt's capped scroll hint."""

    def sizeHint(self):
        return self.widget().sizeHint() if self.widget() else QSize(0, 0)

    def minimumSizeHint(self):
        return QSize(0, 0)

    def hasHeightForWidth(self):
        return True

    def heightForWidth(self, width):
        body = self.widget()
        return body.heightForWidth(width) if body and body.hasHeightForWidth() else self.sizeHint().height()

    def update_scrollbar(self):
        # A visible scrollbar can itself wrap one more line and keep itself visible.
        fits = (self.widget() and self.widget().minimumSizeHint().width() <= self.width()
                and self.heightForWidth(self.width()) <= self.height())
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff if fits
                                        else Qt.ScrollBarPolicy.ScrollBarAsNeeded)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.update_scrollbar()

    def eventFilter(self, watched, event):
        if event.type() == QEvent.Type.LayoutRequest and watched is self.widget():
            self.updateGeometry()
            self.update_scrollbar()
        return super().eventFilter(watched, event)


class ConversationPanel(QFrame):
    def __init__(self, overlay, title):
        super().__init__(overlay)
        self.setStyleSheet(STYLE)
        self.overlay = overlay
        overlay.layout().insertWidget(0, self)
        self.hide()
        self.title = title
        self.badge = ''
        overlay.compact_changed.connect(self.render_toggle)
        self.toggle = QPushButton(title, overlay.header)
        self.toggle.setCheckable(True)
        self.toggle.setAccessibleName(title)
        self.toggle.setStyleSheet('''
            QPushButton { color:#e7edf5; background:#1e2c3a; padding:7px 8px;
                          border:1px solid #354555; border-radius:8px; }
            QPushButton:hover { background:#2a3c4e; }
            QPushButton:checked { background:#25463f; border-color:#81dfca; }
            QPushButton:focus { border-color:#e7edf5; }
        ''')
        header = overlay.header.layout()
        header.insertWidget(min(1, header.count()), self.toggle)
        self.toggle.clicked.connect(self.toggle_panel)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        bar = QHBoxLayout()
        bar.setContentsMargins(12, 12, 12, 8)
        self.navigation = QHBoxLayout()
        self.navigation.setSpacing(2)
        bar.addLayout(self.navigation)
        bar.addStretch()
        self.close_button = QPushButton('Close  ·  Esc')
        self.close_button.setAccessibleName('Close')
        self.close_button.clicked.connect(overlay.dismiss)
        bar.addWidget(self.close_button)
        layout.addLayout(bar)
        self.scroll = PanelScroll()
        self.scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.scroll.setWidgetResizable(True)
        layout.addWidget(self.scroll)

    def set_badge(self, badge):
        self.badge = badge
        self.render_toggle()

    def render_toggle(self):
        text = f'{self.title}  {self.badge}'.strip()
        self.toggle.setText(self.badge if self.overlay.compact else text)
        self.toggle.setToolTip(text)
        self.toggle.setAccessibleName(text)

    def toggle_panel(self):
        if self.overlay.active is self:
            self.overlay.dismiss()
        else:
            self.open()

    def deactivate(self):
        self.setEnabled(False)
        self.hide()
        self.toggle.setChecked(False)
