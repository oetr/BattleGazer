"""Exclusive native panels over the conversation, below its always-available header."""

from PySide6.QtCore import QEvent, QSize, Qt, Signal
from PySide6.QtGui import QShortcut
from PySide6.QtWidgets import (QFrame, QHBoxLayout, QPushButton, QScrollArea, QSizePolicy,
                               QVBoxLayout)


class PanelOverlay(QFrame):
    covered = Signal(bool)

    def __init__(self, header):
        super().__init__()
        self.header = header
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
        fits = self.heightForWidth(self.width()) <= self.height()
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
        self.overlay = overlay
        overlay.layout().insertWidget(0, self)
        self.hide()
        self.toggle = QPushButton(title, overlay.header)
        self.toggle.setCheckable(True)
        self.toggle.setAccessibleName(title)
        self.toggle.setStyleSheet('''
            QPushButton { color:#a7e8dc; background:#21383c; padding:6px; border-radius:6px; }
            QPushButton:checked, QPushButton:hover { background:#365e58; color:white; }
        ''')
        header = overlay.header.layout()
        header.insertWidget(min(1, header.count()), self.toggle)
        self.toggle.clicked.connect(self.toggle_panel)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        bar = QHBoxLayout()
        bar.setContentsMargins(16, 10, 16, 6)
        self.navigation = QHBoxLayout()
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

    def toggle_panel(self):
        if self.overlay.active is self:
            self.overlay.dismiss()
        else:
            self.open()

    def deactivate(self):
        self.setEnabled(False)
        self.hide()
        self.toggle.setChecked(False)
