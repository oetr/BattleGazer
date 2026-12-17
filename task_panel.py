"""Native controls within the protected conversation window, outside the web view."""

from PySide6.QtCore import Qt, QTimer, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (QCheckBox, QHBoxLayout, QLabel, QListWidget, QPushButton,
                               QToolButton, QVBoxLayout, QWidget)

from task_layers import PICTURES


class TaskPanel(QWidget):
    def __init__(self, tasks, header):
        super().__init__()
        self.tasks = tasks
        self.toggle = QToolButton(header)
        self.toggle.setCheckable(True)
        self.toggle.setAccessibleName("Background tasks")
        self.toggle.setStyleSheet("color:#d7e0eb; padding:4px")
        header.layout().insertWidget(1, self.toggle)
        self.toggle.toggled.connect(self.setVisible)
        self.hide()
        self.setStyleSheet("QWidget {color:#edf1f6; background:#171b23} QListWidget {border:0} "
                           "QPushButton {background:#294740; border-radius:4px; padding:5px 9px} "
                           "QPushButton:disabled {background:#272e38; color:#8995a2}")
        layout = QVBoxLayout(self)
        self.rows = QListWidget()
        self.rows.setFixedHeight(72)
        layout.addWidget(self.rows)
        self.details = QLabel()
        self.details.setTextFormat(Qt.TextFormat.PlainText)
        self.details.setWordWrap(True)
        layout.addWidget(self.details)
        bar = QHBoxLayout()
        self.pause = QPushButton()
        self.visibility = QPushButton()
        self.remove = QPushButton("Remove")
        self.restore = QCheckBox("Restore on launch")
        self.pictures = QPushButton("Pictures…")
        for control in (self.pause, self.visibility, self.remove, self.restore, self.pictures):
            bar.addWidget(control)
        layout.addLayout(bar)
        self.selection = None
        self.pause.clicked.connect(lambda: self.change(action=self.pause.text().lower()))
        self.visibility.clicked.connect(lambda: self.change(action=self.visibility.text().lower()))
        self.remove.clicked.connect(lambda: self.change(action="remove"))
        self.restore.clicked.connect(lambda checked: self.change(restore=checked))
        self.pictures.setToolTip("Put PNG files in the local task pictures folder")
        self.pictures.clicked.connect(self.open_pictures)
        self.rows.currentRowChanged.connect(self.refresh)
        self.toggle.toggled.connect(self.refresh)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.refresh)
        self.timer.start(500)
        self.refresh()

    def open_pictures(self):
        try:
            PICTURES.mkdir(parents=True, exist_ok=True)
            if not QDesktopServices.openUrl(QUrl.fromLocalFile(str(PICTURES))):
                self.details.setText(str(PICTURES))
        except OSError as exc:
            self.details.setText(str(exc))

    def change(self, **change):
        if self.selection and not self.tasks.desktop.control_bridge.cancelled.is_set():
            try:
                self.tasks.update(*self.selection, change)
            except Exception as exc:
                self.details.setText(str(exc))
                return
        self.refresh()

    def refresh(self):
        tasks = self.tasks
        self.toggle.setText(f"Tasks {len(tasks.tasks)}")
        if not self.toggle.isChecked():
            return
        entries = [t.describe(tasks.clock()) for t in tasks.tasks.values()]
        role = Qt.ItemDataRole.UserRole
        current = self.rows.currentItem()
        selected = current.data(role) if current else None
        self.rows.blockSignals(True)
        while self.rows.count() > len(entries):
            self.rows.takeItem(self.rows.count() - 1)
        row = 0
        for i, t in enumerate(entries):
            if i == self.rows.count():
                self.rows.addItem("")
            item = self.rows.item(i)
            item.setData(role, t["id"])
            if selected == t["id"]:
                row = i
            event = (t["last_event"] or {}).get("event", "—")
            item.setText(f"{t['name']}  ·  {t['status']}  ·  {', '.join(t['permissions'])}  ·  {event}")
        self.rows.setCurrentRow(row)
        self.rows.blockSignals(False)
        t = entries[row] if entries else None
        self.selection = (t["id"], t["revision"]) if t else None
        enabled = bool(t) and not tasks.desktop.control_bridge.cancelled.is_set()
        self.remove.setEnabled(enabled)
        self.restore.setEnabled(enabled)
        self.restore.setChecked(bool(t and t["restore"]))
        self.visibility.setEnabled(enabled and "draw" in t["permissions"])
        self.visibility.setText("Hide" if not t or t["visible"] else "Show")
        self.pause.setEnabled(enabled and t["status"] != "finished")
        self.pause.setText("Pause" if not t or t["status"] == "running" else "Resume")
        description = "No background tasks"
        if t:
            description = f"{t['kind']} · {t['delivery']}"
            if "region" in t:
                description += f" · monitor {t['monitor']} {t['region']}"
            if t["error"]:
                description += f" · {t['error']}"
        if tasks.restore_errors:
            description += f" · {tasks.restore_errors[0]}"
        self.details.setText(description)
