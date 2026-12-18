"""Native controls within the protected conversation window, outside the web view."""

from PySide6.QtCore import Qt, QTimer, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import QCheckBox, QListWidget, QPushButton, QSizePolicy, QVBoxLayout, QWidget

from conversation_panel import ConversationPanel, card, label, line
from task_layers import PICTURES


class TaskList(QListWidget):
    def minimumSizeHint(self):
        # Even a single row should take just its own height, not Qt's scroll-area minimum.
        return self.sizeHint()


class TaskPanel(ConversationPanel):
    def __init__(self, tasks, overlay):
        super().__init__(overlay, 'Background tasks')
        self.tasks = tasks
        label(self.navigation, 'Background tasks', 'title')
        body = QWidget()
        layout = QVBoxLayout(body)
        layout.setContentsMargins(16, 10, 16, 10)
        self.scroll.setWidget(body)
        self.rows = TaskList()
        # Size to all rows; only the outer panel should scroll.
        self.rows.setSizeAdjustPolicy(QListWidget.SizeAdjustPolicy.AdjustToContents)
        self.rows.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.rows.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        layout.addWidget(self.rows)
        self.controls = card(layout)
        self.summary = label(self.controls, '', 'heading')
        self.details = label(self.controls, '', 'muted')
        self.pause = QPushButton()
        self.visibility = QPushButton()
        self.remove = QPushButton("Remove")
        self.remove.setProperty('role', 'danger')
        self.restore = QCheckBox("Restore on launch")
        self.pictures = QPushButton("Pictures…")
        actions = line(self.controls)
        actions.addWidget(self.pause)
        actions.addWidget(self.visibility)
        actions.addStretch()
        actions.addWidget(self.remove)
        settings = line(self.controls)
        settings.addWidget(self.restore)
        settings.addStretch()
        settings.addWidget(self.pictures)
        self.approve = None
        self.offer = None
        self.selection = None
        self.pause.clicked.connect(lambda: self.change(action=self.pause.text().lower()))
        self.visibility.clicked.connect(lambda: self.change(action=self.visibility.text().lower()))
        self.remove.clicked.connect(lambda: self.change(action="remove"))
        self.restore.clicked.connect(lambda checked: self.change(restore=checked))
        self.pictures.setToolTip("Put PNG files in the local task pictures folder")
        self.pictures.clicked.connect(self.open_pictures)
        self.rows.currentRowChanged.connect(self.select_row)
        self.timer = QTimer(self)
        self.toggle.destroyed.connect(self.timer.stop)
        self.timer.timeout.connect(self.refresh)
        self.timer.start(500)
        self.refresh()

    def open(self):
        self.overlay.present(self)
        self.refresh()

    def deactivate(self):
        super().deactivate()
        self.set_offer(None)

    def select_row(self):
        self.refresh()
        if self.rows.currentItem():
            rect = self.rows.visualItemRect(self.rows.currentItem())
            point = self.rows.viewport().mapTo(self.scroll.widget(), rect.center())
            self.scroll.ensureVisible(point.x(), point.y(), 0, rect.height())

    def set_offer(self, offer, text=""):
        if offer == self.offer:
            return
        # A held button can emit pressed again on pointer re-entry. Never retarget it.
        if self.approve is not None:
            self.approve.setEnabled(False)
            self.approve.hide()
            self.approve.deleteLater()
            self.approve = None
        self.offer = offer
        if offer is not None:
            self.approve = QPushButton(text)
            self.approve.setProperty('role', 'approve')
            self.approve.clicked.connect(lambda: self.allow_once(offer))
            self.controls.addWidget(self.approve)
            self.approve.show()

    def allow_once(self, offer):
        if offer is self.offer:
            self.tasks.approve(*offer)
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
            self.set_offer(None)
            return
        entries = [t.describe(tasks.clock(), native=True) for t in tasks.tasks.values()]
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
        for widget in (self.rows, self.summary, self.pause, self.visibility, self.remove, self.restore):
            widget.setVisible(bool(t))
        self.summary.setText(self.rows.currentItem().text() if t else '')
        self.selection = (t["id"], t["revision"]) if t else None
        enabled = bool(t) and not tasks.desktop.control_bridge.cancelled.is_set()
        self.remove.setEnabled(enabled)
        self.restore.setEnabled(enabled)
        self.restore.setChecked(bool(t and t["restore"]))
        self.visibility.setEnabled(enabled and "draw" in t["permissions"])
        self.visibility.setText("Hide" if not t or t["visible"] else "Show")
        self.pause.setEnabled(enabled and t["status"] not in ("finished", "waiting"))
        self.pause.setText("Pause" if not t or t["status"] == "running" else "Resume")
        description = "No background tasks"
        offer, offer_text = None, ""
        if t:
            description = f"{t['kind']} · {t['delivery']}"
            if "z_index" in t:
                description += f" · z {t['z_index']}"
            if "region" in t:
                layers = ", ".join(name[:13] for name in t["layers"])
                description += f" · monitor {t['monitor']} {t['region']}"
                description += f" · layers: {layers} · colors: {t['color_mode']}"
            if t["kind"] == "live":
                inputs = [f"{s['name']}: " + (f"window {s['window']} / PID {s['pid']}" if 'window' in s
                          else f"monitor {s['monitor']}") + (f" {s['region']}" if 'region' in s else '')
                          for s in t['sources']]
                if 'monitors' in t:
                    target = 'all monitors' if t['monitors'] == 'all' else f"monitors {t['monitors']}"
                else:
                    target = f"monitor {t['monitor']} {t['output'] or 'full'}"
                description += f" · {', '.join(inputs) or 'no capture'} → {target}"
                if stats := t['metrics']:
                    description += (f" · {stats['fps']} fps · {stats['render_ms']} ms · {stats['skipped']} skipped"
                                    f" · {stats['callbacks']} callbacks")
            if t["error"]:
                description += f" · {t['error']}"
            if "requested_key" in t and enabled and t["status"] == "running":
                task = tasks.tasks[t["id"]]
                key = t["requested_key"]
                if task.approved_at is not None:
                    description += f" · Armed: one {key} tap. Pause to revoke."
                elif task.target:
                    window, pid, app = task.target
                    offer = (*self.selection, task.target)
                    app = "".join(c for c in app if c.isalnum())[:24]
                    offer_text = (f"Allow one {key} tap on next match within 30s\n{app}\n"
                                  f"Window {window:#x}  ·  PID {pid}")
                else:
                    description += f" · To request {key}, focus the X11 window containing the crop."
                if t["last_event"] and "tap" in t["last_event"]:
                    description += f" · Last tap: {t['last_event']['tap']}"
        self.set_offer(offer, offer_text)
        if tasks.restore_errors:
            description += f" · {tasks.restore_errors[0]}"
        self.details.setText(description)
