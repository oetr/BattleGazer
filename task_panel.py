"""Native controls within the protected conversation window, outside the web view."""

from textwrap import fill

from PySide6.QtCore import QItemSelectionModel, Qt, QTimer, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import QPushButton, QVBoxLayout, QWidget

from conversation_panel import CheckBox, ConversationPanel, SelectionList, card, label, line
from permissions import AGENT
from task_layers import PICTURES
from task_messages import MAX_BYTES, MAX_PENDING


CAPABILITIES = {
    'draw': 'Draw overlays', 'crop': 'Capture region', 'capture': 'Screen capture',
    'sandbox': 'Sandboxed Python', 'pointer': 'Pointer position', 'wake': 'Notify agent',
    'events': 'Task events', 'waiting for permission': 'Waiting for permission',
}


class TaskPanel(ConversationPanel):
    def __init__(self, tasks, overlay):
        super().__init__(overlay, 'Tasks')
        self.tasks = tasks
        label(self.navigation, 'Background tasks', 'title')
        body = QWidget()
        layout = QVBoxLayout(body)
        layout.setContentsMargins(16, 10, 16, 10)
        layout.setSpacing(12)
        self.scroll.setWidget(body)
        self.rows = SelectionList()
        self.hint = label(layout, self.rows.hint, 'muted')
        layout.addWidget(self.rows)
        self.controls = card(layout)
        self.link_layout = QVBoxLayout()
        layout.addLayout(self.link_layout)
        self.link_rows = ()
        heading = line(self.controls)
        self.summary = label(heading, '', 'heading')
        heading.setStretch(0, 1)
        self.status = label(heading, '', 'accent')
        self.status.setWordWrap(False)
        self.access = label(self.controls, '')
        self.notice = label(self.controls, '', 'warning')
        self.more = QPushButton('Task details')
        self.more.setProperty('role', 'disclosure')
        self.more.setCheckable(True)
        self.details = label(self.controls, '', 'muted')
        self.details.hide()
        self.more.toggled.connect(self.details.setVisible)
        self.pause = QPushButton()
        self.visibility = QPushButton()
        self.remove = None
        self.marked = None
        self.restore = CheckBox("Restore on launch")
        self.restore.setToolTip('Restore the task definition. Resume it individually after launch.')
        self.pictures = QPushButton("Pictures…")
        self.task_actions = line(self.controls)
        self.task_actions.addWidget(self.pause)
        self.task_actions.addWidget(self.visibility)
        self.task_actions.addWidget(self.more)
        self.task_actions.addStretch()
        settings = line(self.controls)
        settings.addWidget(self.restore)
        settings.addStretch()
        settings.addWidget(self.pictures)
        self.target = label(self.controls, '', 'warning')
        self.target.hide()
        self.approve = None
        self.offer = None
        self.selection = None
        self.pause.clicked.connect(lambda: self.change(action=self.pause.text().lower()))
        self.visibility.clicked.connect(lambda: self.change(action=self.visibility.text().lower()))
        self.restore.clicked.connect(lambda checked: self.change(restore=checked))
        self.pictures.setToolTip("Put PNG files in the local task pictures folder")
        self.pictures.clicked.connect(self.open_pictures)
        self.rows.currentRowChanged.connect(self.select_row)
        self.rows.itemSelectionChanged.connect(self.refresh)
        self.timer = QTimer(self)
        self.toggle.destroyed.connect(self.timer.stop)
        self.timer.timeout.connect(self.refresh)
        self.timer.start(500)
        self.refresh()

    def open(self):
        self.overlay.present(self)
        self.refresh()

    def reset_workspace(self, tasks):
        self.tasks = tasks
        self.selection = None
        self.rows.clear()
        self.more.setChecked(False)
        self.refresh()

    def deactivate(self):
        super().deactivate()
        self.set_offer(None)
        self.set_removal(())
        self.show_links(())

    def endpoint(self, owner):
        if owner == AGENT:
            return 'Main agent'
        task = self.tasks.tasks[owner]
        return f"{task.spec.get('name', task.kind)} · {owner[:10]} · contract {task.contract_revision}"

    def link_decision(self, route, allow):
        try:
            self.tasks.decide_link(route, allow)
        except ValueError as exc:
            self.show_notice(str(exc))
            return
        self.refresh()

    def show_links(self, rows):
        if rows == self.link_rows:
            return
        self.link_rows = rows
        while self.link_layout.count():
            widget = self.link_layout.takeAt(0).widget()
            widget.setEnabled(False)
            widget.hide()
            widget.deleteLater()
        for route, active in rows:
            box = card(self.link_layout)
            label(box, 'Message link' if active else 'Allow messages?', 'heading')
            label(box, f'From: {self.endpoint(route.sender)}\nTo: {self.endpoint(route.recipient)}')
            via = f'Channel: {route.channel}' if route.channel else 'Direct'
            if route.alias:
                via += f' · alias {route.alias}'
            if route.event:
                via += f" · {route.event} → {route.describe(active)['operation']}"
            label(box, f'{via} · {route.delivery}', 'accent')
            if not active:
                label(box, 'The sender can share its observations with this recipient, which may act on or relay them.', 'warning')
                if route.sender == AGENT:
                    label(box, 'Approving also sends any waiting messages less than 60 seconds old.', 'muted')
            actions = line(box)
            deny = QPushButton('Revoke link' if active else 'Reject')
            deny.clicked.connect(lambda _, r=route: self.link_decision(r, False))
            actions.addWidget(deny)
            actions.addStretch()
            if not active:
                approve = QPushButton('Allow link')
                approve.setProperty('role', 'approve')
                approve.clicked.connect(lambda _, r=route: self.link_decision(r, True))
                actions.addWidget(approve)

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
        self.target.setVisible(offer is not None)
        if offer is not None:
            window, pid, _ = offer[-1]
            self.target.setText(f'Next match within 30 s  ·  Window {window:#x}  ·  PID {pid}')
            self.approve = QPushButton(text)
            self.approve.setAccessibleDescription(self.target.text())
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
                self.show_notice(str(PICTURES))
        except OSError as exc:
            self.show_notice(str(exc))

    def show_notice(self, message):
        self.notice.setText(message)
        self.notice.setVisible(bool(message))

    def set_removal(self, targets):
        if targets == self.marked:
            return
        # Like an approval, a held Remove press belongs to one exact set of revisions.
        if self.remove is not None:
            self.remove.setEnabled(False)
            self.remove.hide()
            self.task_actions.removeWidget(self.remove)
            self.remove.deleteLater()
        self.marked = targets
        count = len(targets)
        self.remove = QPushButton(f'Remove {count}' if count > 1 else 'Remove')
        self.remove.setProperty('role', 'danger')
        self.remove.clicked.connect(lambda: self.remove_selected(targets))
        self.task_actions.addWidget(self.remove)
        self.remove.setVisible(bool(count))

    def remove_selected(self, targets):
        if targets is not self.marked or self.tasks.desktop.control_bridge.cancelled.is_set():
            return
        try:
            self.tasks.remove_selected(targets)
        except ValueError as exc:
            self.refresh()
            self.show_notice(str(exc))
            return
        self.refresh()

    def change(self, **change):
        if self.selection and not self.tasks.desktop.control_bridge.cancelled.is_set():
            try:
                self.tasks.update(*self.selection, change)
            except Exception as exc:
                self.show_notice(str(exc))
                return
        self.refresh()

    def refresh(self):
        tasks = self.tasks
        pending = [r for r, active in tasks.links.items() if not active]
        self.set_badge(f'{len(pending)}?' if pending else str(len(tasks.tasks)) if tasks.tasks else '')
        if not self.toggle.isChecked():
            self.set_offer(None)
            return
        entries = [t.describe(tasks.clock(), native=True) for t in tasks.tasks.values()]
        role = Qt.ItemDataRole.UserRole
        current = self.rows.currentItem()
        selected = current.data(role) if current else None
        marked = {item.data(role) for item in self.rows.selectedItems()}
        if not self.rows.count() and entries:
            marked.add(entries[0]['id'])
        self.rows.blockSignals(True)
        while self.rows.count() > len(entries):
            self.rows.takeItem(self.rows.count() - 1)
        row = None
        for i, t in enumerate(entries):
            if i == self.rows.count():
                self.rows.addItem("")
            item = self.rows.item(i)
            item.setData(role, t["id"])
            item.setSelected(t['id'] in marked)
            if selected == t["id"]:
                row = i
            item.setText(f"{t['name']}     ·     {t['status'].capitalize()}")
        if row is None and entries:
            row = next((i for i, t in enumerate(entries) if t['id'] in marked), 0)
            self.rows.setCurrentRow(row, QItemSelectionModel.SelectionFlag.NoUpdate)
        elif row is not None and row != self.rows.currentRow():
            self.rows.setCurrentRow(row, QItemSelectionModel.SelectionFlag.NoUpdate)
        self.rows.blockSignals(False)
        # Ctrl-click can leave keyboard focus on an unselected row.
        chosen = [t for t in entries if t['id'] in marked]
        targets = tuple((t['id'], t['revision']) for t in chosen)
        self.set_removal(targets)
        count = len(chosen)
        t = chosen[0] if count == 1 else None
        self.hint.setVisible(len(entries) > 1)
        self.rows.setVisible(bool(entries))
        self.restore.setVisible(bool(t) and not tasks.permissions.session_only)
        for widget in (self.status, self.pause, self.visibility, self.more):
            widget.setVisible(bool(t))
        if t:
            self.summary.setText(t['name'])
            self.access.setText('  ·  '.join(CAPABILITIES.get(key, key) for key in t['permissions']))
        elif count:
            self.summary.setText(f'{count} tasks selected')
            self.access.setText('Remove stops the selected tasks and revokes their permissions and links.')
        elif entries:
            self.summary.setText('No tasks selected')
            self.access.setText('Select a task to see its details and controls.')
        else:
            self.summary.setText('No background tasks')
            self.access.setText('Tasks created in the conversation will appear here.')
        self.status.setText(t['status'].capitalize() if t else '')
        if not t or not self.selection or t['id'] != self.selection[0]:
            self.more.setChecked(False)
        self.selection = targets[0] if t else None
        rows = [(r, False) for r in pending]
        rows.extend((r, True) for r, active in tasks.links.items()
                    if active and t and t['id'] in (r.sender, r.recipient))
        self.show_links(tuple(rows))
        enabled = bool(count) and not tasks.desktop.control_bridge.cancelled.is_set()
        self.remove.setEnabled(enabled)
        enabled = enabled and bool(t)
        self.restore.setEnabled(enabled)
        self.restore.setChecked(bool(t and t["restore"]))
        self.visibility.setEnabled(enabled and "draw" in t["permissions"])
        self.visibility.setText("Hide" if not t or t["visible"] else "Show")
        self.pause.setEnabled(enabled and t["status"] != "finished")
        self.pause.setText("Pause" if not t or t["status"] in ("running", "waiting") else "Resume")
        description = ''
        notices = []
        offer, offer_text = None, ""
        if t:
            description = f"Task {t['id'][:10]} · revision {t['revision']}\n{t['kind']} · Delivery: {t['delivery']}"
            if "z_index" in t:
                description += f" · z {t['z_index']}"
            if "region" in t:
                layers = ", ".join(name[:13] for name in t["layers"])
                description += f"\nMonitor {t['monitor']} {t['region']}"
                description += f" · layers: {layers} · colors: {t['color_mode']}"
            if t["kind"] == "live":
                inputs = [f"{s['name']}: " + (f"window {s['window']} / PID {s['pid']}" if 'window' in s
                          else f"monitor {s['monitor']}") + (f" {s['region']}" if 'region' in s else '')
                          for s in t['sources']]
                if 'monitors' in t:
                    target = 'all monitors' if t['monitors'] == 'all' else f"monitors {t['monitors']}"
                else:
                    target = f"monitor {t['monitor']} {t['output'] or 'full'}"
                description += f"\n{', '.join(inputs) or 'No capture'} → {target}"
                if stats := t['metrics']:
                    description += (f"\n{stats['fps']} fps · {stats['render_ms']} ms · {stats['skipped']} skipped"
                                    f" · {stats['callbacks']} callbacks")
            if box := tasks.bus.boxes.get(t['id']):
                mail = box.stats(tasks.clock())
                description += (f"\nInbox: {mail['pending']}/{MAX_PENDING} pending · {mail['bytes']}/{MAX_BYTES} bytes"
                                f"\n{mail.get('delivered', 0)} delivered · {mail.get('sent', 0)} sent")
                outcomes = [f'{mail[key]} {key}' for key in ('replaced', 'expired', 'cancelled', 'rejected',
                                                              'blocked', 'unsupported') if mail.get(key)]
                if outcomes:
                    description += '\n' + ' · '.join(outcomes)
            if t['last_event']:
                description += f"\nLast event: {t['last_event'].get('event', '—')}"
            if t["error"]:
                notices.append(t['error'])
            if "requested_key" in t and enabled and t["status"] == "running":
                task = tasks.tasks[t["id"]]
                key = t["requested_key"]
                if task.approved_at is not None:
                    notices.append(f"Armed: one {key} tap. Pause to revoke.")
                elif task.target:
                    _, _, app = task.target
                    offer = (*self.selection, task.target)
                    app = "".join(c for c in app if c.isalnum())[:24]
                    offer_text = f"Allow one {key} tap\n{fill(app, width=16)}"
                else:
                    notices.append(f"To request {key}, focus the X11 window containing the crop.")
                if t["last_event"] and "tap" in t["last_event"]:
                    description += f" · Last tap: {t['last_event']['tap']}"
        self.set_offer(offer, offer_text)
        if tasks.restore_errors:
            notices.append(tasks.restore_errors[0])
        self.show_notice('\n'.join(notices))
        self.details.setText(description)
