"""Native consent surfaces in the protected conversation window, outside WebChannel."""

from dataclasses import replace
from itertools import groupby

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import QCheckBox, QFrame, QHBoxLayout, QLineEdit, QPushButton, QSpinBox, QVBoxLayout, QWidget

from conversation_panel import CheckBox, ConversationPanel, card, label, line, scale_type
from permissions import AGENT, NAMES, WRITES, keyboard_keys


# Short action labels keep Manage and Revoke on the same row at the minimum width.
START_TARGETS = {
    'keyboard_read': 'keyboard monitoring', 'keyboard_write': 'keyboard control',
    'mouse_read': 'mouse monitoring', 'mouse_write': 'mouse control',
    'capture': 'screen capture', 'overlay': 'overlay drawing', 'windows': 'window listing',
    'python': 'sandboxed Python', 'task': 'background task',
    'microphone': 'microphone transcription', 'gaze': 'camera gaze sharing',
}


def recipient(request):
    if request.owner == AGENT:
        return 'Main agent'
    return f'Task {request.owner[:10]} · revision {request.revision} · {request.label}'


def usage(info, quota=None):
    blocked = ', '.join(f'{reason}: {n}' for reason, n in info['blocked'].items())
    remaining = info['remaining_s']
    parts = [f"{info['total']} used"]
    if quota:
        parts.append(f"{max(0, quota - info['total'])} remaining")
    if remaining is not None:
        parts.append(f'{remaining:g}s left')
    elif quota is not None:
        parts.append('Until exit')
    parts.append(f"{info['last_second']} last second")
    parts.append(f"{sum(info['blocked'].values())} blocked" + (f' ({blocked})' if blocked else ''))
    return ' · '.join(parts)


class LimitSpinBox(QSpinBox):
    def __init__(self):
        super().__init__()
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

    def wheelEvent(self, event):
        # Scrolling the panel must never change consent, even over the focused limit.
        event.ignore()


class LimitDraft:
    """Keep raw edits, even invalid ones, but never reuse a consent button."""

    def __init__(self):
        self.values = {}
        self.editors = {}
        self.focus = None

    def bind(self, field, widget):
        self.editors[field] = widget
        if field not in self.values:
            return
        value = self.values[field]
        if isinstance(widget, QCheckBox):
            widget.setChecked(value)
        elif isinstance(widget, QSpinBox):
            widget.setValue(value)
        else:
            widget.setText(value)

    def save(self):
        self.focus = None
        for field, widget in self.editors.items():
            if isinstance(widget, QCheckBox):
                self.values[field] = widget.isChecked()
            elif isinstance(widget, QSpinBox):
                self.values[field] = widget.value()
            else:
                self.values[field] = widget.text()
            if widget.hasFocus():
                self.focus = field
                edit = widget.lineEdit() if isinstance(widget, QSpinBox) else widget
                if isinstance(edit, QLineEdit):
                    cursor = edit.cursorPosition()
                    length = edit.selectionLength()
                    # Qt needs a negative length to keep the cursor at the left end.
                    if cursor == edit.selectionStart():
                        length = -length
                    self.typing = edit.text(), cursor - length, length
        self.editors.clear()

    def restore_focus(self):
        widget = self.editors.get(self.focus)
        if widget is None:
            return
        widget.setFocus()
        edit = widget.lineEdit() if isinstance(widget, QSpinBox) else widget
        if isinstance(edit, QLineEdit):
            # A spin box normalizes unfinished input when shown, so restore it afterwards.
            text, anchor, length = self.typing
            edit.setText(text)
            edit.setSelection(anchor, length)


def limits(layout, terms, draft, *, managing=False):
    if terms.keys:
        row = line(layout)
        label(row, 'Allowed keys · space-separated', 'muted')
        keys = QLineEdit(' '.join(terms.keys))
        keys.setAccessibleName('Allowed keys')
        draft.bind('keys', keys)
        row.addWidget(keys, 1)
    operations = {}
    if len(terms.operations) > 1:
        row = line(layout)
        for op in terms.operations:
            check = CheckBox(op)
            check.setChecked(True)
            draft.bind(op, check)
            operations[op] = check
            row.addWidget(check)
        row.addStretch()
    fields = {}
    for field, title in [('rate', '/s'), ('total', ' total'), ('seconds', ' s'), ('hold_ms', ' ms hold')]:
        value = getattr(terms, field)
        if value or field == 'seconds':
            if len(fields) % 2 == 0:
                row = line(layout)
            edit = LimitSpinBox()
            edit.setAccessibleName(field)
            edit.setRange(int(bool(value)), value or 86400)
            edit.setValue(value)
            edit.setSuffix(title)
            if not value:
                edit.setSpecialValueText('Until exit')
            draft.bind(field, edit)
            fields[field] = edit
            row.addWidget(edit)
    priority = CheckBox('My input takes priority during use and for 1s after')
    if terms.kind in WRITES:
        priority.setChecked(not managing or not terms.simultaneous)
        priority.setEnabled(terms.simultaneous)
        draft.bind('priority', priority)
        layout.addWidget(priority)

    def selected():
        values = {k: w.value() for k, w in fields.items()}
        if terms.keys:
            values['keys'] = keyboard_keys(keys.text().split())
        if operations:
            chosen = tuple(op for op, check in operations.items() if check.isChecked())
            if not chosen or chosen == ('chord',):
                raise ValueError('Select an action or deselect this permission')
            if 'type' in chosen and values['keys'] != ('*',):
                raise ValueError('Deselect type to restrict the allowed keys')
            values['operations'] = chosen
            if 'hold' not in chosen:
                values['hold_ms'] = 0
        return replace(terms, **values, simultaneous=terms.simultaneous and not priority.isChecked())
    return selected


class PermissionPanel(ConversationPanel):
    def __init__(self, bridge, overlay):
        super().__init__(overlay, 'Permissions')
        self.bridge, self.store = bridge, bridge.permissions
        self.tabs = {}
        for page in ('Overview', 'Requests', 'History'):
            tab = QPushButton(page)
            tab.setProperty('role', 'tab')
            tab.setCheckable(True)
            tab.clicked.connect(lambda checked, page=page: self.show_page(page))
            self.navigation.addWidget(tab)
            self.tabs[page] = tab
        self.page = None
        self.group = 'Recipient'
        self.deferred = set()
        self.request_owner = None
        self.footer = None
        self.drafts = {}
        self.detail = None
        self.version = None
        self.stats = []
        self.timer = QTimer(self)
        self.toggle.destroyed.connect(self.timer.stop)
        self.timer.timeout.connect(self.refresh)
        self.timer.start(200)
        self.refresh()

    def open(self):
        self.show_page('Requests' if self.store.pending else 'Overview')

    def deactivate(self):
        super().deactivate()
        self.page = self.detail = None
        self.stats.clear()
        # Closing or switching panels defers current prompts, not future requests.
        self.deferred.update(r.id for r in self.store.pending.values())
        self.deferred.update(g.id for g in self.store.grants.values() if not g.enabled)

    def show_page(self, page, detail=None):
        self.page, self.detail = page, detail
        self.refresh(force=True)

    def action_bar(self):
        self.footer = QFrame()
        self.footer.setProperty('role', 'actions')
        self.layout().addWidget(self.footer)
        row = QHBoxLayout(self.footer)
        row.setContentsMargins(12, 8, 12, 8)
        row.setSpacing(8)
        return row

    def button(self, row, text, action, role=''):
        button = QPushButton(text)
        button.setProperty('role', role)
        button.setAutoDefault(False)
        row.addWidget(button)
        version = self.store.version

        def click():
            current = self.scroll.isAncestorOf(button) or (self.footer and self.footer.isAncestorOf(button))
            if self.overlay.active is not self or not current or version != self.store.version:
                self.refresh()
                return
            try:
                action()
                self.refresh()
            except Exception as exc:
                self.error.setText(str(exc)[:240])
                self.error.show()
                self.scroll.verticalScrollBar().setValue(0)
        button.clicked.connect(click)
        return button

    def refresh(self, force=False):
        p = self.store
        version = (p.version, self.bridge.stopped)
        if not force and version == self.version:
            for widget, grant in self.stats:
                widget.setText(usage(grant.info(p.clock()), grant.terms.total))
            return
        self.version = version
        self.stats = []
        count = len(p.pending)
        self.toggle.setText('Permissions' + (f'  ● {count}' if count else ''))
        bar = self.scroll.verticalScrollBar()
        position = bar.value() if not force and self.overlay.active is self else 0
        # Snapshot before hiding the body: focus loss can normalize a half-typed number.
        current = {(r.id, t) for r in p.pending.values() for t in r.terms}
        current.update((g.id, g.terms) for g in p.grants.values())
        for key, draft in list(self.drafts.items()):
            if key in current:
                draft.save()
            else:
                if draft.editors:
                    position = 0  # Show the new terms, not the previous approval position.
                del self.drafts[key]
        # Retire the action bar with its form; a held press must never change targets.
        if self.footer is not None:
            self.footer.hide()
            self.footer.setParent(self.scroll.widget())
            self.footer = None
        old = self.scroll.takeWidget()
        if old:
            old.setEnabled(False)
            old.hide()
            old.deleteLater()
        self.deferred.intersection_update({r.id for r in p.pending.values()} | {g.id for g in p.grants.values()})
        requests = list(p.pending.values())
        ready = None
        if not self.page:
            requests = [r for r in requests if r.id not in self.deferred]
            if not requests:
                ready = next((g for g in p.grants.values() if not g.enabled and g.terms.continuous
                              and g.id not in self.deferred), None)
            if self.bridge.stopped or not (requests or ready):
                if self.overlay.active is self:
                    self.overlay.dismiss()
                return
        page = self.page or ('Overview' if ready else 'Requests')
        body = QWidget()
        layout = QVBoxLayout(body)
        layout.setContentsMargins(16, 10, 16, 10)
        self.error = label(layout, '', 'warning')
        self.error.hide()
        if self.page == 'Overview':
            heading = line(layout)
            label(heading, 'Permissions', 'title')
            heading.addStretch()
            self.button(heading, 'Revoke all', self.store.invalidate, 'danger')
        if page == 'Requests':
            if not requests:
                label(layout, 'No pending requests.', 'muted')
            else:
                index = next((i for i, r in enumerate(requests) if r.owner == self.request_owner), 0)
                request = requests[index]
                if self.request_owner != request.owner:
                    position = 0
                self.request_owner = request.owner
                if len(requests) > 1:
                    row = line(layout)
                    label(row, f'Request {index + 1} of {len(requests)}', 'accent')
                    row.addStretch()
                    def advance():
                        self.request_owner = requests[(index + 1) % len(requests)].owner
                        self.refresh(force=True)
                    self.button(row, 'Next request →', advance)
                self.request(layout, request)
        elif page == 'History':
            for e in reversed(p.history):
                if e['event'] == 'Pending':
                    continue
                label(layout, f"{e['at']} · {e['event']} · {e['owner'][:10]} · {e['label']}", 'title')
                label(layout, '\n'.join(e['contracts']), 'muted')
                if e['usage']:
                    label(layout, usage(e['usage']))
        elif ready:
            box = card(layout)
            label(box, 'Approved but paused  ·  ' + recipient(ready.request), 'warning')
            label(box, ready.terms.describe())
            row = self.action_bar()
            self.button(row, 'Later', lambda: self.defer(ready))
            self.button(row, 'Manage', lambda: self.show_page('Overview', ready))
            row.addStretch()
            self.start(row, ready)
        else:
            self.overview(layout)
        layout.addStretch()
        for name, tab in self.tabs.items():
            tab.setChecked(name == page)
        self.scroll.setWidget(body)
        self.scroll.updateGeometry()
        self.overlay.present(self)
        if not force:
            for draft in self.drafts.values():
                draft.restore_focus()
        bar.setValue(position)

    def defer(self, obj):
        self.deferred.add(obj.id)
        self.show_page(None)

    def request(self, layout, req):
        label(layout, 'Permission requested  ·  ' + recipient(req), 'warning')
        if any(t.continuous for t in req.terms):
            label(layout, 'Continuous control stays paused until you press Start.', 'muted')
        options = []
        for t in sorted(req.terms, key=lambda x: x.kind not in WRITES):
            draft = self.drafts.setdefault((req.id, t), LimitDraft())
            check = CheckBox(NAMES[t.kind])
            check.setProperty('role', 'permission')
            scale_type(check, 1.1)
            check.setAccessibleName(NAMES[t.kind])
            check.setChecked(True)
            draft.bind('selected', check)
            layout.addWidget(check)
            label(layout, t.describe().split(' · ', 1)[1], 'warning' if t.kind in WRITES else 'muted')
            options.append((check, t, limits(layout, t, draft)))
        def selected():
            return [get() for check, _, get in options if check.isChecked()]
        def decide(terms):
            if self.bridge.stopped:
                raise ValueError('Agent stopped')
            self.store.decide(req, terms)
            self.show_page(None)
        row = self.action_bar()
        self.button(row, 'Reject', lambda: decide([]))
        row.addStretch()
        self.button(row, 'Later', lambda: self.defer(req))
        approve = self.button(row, '', lambda: decide(selected()), 'approve')
        def title():
            chosen = [t for check, t, _ in options if check.isChecked()]
            approve.setEnabled(bool(chosen) and not self.bridge.stopped)
            names = [NAMES[t.kind] for t in chosen]
            if len(names) == 1 and chosen[0].kind == 'capture' and chosen[0].total == 1:
                approve.setText('Allow one screenshot')
            else:
                approve.setText('Allow 1 permission' if len(names) == 1 else f'Allow {len(names)} permissions')
            approve.setToolTip(' · '.join(names))
        for check, _, _ in options:
            check.toggled.connect(title)
        title()

    def start(self, row, g):
        text = 'Start ' + START_TARGETS[g.terms.kind]
        def start():
            if not self.bridge.stopped:
                self.store.manage(g, enabled=True)
        button = self.button(row, text, start, 'approve')
        button.setAccessibleName(text + ' · ' + recipient(g.request))
        button.setEnabled(not self.bridge.stopped)

    def grant_card(self, layout, g, *, managing=False):
        box = card(layout)
        heading = line(box)
        label(heading, recipient(g.request), 'heading')
        heading.addStretch()
        state = label(heading, '●  Active' if g.enabled else 'Ⅱ  Paused', 'active' if g.enabled else 'warning')
        state.setWordWrap(False)
        label(box, g.terms.describe())
        stats = label(box, usage(g.info(self.store.clock()), g.terms.total), 'muted')
        self.stats.append((stats, g))
        if managing:
            draft = self.drafts.setdefault((g.id, g.terms), LimitDraft())
            get = limits(box, g.terms, draft, managing=True)
            self.button(box, 'Tighten limits', lambda: self.store.manage(g, terms=get()), 'approve')
        row = line(box)
        if g.enabled:
            self.button(row, 'Pause', lambda: self.store.manage(g, enabled=False), 'pause')
        else:
            self.start(row, g)
        row.addStretch()
        if not managing:
            self.button(row, 'Manage', lambda: self.show_page('Overview', g))
        self.button(row, 'Revoke', lambda: self.store.revoke(g.request.owner, g.terms.kind), 'danger')

    def overview(self, layout):
        p = self.store
        if self.detail and p.grants.get((self.detail.request.owner, self.detail.terms.kind)) is self.detail:
            self.grant_card(layout, self.detail, managing=True)
            return
        row = line(layout)
        label(row, f'{len(p.grants)} grants  ·  Group by', 'muted')
        def group(mode):
            self.group = mode
            self.show_page('Overview')
        for mode in ('Permission', 'Recipient'):
            self.button(row, mode, lambda mode=mode: group(mode), 'approve' if mode == self.group else '')
        if not p.grants:
            label(layout, 'No access granted. Typed chat is available.', 'title')
        by_owner = self.group == 'Recipient'
        def key(g):
            return g.request.owner if by_owner else (g.terms.kind not in WRITES, g.terms.kind)
        for _, grants in groupby(sorted(p.grants.values(), key=key), key):
            entries = sorted(grants, key=lambda g: g.terms.kind not in WRITES)
            first = entries[0]
            row = line(layout)
            label(row, recipient(first.request) if by_owner else NAMES[first.terms.kind], 'title')
            if by_owner:
                self.button(row, 'Revoke recipient', lambda who=first.request.owner: p.invalidate(who), 'danger')
            for g in entries:
                self.grant_card(layout, g)
