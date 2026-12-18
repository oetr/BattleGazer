"""Native consent surfaces in the protected conversation window, outside WebChannel."""

from dataclasses import replace
from itertools import groupby

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (QCheckBox, QHBoxLayout, QLabel, QLineEdit, QPushButton,
                               QSpinBox, QVBoxLayout, QWidget)

from conversation_panel import ConversationPanel
from permissions import AGENT, NAMES, WRITES, keyboard_keys


STYLE = '''
QWidget { background:#151b24; color:#e7edf5; }
QScrollArea { border:0; }
QPushButton, QSpinBox, QLineEdit { background:#263240; border:1px solid #394859; padding:5px 9px; border-radius:6px; }
QPushButton:hover { border-color:#8adbc9; }
QPushButton:disabled { color:#718093; }
QPushButton[role="approve"], QPushButton:checked { background:#226859; color:white; }
QPushButton[role="danger"] { background:#48242e; color:#ffb1b8; }
QLabel[role="title"] { color:#91e2d2; font-weight:600; }
QLabel[role="warning"] { color:#ffc579; font-weight:600; }
QLabel[role="muted"] { color:#aab8ca; }
'''


def recipient(request):
    if request.owner == AGENT:
        return 'Main agent'
    return f'Task {request.owner[:10]} · revision {request.revision} · {request.label}'


def line(layout):
    row = QHBoxLayout()
    layout.addLayout(row)
    return row


def label(layout, text, role=''):
    widget = QLabel()
    widget.setTextFormat(Qt.TextFormat.PlainText)
    widget.setWordWrap(True)
    widget.setText(text)
    widget.setProperty('role', role)
    layout.addWidget(widget)
    return widget


def usage(info):
    blocked = ', '.join(f'{reason}: {n}' for reason, n in info['blocked'].items())
    remaining = info['remaining_s']
    return (f"{info['total']} used · {info['last_second']} last second · "
            f"{sum(info['blocked'].values())} blocked" + (f' ({blocked})' if blocked else '') +
            (f' · {remaining}s left' if remaining is not None else ''))


def limits(layout, terms, *, managing=False):
    if terms.keys:
        row = line(layout)
        label(row, 'Allowed keys · space-separated', 'muted')
        keys = QLineEdit(' '.join(terms.keys))
        keys.setAccessibleName('Allowed keys')
        row.addWidget(keys, 1)
    operations = {}
    if len(terms.operations) > 1:
        row = line(layout)
        for op in terms.operations:
            check = QCheckBox(op)
            check.setChecked(True)
            operations[op] = check
            row.addWidget(check)
        row.addStretch()
    fields = {}
    row = line(layout)
    for field, title in [('rate', '/s'), ('total', ' total'), ('seconds', ' s'), ('hold_ms', ' ms hold')]:
        value = getattr(terms, field)
        if value or field == 'seconds':
            edit = QSpinBox()
            edit.setAccessibleName(field)
            edit.setRange(int(bool(value)), value or 86400)
            edit.setValue(value)
            edit.setSuffix(title)
            if not value:
                edit.setSpecialValueText('Until exit')
            fields[field] = edit
            row.addWidget(edit)
    row.addStretch()
    priority = QCheckBox('Give me priority while active and for 1 second after')
    if terms.kind in WRITES:
        priority.setChecked(not managing or not terms.simultaneous)
        priority.setEnabled(terms.simultaneous)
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
        self.setStyleSheet(STYLE)
        self.tabs = {}
        for page in ('Overview', 'Requests', 'History'):
            tab = QPushButton(page)
            tab.setCheckable(True)
            tab.clicked.connect(lambda checked, page=page: self.show_page(page))
            self.navigation.addWidget(tab)
            self.tabs[page] = tab
        self.page = None
        self.group = 'Permission'
        self.deferred = set()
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

    def button(self, row, text, action, role=''):
        button = QPushButton(text)
        button.setProperty('role', role)
        button.setAutoDefault(False)
        row.addWidget(button)
        version = self.store.version
        body = self.scroll.widget()

        def click():
            if self.overlay.active is not self or body is not self.scroll.widget() or version != self.store.version:
                self.refresh()
                return
            try:
                action()
                self.refresh()
            except Exception as exc:
                self.error.setText(str(exc)[:240])
                self.error.show()
        button.clicked.connect(click)
        return button

    def refresh(self, force=False):
        p = self.store
        version = (p.version, self.bridge.stopped)
        if not force and version == self.version:
            for widget, grant in self.stats:
                widget.setText(usage(grant.info(p.clock())))
            return
        self.version = version
        self.stats = []
        count = len(p.pending)
        self.toggle.setText('Permissions' + (f'  ● {count}' if count else ''))
        old = self.scroll.takeWidget()
        if old:
            old.setEnabled(False)
            old.hide()
            old.deleteLater()
        body = QWidget()
        layout = QVBoxLayout(body)
        self.scroll.setWidget(body)
        layout.setContentsMargins(16, 10, 16, 10)
        self.error = label(layout, '', 'warning')
        self.error.hide()
        self.deferred.intersection_update({r.id for r in p.pending.values()} | {g.id for g in p.grants.values()})
        if not self.page:
            req = next((r for r in p.pending.values() if r.id not in self.deferred), None)
            ready = next((g for g in p.grants.values() if not g.enabled and g.terms.continuous
                          and g.id not in self.deferred), None)
            if self.bridge.stopped or not (req or ready):
                if self.overlay.active is self:
                    self.overlay.dismiss()
                return
            if req:
                self.request(layout, req)
            else:
                label(layout, 'Waiting for you  ·  ' + recipient(ready.request), 'warning')
                label(layout, ready.terms.describe())
                row = line(layout)
                self.start(row, ready)
                self.button(row, 'Later', lambda: self.defer(ready))
                self.button(row, 'Manage', lambda: self.show_page('Overview', ready))
        else:
            heading = line(layout)
            label(heading, 'Permissions', 'title')
            heading.addStretch()
            self.button(heading, 'Revoke all', self.store.invalidate, 'danger')
            if self.page == 'Requests':
                if not count:
                    label(layout, 'No pending requests.', 'muted')
                for r in list(p.pending.values()):
                    self.request(layout, r, expanded=True)
            elif self.page == 'History':
                for e in reversed(p.history):
                    if e['event'] == 'Pending':
                        continue
                    label(layout, f"{e['at']} · {e['event']} · {e['owner'][:10]} · {e['label']}", 'title')
                    label(layout, '\n'.join(e['contracts']), 'muted')
                    if e['usage']:
                        label(layout, usage(e['usage']))
            else:
                self.overview(layout)
        layout.addStretch()
        for page, tab in self.tabs.items():
            tab.setChecked(page == self.page)
        self.scroll.updateGeometry()
        self.overlay.present(self)

    def defer(self, obj):
        self.deferred.add(obj.id)
        self.show_page(None)

    def request(self, layout, req, expanded=False):
        label(layout, 'Permission requested  ·  ' + recipient(req), 'warning')
        options = []
        for t in sorted(req.terms, key=lambda x: x.kind not in WRITES):
            row = line(layout)
            check = QCheckBox()
            check.setAccessibleName(NAMES[t.kind])
            check.setChecked(True)
            row.addWidget(check)
            label(row, t.describe(), 'warning' if t.kind in WRITES else '')
            options.append((check, t, limits(layout, t) if expanded else lambda t=t: replace(t, simultaneous=False)))
            if t.simultaneous and not expanded:
                label(layout, 'User priority retained. Open Edit limits to opt into simultaneous control.', 'muted')
        row = line(layout)
        def selected():
            return [get() for check, _, get in options if check.isChecked()]
        def decide(terms):
            if self.bridge.stopped:
                raise ValueError('Agent stopped')
            self.store.decide(req, terms)
            self.show_page(None)
        approve = self.button(row, '', lambda: decide(selected()), 'approve')
        def title():
            chosen = [t for check, t, _ in options if check.isChecked()]
            approve.setEnabled(bool(chosen) and not self.bridge.stopped)
            names = [NAMES[t.kind] for t in chosen]
            if not names:
                approve.setText('Select a permission')
            elif len(names) == 1 and chosen[0].kind == 'capture' and chosen[0].total == 1:
                approve.setText('Allow one screenshot')
            elif len(names) == 1:
                approve.setText('Allow ' + names[0])
            else:
                approve.setText(f'Allow {len(names)} selected permissions')
            approve.setToolTip(' · '.join(names))
        for check, _, _ in options:
            check.toggled.connect(title)
        title()
        row = line(layout)
        row.addStretch()
        if not expanded:
            self.button(row, 'Edit limits', lambda: self.show_page('Requests'))
        self.button(row, 'Later', lambda: self.defer(req))
        self.button(row, 'Reject', lambda: decide([]), 'danger')

    def start(self, row, g):
        text = 'Start ' + (g.terms.kind.split('_')[0] + ' control' if g.terms.kind in WRITES else NAMES[g.terms.kind])
        def start():
            if not self.bridge.stopped:
                self.store.manage(g, enabled=True)
        self.button(row, text, start, 'approve').setEnabled(not self.bridge.stopped)

    def overview(self, layout):
        p = self.store
        if self.detail and p.grants.get((self.detail.request.owner, self.detail.terms.kind)) is self.detail:
            g = self.detail
            label(layout, recipient(g.request), 'title')
            label(layout, g.terms.describe())
            self.stats.append((label(layout, usage(g.info(p.clock()))), g))
            get = limits(layout, g.terms, managing=True)
            row = line(layout)
            self.button(row, 'Tighten limits', lambda: p.manage(g, terms=get()), 'approve')
            if g.enabled:
                self.button(row, 'Pause', lambda: p.manage(g, enabled=False))
            else:
                self.start(row, g)
            self.button(row, 'Revoke', lambda: p.revoke(g.request.owner, g.terms.kind), 'danger')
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
                row = line(layout)
                label(row, ('' if by_owner else recipient(g.request) + ' · ') +
                      ('' if g.enabled else 'Paused · ') + g.terms.describe())
                self.button(row, 'Manage', lambda g=g: self.show_page('Overview', g))
                self.button(row, 'Revoke', lambda g=g: p.revoke(g.request.owner, g.terms.kind), 'danger')
