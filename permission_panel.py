"""Native consent surfaces in the protected conversation window, outside WebChannel."""

from dataclasses import replace
from itertools import groupby

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (QAbstractButton, QFormLayout, QFrame, QGridLayout, QHBoxLayout,
                               QLineEdit, QPushButton, QSpinBox, QVBoxLayout, QWidget)

from conversation_panel import CheckBox, ConversationPanel, SelectionList, card, label, line, scale_type
from permissions import AGENT, INPUT, LIMITS, MESSAGING, METERED, NAMES, OPERATIONS, WRITES, Terms, keyboard_keys


MODES = dict(ask='Ask as needed', custom='Custom access', full='Full access')


# Short action labels keep Manage and Revoke on the same row at the minimum width.
START_TARGETS = {
    'keyboard_read': 'key monitoring', 'keyboard_write': 'keyboard control',
    'mouse_read': 'mouse monitoring', 'mouse_write': 'mouse control',
    'capture': 'screen capture', 'overlay': 'overlay drawing', 'windows': 'window listing',
    'python': 'sandboxed Python', 'task': 'background task',
    'microphone': 'microphone sharing', 'gaze': 'gaze sharing',
}


def recipient(request):
    if request.owner == AGENT:
        return 'Main agent'
    if request.owner.startswith('worker:'):
        return f'Worker · {request.label}'
    return f'{request.label}  ·  Task {request.owner[:10]} · revision {request.revision}'


def permission_name(kind):
    name = START_TARGETS[kind]
    return name[:1].upper() + name[1:]


def access_text(terms):
    parts = terms.scope() or [NAMES[terms.kind]]
    if terms.hold_ms:
        parts.append(f'hold up to {terms.hold_ms:,} ms')
    if terms.kind in WRITES:
        parts.append('alongside you' if terms.simultaneous else 'your input takes priority + 1 s')
    return ' · '.join(parts)


def limit_text(terms):
    limits = [f'{terms.seconds:,} s or until exit' if terms.seconds else 'Until exit']
    if terms.total == 1:
        limits.append('One use')
    elif terms.kind in METERED:
        limits.extend([f'{terms.rate}/s' if terms.rate else 'Unlimited rate',
                       f'{terms.total:,} total' if terms.total else 'Unlimited uses'])
    return '   ·   '.join(limits)


def usage(info, quota=None):
    blocked = ', '.join(f'{reason}: {n}' for reason, n in info['blocked'].items())
    remaining = info['remaining_s']
    parts = [f"{info['total']:,} used"]
    if quota:
        parts.append(f"{max(0, quota - info['total']):,} remaining")
    if remaining is not None:
        parts.append(f'{remaining:g}s left')
    if info['last_second']:
        parts.append(f"{info['last_second']} last second")
    if blocked:
        parts.append(f"{sum(info['blocked'].values())} blocked ({blocked})")
    return ' · '.join(parts)


def grant_usage(store, grant):
    text = usage(grant.info(store.clock()), grant.terms.total)
    kind = grant.terms.kind
    if grant.automatic and store.rules[kind].total:
        left = store.rules[kind].total - store.budgets[kind].count
        text += f' · {left:,} shared uses left'
    return text


def history_events(records):
    previous = {}
    for event in records:
        if event['event'] == 'Pending':
            continue
        info = event['usage']
        contracts = '\n'.join(event['contracts'])
        if info:
            name = permission_name(info['kind'])
            before = previous.get(info['id'])
            previous[info['id']] = contracts
            if before and before != contracts:
                contracts = f'Before: {before}\nAfter: {contracts}'
            details = contracts + '\n' + usage(info)
        else:
            count = len(event['contracts'])
            name = '1 permission' if count == 1 else f'{count} permissions'
            details = 'Requested:\n' + contracts
        who = 'Main agent' if event['owner'] == AGENT else f"{event['label']} · Task {event['owner'][:10]}"
        action = 'Approved, paused' if event['event'] == 'Ready' else event['event']
        yield event, f'{name}  ·  {action}\n{who}', details


class LimitSpinBox(QSpinBox):
    def __init__(self, field, maximum, suffix, *, name=None):
        super().__init__()
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setButtonSymbols(QSpinBox.ButtonSymbols.PlusMinus)
        self.setAccessibleName(name or field)
        self.setRange(int(bool(maximum)), maximum or LIMITS[field])
        self.setValue(maximum)
        self.setSuffix(suffix)
        if not maximum:
            self.setSpecialValueText('Until exit' if field == 'seconds' else 'Unlimited')
            self.setToolTip('Set a duration in seconds, or zero for access until exit.' if field == 'seconds'
                            else 'Set zero for unlimited.')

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
        if isinstance(widget, QAbstractButton):
            widget.setChecked(value)
        elif isinstance(widget, QSpinBox):
            widget.setValue(value)
        else:
            widget.setText(value)

    def save(self):
        self.focus = None
        for field, widget in self.editors.items():
            if isinstance(widget, QAbstractButton):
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

    def on_change(self, callback):
        for widget in self.editors.values():
            if isinstance(widget, QAbstractButton):
                widget.toggled.connect(callback)
            elif isinstance(widget, QSpinBox):
                widget.valueChanged.connect(callback)
            else:
                widget.textChanged.connect(callback)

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


def alongside_choice(layout, terms, draft, *, checked, approval=False):
    if not terms.simultaneous and not (approval and terms.kind in WRITES):
        return None
    check = CheckBox(f'{NAMES[terms.kind]} alongside you')
    check.setChecked(checked and terms.simultaneous)
    draft.bind('simultaneous', check)
    layout.addWidget(check)
    return check


def add_limit(form, draft, field, title, suffix, value, *, adjustable=False, name=None):
    edit = LimitSpinBox(field, 0 if adjustable else value, suffix, name=name)
    edit.setValue(value)
    draft.bind(field, edit)
    if not adjustable:
        form.addRow(title, edit)
        return edit
    row = QHBoxLayout()
    row.addWidget(edit)
    unlimited = CheckBox(edit.specialValueText())
    unlimited.setAccessibleName((name or field) + ' unlimited')
    unlimited.setChecked(edit.value() == 0)
    finite = edit.value() or value or 1

    def update(number):
        nonlocal finite
        if number:
            finite = number
        unlimited.setChecked(number == 0)

    edit.valueChanged.connect(update)
    unlimited.toggled.connect(lambda checked: edit.setValue(0 if checked else finite))
    row.addWidget(unlimited)
    form.addRow(title, row)
    return edit


def limits(layout, terms, draft, alongside, *, approval=False):
    form = QFormLayout()
    form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.FieldsStayAtSizeHint)
    form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
    form.setSpacing(8)
    layout.addLayout(form)
    fields = {}
    for field, title, suffix in [('seconds', 'Duration', ' s'), ('rate', 'Rate', ' / s'),
                                 ('total', 'Total uses', ''), ('hold_ms', 'Maximum hold', ' ms')]:
        value = getattr(terms, field)
        if not value and field != 'seconds' and not (field in LIMITS and terms.kind in METERED):
            continue
        fields[field] = add_limit(form, draft, field, title, suffix, value,
                                  adjustable=approval and terms.kind in WRITES and field in LIMITS)
    if terms.keys:
        label(layout, 'Allowed keys  ·  separate with spaces', 'muted')
        keys = QLineEdit(' '.join(terms.keys))
        keys.setAccessibleName('Allowed keys')
        draft.bind('keys', keys)
        layout.addWidget(keys)
    operations = {}
    if len(terms.operations) > 1:
        grid = QGridLayout()
        layout.addLayout(grid)
        for i, op in enumerate(terms.operations):
            check = CheckBox(op)
            check.setChecked(True)
            draft.bind(op, check)
            operations[op] = check
            grid.addWidget(check, i // 2, i % 2)
        if 'hold_ms' in fields:
            fields['hold_ms'].setEnabled(operations['hold'].isChecked())
            operations['hold'].toggled.connect(fields['hold_ms'].setEnabled)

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
        if alongside is not None:
            values['simultaneous'] = alongside.isChecked()
        result = replace(terms, **values)
        if not terms.permits(result, confirmed=approval):
            raise ValueError('Choose only the requested keys and actions.')
        return result
    return selected


class PermissionChoice:
    def __init__(self, layout, terms, draft):
        self.terms = terms
        self.draft = draft
        box = card(layout)
        row = line(box)
        self.check = CheckBox(permission_name(terms.kind))
        self.check.setProperty('role', 'permission')
        scale_type(self.check, 1.1)
        self.check.setAccessibleName(NAMES[terms.kind])
        self.check.setChecked(True)
        draft.bind('selected', self.check)
        row.addWidget(self.check, 1)
        self.edit = QPushButton()
        self.edit.setCheckable(True)
        self.edit.setProperty('role', 'disclosure')
        self.edit.setAccessibleName('Edit limits: ' + NAMES[terms.kind])
        draft.bind('expanded', self.edit)
        row.addWidget(self.edit)
        self.scope = label(box, '')
        # Show the requested mouse mode outside Limits. Keyboard sharing stays opt-in.
        self.alongside = alongside_choice(box, terms, draft, checked=terms.kind == 'mouse_write', approval=True)
        self.summary = label(box, '', 'accent')
        self.problem = label(box, '', 'warning')
        self.form = QWidget()
        self.form.setProperty('role', 'content')
        box.addWidget(self.form)
        content = QVBoxLayout(self.form)
        content.setContentsMargins(0, 4, 0, 4)
        self.read = limits(content, terms, draft, self.alongside, approval=True)
        label(content, 'Requested: ' + terms.describe(), 'muted')
        self.confirm = CheckBox('Confirm more access than requested')
        self.confirm.setAccessibleName('Confirm expansion: ' + NAMES[terms.kind])
        box.addWidget(self.confirm)
        self.expansion = None

    def preview(self):
        selected = self.check.isChecked()
        expanded = selected and self.edit.isChecked()
        self.edit.setEnabled(selected)
        self.edit.setText('Limits ▴' if expanded else 'Limits ▾')
        if self.alongside is not None:
            self.alongside.setVisible(selected)
        self.form.setVisible(expanded)
        self.problem.setVisible(False)
        self.confirm.hide()
        if not selected:
            self.confirm.setChecked(False)
            self.scope.setText(access_text(self.terms))
            self.summary.setText('Not selected')
            return None
        try:
            terms = self.read()
        except ValueError as exc:
            self.confirm.setChecked(False)
            self.scope.setText(access_text(self.terms))
            self.problem.setText(str(exc))
            self.problem.show()
            self.summary.setText('Check limits before allowing')
            return None
        self.scope.setText(access_text(terms))
        if terms.simultaneous:
            self.problem.setText('Control can continue while you are using the device.')
            self.problem.show()
        activation = 'Needs Start if you only allow' if terms.continuous else 'Available on approval'
        self.summary.setText(f'{activation}   ·   {limit_text(terms)}')
        expansion = terms if self.terms.expands_limits(terms) else None
        if self.expansion != expansion:
            self.expansion = expansion
            self.confirm.setChecked(False)
        if expansion:
            self.problem.setText('Exceeds request: ' + self.terms.describe())
            self.problem.show()
            self.confirm.show()
            if not self.confirm.isChecked():
                return None
        return terms


class SavedChoice:
    """Edit one desktop-wide rule. Never derive it from a one-off request."""

    def __init__(self, layout, kind, rule, draft):
        self.kind = kind
        self.draft = draft
        row = line(layout)
        self.enabled = CheckBox(permission_name(kind))
        self.enabled.setAccessibleName(NAMES[kind])
        self.enabled.setChecked(rule is not None)
        draft.bind('selected', self.enabled)
        row.addWidget(self.enabled, 1)
        self.state = label(row, '', 'muted')
        self.state.setWordWrap(False)
        self.edit = QPushButton()
        self.edit.setProperty('role', 'disclosure')
        self.edit.setCheckable(True)
        self.edit.setAccessibleName('Configure ' + NAMES[kind])
        draft.bind('expanded', self.edit)
        row.addWidget(self.edit)
        self.summary = label(layout, '', 'accent')
        self.details = QWidget()
        self.details.setProperty('role', 'content')
        layout.addWidget(self.details)
        form = QVBoxLayout(self.details)
        form.setContentsMargins(12, 0, 0, 6)
        label(form, NAMES[kind], 'muted')
        if kind.startswith('keyboard'):
            label(form, 'Separate keys with spaces. * includes all keys, even sensitive typing.', 'warning')
            keys = QLineEdit(' '.join(rule.keys) if rule else '')
            keys.setAccessibleName(NAMES[kind] + ' keys')
            draft.bind('keys', keys)
            form.addWidget(keys)
        if kind in OPERATIONS:
            defaults = {'mouse_write': 'click', 'mouse_read': 'position', 'keyboard_write': 'tap'}
            grid = QGridLayout()
            form.addLayout(grid)
            for i, op in enumerate(sorted(OPERATIONS[kind])):
                check = CheckBox(op)
                check.setAccessibleName(NAMES[kind] + ' ' + op)
                check.setChecked(op in rule.operations if rule else op == defaults[kind])
                draft.bind(op, check)
                grid.addWidget(check, i // 2, i % 2)
        if kind in WRITES:
            hint = ('Typing needs type and *. Shortcuts need tap and chord. Each character or key counts as one use.'
                    if kind == 'keyboard_write' else
                    'Clicking a screenshot needs move and click. Allow at least two uses and two per second.')
            label(form, hint, 'muted')
            alongside = CheckBox('Alongside you instead of yielding for 1 s')
            alongside.setAccessibleName(NAMES[kind] + ' alongside')
            alongside.setChecked(bool(rule and rule.simultaneous))
            draft.bind('simultaneous', alongside)
            form.addWidget(alongside)
        if kind in INPUT | METERED:
            numbers = QFormLayout()
            numbers.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
            form.addLayout(numbers)
        if kind in INPUT:
            add_limit(numbers, draft, 'seconds', 'Duration', ' s', rule.seconds if rule else 0,
                      adjustable=True, name=NAMES[kind] + ' seconds')
            label(form, 'Duration is per activation. The saved rule can activate again on request.', 'muted')
        if kind in METERED:
            for field, title, suffix in [('rate', 'Rate', ' / s'), ('total', 'Total uses', ''),
                                         ('hold_ms', 'Maximum hold', ' ms')]:
                if field == 'hold_ms' and kind not in WRITES:
                    continue
                default = (10 if kind in WRITES else 1) if field == 'rate' else 0
                value = getattr(rule, field) if rule else default
                edit = add_limit(numbers, draft, field, title, suffix, 1000 if field == 'hold_ms' else value,
                                 adjustable=field != 'hold_ms', name=NAMES[kind] + ' ' + field)
                if field == 'hold_ms':
                    edit.setValue(draft.values.get(field, value or 250))
            label(form, 'Zero means unlimited. Rate and total are independent.', 'muted')
        self.enabled.toggled.connect(self.edit.setChecked)

    def read(self):
        widgets = self.draft.editors
        kind = self.kind
        data = dict(kind=kind)
        if kind in INPUT:
            data['seconds'] = widgets['seconds'].value()
        if 'keys' in widgets:
            data['keys'] = widgets['keys'].text().split()
        if kind in OPERATIONS:
            data['operations'] = [op for op in OPERATIONS[kind] if widgets[op].isChecked()]
            if data['operations'] == ['chord']:
                raise ValueError('Choose an action to use with chords')
        if kind in WRITES:
            data['simultaneous'] = widgets['simultaneous'].isChecked()
            if widgets['hold'].isChecked():
                data['hold_ms'] = widgets['hold_ms'].value()
        if kind in METERED:
            data.update(rate=widgets['rate'].value(), total=widgets['total'].value())
        return Terms.parse(data)

    def preview(self):
        allowed = self.enabled.isChecked()
        self.state.setText('Allowed' if allowed else 'Ask')
        self.edit.setEnabled(allowed)
        self.edit.setText('Less ▴' if self.edit.isChecked() else 'Details ▾')
        self.details.setVisible(allowed and self.edit.isChecked())
        self.summary.setVisible(allowed)
        if not allowed:
            return True
        if self.kind in WRITES:
            widgets = self.draft.editors
            widgets['hold_ms'].setEnabled(widgets['hold'].isChecked())
        try:
            self.summary.setText(self.read().describe(saved=True))
        except ValueError as exc:
            self.summary.setText(str(exc))
            return False
        return True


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
        self.marked = set()
        self.deferred = set()
        self.request_owner = None
        self.footer = None
        self.history_limit = 40
        self.expanded_events = {}
        self.drafts = {}
        self.rule_drafts = {}
        self.edit_mode = None
        self.detail = None
        self.version = None
        self.stats = []
        self.timer = QTimer(self)
        self.toggle.destroyed.connect(self.timer.stop)
        self.timer.timeout.connect(self.refresh)
        self.timer.start(200)
        self.refresh()

    def open(self):
        self.show_page('Requests' if self.store.pending and not self.store.paused else 'Overview')

    def deactivate(self):
        super().deactivate()
        self.marked.clear()
        self.rule_drafts.clear()
        self.edit_mode = None
        self.page = self.detail = None
        self.stats.clear()
        # Closing or switching panels defers current prompts, not future requests.
        self.deferred.update(r.id for r in self.store.pending.values())
        self.deferred.update(g.id for g in self.store.grants.values() if not g.enabled)

    def show_page(self, page, detail=None, *, mode=None):
        self.marked.clear()
        self.rule_drafts.clear()
        self.edit_mode = mode
        self.page, self.detail = page, detail
        self.refresh(force=True)

    def action_bar(self):
        self.footer = QFrame()
        self.footer.setProperty('role', 'actions')
        self.layout().addWidget(self.footer)
        row = QHBoxLayout(self.footer)
        row.setContentsMargins(12, 8, 12, 8)
        row.setSpacing(6)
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
        tasks = getattr(self.bridge, 'tasks', None)
        links = tuple(tasks.links.items()) if tasks and self.page == 'Revoke' else ()
        version = (p.version, self.bridge.stopped, links)
        if not force and version == self.version:
            for widget, grant in self.stats:
                widget.setText(grant_usage(p, grant))
            return
        self.version = version
        self.stats = []
        count = len(p.pending)
        self.set_badge('Ⅱ Paused' if p.paused else f'● {count}' if count else '')
        bar = self.scroll.verticalScrollBar()
        position = bar.value() if not force and self.overlay.active is self else 0
        # Snapshot before hiding the body: focus loss can normalize a half-typed number.
        current = {(r.id, t) for r in p.pending.values() for t in r.terms}
        current.update((g.id, g.terms) for g in p.grants.values())
        if p.paused or self.bridge.stopped:
            self.edit_mode = None
            self.rule_drafts.clear()
        for draft in self.rule_drafts.values():
            draft.save()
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
                              and not p.consumed(g) and g.id not in self.deferred), None)
            if p.paused or self.bridge.stopped or not (requests or ready):
                if self.overlay.active is self:
                    self.overlay.dismiss()
                return
        page = self.page or ('Overview' if ready else 'Requests')
        body = QWidget()
        layout = QVBoxLayout(body)
        layout.setContentsMargins(16, 10, 16, 10)
        layout.setSpacing(12)
        self.error = label(layout, '', 'warning')
        self.error.hide()
        if self.detail and p.grants.get((self.detail.request.owner, self.detail.terms.kind)) is not self.detail:
            self.detail = None
        if page != 'History':
            self.global_controls(layout)
        if p.paused and page != 'History':
            label(layout, 'Conversation only', 'title')
            label(layout, 'Typed chat and voice still work. Desktop actions, tools and background jobs are paused.')
            label(layout, 'After resuming permissions, restart suspended jobs individually in Tasks.', 'muted')
        elif page == 'Requests':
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
            self.history(layout)
        elif page == 'Revoke':
            self.revoke_selection(layout, tasks, links)
        elif ready:
            box = card(layout)
            label(box, permission_name(ready.terms.kind), 'title')
            label(box, recipient(ready.request), 'muted')
            label(box, 'Approved but paused. Select Start to enable control.', 'warning')
            label(box, access_text(ready.terms))
            label(box, limit_text(ready.terms), 'accent')
            row = self.action_bar()
            self.button(row, 'Later', lambda: self.defer(ready))
            self.button(row, 'Manage', lambda: self.show_page('Overview', ready), 'disclosure')
            row.addStretch()
            self.start(row, ready)
        else:
            self.overview(layout)
        layout.addStretch()
        for name, tab in self.tabs.items():
            tab.setChecked(name == ('Overview' if page in ('Active', 'Revoke') else page))
        self.scroll.setWidget(body)
        self.scroll.updateGeometry()
        self.overlay.present(self)
        if not force:
            for draft in (*self.drafts.values(), *self.rule_drafts.values()):
                draft.restore_focus()
        bar.setValue(position)

    def global_controls(self, layout):
        p = self.store
        row = line(layout)
        paused = p.paused

        def toggle():
            self.bridge.pause_permissions(not paused)
            self.show_page('Overview')

        pause = self.button(row, 'Resume permissions' if paused else 'Pause all permissions', toggle, 'pause')
        pause.setEnabled(not self.bridge.stopped)
        pause.setToolTip('Keep chat and voice available without tools or desktop access')
        row.addStretch()
        def clear():
            p.invalidate()
            self.show_page('Overview')

        revoke = self.button(row, 'Revoke all', clear, 'danger')
        revoke.setEnabled(bool(p.pending or p.grants or p.rules or p.messaging or p.settings is not None
                               or p.authority.delegation or p.authority.runs))
        revoke.setToolTip('Clear saved access in every profile, active grants, worker approvals and pending requests')
        if not paused and self.page != 'Revoke' and (p.grants or p.pending):
            self.button(layout, 'Bulk revoke…', lambda: self.show_page('Revoke'), 'disclosure').setToolTip(
                'Select permissions, requests and message links to revoke together')

    def revoke_selection(self, layout, tasks, links):
        p = self.store
        label(layout, 'Select permissions to revoke', 'heading')
        label(layout, SelectionList.hint + ' Selected requests will be rejected. Saved rules stay in place; '
              'revoked grants stay off for these recipients this session.', 'muted')
        rows = SelectionList()
        layout.addWidget(rows)
        grants = tuple(p.grants.values())
        requests = tuple(p.pending.values())
        entries = [(g.id, f'{permission_name(g.terms.kind)} · {recipient(g.request)}') for g in grants]
        entries.extend(((r.id, r.terms), f'Pending: {recipient(r)} · ' + ', '.join(permission_name(t.kind) for t in r.terms))
                       for r in requests)
        def endpoint(owner):
            if owner == AGENT:
                return 'Main agent'
            task = tasks.tasks[owner]
            return f"{task.spec.get('name', task.kind)} · {owner[:10]}"
        for route, active in links:
            state = 'Link' if active else 'Pending link'
            text = f'{state}: {endpoint(route.sender)} → {endpoint(route.recipient)}'
            entries.append(((route, active), f"{text} · {route.channel or 'direct'} · {route.delivery}"))
        for i, (key, text) in enumerate(entries):
            rows.addItem(text)
            item = rows.item(i)
            item.setToolTip(text)
            item.setSelected(key in self.marked)

        def apply():
            marked = self.marked.copy()
            for route, active in links:
                if (route, active) in marked and tasks.links.get(route) is active:
                    tasks.decide_link(route, False)
            p.withdraw([g for g in grants if g.id in marked], 'Revoked')
            for req in requests:
                if (req.id, req.terms) in marked and p.pending.get(req.owner) is req:
                    p.decide(req, [])
            self.show_page('Overview')

        bar = self.action_bar()
        self.button(bar, 'Cancel', lambda: self.show_page('Overview'))
        bar.addStretch()
        revoke = self.button(bar, 'Revoke selected', apply, 'danger')
        def selection():
            self.marked = {entries[rows.row(item)][0] for item in rows.selectedItems()}
            revoke.setEnabled(bool(self.marked))
            revoke.setText(f'Revoke selected · {len(self.marked)}')
        rows.itemSelectionChanged.connect(selection)
        selection()

    def defer(self, obj):
        self.deferred.add(obj.id)
        self.show_page(None)

    def history(self, layout):
        label(layout, 'Access history', 'title')
        events = list(history_events(self.store.history))
        if not events:
            label(layout, 'No permission decisions this session.', 'muted')
            return
        # Timestamps can repeat within a second. Only expand the original record.
        self.expanded_events = {id(e): e for e, _, _ in events if id(e) in self.expanded_events}
        for event, summary, details in reversed(events[-self.history_limit:]):
            row = line(layout)
            label(row, event['at'], 'muted').setWordWrap(False)
            label(row, summary)
            row.setStretch(1, 1)
            toggle = QPushButton('Details')
            toggle.setProperty('role', 'disclosure')
            toggle.setAccessibleName('Details: ' + summary)
            toggle.setCheckable(True)
            row.addWidget(toggle)
            detail = label(layout, details, 'muted')
            detail.hide()

            def expand(checked, record=event, widget=detail):
                if checked:
                    self.expanded_events[id(record)] = record
                else:
                    self.expanded_events.pop(id(record), None)
                widget.setVisible(checked)

            toggle.toggled.connect(expand)
            toggle.setChecked(id(event) in self.expanded_events)
        if len(events) > self.history_limit:
            def earlier():
                self.history_limit += 40
                position = self.scroll.verticalScrollBar().value()
                self.refresh(force=True)
                self.scroll.verticalScrollBar().setValue(position)
            self.button(layout, 'Show older events', earlier)

    def request(self, layout, req):
        if req.owner == AGENT:
            label(layout, 'Main agent requests access', 'title')
        else:
            label(layout, req.label, 'title')
            label(layout, f'Task {req.owner[:10]} · revision {req.revision} requests access', 'muted')
        self.button(layout, 'Configure reusable access…',
                    lambda: self.show_page('Overview', mode='custom'), 'disclosure')
        options = []
        for t in sorted(req.terms, key=lambda x: x.kind not in WRITES):
            draft = self.drafts.setdefault((req.id, t), LimitDraft())
            options.append(PermissionChoice(layout, t, draft))

        def selected():
            return [o.read() for o in options if o.check.isChecked()]

        def decide(terms, *, start=False):
            if self.bridge.stopped:
                raise ValueError('Agent stopped')
            confirmed = [o.expansion for o in options if o.confirm.isChecked()]
            self.store.decide(req, terms, start=start, confirmed=confirmed)
            self.show_page(None)
        row = self.action_bar()
        self.button(row, 'Reject', lambda: decide([]))
        row.addStretch()
        self.button(row, 'Later', lambda: self.defer(req))
        actions = QVBoxLayout()
        row.addLayout(actions)
        approve = self.button(actions, '', lambda: decide(selected()), 'approve')
        start = self.button(actions, 'Allow and Start', lambda: decide(selected(), start=True), 'approve')

        def preview():
            chosen = [t for option in options if (t := option.preview()) is not None]
            count = sum(o.check.isChecked() for o in options)
            approve.setEnabled(count > 0 and count == len(chosen) and not self.bridge.stopped)
            continuous = any(t.continuous for t in chosen)
            start.setVisible(continuous)
            start.setEnabled(continuous and approve.isEnabled())
            start.setToolTip('Enable all selected permissions now: ' + ', '.join(NAMES[t.kind] for t in chosen))
            if any(t.simultaneous for t in chosen):
                approve.setText('Allow alongside you' if count == 1 else f'Allow {count} · alongside you')
            elif count == len(chosen) == 1 and chosen[0].kind == 'capture' and chosen[0].total == 1:
                approve.setText('Allow one screenshot')
            else:
                approve.setText('Allow 1 permission' if count == 1 else f'Allow {count} permissions')
            approve.setToolTip(' · '.join(NAMES[t.kind] for t in chosen))

        for option in options:
            option.draft.on_change(preview)
            option.confirm.toggled.connect(preview)
        preview()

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
        title = permission_name(g.terms.kind) if managing or self.group == 'Recipient' else recipient(g.request)
        label(heading, title, 'heading')
        exhausted = self.store.consumed(g)
        current = self.store.state(g.request.owner, g.terms.kind)
        status = {'active': '●  Active', 'paused': 'Ⅱ  Paused'}.get(current, current.capitalize())
        state = label(heading, status, 'active' if self.store.active(g) else 'warning')
        state.setWordWrap(False)
        heading.setStretch(0, 1)
        if managing:
            label(box, recipient(g.request), 'muted')
        label(box, access_text(g.terms))
        label(box, limit_text(g.terms), 'accent')
        stats = label(box, grant_usage(self.store, g), 'muted')
        self.stats.append((stats, g))
        if exhausted:
            self.button(box, 'Revoke', lambda: self.store.revoke(g.request.owner, g.terms.kind), 'danger')
            return
        if managing:
            draft = self.drafts.setdefault((g.id, g.terms), LimitDraft())
            alongside = alongside_choice(box, g.terms, draft, checked=True)
            get = limits(box, g.terms, draft, alongside)
            problem = label(box, '', 'warning')
            apply = self.button(box, 'Tighten limits', lambda: self.store.manage(g, terms=get()), 'approve')

            def validate():
                try:
                    apply.setEnabled(get() != g.terms)
                    problem.hide()
                except ValueError as exc:
                    apply.setEnabled(False)
                    problem.setText(str(exc))
                    problem.show()

            draft.on_change(validate)
            validate()
        if not g.enabled:
            start = line(box)
            self.start(start, g)
            start.addStretch()
        row = line(box)
        if g.enabled:
            self.button(row, 'Pause', lambda: self.store.manage(g, enabled=False), 'pause')
        row.addStretch()
        if not managing:
            self.button(row, 'Manage', lambda: self.show_page('Overview', g))
        self.button(row, 'Revoke', lambda: self.store.revoke(g.request.owner, g.terms.kind), 'danger')

    def access_modes(self, layout):
        p = self.store
        if p.session_only:
            label(layout, 'Workspace access lasts until you switch or quit. Launch permissions stay separate.', 'muted')
        row = line(layout)
        for mode, title in MODES.items():
            button = self.button(row, title, lambda m=mode: self.show_page('Overview', mode=m), 'tab')
            button.setCheckable(True)
            button.setChecked(mode == (self.edit_mode or p.mode))
            button.setEnabled(not self.bridge.stopped)
        if not self.edit_mode:
            if p.mode == 'ask':
                label(layout, 'Approve individual requests for this session.', 'muted')
            else:
                lifetime = 'this session' if p.session_only else 'until revoked'
                label(layout, f'{MODES[p.mode]} · {lifetime}', 'accent')
                label(layout, 'Main agent and all jobs, including new scripts and revisions. '
                      'Uncovered actions still ask.', 'muted')
                if p.rules:
                    label(layout, 'Saved permissions · main agent status', 'heading')
                    for kind in sorted(p.rules, key=lambda k: k not in WRITES):
                        state = p.state(AGENT, kind)
                        grant = p.grants.get((AGENT, kind))
                        source = ' · manual override' if grant and not grant.automatic else ''
                        if grant and grant.restricted:
                            source = ' · tightened'
                        label(layout, f'{permission_name(kind)} · {state.capitalize()}{source}',
                              'active' if state == 'active' else 'muted' if state == 'saved' else 'warning')
                    if WRITES.intersection(p.rules):
                        def restart():
                            if not self.bridge.stopped:
                                p.start_saved_controls()
                        start = self.button(layout, 'Start saved controls', restart, 'approve')
                        start.setEnabled(not self.bridge.stopped and any(p.restartable_controls()))
                        label(layout, 'Resume saved keyboard and mouse control for the main agent only. '
                              'Keeps existing limits and usage. Revoked or exhausted controls stay off.', 'muted')
                if p.messaging:
                    label(layout, 'Saved messaging: ' + ', '.join(MESSAGING[k] for k in MESSAGING if k in p.messaging))
            return

        mode = self.edit_mode
        options = []
        messages = {}
        if mode == 'ask':
            scope = 'this workspace session' if p.session_only else 'this profile'
            label(layout, f'Remove saved access for {scope} and cancel its automatic grants. '
                  'New requests will need your approval.')
        else:
            label(layout, 'This workspace session only' if p.session_only else 'Until revoked · including after restart', 'title')
            scope = ('Desktop-wide for the main agent and all jobs, including new and revised scripts. '
                     if 'task' in p.available else 'For the main agent. ')
            label(layout, scope + 'Covered actions start without asking. Allowed devices can activate on request.',
                  'warning')
        if mode == 'full':
            if 'keyboard_read' in p.available:
                label(layout, 'Includes sensitive typing, screen capture and unlimited input alongside you. '
                      'Your input will not take priority.', 'warning')
            label(layout, 'All available capabilities in this profile: ' + ' · '.join(
                NAMES[k] for k in NAMES if k in p.available))
        elif mode == 'custom':
            label(layout, 'Unchecked permissions still ask. Limits are shared across jobs. Changing a rule '
                  'starts a new budget for that capability.', 'muted')
            box = card(layout)
            for kind in NAMES:
                if kind in p.available:
                    draft = self.rule_drafts.setdefault(kind, LimitDraft())
                    options.append(SavedChoice(box, kind, p.rules.get(kind), draft))

        if mode != 'ask' and 'task' in p.available:
            box = card(layout)
            label(box, 'Task messaging', 'heading')
            label(box, 'Tasks can share screen content or typing with recipients that lack those permissions. '
                  'Recipients can relay it or act on it. Waking the agent can incur model costs.', 'warning')
            if mode == 'full':
                label(box, 'All directions, channels and agent wake-ups are allowed without asking.')
            else:
                label(box, 'Choose directions first. Channels and wake-ups also need their own checkmarks.', 'muted')
                draft = self.rule_drafts.setdefault('messaging', LimitDraft())
                for key, title in MESSAGING.items():
                    check = messages[key] = CheckBox(title)
                    check.setAccessibleName(title)
                    check.setChecked(key in p.messaging)
                    draft.bind(key, check)
                    box.addWidget(check)

        pending = p.pending.get(AGENT)
        requested = {t.kind: t for t in pending.terms if t.kind in WRITES} if pending else {}
        confirm = None
        if mode == 'custom' and requested:
            warning = label(layout, '', 'warning')
            confirm = CheckBox('Confirm broader saved controls')
            layout.addWidget(confirm)

        def save():
            if self.bridge.stopped or p.paused:
                return
            terms = ([Terms.unrestricted(k) for k in NAMES if k in p.available] if mode == 'full' else
                     [o.read() for o in options if o.enabled.isChecked()])
            choices = [k for k, check in messages.items() if check.isChecked()]
            p.configure(mode, terms, messaging=choices if mode == 'custom' else None)
            self.show_page('Requests' if p.pending else 'Overview')

        row = self.action_bar()
        self.button(row, 'Cancel', lambda: self.show_page('Overview'))
        row.addStretch()
        title = dict(ask='Use ask as needed', full='Confirm full access', custom='Save custom access')[mode]
        apply = self.button(row, title, save, 'approve')
        if options:
            expansions = []
            def preview():
                nonlocal expansions
                valid = [o.preview() for o in options]
                selected = [o for o in options if o.enabled.isChecked()]
                ready = all(valid) and (bool(selected) or any(c.isChecked() for c in messages.values()))
                if confirm is not None:
                    broader = [o.read() for o in selected if o.kind in requested
                               and requested[o.kind].expands_limits(o.read())] if ready else []
                    if broader != expansions:
                        expansions = broader
                        confirm.setChecked(False)
                    warning.setText('\n'.join('Exceeds request: ' + requested[t.kind].describe() for t in broader))
                    warning.setVisible(bool(broader))
                    confirm.setVisible(bool(broader))
                    ready = ready and (not broader or confirm.isChecked())
                apply.setEnabled(ready)
            if confirm is not None:
                confirm.toggled.connect(preview)
            if messages:
                self.rule_drafts['messaging'].on_change(preview)
            for option in options:
                option.draft.on_change(preview)
            preview()

    def overview(self, layout):
        p = self.store
        if self.detail:
            back = line(layout)
            self.button(back, '← Overview', lambda: self.show_page('Overview'), 'disclosure')
            back.addStretch()
            if self.detail.automatic:
                label(layout, 'Changes here affect only this recipient this session. Edit Custom access '
                      'to change the saved rule for all jobs.', 'muted')
            self.grant_card(layout, self.detail, managing=True)
            return
        if self.page == 'Active':
            self.button(layout, '← Overview', lambda: self.show_page('Overview'), 'disclosure')
        else:
            self.access_modes(layout)
            if self.edit_mode:
                return
            if p.rules or len(p.grants) > 3:
                count = sum(p.active(g) for g in p.grants.values())
                self.button(layout, f'Active permissions · {count}', lambda: self.show_page('Active'))
                return
        if not p.grants:
            label(layout, 'No active grants. Typed chat is available.', 'muted')
            return
        row = line(layout)
        label(row, 'Group by', 'muted')
        row.addStretch()
        def group(mode):
            self.group = mode
            self.show_page(self.page)
        for mode in ('Permission', 'Recipient'):
            option = self.button(row, mode, lambda mode=mode: group(mode), 'tab')
            option.setCheckable(True)
            option.setChecked(mode == self.group)
        by_owner = self.group == 'Recipient'
        def key(g):
            return g.request.owner if by_owner else (g.terms.kind not in WRITES, g.terms.kind)
        for _, grants in groupby(sorted(p.grants.values(), key=key), key):
            entries = sorted(grants, key=lambda g: g.terms.kind not in WRITES)
            first = entries[0]
            row = line(layout)
            label(row, recipient(first.request) if by_owner else permission_name(first.terms.kind), 'accent')
            row.setStretch(0, 1)
            if by_owner:
                revoke = self.button(row, 'Revoke group', lambda who=first.request.owner: p.revoke_group(who), 'danger')
                revoke.setToolTip('Revoke access and cancel pending requests for this recipient only')
            for g in entries:
                self.grant_card(layout, g)
