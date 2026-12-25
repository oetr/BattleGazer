"""User-owned workspace controls in the protected, native part of the chat window."""

from PySide6.QtWidgets import QLineEdit, QListWidget, QPlainTextEdit, QPushButton, QVBoxLayout, QWidget

from conversation_panel import ConversationPanel, card, label, line


SWITCH_NOTICE = ('Switching stops work, clears chat and drafts, and resets access. '
                 'Unsaved changes will be lost. Loaded tasks stay suspended.')


class WorkspacePanel(ConversationPanel):
    def __init__(self, store, overlay):
        super().__init__(overlay, 'Workspaces')
        self.store = store
        self.heading = label(self.navigation, 'Workspaces', 'title')
        self.editing = False

    def clear_page(self):
        self.editing = False
        old = self.scroll.takeWidget()
        if old is not None:
            old.hide()
            old.deleteLater()

    def page(self, title):
        self.clear_page()
        self.heading.setText(title)
        body = QWidget()
        layout = QVBoxLayout(body)
        layout.setContentsMargins(16, 10, 16, 16)
        layout.setSpacing(12)
        self.error = label(layout, '', 'warning')
        self.error.hide()
        self.scroll.setWidget(body)
        self.scroll.verticalScrollBar().setValue(0)
        return layout

    def button(self, row, text, action, role=''):
        button = QPushButton(text)
        button.setProperty('role', role)
        row.addWidget(button)

        def click():
            if self.overlay.active is not self or not self.scroll.isAncestorOf(button):
                return
            try:
                action()
            except Exception as exc:
                self.error.setText(str(exc)[:240])
                self.error.show()
                self.scroll.verticalScrollBar().setValue(0)
        button.clicked.connect(click)
        return button

    def open(self):
        # A permission prompt can temporarily replace the editor in the shared overlay.
        if not self.editing:
            self.overview()
        self.overlay.present(self)

    def overview(self, notice=''):
        layout = self.page('Workspaces')
        current = self.store.current
        if notice:
            label(layout, notice, 'active')
        box = card(layout)
        label(box, f"Current · {current['name']}" if current else 'Current · Launch session', 'heading')
        label(box, 'Save the design brief and all task definitions, including scripts. '
              'Chat, permissions and running state are never saved here.', 'muted')
        row = line(box)
        self.button(row, 'New workspace', lambda: self.edit(new=True), 'approve')
        self.button(row, 'Save workspace…', lambda: self.edit(new=False))
        row.addStretch()
        names = self.store.names()
        if names:
            saved = card(layout)
            label(saved, 'Saved for this launch profile', 'heading')
            choices = QListWidget()
            choices.setAccessibleName('Saved workspaces')
            choices.addItems(names)
            saved.addWidget(choices)
            choices.ensurePolished()
            choices.setMaximumHeight(min(240, choices.sizeHintForRow(0) * len(names) + 6))
            row = line(saved)
            load = self.button(row, 'Open workspace…', lambda: self.confirm(choices.currentItem().text()))
            row.addStretch()
            choices.currentRowChanged.connect(lambda index: load.setEnabled(index >= 0))
            load.setEnabled(False)
        layout.addStretch()

    def edit(self, *, new):
        layout = self.page('New workspace' if new else 'Save workspace')
        self.editing = True
        box = card(layout)
        current = {} if new else self.store.current or {}
        label(box, 'Workspace name', 'heading')
        name = QLineEdit(current.get('name', ''))
        name.setAccessibleName('Workspace name')
        name.setPlaceholderText('e.g. Practice timer')
        box.addWidget(name)
        label(box, 'Design brief · optional', 'heading')
        brief = QPlainTextEdit(current.get('brief', ''))
        brief.setAccessibleName('Design brief')
        brief.setTabChangesFocus(True)
        brief.setPlaceholderText('What should the main agent know about this workspace?')
        brief.setFixedHeight(brief.fontMetrics().lineSpacing() * 4 + 24)
        box.addWidget(brief)
        label(box, 'The main agent gets this brief as context. Send a message to start designing together.', 'muted')
        if new:
            label(box, 'Start with no tasks. ' + SWITCH_NOTICE, 'warning')
        elif current:
            label(box, 'Keep the name to update this save, or change it to save a copy without switching.', 'muted')

        def submit():
            title, text = name.text().strip(), brief.toPlainText().strip()
            if new:
                self.store.desktop.switch_workspace(title, new_brief=text)
            else:
                self.store.save(title, text)
                self.overview(f'Saved {title}.' if current.get('name') == title else f'Saved {title}. Open it below to switch.')

        self.actions(box, 'Create and open' if new else 'Save', submit)
        layout.addStretch()
        name.selectAll()
        name.setFocus()

    def confirm(self, name):
        data = self.store.read(name)
        layout = self.page('Open workspace')
        box = card(layout)
        label(box, name, 'heading')
        label(box, f"Task definitions: {len(data['tasks'])}", 'muted')
        if data['brief']:
            label(box, 'Brief for the main agent', 'accent')
            label(box, data['brief'])
        label(box, SWITCH_NOTICE, 'warning')
        self.actions(box, 'Open', lambda: self.store.desktop.switch_workspace(name))
        layout.addStretch()

    def actions(self, box, title, action):
        row = line(box)
        self.button(row, 'Cancel', self.overview)
        row.addStretch()
        self.button(row, title, action, 'approve')
