"""User-owned workspace controls in the protected, native part of the chat window."""

import os
from urllib.parse import urlsplit

from PySide6.QtWidgets import QLineEdit, QListWidget, QPlainTextEdit, QPushButton, QVBoxLayout, QWidget

from conversation_panel import ConversationPanel, card, label, line
from desktop_control import ToolProfile
from permissions import Terms


SWITCH_NOTICE = ('Switching stops work, clears chat, worker histories and drafts, and resets access. '
                 'Unsaved changes will be lost. Loaded tasks and workers stay stopped.')


def model_label(spec):
    backend = spec['backend']
    if backend == 'local':
        host = urlsplit(os.environ.get('LLAMA_SERVER_URL', 'http://127.0.0.1')).hostname
        backend = f'Configured server · {host or "unknown host"}'
    return f"{backend} · {spec['model'] or 'default model'}"


def feed_label(spec):
    sources = ' + '.join('microphone' if feed == 'mic' else 'system audio' for feed in spec['feeds'])
    return sources + (' · drafts and finals' if spec['drafts'] else ' · finals only')


class WorkspacePanel(ConversationPanel):
    def __init__(self, store, overlay):
        super().__init__(overlay, 'Workspaces')
        self.store = store
        self.bridge = store.desktop.control_bridge
        self.workers = self.bridge.workers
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
        if current and self.bridge.profile is ToolProfile.DESKTOP:
            row = line(box)
            self.button(row, 'Workers', self.roster, 'approve')
            count = sum(w.active for w in self.workers.items.values())
            label(row, f'{count} running · {len(self.workers.items)} defined', 'muted')
        label(box, 'Save the design brief, scripts, tasks and worker settings including role prompts. '
              'Chat, shared briefings, permissions and running state are never saved here.', 'muted')
        row = line(box)
        self.button(row, 'New workspace', lambda: self.edit(new=True), '' if current else 'approve')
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

    def roster(self, notice=''):
        layout = self.page('Workers')
        row = line(layout)
        self.button(row, '‹ Workspaces', self.overview)
        row.addStretch()
        self.button(row, 'Shared briefing…', self.briefing).setEnabled(any(w.active for w in self.workers.items.values()))
        if notice:
            label(layout, notice, 'active')
        if not self.workers.items:
            label(layout, 'Ask the main agent to propose workers with individual roles, models and audio sources. '
                  'Review each proposal here before it receives anything.', 'muted')
        for worker in self.workers.items.values():
            self.worker_card(layout, worker)
        layout.addStretch()

    def worker_card(self, layout, worker):
        spec = worker.spec
        box = card(layout)
        label(box, spec['name'], 'heading')
        label(box, worker.status, 'warning' if worker.error else 'accent')
        label(box, model_label(spec))
        label(box, feed_label(spec) + (' · screen capture' if 'capture' in spec else ''), 'muted')
        row = line(box)
        if worker.active:
            self.button(row, 'Stop worker', lambda: self.stop_worker(worker), 'danger')
        else:
            self.button(row, 'Review…', lambda: self.review_worker(worker))
        self.button(row, 'Show window', lambda: self.workers.show(worker))
        self.button(row, 'Hide', lambda: worker.window and worker.window.hide())
        row.addStretch()

    def stop_worker(self, worker):
        self.workers.stop(worker)
        self.roster()

    def review_worker(self, worker):
        spec = worker.spec
        layout = self.page('Review worker')
        box = card(layout)
        label(box, spec['name'], 'heading')
        label(box, model_label(spec), 'accent')
        label(box, f"Transcripts: {feed_label(spec)} · at most one request every {spec['interval_ms']} ms")
        if scope := spec.get('capture'):
            capture = Terms.parse(dict(kind='capture', **scope, rate=4, total=0))
            label(box, 'Image with each request · ' + capture.describe(), 'warning')
        else:
            label(box, 'No screen capture', 'muted')
        label(box, 'Role prompt', 'heading')
        prompt = QPlainTextEdit(spec['prompt'])
        prompt.setAccessibleName('Role prompt')
        prompt.setReadOnly(True)
        prompt.setFixedHeight(prompt.fontMetrics().lineSpacing() * 6 + 24)
        box.addWidget(prompt)
        label(box, 'Starting allows this model to receive the prompt, shared briefings and selected inputs. '
              'Restarting keeps this session’s context. Workers return text only and cannot use tools.', 'muted')

        def start():
            self.workers.start(worker)
            self.roster(f"Started {spec['name']}.")

        row = line(box)
        self.button(row, 'Cancel', self.roster)
        row.addStretch()
        self.button(row, 'Approve and start', start, 'approve')
        self.button(layout, 'Remove worker and history…', lambda: self.confirm_remove(worker), 'danger')
        layout.addStretch()

    def confirm_remove(self, worker):
        layout = self.page('Remove worker')
        box = card(layout)
        label(box, f"Remove {worker.spec['name']} and clear its history? Save the workspace to update the saved copy.",
              'warning')

        def remove():
            self.workers.remove(worker)
            self.roster()

        row = line(box)
        self.button(row, 'Cancel', self.roster)
        row.addStretch()
        self.button(row, 'Remove', remove, 'danger')
        layout.addStretch()

    def briefing(self):
        layout = self.page('Shared briefing')
        self.editing = True
        box = card(layout)
        recipients = [w for w in self.workers.items.values() if w.active]
        label(box, 'Share with running workers', 'heading')
        for worker in recipients:
            label(box, worker.spec['name'] + ' · ' + model_label(worker.spec))
        label(box, 'Replaces the briefing for future replies. Not sent to the main agent or saved in the workspace.',
              'muted')
        text = QPlainTextEdit()
        text.setAccessibleName('Shared briefing')
        text.setTabChangesFocus(True)
        text.setPlaceholderText('What should these workers know for this session?')
        box.addWidget(text)

        def share():
            if recipients != [w for w in self.workers.items.values() if w.active]:
                raise ValueError('Running workers changed. Review the recipients again before sharing.')
            self.workers.broadcast(text.toPlainText())
            self.roster(f'Briefing shared with {len(recipients)} running worker(s).')

        row = line(box)
        self.button(row, 'Cancel', self.roster)
        row.addStretch()
        self.button(row, 'Share briefing', share, 'approve')
        layout.addStretch()
        text.setFocus()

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
        label(box, f"Task definitions: {len(data['tasks'])} · Workers: {len(data['workers'])}", 'muted')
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
