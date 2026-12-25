"""User-owned workspace controls in the protected, native part of the chat window."""

import os
from urllib.parse import urlsplit

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QCheckBox, QLineEdit, QListWidget, QPlainTextEdit, QPushButton, QVBoxLayout, QWidget

from conversation_panel import ConversationPanel, card, label, line
from desktop_control import ToolProfile
from permissions import Terms
from voice_input import DEFAULT_ASR_URL
from workspace_agents import BACKENDS, FEEDS


SWITCH_NOTICE = ('Switching stops work, clears chat, worker histories and drafts, and resets access. '
                 'Unsaved changes will be lost. Loaded tasks and workers stay stopped.')


def endpoint_host(url):
    try:
        return urlsplit(url).hostname or 'unknown host'
    except ValueError:
        return 'invalid address'


def model_label(spec):
    backend = spec['backend']
    if backend == 'local':
        host = endpoint_host(os.environ.get('LLAMA_SERVER_URL', 'http://127.0.0.1'))
        backend = f'Configured server · {host}'
    return f"{backend} · {spec['model'] or 'default model'}"


def feed_label(spec):
    if not spec['feeds']:
        return 'No audio · assignments only'
    sources = ' + '.join('microphone' if feed == 'mic' else 'system audio' for feed in spec['feeds'])
    return sources + (' · drafts and finals' if spec['drafts'] else ' · finals only')


def ago(ms):
    return 'none' if ms is None else f'{ms / 1000:.0f}s ago'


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

    def watch(self, refresh):
        body = self.scroll.widget()
        timer = QTimer(body)
        timer.timeout.connect(lambda: refresh() if self.overlay.active is self and self.scroll.widget() is body else None)
        timer.start(1000)
        refresh()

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
        box = card(layout)
        focus = self.bridge.focus
        label(box, 'Focus · main agent off' if focus else 'Main agent · Focus off', 'heading')
        label(box, 'Focus cancels the main turn and blocks chat and tools. Approved workers and layout scripts continue. '
              'On exit, audio reconnects and workers return to pre-Focus context. Focus replies stay out of '
              'the main agent’s tools. Existing tasks keep their state local until recreated or the workspace '
              'is reloaded. Screenshots and live feeds exclude worker windows.', 'muted')
        row = line(box)
        self.button(row, 'Leave Focus' if focus else 'Enter Focus', lambda: self.focus(not focus), 'approve')
        self.button(row, 'Audio and preflight', self.preflight)
        row.addStretch()
        if grant := self.workers.delegation:
            label(box, 'Delegated · ' + ', '.join(sorted(grant.backends)) + ' · ' +
                  (', '.join(sorted(grant.feeds)) or 'no audio'), 'active')
            self.button(box, 'Revoke delegation', self.revoke, 'danger')
        else:
            self.button(box, 'Delegate workers…', self.delegate)
        if self.layout_tasks():
            self.button(box, 'Suspend layouts for manual control', self.suspend_layouts, 'pause')
        if not self.workers.items:
            label(layout, 'Ask the main agent to propose workers. Review them individually here or delegate '
                  'management once for this workspace session.', 'muted')
        rows = {worker: (worker.active, self.worker_card(layout, worker)) for worker in self.workers.items.values()}
        layout.addStretch()

        def refresh():
            if rows.keys() != set(self.workers.items.values()) or any(w.active != active for w, (active, _) in rows.items()):
                self.roster()
                return
            for worker, (_, status) in rows.items():
                info = worker.health()
                text = info['status']
                if worker.active:
                    text += f" · last input: {ago(info['received_ms_ago'])} · reply: {ago(info['output_ms_ago'])}"
                    if targets := self.workers.forwards_to(worker):
                        text += ' · forwards to: ' + ', '.join(targets)
                elif worker.last_stop and not worker.error:
                    text += ' · ' + worker.last_stop['reason']
                status.setText(text)

        self.watch(refresh)

    def delegate(self):
        layout = self.page('Delegate workers')
        context = self.workers.review_context
        box = card(layout)
        label(box, 'This workspace session only', 'heading')
        label(box, 'The main agent can inspect settings, edit, stop or remove workers and their histories, '
              'and start workers on the selected backends and transcripts without further review.')
        label(box, 'It can read non-Focus replies from workers started under this delegation, even after Stop. '
              'Changing approval starts a fresh model context and keeps the window history.')
        label(box, 'The main agent can send assignments and link delegated workers. Linked replies can share '
              'details from selected transcripts and briefings, even in Focus. '
              'Audio sources stay under your control. No keyboard, mouse or automatic screen capture.', 'muted')
        label(box, 'Allowed backends', 'heading')
        backends = {}
        for backend in BACKENDS:
            choice = QCheckBox(model_label(dict(backend=backend, model='any model')))
            box.addWidget(choice)
            backends[backend] = choice
        label(box, 'Allowed transcripts', 'heading')
        feeds = {}
        for source in FEEDS:
            choice = QCheckBox('Microphone' if source == 'mic' else 'System audio')
            box.addWidget(choice)
            feeds[source] = choice
        label(box, 'Revoking stops delegated workers. Opening a workspace ends delegation.', 'muted')

        def approve():
            if context != self.workers.review_context:
                raise ValueError('Workspace changed; review delegation again')
            self.workers.delegate([k for k, c in backends.items() if c.isChecked()],
                                  [k for k, c in feeds.items() if c.isChecked()])
            self.roster('Worker management delegated.')

        row = line(box)
        self.button(row, 'Cancel', self.roster)
        row.addStretch()
        self.button(row, 'Delegate for session', approve, 'approve')
        layout.addStretch()

    def revoke(self):
        self.workers.revoke_delegation()
        self.roster('Delegation revoked.')

    def focus(self, enabled):
        try:
            self.bridge.set_focus(enabled)
        except Exception as exc:
            self.roster()
            if self.bridge.focus:
                raise RuntimeError('Focus is still protecting this workspace. Retry Leave Focus. ' + str(exc)) from exc
            raise
        self.roster()

    def layout_tasks(self):
        return [t for t in self.bridge.tasks.tasks.values() if t.spec.get('worker_windows')]

    def suspend_layouts(self):
        for task in self.layout_tasks():
            if task.status == 'running':
                self.bridge.tasks.update(task.id, task.revision, dict(action='suspend'))
        self.roster('Layouts suspended. Use Show window to recenter an output, or resume a layout in Tasks.')

    def preflight(self):
        layout = self.page('Audio and preflight')
        self.button(line(layout), '‹ Workers', self.roster)
        desktop = self.store.desktop
        host = endpoint_host(os.environ.get('BATTLEGAZER_NEMOTRON_URL', DEFAULT_ASR_URL))
        label(layout, f'Transcription server · {host}. Enable only sources you have permission to share.', 'muted')
        label(layout, 'Mute stops all audio capture. Workers finish queued work. Resume uses live audio only.', 'muted')

        def toggle_audio():
            desktop.set_audio_muted(not self.workers.audio_paused, desktop.microphone_request_generation + 1)
            refresh()

        toggle = self.button(line(layout), 'Mute all audio', toggle_audio)
        mic = card(layout)
        label(mic, 'Microphone', 'heading')
        label(mic, 'Shared with subscribed workers and, outside Focus, the main agent.', 'muted')
        mic_state = label(mic, '', 'accent')
        row = line(mic)

        def mute(muted):
            desktop.set_microphone_muted(muted, desktop.microphone_request_generation + 1)
            refresh()

        enable_mic = self.button(row, 'Enable microphone', lambda: mute(False))
        disable_mic = self.button(row, 'Stop microphone', lambda: mute(True))
        row.addStretch()
        playback = card(layout)
        label(playback, 'System audio', 'heading')
        label(playback, 'Captures all sound on the default playback device for subscribed workers only.', 'muted')
        system_state = label(playback, '', 'accent')
        row = line(playback)
        system = self.workers.system
        enable_system = self.button(row, 'Start system audio', lambda: self.playback(True))
        disable_system = self.button(row, 'Stop system audio', lambda: self.playback(False))
        row.addStretch()
        checks = card(layout)
        label(checks, 'Session checks', 'heading')
        diagnostics = label(checks, '')
        label(checks, 'Test idle workers with a short request to each approved model. The test sends no role, '
              'conversation, briefing or image.', 'muted')

        def probe():
            for worker in self.workers.items.values():
                worker.probe()
            refresh()

        test_models = self.button(line(checks), 'Test idle models', probe)
        label(checks, 'Speak or play a short sample. Check that the transcript age resets and a worker replies. '
              'If a source stalls, stop it and start it again.', 'muted')
        layout.addStretch()

        def refresh():
            feeds = self.workers.feeds()
            for source, field in (('mic', mic_state), ('system', system_state)):
                data = feeds[source]
                field.setText(f"{data['status']} · audio: {ago(data.get('audio_ms_ago'))} · "
                              f"transcript: {ago(data.get('transcript_ms_ago'))}")
            ready = not (self.bridge.stopped or self.bridge.cancelled.is_set() or self.bridge.permissions.paused)
            paused = self.workers.audio_paused
            toggle.setText('Resume audio' if paused else 'Mute all audio')
            toggle.setEnabled(ready if paused else not desktop.microphone_requested_muted or system.voice is not None)
            enable_mic.setEnabled(ready and not paused and desktop.voice is not None and desktop.microphone_requested_muted)
            disable_mic.setEnabled(not desktop.microphone_requested_muted)
            enable_system.setEnabled(ready and not paused and self.workers.subscribed('system') and system.voice is None)
            disable_system.setEnabled(system.voice is not None)
            test_models.setEnabled(ready and any(w.can_probe() for w in self.workers.items.values()))
            lines = []
            if not ready:
                lines.append('Check Stop and paused permissions.')
            if not self.workers.items:
                lines.append('No workers configured.')
            for worker in self.workers.items.values():
                info = worker.health()
                lines.append(f"{info['name']} · {info['status']} · reply: {ago(info['output_ms_ago'])}")
                if worker.probed:
                    lines.append('  Model test passed')
                for source in info['feeds']:
                    if worker.active and feeds[source]['status'] != 'Listening':
                        lines.append(f"  {source}: {feeds[source]['status']}")
            for task in self.layout_tasks():
                info = task.error or task.display_status
                lines.append(f"Layout · {task.spec.get('name', task.id[:8])}: {info}")
            diagnostics.setText('\n'.join(lines))

        self.watch(refresh)

    def playback(self, enabled):
        system = self.workers.system
        if enabled:
            system.start()
        else:
            system.stop()
        self.preflight()

    def worker_card(self, layout, worker):
        spec = worker.spec
        box = card(layout)
        label(box, spec['name'], 'heading')
        status = label(box, worker.status, 'warning' if worker.error else 'accent')
        label(box, model_label(spec) + (' · delegated' if worker.delegated else ''))
        label(box, feed_label(spec) + (' · screen capture' if 'capture' in spec else ''), 'muted')
        row = line(box)
        if worker.active:
            self.button(row, 'Stop worker', lambda: self.stop_worker(worker), 'danger')
        else:
            self.button(row, 'Review…', lambda: self.review_worker(worker))
        self.button(row, 'Show window', lambda: self.workers.show(worker))
        self.button(row, 'Hide', lambda: worker.window and worker.window.hide())
        row.addStretch()
        return status

    def stop_worker(self, worker):
        self.workers.stop(worker)
        self.roster()

    def review_worker(self, worker):
        spec = worker.spec
        context = self.workers.review_context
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
              'Selected active audio feeds restart to exclude earlier sound. Speech during reconnection may be missed. '
              'Restarting keeps context unless switching from delegated to native approval. '
              'Workers return text only and cannot use tools.', 'muted')

        def start():
            if context != self.workers.review_context or worker.active:
                raise ValueError('Worker approval changed. Review the worker again before starting.')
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
        review = self.workers.review_briefing()
        _, recipients = review
        label(box, 'Share with running workers', 'heading')
        for worker, run in recipients.items():
            approval = 'delegated' if run.delegation else 'native'
            label(box, f"{worker.spec['name']} · {model_label(worker.spec)} · {approval}")
        label(box, 'Replaces the briefing for future replies. Not saved in the workspace. The main agent can '
              'read delegated replies outside Focus, and linked workers can share reply excerpts even in Focus.', 'muted')
        text = QPlainTextEdit()
        text.setAccessibleName('Shared briefing')
        text.setTabChangesFocus(True)
        text.setPlaceholderText('What should these workers know for this session?')
        box.addWidget(text)

        def share():
            self.workers.broadcast(text.toPlainText(), review)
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
