"""Opt-in playback monitor. A separate local ASR stream, never the main agent's microphone."""

import shutil
import time

from PySide6.QtCore import QObject, QProcess, Qt, Signal

from voice_input import VoiceInput


class SystemFeed(QObject):
    update = Signal(int, object)
    changed = Signal()

    def __init__(self, workers):
        super().__init__()
        self.workers = workers
        self.process = self.voice = None
        self.generation = 0
        self.since_ns = 0
        self.error = ''
        self.update.connect(self.deliver, Qt.ConnectionType.QueuedConnection)

    def deliver(self, generation, event):
        if (generation == self.generation and self.voice is not None and not self.voice.muted
                and event.get('_utterance_ns', 0) > self.since_ns):
            self.workers.receive('system', event)

    @property
    def muted(self):
        return self.voice is not None and self.voice.muted

    def set_muted(self, muted):
        if self.voice is None or self.muted == muted:
            return
        self.since_ns = time.monotonic_ns()
        if muted:
            self._stop_capture()
            self.workers.cut_audio('system')
            self.voice.set_muted(True, discard=True)
        else:
            if not self.workers.subscribed('system'):
                self.stop()
                return
            executable = shutil.which('parec')
            if not executable:
                self.stop('Playback monitor unavailable')
                return
            self.voice.set_muted(False)
            self._start_capture(executable)
        self.changed.emit()

    def health(self):
        return self.voice.health() if self.voice else dict(status=self.error or 'Off')

    def start(self):
        if self.workers.audio_paused:
            raise ValueError('Resume audio before starting another source')
        self.stop()
        if not self.workers.subscribed('system'):
            raise ValueError('Start a worker subscribed to system audio first')
        executable = shutil.which('parec')
        if not executable:
            raise ValueError('System audio requires parec and a PulseAudio-compatible playback monitor')
        generation = self.generation
        mic = self.workers.bridge.controller.desktop.voice
        voice = self.voice = VoiceInput(endpointing_mode=mic.endpointing_mode if mic else 'client',
                                       on_transcription=lambda event: self.update.emit(generation, event))
        voice.set_main_delivery(False)
        voice.start()
        self._start_capture(executable)
        self.changed.emit()

    def restart_capture(self):
        # The old process and its pipe can both hold unobserved, untimestamped audio.
        if self.process is not None:
            executable = self.process.program()
            self._stop_capture()
            self._start_capture(executable)

    def _start_capture(self, executable):
        process = self.process = QProcess(self)
        process.setStandardErrorFile(QProcess.nullDevice())

        def read():
            if self.process is process and self.workers.subscribed('system'):
                self.voice.enqueue_audio(bytes(process.readAllStandardOutput()))

        def disconnected():
            if self.process is process:
                self.stop('Playback monitor disconnected')

        process.readyReadStandardOutput.connect(read)
        process.errorOccurred.connect(disconnected)
        process.finished.connect(disconnected)
        process.start(executable, ['--device=@DEFAULT_MONITOR@', '--raw', '--rate=16000', '--channels=1',
                                   '--format=s16le', '--latency-msec=100'])

    def _stop_capture(self):
        process, self.process = self.process, None
        if process is not None:
            process.kill()
            process.deleteLater()

    def stop(self, error=''):
        self.generation += 1
        self.error = error
        self._stop_capture()
        if self.voice is not None:
            self.voice.stop(wait=False)
            self.voice = None
            self.workers.clear_drafts('system')
            self.changed.emit()
