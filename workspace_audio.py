"""Opt-in playback monitor. A separate local ASR stream, never the main agent's microphone."""

import shutil

from PySide6.QtCore import QObject, QProcess, Qt, Signal

from voice_input import VoiceInput


class SystemFeed(QObject):
    update = Signal(int, object)

    def __init__(self, workers):
        super().__init__()
        self.workers = workers
        self.process = self.voice = None
        self.generation = 0
        self.error = ''
        self.update.connect(self.deliver, Qt.ConnectionType.QueuedConnection)

    def deliver(self, generation, event):
        if generation == self.generation and self.voice is not None:
            self.workers.receive('system', event)

    def health(self):
        return self.voice.health() if self.voice else dict(status=self.error or 'Off')

    def start(self):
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
        process = self.process = QProcess(self)
        process.setStandardErrorFile(QProcess.nullDevice())

        def disconnected():
            if self.process is process:
                self.stop('Playback monitor disconnected')

        process.readyReadStandardOutput.connect(lambda: voice.enqueue_audio(bytes(process.readAllStandardOutput())))
        process.errorOccurred.connect(disconnected)
        process.finished.connect(disconnected)
        voice.start()
        process.start(executable, ['--device=@DEFAULT_MONITOR@', '--raw', '--rate=16000', '--channels=1',
                                   '--format=s16le', '--latency-msec=100'])

    def stop(self, error=''):
        self.generation += 1
        self.error = error
        process, self.process = self.process, None
        if process is not None:
            process.kill()
            process.deleteLater()
        if self.voice is not None:
            self.voice.stop(wait=False)
            self.voice = None
            self.workers.clear_drafts('system')
