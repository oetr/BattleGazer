#!/usr/bin/env python3
"""Standalone Qt microphone capture experiment for BattleGazer."""

from __future__ import annotations

import argparse
import os
import sys
import time
import wave
from pathlib import Path

from PySide6.QtCore import QObject, QCoreApplication, QTimer, Signal, Slot
from PySide6.QtMultimedia import QAudio, QAudioFormat, QAudioSource, QMediaDevices

SAMPLE_RATE = 16_000
CHANNELS = 1
SAMPLE_WIDTH = 2
BYTES_PER_SECOND = SAMPLE_RATE * CHANNELS * SAMPLE_WIDTH
DEVICE_ENV = "BATTLEGAZER_AUDIO_DEVICE"


def device_id(device: object) -> str:
    """Return a Qt device ID as readable text (also useful for PulseAudio IDs)."""
    return bytes(device.id()).decode("utf-8", errors="replace")


def list_devices() -> list[object]:
    devices = list(QMediaDevices.audioInputs())
    if not devices:
        print("No Qt audio input devices are available.", file=sys.stderr)
        return devices
    for index, device in enumerate(devices, start=1):
        default = " (default)" if device == QMediaDevices.defaultAudioInput() else ""
        print(f"{index}. {device.description()}{default}\n   Qt ID: {device_id(device)}")
    return devices


def select_device(devices: list[object], requested: str | None) -> object:
    if requested is None:
        device = QMediaDevices.defaultAudioInput()
        if not device.isNull():
            return device
        raise RuntimeError("Qt has no default audio input; use --list-devices to inspect available devices")

    exact_ids = [device for device in devices if device_id(device) == requested]
    if len(exact_ids) == 1:
        return exact_ids[0]
    exact_descriptions = [device for device in devices if device.description() == requested]
    if len(exact_descriptions) == 1:
        return exact_descriptions[0]

    choices = "; ".join(
        f"{device.description()} [Qt ID: {device_id(device)}]" for device in devices
    ) or "none"
    if len(exact_descriptions) > 1:
        problem = f"'{requested}' matches multiple device descriptions"
    else:
        problem = f"'{requested}' does not match a Qt audio input ID or unique description"
    raise RuntimeError(f"{DEVICE_ENV} {problem}. Available choices: {choices}")


def requested_format() -> QAudioFormat:
    audio_format = QAudioFormat()
    audio_format.setSampleRate(SAMPLE_RATE)
    audio_format.setChannelCount(CHANNELS)
    audio_format.setSampleFormat(QAudioFormat.SampleFormat.Int16)
    return audio_format


def describe_format(audio_format: QAudioFormat) -> str:
    sample_format = audio_format.sampleFormat()
    return (f"{audio_format.sampleRate()} Hz, {audio_format.channelCount()} channel(s), "
            f"{sample_format.name}")


class MicrophoneCapture(QObject):
    """Capture unconverted PCM from a Qt input and emit every available chunk."""

    audioData = Signal(bytes)
    stateChanged = Signal(str)
    errorOccurred = Signal(str)

    def __init__(self, requested_device: str | None = None, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self.requested_device = requested_device
        self.device: object | None = None
        self.audio_format = requested_format()
        self.audio_source: QAudioSource | None = None
        self.io_device: object | None = None
        self._last_error = QAudio.Error.NoError

    def start(self) -> None:
        if self.audio_source is not None:
            raise RuntimeError("Microphone capture is already running")

        devices = list(QMediaDevices.audioInputs())
        self.device = select_device(devices, self.requested_device)
        if not self.device.isFormatSupported(self.audio_format):
            raise RuntimeError(
                f"Device '{self.device.description()}' does not support "
                f"{describe_format(self.audio_format)}"
            )

        self.audio_source = QAudioSource(self.device, self.audio_format, self)
        self.audio_source.stateChanged.connect(self._on_state_changed)
        self._start_input()

    def restart_capture(self) -> None:
        # Drop buffered samples without selecting a different device or opening a muted mic.
        self.io_device = None
        if self.audio_source is not None:
            self.audio_source.reset()
            try:
                self._start_input()
            except RuntimeError as exc:
                self.errorOccurred.emit(str(exc))
                raise

    def _start_input(self) -> None:
        self.io_device = self.audio_source.start()
        if self.io_device is None:
            error = self.audio_source.error()
            self.audio_source.stop()
            self.audio_source.deleteLater()
            self.audio_source = None
            self.io_device = None
            raise RuntimeError(f"Qt could not start microphone capture (error: {error.name})")

        self.io_device.readyRead.connect(self._on_ready_read)
        actual_format = self.audio_source.format()
        if (actual_format.sampleRate() != SAMPLE_RATE
                or actual_format.channelCount() != CHANNELS
                or actual_format.sampleFormat() != QAudioFormat.SampleFormat.Int16):
            self.stop()
            raise RuntimeError(
                "Qt opened an unexpected audio format: "
                f"requested {describe_format(self.audio_format)}, got {describe_format(actual_format)}"
            )

    def stop(self) -> None:
        source = self.audio_source
        if source is None:
            return
        source.stop()
        self.audio_source = None
        self.io_device = None
        source.deleteLater()

    @Slot()
    def _on_ready_read(self) -> None:
        device = self.io_device
        if device is None:
            return
        data = bytes(device.readAll())
        if data:
            self.audioData.emit(data)

    def _on_state_changed(self, state: QAudio.State) -> None:
        source = self.audio_source
        if source is None:
            return
        self.stateChanged.emit(state.name)
        error = source.error()
        if error.value != QAudio.Error.NoError.value and error.value != self._last_error.value:
            self._last_error = error
            self.errorOccurred.emit(error.name)
        elif error.value == QAudio.Error.NoError.value:
            self._last_error = error


def record(args: argparse.Namespace) -> int:
    app = QCoreApplication(sys.argv[:1])
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    wav_file = wave.open(str(output), "wb")
    wav_file.setnchannels(CHANNELS)
    wav_file.setsampwidth(SAMPLE_WIDTH)
    wav_file.setframerate(SAMPLE_RATE)

    capture = MicrophoneCapture(os.environ.get(DEVICE_ENV))
    capture.audioData.connect(wav_file.writeframesraw)
    capture.stateChanged.connect(lambda state: print(f"Capture state: {state}", file=sys.stderr, flush=True))
    had_error = False
    wav_closed = False

    def report_error(error: str) -> None:
        nonlocal had_error
        had_error = True
        print(f"Capture error: {error}", file=sys.stderr, flush=True)

    capture.errorOccurred.connect(report_error)
    try:
        capture.start()
    except (RuntimeError, OSError) as exc:
        wav_file.close()
        print(f"Microphone error: {exc}", file=sys.stderr)
        return 1

    assert capture.device is not None and capture.audio_source is not None
    source = capture.audio_source
    print(f"Selected device: {capture.device.description()} [Qt ID: {device_id(capture.device)}]")
    print(f"Requested format: {describe_format(capture.audio_format)}")
    print(f"Actual Qt stream format: {describe_format(source.format())}")
    print(f"Device preferred format: {describe_format(capture.device.preferredFormat())}")
    print(f"Audio buffer size: {source.bufferSize()} bytes")
    print(f"Recording to: {output} for {args.record_seconds:g} seconds")
    sys.stdout.flush()

    started_at = time.monotonic()
    first_data_at: float | None = None
    last_data_at = started_at
    total_bytes = 0
    warned_stall = False

    def count_data(data: bytes) -> None:
        nonlocal first_data_at, last_data_at, total_bytes, warned_stall
        now = time.monotonic()
        if first_data_at is None:
            first_data_at = now
        elif warned_stall:
            print(f"Audio resumed after {now - last_data_at:.2f}s without data", file=sys.stderr, flush=True)
            warned_stall = False
        last_data_at = now
        total_bytes += len(data)

    # Connect after the WAV writer so each chunk is drained, saved, and counted promptly.
    capture.audioData.connect(count_data)
    timer = QTimer()
    timer.setInterval(1000)

    def check_progress() -> None:
        nonlocal warned_stall, wav_closed
        now = time.monotonic()
        if first_data_at is not None and now - last_data_at >= 2.0 and not warned_stall:
            warned_stall = True
            print(f"Possible capture stall: no audio data for {now - last_data_at:.1f}s", file=sys.stderr, flush=True)
        if now - started_at >= args.record_seconds:
            timer.stop()
            capture.stop()
            wav_file.close()
            wav_closed = True
            elapsed = now - started_at
            active_duration = now - first_data_at if first_data_at is not None else 0.0
            average_rate = total_bytes / elapsed if elapsed else 0.0
            active_rate = total_bytes / active_duration if active_duration else 0.0
            print(f"Total captured bytes: {total_bytes}")
            print(f"Capture duration: {elapsed:.2f}s (first audio after "
                  f"{(first_data_at - started_at) if first_data_at else elapsed:.2f}s)")
            print(f"Average throughput: {average_rate:.0f} bytes/s overall; "
                  f"{active_rate:.0f} bytes/s from first audio (expected {BYTES_PER_SECOND})")
            if total_bytes == 0:
                print("No audio data was captured.", file=sys.stderr)
            elif active_rate < BYTES_PER_SECOND * 0.90 or active_rate > BYTES_PER_SECOND * 1.10:
                print("Warning: measured throughput differs from the expected real-time rate.", file=sys.stderr)
            print("Qt reported no capture errors." if not had_error else "Qt reported capture errors.")
            app.quit()

    timer.timeout.connect(check_progress)
    timer.start()
    try:
        return_code = app.exec()
    finally:
        capture.stop()
        if not wav_closed:
            wav_file.close()
    return 1 if had_error or total_bytes == 0 else return_code


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list-devices", action="store_true", help="list Qt audio input IDs and descriptions")
    parser.add_argument("--record-seconds", type=float, default=15.0, help="recording duration (default: 15)")
    parser.add_argument("--output", help="output WAV path (required unless --list-devices is used)")
    args = parser.parse_args()

    if args.list_devices:
        QCoreApplication(sys.argv[:1])
        devices = list_devices()
        return 0 if devices else 1
    if args.record_seconds <= 0:
        parser.error("--record-seconds must be greater than zero")
    if not args.output:
        parser.error("--output is required unless --list-devices is used")
    return record(args)


if __name__ == "__main__":
    raise SystemExit(main())
