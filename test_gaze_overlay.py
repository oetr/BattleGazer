from __future__ import annotations

import argparse
from contextlib import ExitStack, redirect_stderr
import io
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, call, patch

from PySide6.QtCore import QPoint, QRect

import gaze_overlay


class CameraCancellationTests(unittest.TestCase):
    def test_stop_during_initialization_or_warmup_prevents_further_camera_work(self):
        for phase in ('landmarker', 'warmup'):
            thread = gaze_overlay.CameraThread('one', '/dev/mock', Path('mock'))
            cv, mp, landmarker = Mock(), Mock(), Mock()
            camera = cv.VideoCapture.return_value
            camera.get.return_value = 640
            def create(options):
                if phase == 'landmarker':
                    thread.stop()
                return landmarker
            mp.tasks.vision.FaceLandmarker.create_from_options.side_effect = create
            camera.grab.side_effect = thread.stop
            with self.subTest(phase=phase), patch.dict(sys.modules, cv2=cv, mediapipe=mp):
                thread.run()
                landmarker.close.assert_called_once()
                if phase == 'landmarker':
                    cv.VideoCapture.assert_not_called()
                else:
                    camera.grab.assert_called_once()
                    camera.read.assert_not_called()
                    camera.release.assert_called_once()


class OverlayStartupTests(unittest.TestCase):
    def setUp(self) -> None:
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.args = argparse.Namespace(
            no_gaze=False, checkpoint=Path("missing-checkpoint.pt"),
            landmarker=Path("missing-landmarker.task"), socket=Path("unused.sock"),
            voice_debug=False, voice_endpointing="client",
        )
        self.geometries = [(-1920, 0, 1920, 1080), (0, 0, 2560, 1440)]
        self.checkpoint = {
            "camera_ids": ["one", "two"],
            "screen_geometries": self.geometries,
            "desktop_geometry": (-1920, 0, 4480, 1440),
        }
        self.mocks = {
            name: stack.enter_context(patch(f"gaze_overlay.{name}"))
            for name in (
                "QApplication", "QCursor", "GazeOverlay", "QTimer", "HotkeyBridge",
                "DesktopControlBridge", "DesktopSocketServer", "VoiceUpdateBridge",
                "MouseOutput", "TimedDeltas", "load_checkpoint", "discover_cameras",
                "CameraThread", "predict",
            )
        }
        self.mocks["QTimer"].side_effect = lambda: Mock()
        self.mocks["CameraThread"].side_effect = lambda *args: Mock()
        self.mocks["load_checkpoint"].return_value = (Mock(), self.checkpoint, Mock())
        self.mocks["discover_cameras"].return_value = {"one": "/dev/one", "two": "/dev/two"}
        self.mocks["QCursor"].pos.return_value = QPoint(200, 300)
        screens = []
        for index, geometry in enumerate(self.geometries):
            screen = Mock()
            screen.geometry.return_value = QRect(*geometry)
            screen.name.return_value = f"screen-{index}"
            screens.append(screen)
        application = self.mocks["QApplication"].instance.return_value
        application.screens.return_value = screens
        self.window = stack.enter_context(
            patch("conversation_window.create_conversation_window")
        ).return_value
        self.voice = stack.enter_context(patch("voice_input.VoiceInput")).return_value
        stack.enter_context(patch("microphone.MicrophoneCapture"))
        stack.enter_context(patch("PySide6.QtCore.QSettings"))
        stack.enter_context(patch("builtins.print"))

    def test_no_gaze_keeps_desktop_control_without_models_or_cameras(self) -> None:
        self.args.no_gaze = True
        desktop = gaze_overlay.OverlayApplication(self.args)
        self.assertFalse(desktop.gaze_enabled)
        self.assertEqual(desktop.geometry, (-1920, 0, 4480, 1440))
        self.assertEqual(desktop.camera_threads, [])
        for name in ("load_checkpoint", "discover_cameras", "CameraThread"):
            self.mocks[name].assert_not_called()
        desktop.timer.start.assert_not_called()
        desktop.snapshot_timer.start.assert_called_once_with(30)
        desktop.control_server.start.assert_called_once_with()
        self.window.show.assert_called_once_with()
        self.voice.start.assert_called_once_with()
        self.assertIsNone(desktop.desktop_state()["gaze"])
        self.assertEqual(desktop.desktop_state()["mouse"], {"monitor": 1, "x": 200, "y": 300})
        self.assertIsNone(desktop._voice_desktop_snapshot()["gaze"])
        desktop.update_prediction()
        self.mocks["predict"].assert_not_called()
        response = desktop.desktop_controller.dispatch({"command": "screenshot_gaze"})
        self.assertFalse(response["ok"])
        self.assertIn("Gaze position is not available", response["error"])
        desktop.shutdown()
        desktop.shutdown()
        desktop.timer.stop.assert_called_once_with()
        desktop.snapshot_timer.stop.assert_called_once_with()
        desktop.control_server.stop.assert_called_once_with()
        self.voice.stop.assert_called_once_with()
        self.window.close.assert_called_once_with()

    def test_cameras_and_prediction_start_only_on_grant(self) -> None:
        desktop = gaze_overlay.OverlayApplication(self.args)
        self.assertTrue(desktop.gaze_enabled)
        self.mocks["load_checkpoint"].assert_called_once_with(self.args.checkpoint)
        self.mocks['discover_cameras'].assert_not_called()
        desktop.timer.start.assert_not_called()
        desktop.set_gaze_active(True)
        self.mocks["discover_cameras"].assert_called_once_with()
        self.assertEqual(self.mocks["CameraThread"].call_args_list, [
            call("one", "/dev/one", self.args.landmarker),
            call("two", "/dev/two", self.args.landmarker),
        ])
        for thread in desktop.camera_threads:
            thread.start.assert_called_once_with()
        desktop.timer.start.assert_called_once_with(30)
        cameras = list(desktop.camera_threads)
        def joined(timeout):
            self.assertTrue(all(thread.stop.called for thread in cameras))
            return True
        cameras[0].wait.side_effect = joined
        desktop.set_gaze_active(False)
        for thread in cameras:
            thread.stop.assert_called_once()
        self.assertFalse(desktop.camera_threads)
        desktop.shutdown()

    def test_default_mode_still_rejects_missing_cameras(self) -> None:
        self.mocks["discover_cameras"].return_value = {}
        with self.assertRaisesRegex(RuntimeError, "C920 camera IDs do not match checkpoint"):
            gaze_overlay.OverlayApplication(self.args).set_gaze_active(True)
        self.mocks["CameraThread"].assert_not_called()

    def test_default_mode_still_rejects_changed_monitor_geometry(self) -> None:
        self.checkpoint["screen_geometries"] = [(0, 0, 1920, 1080)]
        with self.assertRaisesRegex(RuntimeError, "Current monitor geometry differs"):
            gaze_overlay.OverlayApplication(self.args)
        self.mocks["discover_cameras"].assert_not_called()


class OverlayCommandLineTests(unittest.TestCase):
    def test_no_gaze_accepts_missing_model_files(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            arguments = [
                "gaze_overlay.py", "--no-gaze",
                "--checkpoint", str(Path(directory) / "missing.pt"),
                "--landmarker", str(Path(directory) / "missing.task"),
            ]
            with (
                patch.object(sys, "argv", arguments),
                patch.object(gaze_overlay, "OverlayApplication") as overlay,
                patch.object(gaze_overlay, "QApplication") as application,
                patch.object(gaze_overlay, "QTimer"),
            ):
                application.instance.return_value.exec.return_value = 0
                with self.assertRaises(SystemExit) as stopped:
                    gaze_overlay.main()
                self.assertEqual(stopped.exception.code, 0)
                self.assertTrue(overlay.call_args.args[0].no_gaze)
                overlay.return_value.shutdown.assert_called_once_with()

    def test_default_mode_still_requires_both_model_files(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "gaze.pt"
            landmarker = Path(directory) / "face.task"
            for checkpoint_exists, message in (
                (False, "CNN checkpoint not found"),
                (True, "Face Landmarker model not found"),
            ):
                with self.subTest(checkpoint_exists=checkpoint_exists):
                    if checkpoint_exists:
                        checkpoint.touch()
                    arguments = [
                        "gaze_overlay.py", "--checkpoint", str(checkpoint),
                        "--landmarker", str(landmarker),
                    ]
                    with (
                        patch.object(sys, "argv", arguments),
                        patch.object(gaze_overlay, "OverlayApplication") as overlay,
                        redirect_stderr(io.StringIO()) as errors,
                    ):
                        with self.assertRaises(SystemExit) as stopped:
                            gaze_overlay.main()
                        self.assertEqual(stopped.exception.code, 2)
                        self.assertIn(message, errors.getvalue())
                        overlay.assert_not_called()


if __name__ == "__main__":
    unittest.main()
