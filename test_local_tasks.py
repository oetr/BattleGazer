import unittest

from desktop_control import ToolProfile
from local_tasks import TaskManager


class TaskTests(unittest.TestCase):
    def setUp(self):
        self.now = 0
        self.manager = TaskManager(ToolProfile.DESKTOP, clock=lambda: self.now, wall=lambda: 100 + self.now)

    def test_retry_move_and_remove_are_revision_guarded(self):
        start = dict(spec={"kind": "clock"}, key="clock-1")
        first = self.manager.execute("task_start", start)
        moved = self.manager.update(first["id"], 1, {"anchor": "pointer"})
        self.assertEqual(self.manager.execute("task_start", start)["revision"], 2)
        with self.assertRaises(ValueError):
            self.manager.update(first["id"], 1, {"action": "remove"})
        self.assertEqual(self.manager.execute("task_list", {})["tasks"][0]["anchor"], "pointer")
        self.manager.update(moved.id, 2, {"action": "remove"})
        with self.assertRaises(ValueError):
            self.manager.execute("task_start", start)

    def test_hidden_time_advances_paused_and_suspended_time_does_not(self):
        timer = self.manager.start(dict(kind="countdown", duration_ms=5000, delivery="immediate"))
        self.manager.update(timer.id, 1, {"action": "hide"})
        self.now = 2
        self.manager.update(timer.id, 2, {"action": "pause"})
        self.now = 15
        self.manager.update(timer.id, 3, {"action": "resume"})
        self.now = 16
        self.manager.suspend()
        self.now = 30
        self.assertEqual(self.manager.execute("task_list", {})["tasks"][0]["remaining_ms"], 2000)
        self.manager.update(timer.id, 5, {"action": "resume"})
        self.now = 32
        self.manager.advance()
        self.manager.advance()
        self.assertEqual(self.manager.events.take(self.now)["events"][0]["count"], 1)

    def test_batched_counts_duplicates_and_flushes_from_first_event(self):
        task = self.manager.start(dict(kind="clock", delivery="batched"))
        for i in range(9):
            self.manager.emit(task, "changed")
        self.assertFalse(self.manager.events.take(4.99)["events"])
        self.now = 5
        self.assertEqual(self.manager.events.take(5)["events"][0]["count"], 9)
        for i in range(10):
            self.manager.emit(task, "changed")
        self.assertEqual(self.manager.events.take(5)["events"][0]["count"], 10)

    def test_queue_limits_expiry_and_stale_wake_cancellation(self):
        task = self.manager.start(dict(kind="clock", delivery="immediate"))
        for i in range(130):
            self.manager.emit(task, "changed")
        self.assertEqual(self.manager.events.take(0)["dropped"], 2)
        self.manager.emit(task, "changed")
        self.assertFalse(self.manager.events.take(60)["events"])
        self.manager.emit(task, "changed")
        self.manager.update(task.id, 1, {"action": "remove"})
        self.assertFalse(self.manager.events.take(61)["events"])
