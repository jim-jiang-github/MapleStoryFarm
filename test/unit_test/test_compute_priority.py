from __future__ import annotations

import unittest
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "webui"))

from infra.lifecycle import ApplicationServices  # noqa: E402
from runtime import priority  # noqa: E402


class ComputePriorityTest(unittest.TestCase):
    def tearDown(self):
        priority.release("lie")

    def test_lie_priority_exclusively_marks_compute_paused(self):
        self.assertFalse(priority.paused())
        priority.acquire("lie", 100)
        self.assertTrue(priority.paused())
        self.assertEqual(priority.owner(), "lie")
        priority.release("lie")
        self.assertFalse(priority.paused())

    def test_services_stop_in_reverse_and_resume_in_startup_order(self):
        events = []

        def resource(name):
            return (
                name,
                lambda: events.append("start:" + name),
                lambda: events.append("stop:" + name),
            )

        services = ApplicationServices((
            resource("capture"), resource("detector"),
            resource("shared-input"), resource("lie"),
        ))
        services.start()
        events.clear()
        stopped = services.suspend(
            exclude={"capture", "shared-input", "lie"})
        self.assertEqual(stopped, ["detector"])
        self.assertEqual(events, ["stop:detector"])
        events.clear()
        resumed = services.resume()
        self.assertEqual(resumed, ["detector"])
        self.assertEqual(events, ["start:detector"])


if __name__ == "__main__":
    unittest.main()
