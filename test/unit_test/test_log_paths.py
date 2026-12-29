"""Runtime log files live outside profiles and beside lie evidence."""
import io
import json
import re
import sys
import tempfile
import unittest
from collections import deque
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "webui"))

from infra import bootstrap
from infra import paths as apppaths
from runtime import lie


class LogPathTest(unittest.TestCase):
    def test_console_tee_prefixes_each_line_with_timestamp(self):
        out = io.StringIO()
        tee = bootstrap._TimestampTee(out)
        tee.write("第一段")
        tee.write(" 后续\n第二行\n")
        tee.flush()
        lines = out.getvalue().splitlines()
        self.assertEqual(len(lines), 2)
        self.assertRegex(lines[0], r"^\[\d{2}-\d{2} \d{2}:\d{2}:\d{2}\] 第一段 后续$")
        self.assertRegex(lines[1], r"^\[\d{2}-\d{2} \d{2}:\d{2}:\d{2}\] 第二行$")

    def test_service_log_is_under_log_root(self):
        self.assertEqual(bootstrap.LOG_FILE.parent, apppaths.LOG_ROOT)
        self.assertEqual(bootstrap.LOG_FILE.name, "service.log")

    def test_lie_log_writes_global_and_session_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            debug_root = root / "debug"
            global_log = debug_root / "lie.log"
            session = {"id": "", "start": 0.0, "start_reason": "", "result": "",
                       "dir": "", "log_file": "", "live": False, "saved_frames": 0,
                       "save_frames": True}
            with (
                patch.object(lie, "DEBUG_DIR", debug_root),
                patch.object(lie, "LOG_FILE", global_log),
                patch.object(lie, "_SESSION_LOG_FILE", None),
                patch.object(lie, "_debug_session", session),
                patch.object(lie, "_log_lines", deque(maxlen=80)),
                patch.object(lie, "_save_frames_allowed", return_value=True),
            ):
                lie._begin_debug_session("自测")
                lie._log("session marker")
                self.assertEqual(Path(lie.active_log_file()).parent.name, session["id"])

                lie._flush_debug_session("manual", "自测结束")
                lie._close_session_log()
                self.assertEqual(Path(lie.active_log_file()), global_log)

            session_dir = debug_root / session["id"]
            self.assertIn("session marker", global_log.read_text(encoding="utf-8"))
            self.assertIn("session marker",
                          (session_dir / "lie.log").read_text(encoding="utf-8"))
            payload = json.loads((session_dir / "session.json").read_text(encoding="utf-8"))
            self.assertEqual(payload["log_file"], str(session_dir / "lie.log"))


if __name__ == "__main__":
    unittest.main()
