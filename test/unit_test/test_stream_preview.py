"""Preview modes must remain independent of detection and other clients."""

import asyncio
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
TEST_DATA = tempfile.TemporaryDirectory()
os.environ["MAPLE_DATA_DIR"] = TEST_DATA.name
sys.path.insert(0, str(ROOT / "webui"))

from web.routes import stream as stream_route


class StreamPreviewTest(unittest.TestCase):
    def test_raw_preview_uses_capture_without_annotations(self):
        async def run():
            with (
                patch.object(stream_route.screen.grabber, "snapshot", return_value="raw") as snapshot,
                patch.object(stream_route.screen.grabber, "note_sent"),
                patch.object(stream_route.render, "overlay_char", side_effect=AssertionError("overlay")),
                patch.object(stream_route.login_overlay, "overlay_frame", return_value="login-raw") as login,
                patch.object(stream_route.render, "encode", return_value=b"image") as encode,
            ):
                response = await stream_route.stream(raw=1, bg=0, bars=1, nav=1)
                frame = await response.body_iterator.__anext__()
                await response.body_iterator.aclose()
                self.assertIn(b"image", frame)
                snapshot.assert_called_once()
                login.assert_called_once_with("raw")
                encode.assert_called_once_with("login-raw", None, stream_route.settings.JPEG_STREAM_Q)

        asyncio.run(run())

    def test_default_preview_keeps_character_overlay(self):
        async def run():
            with (
                patch.dict(stream_route.detector.det_state, {"enabled": False}),
                patch.object(stream_route.screen.grabber, "snapshot", return_value="raw"),
                patch.object(stream_route.screen.grabber, "note_sent"),
                patch.object(stream_route.render, "overlay_char", return_value="annotated") as overlay,
                patch.object(stream_route.login_overlay, "overlay_frame", return_value="login") as login,
                patch.object(stream_route.render, "encode", return_value=b"image") as encode,
            ):
                response = await stream_route.stream()
                await response.body_iterator.__anext__()
                await response.body_iterator.aclose()
                overlay.assert_called_once_with("raw")
                login.assert_called_once_with("annotated")
                encode.assert_called_once_with("login", None, stream_route.settings.JPEG_STREAM_Q)

        asyncio.run(run())

    def test_raw_preview_can_add_only_status_bar_annotations(self):
        async def run():
            with (
                patch.object(stream_route.screen.grabber, "snapshot", return_value="raw"),
                patch.object(stream_route.screen.grabber, "note_sent"),
                patch.object(stream_route.render, "overlay_char", side_effect=AssertionError("character overlay")),
                patch.object(stream_route.statusbars, "bars_overlay_frame", return_value="bars") as overlay,
                patch.object(stream_route.login_overlay, "overlay_frame", return_value="login-bars") as login,
                patch.object(stream_route.render, "encode", return_value=b"image") as encode,
            ):
                response = await stream_route.stream(raw=1, raw_bars=1, bars=1)
                await response.body_iterator.__anext__()
                await response.body_iterator.aclose()
                overlay.assert_called_once_with("raw")
                login.assert_called_once_with("bars")
                encode.assert_called_once_with("login-bars", None, stream_route.settings.JPEG_STREAM_Q)

        asyncio.run(run())

    def test_hidden_preview_keeps_status_bar_annotations(self):
        async def run():
            frame = unittest.mock.Mock()
            base = frame.copy.return_value
            with (
                patch.dict(stream_route.detector.det_state, {"enabled": False}),
                patch.object(stream_route.screen.grabber, "snapshot", return_value=frame),
                patch.object(stream_route.screen.grabber, "note_sent"),
                patch.object(stream_route.render, "overlay_char", return_value=frame),
                patch.object(stream_route.statusbars, "bars_overlay_frame", return_value="bars") as overlay,
                patch.object(stream_route.login_overlay, "overlay_frame", side_effect=AssertionError("login overlay")),
                patch.object(stream_route.render, "encode_annotations_only", return_value=b"image") as encode,
            ):
                response = await stream_route.stream(bg=0, bars=1)
                await response.body_iterator.__anext__()
                await response.body_iterator.aclose()
                overlay.assert_called_once_with(frame)
                encode.assert_called_once_with("bars", base, None, stream_route.settings.JPEG_STREAM_Q)

        asyncio.run(run())

    def test_snapshot_adds_login_overlay_before_encoding(self):
        async def run():
            with (
                patch.object(stream_route.screen.grabber, "snapshot", return_value="raw"),
                patch.object(stream_route.render, "overlay_char", return_value="annotated"),
                patch.object(stream_route.login_overlay, "overlay_frame", return_value="login") as overlay,
                patch.object(stream_route.render, "encode", return_value=b"image") as encode,
            ):
                response = await stream_route.snapshot()
                self.assertEqual(response.body, b"image")
                overlay.assert_called_once_with("annotated")
                encode.assert_called_once_with("login", width=None, quality=92)

        asyncio.run(run())


if __name__ == "__main__":
    unittest.main()
