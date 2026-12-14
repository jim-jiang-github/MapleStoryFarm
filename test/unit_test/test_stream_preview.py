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
                patch.object(stream_route.render, "encode", return_value=b"image") as encode,
            ):
                response = await stream_route.stream(raw=1, bg=0, bars=1, nav=1)
                frame = await response.body_iterator.__anext__()
                await response.body_iterator.aclose()
                self.assertIn(b"image", frame)
                snapshot.assert_called_once()
                encode.assert_called_once_with("raw", None, stream_route.settings.JPEG_STREAM_Q)

        asyncio.run(run())

    def test_default_preview_keeps_character_overlay(self):
        async def run():
            with (
                patch.dict(stream_route.detector.det_state, {"enabled": False}),
                patch.object(stream_route.screen.grabber, "snapshot", return_value="raw"),
                patch.object(stream_route.screen.grabber, "note_sent"),
                patch.object(stream_route.render, "overlay_char", return_value="annotated") as overlay,
                patch.object(stream_route.render, "encode", return_value=b"image") as encode,
            ):
                response = await stream_route.stream()
                await response.body_iterator.__anext__()
                await response.body_iterator.aclose()
                overlay.assert_called_once_with("raw")
                encode.assert_called_once_with("annotated", None, stream_route.settings.JPEG_STREAM_Q)

        asyncio.run(run())


if __name__ == "__main__":
    unittest.main()
