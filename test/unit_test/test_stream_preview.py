"""Preview modes must remain independent of detection and other clients."""

import asyncio
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
TEST_DATA = tempfile.TemporaryDirectory()
os.environ["MAPLE_DATA_DIR"] = TEST_DATA.name
sys.path.insert(0, str(ROOT / "webui"))

from web.routes import stream as stream_route


class StreamPreviewTest(unittest.TestCase):
    def test_crop_preview_encodes_only_minimap_region_at_target_width(self):
        async def run():
            source = np.zeros((100, 200, 3), np.uint8)
            source[20:80, 20:100] = 180
            source[0:20, :] = 10
            with (
                patch.object(stream_route.statusbars, "hp_active", return_value=False),
                patch.object(stream_route.screen.grabber, "snapshot", return_value=source),
                patch.object(stream_route.screen.grabber, "note_sent"),
                patch.object(stream_route.render, "encode", return_value=b"image") as encode,
            ):
                response = await stream_route.stream(
                    raw=1, w=320, crop="0.1,0.2,0.5,0.8")
                frame = await response.body_iterator.__anext__()
                await response.body_iterator.aclose()
            self.assertIn(b"image", frame)
            encoded = encode.call_args.args[0]
            self.assertEqual(encoded.shape, (240, 320, 3))
            self.assertTrue(np.all(encoded == 180))

        asyncio.run(run())

    def test_raw_preview_can_add_navigation_without_character_annotations(self):
        async def run():
            with (
                patch.object(stream_route.statusbars, "hp_active", return_value=True),
                patch.object(stream_route.screen.grabber, "snapshot", return_value="raw") as snapshot,
                patch.object(stream_route.screen.grabber, "note_sent"),
                patch.object(stream_route.render, "overlay_char", side_effect=AssertionError("overlay")),
                patch.object(stream_route.navfeature, "terrain_overlay", return_value="nav") as nav,
                patch.object(stream_route.login_overlay, "overlay_frame", return_value="login-raw") as login,
                patch.object(stream_route.render, "encode", return_value=b"image") as encode,
            ):
                response = await stream_route.stream(raw=1, bg=0, bars=1, nav=1)
                frame = await response.body_iterator.__anext__()
                await response.body_iterator.aclose()
                self.assertIn(b"image", frame)
                snapshot.assert_called_once()
                nav.assert_called_once_with("raw")
                login.assert_called_once_with("nav")
                encode.assert_called_once_with("login-raw", None, stream_route.settings.JPEG_STREAM_Q)

        asyncio.run(run())

    def test_default_preview_keeps_character_overlay(self):
        async def run():
            with (
                patch.object(stream_route.statusbars, "hp_active", return_value=True),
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
                patch.object(stream_route.statusbars, "hp_active", return_value=True),
                patch.object(stream_route.screen.grabber, "snapshot", return_value="raw"),
                patch.object(stream_route.screen.grabber, "note_sent"),
                patch.object(stream_route.render, "overlay_char", side_effect=AssertionError("character overlay")),
                patch.object(stream_route.statusbars, "bars_overlay_frame", return_value="bars") as overlay,
                patch.object(stream_route.navfeature, "terrain_overlay",
                             side_effect=AssertionError("nav overlay")),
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
                patch.object(stream_route.statusbars, "hp_active", return_value=True),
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
                patch.object(stream_route.statusbars, "hp_active", return_value=True),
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


class HiddenDataPreviewTest(unittest.TestCase):
    def test_stream_hides_every_overlay_until_hp_is_recognized(self):
        async def run():
            with (
                patch.object(stream_route.statusbars, "hp_active", return_value=False),
                patch.dict(stream_route.detector.det_state,
                           {"enabled": True, "annotated": "stale"}),
                patch.object(stream_route.screen.grabber, "snapshot",
                             return_value="raw"),
                patch.object(stream_route.screen.grabber, "note_sent"),
                patch.object(stream_route.render, "overlay_char",
                             side_effect=AssertionError("character overlay")),
                patch.object(stream_route.statusbars, "bars_overlay_frame",
                             side_effect=AssertionError("bars overlay")),
                patch.object(stream_route.navfeature, "terrain_overlay",
                             side_effect=AssertionError("nav overlay")),
                patch.object(stream_route.login_overlay, "overlay_frame",
                             side_effect=AssertionError("login overlay")),
                patch.object(stream_route.render, "encode",
                             return_value=b"image") as encode,
            ):
                response = await stream_route.stream(bars=1, nav=1)
                await response.body_iterator.__anext__()
                await response.body_iterator.aclose()
                encode.assert_called_once_with(
                    "raw", None, stream_route.settings.JPEG_STREAM_Q)

        asyncio.run(run())

    def test_snapshot_hides_overlays_until_hp_is_recognized(self):
        async def run():
            with (
                patch.object(stream_route.statusbars, "hp_active", return_value=False),
                patch.object(stream_route.screen.grabber, "snapshot",
                             return_value="raw"),
                patch.object(stream_route.render, "overlay_char",
                             side_effect=AssertionError("character overlay")),
                patch.object(stream_route.statusbars, "bars_overlay_frame",
                             side_effect=AssertionError("bars overlay")),
                patch.object(stream_route.login_overlay, "overlay_frame",
                             side_effect=AssertionError("login overlay")),
                patch.object(stream_route.render, "encode",
                             return_value=b"image") as encode,
            ):
                response = await stream_route.snapshot(bars=1)
                self.assertEqual(response.body, b"image")
                encode.assert_called_once_with(
                    "raw", width=None, quality=92)

        asyncio.run(run())


if __name__ == "__main__":
    unittest.main()
