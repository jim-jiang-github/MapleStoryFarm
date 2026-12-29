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
os.environ["TIMESAVER_DATA_DIR"] = TEST_DATA.name
sys.path.insert(0, str(ROOT / "webui"))

from web.routes import stream as stream_route
from vision import render


class ConnectedRequest:
    async def is_disconnected(self):
        return False


CONNECTED_REQUEST = ConnectedRequest()


class StreamPreviewTest(unittest.TestCase):
    def test_disconnected_client_stops_before_capture_and_jpeg_encoding(self):
        class Disconnected:
            async def is_disconnected(self):
                return True

        async def run():
            with (
                patch.object(stream_route.screen.grabber, "snapshot") as snapshot,
                patch.object(stream_route.render, "encode") as encode,
            ):
                response = await stream_route.stream(request=Disconnected())
                with self.assertRaises(StopAsyncIteration):
                    await response.body_iterator.__anext__()
            snapshot.assert_not_called()
            encode.assert_not_called()

        asyncio.run(run())

    def test_remote_cursor_overlay_uses_phone_control_mapping(self):
        source = np.zeros((100, 200, 3), np.uint8)
        with patch.object(
                stream_route.phonecontrol, "cursor_position",
                return_value={"x": 0.25, "y": 0.75}) as cursor, \
             patch.object(stream_route.render, "overlay_cursor",
                          return_value="with-cursor") as overlay:
            result = stream_route._overlay_remote_cursor(source, True)
        self.assertEqual(result, "with-cursor")
        cursor.assert_called_once_with()
        overlay.assert_called_once_with(source, 0.25, 0.75)
        self.assertIs(stream_route._overlay_remote_cursor(source, False), source)

    def test_cursor_pointer_is_drawn_inside_frame(self):
        frame = np.zeros((100, 200, 3), np.uint8)
        result = render.overlay_cursor(frame, 0.5, 0.5)
        self.assertIs(result, frame)
        self.assertGreater(int(np.count_nonzero(frame)), 50)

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
                    CONNECTED_REQUEST, raw=1, w=320, crop="0.1,0.2,0.5,0.8")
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
                patch.object(stream_route.login_overlay, "overlay_cached_frame",
                             side_effect=AssertionError("login overlay")) as login,
                patch.object(stream_route.render, "encode", return_value=b"image") as encode,
            ):
                response = await stream_route.stream(
                    CONNECTED_REQUEST, raw=1, bg=0, bars=1, nav=1)
                frame = await response.body_iterator.__anext__()
                await response.body_iterator.aclose()
                self.assertIn(b"image", frame)
                snapshot.assert_called_once()
                nav.assert_called_once_with("raw")
                login.assert_not_called()
                encode.assert_called_once_with("nav", None, stream_route.settings.JPEG_STREAM_Q)

        asyncio.run(run())

    def test_default_preview_keeps_character_overlay(self):
        async def run():
            with (
                patch.object(stream_route.statusbars, "hp_active", return_value=True),
                patch.dict(stream_route.detector.det_state, {"enabled": False}),
                patch.object(stream_route.screen.grabber, "snapshot", return_value="raw"),
                patch.object(stream_route.screen.grabber, "note_sent"),
                patch.object(stream_route.render, "overlay_char", return_value="annotated") as overlay,
                patch.object(stream_route.login_overlay, "overlay_cached_frame",
                             side_effect=AssertionError("login overlay")) as login,
                patch.object(stream_route.render, "encode", return_value=b"image") as encode,
            ):
                response = await stream_route.stream(CONNECTED_REQUEST)
                await response.body_iterator.__anext__()
                await response.body_iterator.aclose()
                overlay.assert_called_once_with("raw")
                login.assert_not_called()
                encode.assert_called_once_with("annotated", None, stream_route.settings.JPEG_STREAM_Q)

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
                patch.object(stream_route.login_overlay, "overlay_cached_frame",
                             side_effect=AssertionError("login overlay")) as login,
                patch.object(stream_route.render, "encode", return_value=b"image") as encode,
            ):
                response = await stream_route.stream(
                    CONNECTED_REQUEST, raw=1, raw_bars=1, bars=1)
                await response.body_iterator.__anext__()
                await response.body_iterator.aclose()
                overlay.assert_called_once_with("raw")
                login.assert_not_called()
                encode.assert_called_once_with("bars", None, stream_route.settings.JPEG_STREAM_Q)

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
                patch.object(stream_route.login_overlay, "overlay_cached_frame",
                             side_effect=AssertionError("login overlay")),
                patch.object(stream_route.render, "encode_annotations_only", return_value=b"image") as encode,
            ):
                response = await stream_route.stream(
                    CONNECTED_REQUEST, bg=0, bars=1)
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
                patch.object(stream_route.login_overlay, "overlay_cached_frame",
                             return_value="login") as overlay,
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
                patch.object(stream_route.login_overlay, "overlay_cached_frame",
                             side_effect=AssertionError("login overlay")),
                patch.object(stream_route.render, "encode",
                             return_value=b"image") as encode,
            ):
                response = await stream_route.stream(
                    CONNECTED_REQUEST, bars=1, nav=1)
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
                patch.object(stream_route.login_overlay, "overlay_cached_frame",
                             side_effect=AssertionError("login overlay")),
                patch.object(stream_route.render, "encode",
                             return_value=b"image") as encode,
            ):
                response = await stream_route.snapshot(bars=1)
                self.assertEqual(response.body, b"image")
                encode.assert_called_once_with(
                    "raw", width=None, quality=92)

        asyncio.run(run())


class PhoneFastPreviewTest(unittest.TestCase):
    CLIENT = "phone-fast-test-01"

    def tearDown(self):
        with stream_route._PHONE_PROFILE_LOCK:
            stream_route._PHONE_PROFILES.pop(self.CLIENT, None)

    def test_capture_boost_temporarily_raises_rate_and_restores_config(self):
        grabber = stream_route.screen.Grabber(target_fps=15)
        self.assertAlmostEqual(grabber.interval, 1 / 15)
        low = grabber.acquire_capture_boost(30)
        self.assertAlmostEqual(grabber.interval, 1 / 30)
        high = grabber.acquire_capture_boost(60)
        self.assertAlmostEqual(grabber.interval, 1 / 60)
        grabber.release_capture_boost(high)
        self.assertAlmostEqual(grabber.interval, 1 / 30)
        grabber.set_capture_fps(20, persist=False)
        self.assertAlmostEqual(grabber.interval, 1 / 30)
        grabber.release_capture_boost(low)
        self.assertAlmostEqual(grabber.interval, 1 / 20)

    def test_fast_phone_preview_shows_login_overlay_without_hp(self):
        async def run():
            stream_route.set_phone_preview_profile(self.CLIENT, True)
            with (
                patch.object(stream_route.statusbars, "hp_active", return_value=False),
                patch.object(stream_route.screen.grabber, "snapshot", return_value="raw"),
                patch.object(stream_route.screen.grabber, "note_sent"),
                patch.object(stream_route.loginflow, "is_detecting", return_value=True),
                patch.object(stream_route.login_overlay, "overlay_cached_frame",
                             return_value="with-login") as login,
                patch.object(stream_route, "_overlay_remote_cursor",
                             return_value="with-cursor") as cursor,
                patch.object(stream_route.render, "encode", return_value=b"image") as encode,
            ):
                response = await stream_route.stream(
                    CONNECTED_REQUEST, raw=1, client=self.CLIENT)
                await response.body_iterator.__anext__()
                await response.body_iterator.aclose()
            login.assert_called_once_with("raw")
            cursor.assert_called_once_with("with-login", True)
            encode.assert_called_once_with(
                "with-cursor", stream_route.PHONE_FAST_W, stream_route.PHONE_FAST_Q)

        asyncio.run(run())

    def test_fast_phone_preview_uses_live_login_preview_without_reconnect_mode(self):
        async def run():
            stream_route.set_phone_preview_profile(self.CLIENT, True)
            with (
                patch.object(stream_route.statusbars, "hp_active", return_value=False),
                patch.object(stream_route.screen.grabber, "snapshot", return_value="raw"),
                patch.object(stream_route.screen.grabber, "note_sent"),
                patch.object(stream_route.loginflow, "is_detecting", return_value=False),
                patch.object(stream_route.login_overlay, "overlay_cached_frame",
                             side_effect=AssertionError("login cache used outside error mode")) as login,
                patch.object(stream_route.login_overlay, "overlay_live_frame",
                             return_value="manual-login") as live,
                patch.object(stream_route.render, "encode", return_value=b"image") as encode,
            ):
                response = await stream_route.stream(
                    CONNECTED_REQUEST, raw=1, client=self.CLIENT)
                await response.body_iterator.__anext__()
                await response.body_iterator.aclose()
            login.assert_not_called()
            live.assert_called_once_with("raw")
            encode.assert_called_once_with(
                "manual-login", stream_route.PHONE_FAST_W, stream_route.PHONE_FAST_Q)

        asyncio.run(run())

    def test_fast_phone_preview_falls_back_live_when_auto_cache_is_empty(self):
        async def run():
            stream_route.set_phone_preview_profile(self.CLIENT, True)
            with (
                patch.object(stream_route.statusbars, "hp_active", return_value=False),
                patch.object(stream_route.screen.grabber, "snapshot", return_value="raw"),
                patch.object(stream_route.screen.grabber, "note_sent"),
                patch.object(stream_route.loginflow, "is_detecting", return_value=True),
                patch.object(stream_route.login_overlay, "overlay_cached_frame",
                             return_value="raw") as cached,
                patch.object(stream_route.login_overlay, "overlay_live_frame",
                             return_value="live-login") as live,
                patch.object(stream_route.render, "encode", return_value=b"image") as encode,
            ):
                response = await stream_route.stream(
                    CONNECTED_REQUEST, raw=1, client=self.CLIENT)
                await response.body_iterator.__anext__()
                await response.body_iterator.aclose()
            cached.assert_called_once_with("raw")
            live.assert_called_once_with("raw")
            encode.assert_called_once_with(
                "live-login", stream_route.PHONE_FAST_W, stream_route.PHONE_FAST_Q)

        asyncio.run(run())

    def test_phone_preview_can_disable_server_drawn_cursor(self):
        async def run():
            stream_route.set_phone_preview_profile(self.CLIENT, True)
            with (
                patch.object(stream_route.statusbars, "hp_active", return_value=False),
                patch.object(stream_route.screen.grabber, "snapshot", return_value="raw"),
                patch.object(stream_route.screen.grabber, "note_sent"),
                patch.object(stream_route, "_overlay_remote_cursor",
                             return_value="raw") as cursor,
                patch.object(stream_route.render, "encode", return_value=b"image"),
            ):
                response = await stream_route.stream(
                    CONNECTED_REQUEST, raw=1, client=self.CLIENT, remote_cursor=0)
                await response.body_iterator.__anext__()
                await response.body_iterator.aclose()
            cursor.assert_called_once_with("raw", False)

        asyncio.run(run())

    def test_fast_phone_profile_uses_low_bandwidth_stream_without_capture_boost(self):
        async def run():
            stream_route.set_phone_preview_profile(self.CLIENT, True)
            with (
                patch.object(stream_route.statusbars, "hp_active", return_value=False),
                patch.object(stream_route.screen.grabber, "snapshot", return_value="raw"),
                patch.object(stream_route.screen.grabber, "note_sent"),
                patch.object(stream_route.screen.grabber, "acquire_capture_boost",
                             side_effect=AssertionError("mobile must not boost capture")) as acquire,
                patch.object(stream_route.screen.grabber, "release_capture_boost") as release,
                patch.object(stream_route.render, "encode", return_value=b"image") as encode,
            ):
                response = await stream_route.stream(
                    CONNECTED_REQUEST, raw=1, w=1366, q=90, client=self.CLIENT)
                await response.body_iterator.__anext__()
                await response.body_iterator.aclose()
            acquire.assert_not_called()
            release.assert_not_called()
            self.assertEqual(encode.call_args.args[1], 960)
            self.assertEqual(encode.call_args.args[2], 80)

        asyncio.run(run())

    def test_profile_switch_applies_to_the_existing_stream(self):
        async def run():
            stream_route.set_phone_preview_profile(self.CLIENT, False)
            async def no_sleep(_delay):
                return None
            with (
                patch.object(stream_route.statusbars, "hp_active", return_value=False),
                patch.object(stream_route.screen.grabber, "snapshot", return_value="raw"),
                patch.object(stream_route.screen.grabber, "note_sent"),
                patch.object(stream_route.screen.grabber, "acquire_capture_boost",
                             side_effect=AssertionError("mobile must not boost capture")),
                patch.object(stream_route.screen.grabber, "release_capture_boost") as release,
                patch.object(stream_route.asyncio, "sleep", side_effect=no_sleep),
                patch.object(stream_route.render, "encode", side_effect=[
                    b"normal", b"fast", b"normal-again",
                ]) as encode,
            ):
                response = await stream_route.stream(
                    CONNECTED_REQUEST, raw=1, w=1366, q=90, client=self.CLIENT)
                iterator = response.body_iterator
                await iterator.__anext__()
                self.assertEqual(encode.call_args.args[1:],
                                 (stream_route._portrait_output_width(
                                     stream_route.PHONE_PORTRAIT_H),
                                  stream_route.PHONE_PORTRAIT_Q))

                stream_route.set_phone_preview_profile(self.CLIENT, True)
                await iterator.__anext__()
                self.assertEqual(encode.call_args.args[1:], (960, 80))

                stream_route.set_phone_preview_profile(self.CLIENT, False)
                await iterator.__anext__()
                self.assertEqual(encode.call_args.args[1:],
                                 (stream_route._portrait_output_width(
                                     stream_route.PHONE_PORTRAIT_H),
                                  stream_route.PHONE_PORTRAIT_Q))
                release.assert_not_called()
                await iterator.aclose()

        asyncio.run(run())

    def test_portrait_quality_setting_applies_without_reconnecting(self):
        async def run():
            async def no_sleep(_delay):
                return None

            with (
                patch.object(stream_route.statusbars, "hp_active", return_value=False),
                patch.object(stream_route.screen.grabber, "snapshot", return_value="raw"),
                patch.object(stream_route.screen.grabber, "note_sent"),
                patch.object(stream_route.asyncio, "sleep", side_effect=no_sleep),
                patch.object(stream_route.render, "encode", return_value=b"image") as encode,
            ):
                response = await stream_route.stream(
                    CONNECTED_REQUEST, raw=1, w=1366, q=90, client=self.CLIENT)
                iterator = response.body_iterator
                await iterator.__anext__()
                self.assertEqual(encode.call_args.args[1:],
                                 (stream_route._portrait_output_width(720),
                                  stream_route.PHONE_PORTRAIT_Q))

                stream_route.set_phone_portrait_height(self.CLIENT, 540)
                await iterator.__anext__()
                self.assertEqual(encode.call_args.args[1:],
                                 (stream_route._portrait_output_width(540),
                                  stream_route.PHONE_PORTRAIT_Q))

                stream_route.set_phone_portrait_height(self.CLIENT, 360)
                await iterator.__anext__()
                self.assertEqual(encode.call_args.args[1:],
                                 (stream_route._portrait_output_width(360),
                                  stream_route.PHONE_PORTRAIT_Q))
                await iterator.aclose()

        asyncio.run(run())

    def test_portrait_minimap_crop_keeps_enough_width(self):
        async def run():
            with (
                patch.object(stream_route.statusbars, "hp_active", return_value=False),
                patch.object(stream_route.screen.grabber, "snapshot", return_value="raw"),
                patch.object(stream_route.screen.grabber, "note_sent"),
                patch.object(stream_route.render, "encode", return_value=b"image") as encode,
            ):
                response = await stream_route.stream(
                    CONNECTED_REQUEST, raw=1, w=1366, q=90,
                    client=self.CLIENT, crop="0.1,0.1,0.4,0.4")
                await response.body_iterator.__anext__()
                await response.body_iterator.aclose()
            self.assertEqual(encode.call_args.args[1],
                             stream_route.PHONE_PORTRAIT_CROP_W)

        asyncio.run(run())

    def test_portrait_720p_uses_source_aspect_ratio(self):
        with patch.object(stream_route.screen.grabber, "client_size", (2560, 1600)):
            self.assertEqual(stream_route._portrait_output_width(720), 1152)
        with patch.object(stream_route.screen.grabber, "client_size", (1366, 768)):
            self.assertEqual(stream_route._portrait_output_width(720), 1281)

    def test_mobile_fps_never_exceeds_configured_limit_or_ten(self):
        async def run():
            async def capture_sleep(delay):
                delays.append(delay)

            delays = []
            with (
                patch.object(stream_route.statusbars, "hp_active", return_value=False),
                patch.object(stream_route.screen.grabber, "snapshot", return_value="raw"),
                patch.object(stream_route.screen.grabber, "note_sent"),
                patch.object(stream_route.screen.grabber, "stream_fps_limit", 6),
                patch.object(stream_route.asyncio, "sleep", side_effect=capture_sleep),
                patch.object(stream_route.render, "encode", return_value=b"image"),
            ):
                response = await stream_route.stream(
                    CONNECTED_REQUEST, raw=1, fps=60, client=self.CLIENT)
                iterator = response.body_iterator
                await iterator.__anext__()
                await iterator.__anext__()
                await iterator.aclose()
            self.assertAlmostEqual(delays[0], 1 / 6, places=1)

        asyncio.run(run())

    def test_profile_endpoint_validates_client_id(self):
        async def run():
            bad = await stream_route.phone_stream_profile(
                {"client": "x", "fast": True})
            self.assertEqual(bad.status_code, 400)
            good = await stream_route.phone_stream_profile(
                {"client": self.CLIENT, "fast": True, "portrait_h": 720})
            self.assertEqual(good.status_code, 200)
            self.assertTrue(stream_route._phone_preview_profile_fast(self.CLIENT))
            self.assertEqual(stream_route._phone_preview_profile(self.CLIENT)[1], 720)
            bad_w = await stream_route.phone_stream_profile(
                {"client": self.CLIENT, "fast": False, "portrait_h": 100})
            self.assertEqual(bad_w.status_code, 400)

        asyncio.run(run())


class ExternalNetworkStreamTest(unittest.TestCase):
    CLIENT = "phone-external-test-01"

    @staticmethod
    def request_for(host, forwarded=None):
        class Req:
            client = type("Client", (), {"host": host})()
            headers = {"x-forwarded-for": forwarded} if forwarded else {}

            async def is_disconnected(self):
                return False

        return Req()

    def tearDown(self):
        with stream_route._PHONE_PROFILE_LOCK:
            stream_route._PHONE_PROFILES.pop(self.CLIENT, None)

    def test_client_ip_classification_and_override(self):
        for host in ("127.0.0.1", "::1", "::ffff:127.0.0.1",
                     "192.168.1.20", "10.0.0.5", "172.16.4.2",
                     "169.254.1.2", "fe80::1", "fd00::1"):
            self.assertFalse(stream_route._is_external_client(self.request_for(host)), host)
        for host in ("8.8.8.8", "100.64.0.1", "2001:4860:4860::8888", ""):
            self.assertTrue(stream_route._is_external_client(self.request_for(host)), host)
        with patch.dict(os.environ, {"TIMESAVER_STREAM_NETWORK": "external"}):
            self.assertTrue(stream_route._is_external_client(self.request_for("127.0.0.1")))
        with patch.dict(os.environ, {"TIMESAVER_STREAM_NETWORK": "lan"}):
            self.assertFalse(stream_route._is_external_client(self.request_for("8.8.8.8")))
        self.assertTrue(stream_route._is_external_client(
            self.request_for("127.0.0.1", "8.8.8.8, 10.0.0.2")))
        self.assertFalse(stream_route._is_external_client(
            self.request_for("127.0.0.1", "192.168.1.20")))

    def test_external_preview_caps_width_quality_and_fps(self):
        async def run():
            delays = []
            async def capture_sleep(delay):
                delays.append(delay)
            with (
                patch.object(stream_route.statusbars, "hp_active", return_value=False),
                patch.object(stream_route.screen.grabber, "snapshot", return_value="raw"),
                patch.object(stream_route.screen.grabber, "note_sent"),
                patch.object(stream_route.screen.grabber, "acquire_capture_boost",
                             side_effect=AssertionError("external must not boost capture")),
                patch.object(stream_route.asyncio, "sleep",
                             side_effect=capture_sleep),
                patch.object(stream_route.render, "encode", return_value=b"image") as encode,
            ):
                response = await stream_route.stream(
                    self.request_for("8.8.8.8"), raw=1, w=1366, q=90, fps=30)
                iterator = response.body_iterator
                await iterator.__anext__()
                await iterator.__anext__()
                await iterator.aclose()
            self.assertEqual(encode.call_args.args[1:],
                             (stream_route.EXTERNAL_W, stream_route.EXTERNAL_Q))
            self.assertAlmostEqual(delays[0], 1 / stream_route.EXTERNAL_FPS, places=2)

        asyncio.run(run())

    def test_external_fast_profile_avoids_capture_boost_and_uses_low_bandwidth(self):
        async def run():
            stream_route.set_phone_preview_profile(self.CLIENT, True)
            delays = []
            async def capture_sleep(delay):
                delays.append(delay)
            with (
                patch.object(stream_route.statusbars, "hp_active", return_value=False),
                patch.object(stream_route.screen.grabber, "snapshot", return_value="raw"),
                patch.object(stream_route.screen.grabber, "note_sent"),
                patch.object(stream_route.screen.grabber, "acquire_capture_boost",
                             side_effect=AssertionError("external must not boost capture")),
                patch.object(stream_route.screen.grabber, "release_capture_boost") as release,
                patch.object(stream_route.asyncio, "sleep",
                             side_effect=capture_sleep),
                patch.object(stream_route.render, "encode", return_value=b"image") as encode,
            ):
                response = await stream_route.stream(
                    self.request_for("8.8.8.8"), raw=1, w=1366, q=90,
                    fps=30, client=self.CLIENT)
                iterator = response.body_iterator
                await iterator.__anext__()
                await iterator.__anext__()
                await iterator.aclose()
            self.assertEqual(encode.call_args.args[1:],
                             (stream_route.EXTERNAL_FAST_W, stream_route.EXTERNAL_FAST_Q))
            self.assertAlmostEqual(delays[0], 1 / stream_route.EXTERNAL_FAST_FPS, places=2)
            release.assert_not_called()

        asyncio.run(run())

    def test_external_portrait_quality_is_true_720p(self):
        async def run():
            stream_route.set_phone_preview_profile(self.CLIENT, False)
            stream_route.set_phone_portrait_height(self.CLIENT, 720)
            with (
                patch.object(stream_route.statusbars, "hp_active", return_value=False),
                patch.object(stream_route.screen.grabber, "snapshot", return_value="raw"),
                patch.object(stream_route.screen.grabber, "note_sent"),
                patch.object(stream_route.render, "encode", return_value=b"image") as encode,
            ):
                response = await stream_route.stream(
                    self.request_for("8.8.8.8"), raw=1, w=1366, q=90,
                    client=self.CLIENT)
                await response.body_iterator.__anext__()
                await response.body_iterator.aclose()
            self.assertEqual(encode.call_args.args[1],
                             stream_route._portrait_output_width(720))
            self.assertEqual(encode.call_args.args[2],
                             stream_route.PHONE_PORTRAIT_Q)

        asyncio.run(run())


if __name__ == "__main__":
    unittest.main()
