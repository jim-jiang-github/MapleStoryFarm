"""Application lifecycle must not start hardware until explicitly entered."""

import os
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import urllib.request
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
TEST_DATA = tempfile.TemporaryDirectory()
os.environ["TIMESAVER_DATA_DIR"] = TEST_DATA.name
sys.path.insert(0, str(ROOT / "webui"))

from fastapi.testclient import TestClient
from infra.lifecycle import ApplicationServices
from web.app import create_app
from web import app as webapp


class LifecycleTest(unittest.TestCase):
    def test_import_server_does_not_start_threads_or_input(self):
        code = """
import sys, threading
sys.path.insert(0, sys.argv[1])
before = {t.ident for t in threading.enumerate()}
import server
assert not server.screen.grabber.is_alive()
assert not server.botrun.game_bot.sender._started
assert not [t for t in threading.enumerate() if t.ident not in before]
"""
        with tempfile.TemporaryDirectory() as tmp:
            env = dict(os.environ, TIMESAVER_DATA_DIR=tmp, TIMESAVER_HEADLESS="1")
            subprocess.run(
                [sys.executable, "-c", code, str(ROOT / "webui")],
                env=env,
                check=True,
                capture_output=True,
                text=True,
            )

    def test_application_lifespan_starts_and_stops_twice(self):
        events = []
        services = ApplicationServices((
            ("capture", lambda: events.append("capture+"),
             lambda: events.append("capture-")),
            ("worker", lambda: events.append("worker+"),
             lambda: events.append("worker-")),
        ))
        app = create_app(services)
        self.assertEqual(events, [])
        for _ in range(2):
            with TestClient(app):
                self.assertEqual(events[-2:], ["capture+", "worker+"])
            self.assertEqual(events[-2:], ["worker-", "capture-"])

    def test_client_disconnect_callback_is_ignored(self):
        class _Callback:
            __qualname__ = "_ProactorBasePipeTransport._call_connection_lost"

        class _Handle:
            _callback = _Callback()

        loop = type("Loop", (), {"default_exception_handler": lambda self, c: None})()
        forwarded = []
        previous = lambda current, context: forwarded.append(context)
        reset = ConnectionResetError(10054, "An existing connection was forcibly closed")
        benign = {"exception": reset, "handle": _Handle(), "message": "Exception in callback"}
        webapp._loop_exception_handler(loop, benign, previous)
        self.assertEqual(forwarded, [])

        other = {"exception": RuntimeError("boom"), "handle": _Handle(), "message": ""}
        webapp._loop_exception_handler(loop, other, previous)
        self.assertEqual(forwarded, [other])

    def test_startup_failure_cleans_partially_started_resources(self):
        events = []

        def fail():
            events.append("worker+")
            raise RuntimeError("startup failure")

        services = ApplicationServices((
            ("capture", lambda: events.append("capture+"),
             lambda: events.append("capture-")),
            ("worker", fail, lambda: events.append("worker-")),
        ))
        with self.assertRaisesRegex(RuntimeError, "startup failure"):
            services.start()
        self.assertEqual(events, ["capture+", "worker+", "worker-", "capture-"])

    def test_shutdown_attempts_remaining_resources_after_failure(self):
        events = []
        fail_once = [True]

        def stop_worker():
            events.append("worker-")
            if fail_once and fail_once.pop():
                raise RuntimeError("blocked")

        services = ApplicationServices((
            ("capture", lambda: events.append("capture+"),
             lambda: events.append("capture-")),
            ("worker", lambda: events.append("worker+"), stop_worker),
        ))
        services.start()
        with self.assertRaisesRegex(RuntimeError, "worker: blocked"):
            services.stop()
        self.assertEqual(events[-2:], ["worker-", "capture-"])
        services.stop()

    def test_deferred_sender_opens_only_on_start_and_can_restart(self):
        from inputs.sender import Sender

        with patch.object(Sender, "_apply") as apply:
            sender = Sender("soft", defer_start=True)
            apply.assert_not_called()
            for _ in range(2):
                sender.start()
                self.assertTrue(sender._retry_thread.is_alive())
                sender.close()
                self.assertIsNone(sender._retry_thread)
            self.assertEqual(apply.call_count, 2)

    def test_production_worker_threads_restart_without_capture_or_input(self):
        import time
        import server

        def fake_capture():
            while server.screen.grabber.running:
                time.sleep(0.01)

        with (
            patch.dict(os.environ, {"TIMESAVER_HEADLESS": "1"}),
            patch.object(server.screen.grabber, "run", fake_capture),
            patch.object(server.botrun.game_bot.sender, "start"),
            patch.object(server.botrun.game_bot.sender, "close"),
        ):
            services = server.build_services()
            app = server.create_app(services)
            for _ in range(2):
                with TestClient(app) as client:
                    self.assertEqual(client.get("/api/ver").status_code, 200)
                    self.assertTrue(server.screen.grabber.is_alive())
                self.assertFalse(server.screen.grabber.is_alive())
                self.assertFalse(server.statusbars._worker.is_alive())
                self.assertFalse(server.motion._worker.is_alive())
                self.assertFalse(server.minimap._worker.is_alive())

    def test_party_and_upgrade_workers_can_restart_without_a_game(self):
        from runtime import partyinvite, upgrade
        from capture import screen

        with (
            patch.dict(os.environ, {"TIMESAVER_HEADLESS": "0"}),
            patch.object(screen.grabber, "window_found", False),
        ):
            for worker in (partyinvite, upgrade):
                try:
                    for _ in range(2):
                        worker.start()
                        self.assertTrue(worker._worker.is_alive())
                        worker.stop()
                        self.assertFalse(worker._worker.is_alive())
                finally:
                    worker.stop()

    def test_debug_mode_restores_sources_on_shutdown(self):
        import time
        import server

        def fake_capture():
            while server.screen.grabber.running:
                time.sleep(0.01)

        def enable_debug():
            server.screen.grabber.debug_frames = object()
            return 0

        with (
            patch.dict(os.environ, {"TIMESAVER_HEADLESS": "1"}),
            patch.object(server.screen.grabber, "run", fake_capture),
            patch.object(server.screen.grabber, "enable_debug_frames", enable_debug),
            patch.object(server.botrun.game_bot.sender, "start"),
            patch.object(server.botrun.game_bot.sender, "close"),
        ):
            app = server.create_app(server.build_services(debug_frames=True))
            with TestClient(app):
                self.assertIs(
                    server.window._game_window_provider, server.window.find_debug_window
                )
            self.assertIsNone(server.screen.grabber.debug_frames)
            self.assertIs(
                server.window._game_window_provider, server.window._find_local_game_window
            )
            self.assertIsNone(server.lie._start_detector)

    def test_http_server_starts_and_releases_port(self):
        import server
        import uvicorn

        def fake_capture():
            while server.screen.grabber.running:
                time.sleep(0.01)

        with (
            patch.dict(os.environ, {"TIMESAVER_HEADLESS": "1"}),
            patch.object(server.screen.grabber, "run", fake_capture),
            patch.object(server.botrun.game_bot.sender, "start"),
            patch.object(server.botrun.game_bot.sender, "close"),
            socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener,
        ):
            listener.bind(("127.0.0.1", 0))
            listener.listen()
            port = listener.getsockname()[1]
            app = server.create_app(server.build_services())
            running = uvicorn.Server(uvicorn.Config(app, log_level="error"))
            thread = threading.Thread(target=running.run, kwargs={"sockets": [listener]})
            thread.start()
            try:
                deadline = time.monotonic() + 10
                while not running.started and thread.is_alive() and time.monotonic() < deadline:
                    time.sleep(0.02)
                self.assertTrue(running.started, "HTTP server did not start")
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/ver", timeout=5) as response:
                    self.assertEqual(response.status, 200)
            finally:
                running.should_exit = True
                thread.join(timeout=15)
            self.assertFalse(thread.is_alive())
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
                self.assertNotEqual(probe.connect_ex(("127.0.0.1", port)), 0)


if __name__ == "__main__":
    unittest.main()
