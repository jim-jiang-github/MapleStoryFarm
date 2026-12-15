"""Windows system-tray controls for the packaged WebUI application."""
from __future__ import annotations

import sys
import webbrowser
from pathlib import Path


def _icon_path():
    if getattr(sys, "frozen", False):
        root = Path(getattr(sys, "_MEIPASS"))
    else:
        root = Path(__file__).resolve().parents[2]
    return root / "assets" / "maplestoryfarm.png"


def start(url, request_exit):
    import pystray
    from PIL import Image

    def open_webui(_icon, _item):
        webbrowser.open(url, new=0)

    def exit_application(icon, _item):
        request_exit()
        icon.stop()

    with Image.open(_icon_path()) as source:
        image = source.convert("RGBA")

    icon = pystray.Icon(
        "MapleStoryFarm",
        image,
        "MapleStoryFarm",
        pystray.Menu(
            pystray.MenuItem("打开 WebUI", open_webui),
            pystray.MenuItem("退出", exit_application),
        ),
    )
    icon.run_detached()
    return icon
