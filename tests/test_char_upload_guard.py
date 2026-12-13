# -*- coding: utf-8 -*-
"""Low-score nameplate uploads must not overwrite the active profile template."""
import asyncio
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "webui"))

from vision import charfinder
from web.routes import char as r_char


class CharUploadGuardTest(unittest.TestCase):
    def _call(self, payload, score=0.39):
        gray = np.zeros((16, 48), dtype=np.uint8)
        with tempfile.TemporaryDirectory() as tmp:
            tpl = Path(tmp) / "chartpl.png"
            with (
                patch.object(charfinder, "CHAR_TPL_FILE", tpl),
                patch.dict(charfinder.char_state, {"thresh": 0.8}),
                patch.object(charfinder, "_decode_data_url", return_value=b"png"),
                patch.object(charfinder, "_gray_from_image", return_value=gray),
                patch.object(charfinder, "probe_char_template", return_value=(score, 1.0)),
                patch.object(charfinder, "_install_char_tpl", return_value=(score, 1.0)) as install,
            ):
                resp = asyncio.run(r_char.char_upload(payload))
                return resp, tpl.exists(), install

    def test_low_score_is_rejected_without_writing_template(self):
        resp, existed, install = self._call({"image": "data:image/png;base64,eA=="})
        body = json.loads(resp.body)

        self.assertEqual(resp.status_code, 400)
        self.assertFalse(body["ok"])
        self.assertTrue(body["need_force"])
        self.assertFalse(existed)
        install.assert_not_called()

    def test_explicit_force_still_allows_low_score_upload(self):
        resp, existed, install = self._call(
            {"image": "data:image/png;base64,eA==", "force": True})

        self.assertEqual(resp.status_code, 200)
        self.assertTrue(json.loads(resp.body)["ok"])
        self.assertTrue(existed)
        install.assert_called_once()


if __name__ == "__main__":
    unittest.main()
