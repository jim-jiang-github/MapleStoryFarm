"""配置模板、首次初始化、重置和打包资源的回归测试。"""

import asyncio
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
TEST_DATA = tempfile.TemporaryDirectory()
os.environ["TIMESAVER_DATA_DIR"] = TEST_DATA.name
sys.path.insert(0, str(ROOT / "webui"))
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "packaging"))

from bot import config
from infra import paths, profiles
from vision import masks, statusbars
from web.routes import bars as bars_route
from web.routes import masks as masks_route

import build_exe


class ConfigDefaultsTest(unittest.TestCase):
    def test_bot_template_matches_factory_defaults(self):
        template = json.loads(
            paths.default_config_file("botconf.json").read_text(encoding="utf-8")
        )
        self.assertEqual(template, config.DEFAULTS)
        self.assertEqual(config.DEFAULTS["bot_mode"], "area")
        self.assertEqual(config.DEFAULTS["mm_zone"], [])
        self.assertEqual(config.DEFAULTS["all_chat_key"], "KeyT")
        self.assertIn("KeyT", config.ENUMS["all_chat_key"])
        self.assertEqual(
            config.clamp_cfg({"all_chat_key": "KeyT"})["all_chat_key"], "KeyT")

    def test_new_profile_uses_skill_one_defaults(self):
        expected = {
            "key": "ControlLeft",
            "type": "single",
            "dir": "front",
            "ground": [0, 100, 21, 21],
            "jump": False,
            "jump_delay_ms": -100,
            "jrect": [0, 100, 200, 60],
            "cd_ms": 0,
            "single_slow": False,
            "single_slow_ms": 600,
            "mp_min_pct": 0,
        }
        self.assertEqual(config.DEFAULTS["skills"], [expected])
        template = json.loads(
            paths.default_config_file("botconf.json").read_text(encoding="utf-8")
        )
        self.assertEqual(template["skills"], [expected])

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with (
                patch.object(paths, "DATA_ROOT", root),
                patch.object(paths, "DATA_DIR", root / "profiles" / "default"),
                patch.object(paths, "ACTIVE_PROFILE", "default"),
            ):
                profile_id = profiles.create(root, "新角色")
                paths.activate_profile(profile_id)
                copied = json.loads(
                    paths.data_file("botconf.json").read_text(encoding="utf-8")
                )
        self.assertEqual(copied["skills"], [expected])

    def test_area_mode_defaults_to_full_minimap_width(self):
        full = [0.0, 0.0, 1.0, 1.0]
        self.assertEqual(config.DEFAULT_MM_ZONE, full)
        # 新账号或未设置范围时，范围挂机默认覆盖小地图最左到最右
        self.assertEqual(config.clamp_cfg({"bot_mode": "area"})["mm_zone"], full)
        self.assertEqual(
            config.clamp_cfg({"bot_mode": "area", "mm_zone": []})["mm_zone"], full)
        self.assertEqual(config.clamp_cfg({"patrol": True})["mm_zone"], full)
        # 定点模式不补默认范围；显式非法范围仍清空
        self.assertEqual(config.clamp_cfg({"bot_mode": "fixed"})["mm_zone"], [])
        self.assertEqual(
            config.clamp_cfg({"bot_mode": "area", "mm_zone": "x"})["mm_zone"], [])

    def test_new_account_detection_defaults(self):
        species = json.loads(
            paths.default_config_file("speciesconf.json").read_text(encoding="utf-8")
        )
        self.assertFalse(species["enabled"])
        detconf = json.loads(
            paths.default_config_file("detconf.json").read_text(encoding="utf-8")
        )
        self.assertEqual(
            (detconf["show_conf"], detconf["show_hits"], detconf["max_fps"]),
            (0.85, 3, 15),
        )
        from vision import detector
        self.assertEqual(detector.DEFAULT_MODE, "cpu_fast")
        from navui import debugger as navdebug
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(navdebug, "CFG_FILE", Path(tmp) / "navdbg.json"),
        ):
            self.assertFalse(navdebug.NavDebugger().cfg["nav_enabled"])

    def test_pick_interval_is_fixed_at_200ms(self):
        self.assertEqual(config.PICK_INTERVAL_MS, 200)
        self.assertEqual(config.DEFAULTS["pick_ms"], 200)
        for requested in (60, 130, 200, 500, 2000, "bad"):
            cfg = config.clamp_cfg({"pick_ms": requested})
            self.assertEqual(cfg["pick_ms"], 200)

    def test_auto_hp_and_mp_can_switch_independently(self):
        legacy = config.clamp_cfg({"auto_supplies": True})
        self.assertTrue(legacy["auto_hp"])
        self.assertTrue(legacy["auto_mp"])

        hp_only = config.clamp_cfg({"auto_hp": True, "auto_mp": False})
        self.assertTrue(hp_only["auto_supplies"])
        self.assertTrue(hp_only["auto_hp"])
        self.assertFalse(hp_only["auto_mp"])

        disabled = config.clamp_cfg({
            "auto_supplies": True, "auto_hp": False, "auto_mp": False,
        })
        self.assertFalse(disabled["auto_supplies"])
        self.assertFalse(disabled["auto_hp"])
        self.assertFalse(disabled["auto_mp"])

    def test_single_slow_is_a_skill_property_and_migrates_old_config(self):
        cfg = config.clamp_cfg({
            "single_slow": True, "single_slow_ms": 900,
            "skills": [
                {"key": "KeyA"},
                {"key": "KeyB", "single_slow": False, "single_slow_ms": 400},
                {"key": "KeyC", "single_slow_ms": 99999},
            ],
        })
        self.assertNotIn("single_slow", cfg)
        self.assertNotIn("single_slow_ms", cfg)
        self.assertTrue(cfg["skills"][0]["single_slow"])
        self.assertEqual(cfg["skills"][0]["single_slow_ms"], 900)
        self.assertFalse(cfg["skills"][1]["single_slow"])
        self.assertEqual(cfg["skills"][1]["single_slow_ms"], 400)
        self.assertTrue(cfg["skills"][2]["single_slow"])
        self.assertEqual(cfg["skills"][2]["single_slow_ms"], 2000)

    def test_skill_count_is_unbounded(self):
        keys = [f"Key{chr(ord('A') + index)}" for index in range(12)]
        cfg = config.clamp_cfg({"skills": [{"key": key} for key in keys]})
        self.assertEqual(len(cfg["skills"]), 12)
        self.assertEqual([skill["key"] for skill in cfg["skills"]], keys)

    def test_buff_config_clamps_and_is_unbounded(self):
        buffs = config.clamp_cfg({"buffs": [
            {"key": "KeyQ", "interval_ms": 2500, "hp_min_pct": 80.55, "mp_min_pct": 30},
            {"key": "Nope", "interval_ms": -1, "hp_min_pct": 999, "mp_min_pct": -1},
        ]})["buffs"]
        self.assertEqual(len(buffs), 2)
        self.assertEqual(buffs[0], {"key": "KeyQ", "interval_ms": 2500,
                                    "hp_min_pct": 80.5, "mp_min_pct": 30.0})
        self.assertEqual(buffs[1], {"key": "", "interval_ms": 60000,
                                    "hp_min_pct": 100.0, "mp_min_pct": 0.0})
        self.assertEqual(
            len(config.clamp_cfg({"buffs": [{"key": "KeyA"}] * 12})["buffs"]), 12)

    def test_initialization_and_existing_files(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(paths, "DATA_DIR", Path(tmp)),
        ):
            for name in paths.DEFAULT_CONFIGS:
                target = paths.data_file(name)
                self.assertEqual(
                    json.loads(target.read_text(encoding="utf-8")),
                    json.loads(
                        paths.default_config_file(name).read_text(encoding="utf-8")
                    ),
                )
                target.write_text('{"local": true}', encoding="utf-8")
                paths.data_file(name)
                self.assertEqual(target.read_text(encoding="utf-8"), '{"local": true}')

    def test_bars_config_is_global(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(paths, "DATA_ROOT", Path(tmp)),
            patch.object(paths, "DATA_DIR", Path(tmp) / "profiles" / "default"),
            patch.object(paths, "ACTIVE_PROFILE", "default"),
        ):
            paths.DATA_DIR.mkdir(parents=True, exist_ok=True)
            bar_file = paths.global_data_file("bars.json")
            self.assertEqual(bar_file, Path(tmp) / "bars.json")
            self.assertNotEqual(bar_file, paths.DATA_DIR / "bars.json")
            self.assertTrue(bar_file.is_file())
            bar_file.write_text('{"local": true}', encoding="utf-8")
            self.assertEqual(
                paths.global_data_file("bars.json").read_text(encoding="utf-8"),
                '{"local": true}',
            )

    def test_missing_default_is_reported(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(paths, "DATA_DIR", Path(tmp)),
            patch.object(paths, "RES_DIR", Path(tmp)),
        ):
            with self.assertRaises(FileNotFoundError):
                paths.data_file("bars.json")
            self.assertFalse((Path(tmp) / "bars.json").exists())

    def test_resets_restore_defaults_and_disk(self):
        with tempfile.TemporaryDirectory() as tmp:
            bar_file = Path(tmp) / "bars.json"
            mask_file = Path(tmp) / "masks.json"
            old_bars, old_meta = statusbars.bar_snapshot(), dict(statusbars.BAR_META)
            old_masks = masks.mask_snapshot()
            try:
                with (
                    patch.object(statusbars, "BAR_FILE", bar_file),
                    patch.object(masks, "MASK_FILE", mask_file),
                ):
                    with statusbars.bar_lock:
                        statusbars.BAR_META.update(source="manual", res=[100, 100])
                    self.assertEqual(
                        asyncio.run(bars_route.bars_reset()).status_code, 200
                    )
                    self.assertEqual(statusbars.BAR_META["res"], None)
                    self.assertEqual(statusbars.BAR_META["source"], "auto")
                    self.assertEqual(
                        json.loads(bar_file.read_text(encoding="utf-8"))["bars"],
                        statusbars.bar_snapshot(),
                    )
                    self.assertEqual(
                        asyncio.run(masks_route.masks_reset()).status_code, 200
                    )
                    self.assertEqual(
                        json.loads(mask_file.read_text(encoding="utf-8"))["masks"],
                        masks.mask_snapshot(),
                    )
                    self.assertEqual(masks.mask_snapshot(), masks.DEFAULT_MASKS)
            finally:
                with statusbars.bar_lock:
                    statusbars.BAR_CFG.clear()
                    statusbars.BAR_CFG.update(old_bars)
                    statusbars.BAR_META.update(old_meta)
                with masks.mask_lock:
                    masks.UI_MASKS[:] = old_masks

    def test_reset_write_error_preserves_memory(self):
        old_bars, old_masks = statusbars.bar_snapshot(), masks.mask_snapshot()
        with patch.object(
            bars_route.jsonstore, "write_json", side_effect=OSError("write failed")
        ):
            self.assertEqual(asyncio.run(bars_route.bars_reset()).status_code, 500)
            self.assertEqual(asyncio.run(masks_route.masks_reset()).status_code, 500)
        self.assertEqual(statusbars.bar_snapshot(), old_bars)
        self.assertEqual(masks.mask_snapshot(), old_masks)

    def test_packaging_excludes_runtime_configs(self):
        with tempfile.TemporaryDirectory() as tmp:
            stage = Path(tmp) / "stage"
            with patch.object(build_exe, "STAGE", stage):
                build_exe.stage_assets()
            for name in ("profiles.css", "profiles.js"):
                self.assertEqual(
                    (stage / "webui" / "static" / name).read_bytes(),
                    (build_exe.WEBUI / "static" / name).read_bytes(),
                )
            for name in paths.DEFAULT_CONFIGS:
                self.assertFalse((stage / "webui" / name).exists())
                self.assertTrue((stage / "webui" / "defaults" / name).is_file())
            for name in (
                "charconf.json",
                "chartpl.png",
                "navdbg.json",
                "ui.json",
                "profiles.json",
            ):
                self.assertFalse((stage / "webui" / name).exists())


if __name__ == "__main__":
    unittest.main()
