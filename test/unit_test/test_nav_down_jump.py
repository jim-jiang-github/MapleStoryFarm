# -*- coding: utf-8 -*-
"""down_jump（annotations v10）对下穿平台边与地形着色的约束。"""
import unittest
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from nav import mapdata as mapdata_mod
from nav.mapdata import MapData
from nav.navgraph import NavGraph
from nav.overlay import Overlay


def _md(version=10, down_jump=None, map_forbidden=False):
    fh1 = {"id": 1, "x1": 0.0, "y1": 100.0,
           "x2": 100.0, "y2": 100.0, "prev": 0, "next": 0, "layer": 0}
    fh2 = {"id": 2, "x1": 0.0, "y1": 200.0,
           "x2": 100.0, "y2": 200.0, "prev": 0, "next": 0, "layer": 0}
    if down_jump is None and version >= 10:
        down_jump = {"map_forbidden": map_forbidden, "max_drop": 600.0,
                     "spans": []}
    return SimpleNamespace(
        footholds=[fh1, fh2],
        _by_id={1: fh1, 2: fh2},
        ropes=[], ladders=[], body_half_w=0.0,
        annotations_version=version,
        down_jump=down_jump,
    )


def _span(x0, x1, can=True, target=2, drop=100.0):
    return {"from_fh": 1, "x0": x0, "x1": x1,
            "can_down_jump": can, "target_fh": target,
            "drop": drop, "reason": "ok" if can else "foothold_forbidden"}


class DownJumpGraphTests(unittest.TestCase):
    def test_mapdata_reads_version_and_down_jump(self):
        ann = {
            "version": 10,
            "fullmap": {"minx": 0, "miny": 0, "s": 1, "w": 100, "h": 200},
            "footholds": [],
            "ladders_ropes": [],
            "down_jump": {"map_forbidden": False, "max_drop": 600.0,
                          "spans": [_span(40, 60)]},
        }
        with tempfile.TemporaryDirectory(prefix="msf-downjump-") as tmp:
            d = Path(tmp) / "000000000"
            d.mkdir()
            (d / "annotations.json").write_text(
                json.dumps(ann), encoding="utf-8")
            with patch.object(mapdata_mod, "DATA_DIR", Path(tmp)):
                md = MapData("000000000")
        self.assertEqual(md.annotations_version, 10)
        self.assertIsInstance(md.down_jump, dict)
        self.assertEqual(len(md.down_jump["spans"]), 1)

    def _graph(self, **kwargs):
        version = kwargs.pop("version", 10)
        dj = kwargs.pop("down_jump", None)
        map_forbidden = kwargs.pop("map_forbidden", False)
        return NavGraph(_md(version, dj, map_forbidden),
                        step_len=50.0, drop_through=True, **kwargs)

    def _node(self, g, fid, x):
        return next(i for i, (nx, _ny, nfid) in enumerate(g.nodes)
                    if nfid == fid and abs(nx - x) < 1e-6)

    def _has_drop(self, g, i, j):
        return g.edges[i].get(j, (None, None))[1] == "drop"

    def test_allowed_span_links_center_down_through(self):
        g = self._graph(down_jump={"max_drop": 600.0, "spans": [_span(50, 50)]})
        self.assertTrue(g.stats["down_jump"])
        i = self._node(g, 1, 50.0)
        j = self._node(g, 2, 50.0)
        self.assertTrue(self._has_drop(g, i, j))

    def test_span_conditions_block_center_down_through(self):
        cases = [
            ("can_down_jump=false",
             {"max_drop": 600.0, "spans": [_span(40, 60, can=False)]}, False),
            ("target mismatch",
             {"max_drop": 600.0, "spans": [_span(40, 60, target=3)]}, False),
            ("x outside span",
             {"max_drop": 600.0, "spans": [_span(60, 80)]}, False),
            ("missing span",
             {"max_drop": 600.0, "spans": []}, False),
            ("map forbidden",
             {"map_forbidden": True, "max_drop": 600.0,
              "spans": [_span(40, 60)]}, True),
            ("drop exceeds max_drop",
             {"max_drop": 50.0, "spans": [_span(40, 60, drop=100.0)]}, False),
        ]
        for name, dj, forbidden in cases:
            with self.subTest(name=name):
                g = self._graph(down_jump=dj, map_forbidden=forbidden)
                i = self._node(g, 1, 50.0)
                j = self._node(g, 2, 50.0)
                self.assertFalse(self._has_drop(g, i, j))

    def test_endpoint_walkoff_ignores_down_jump_restriction(self):
        g = self._graph(down_jump={"map_forbidden": True, "max_drop": 600.0,
                                   "spans": []})
        i = self._node(g, 1, 100.0)
        j = self._node(g, 2, 100.0)
        self.assertTrue(self._has_drop(g, i, j))
        center = self._node(g, 1, 50.0)
        lower = self._node(g, 2, 50.0)
        self.assertFalse(self._has_drop(g, center, lower))

    def test_version_below_10_and_missing_down_jump_keep_old_logic(self):
        for version, dj in ((9, {"map_forbidden": True, "spans": []}),
                            (10, None)):
            with self.subTest(version=version, dj=dj):
                md = _md(version, None)
                if version == 9:
                    md.down_jump = dj
                elif version == 10:
                    md.down_jump = None
                g = NavGraph(md, step_len=50.0, drop_through=True)
                i = self._node(g, 1, 50.0)
                j = self._node(g, 2, 50.0)
                self.assertTrue(self._has_drop(g, i, j))

    def test_can_down_jump_inclusive_bounds(self):
        g = self._graph(down_jump={"max_drop": 600.0,
                                   "spans": [_span(40, 60)]})
        self.assertTrue(g._can_down_jump(40.0, 1, 2))
        self.assertTrue(g._can_down_jump(60.0, 1, 2))
        self.assertFalse(g._can_down_jump(39.9, 1, 2))
        self.assertFalse(g._can_down_jump(50.0, 9, 2))
        self.assertTrue(g._can_down_jump(50.0, 1, None))


class _FakeLocator:
    def __init__(self, md):
        self.md = md
        self.M = np.eye(3)

    def to_screen(self, wx, wy):
        return wx, wy


class WallLayerTests(unittest.TestCase):
    def test_nearest_never_lands_on_vertical_collision_foothold(self):
        platform = {"id": 1, "x1": 0.0, "y1": 100.0,
                    "x2": 100.0, "y2": 100.0, "prev": 0, "next": 0,
                    "layer": 0}
        wall = {"id": 2, "x1": 50.0, "y1": 80.0,
                "x2": 50.0, "y2": 100.0, "prev": 0, "next": 0,
                "layer": 0}
        md = SimpleNamespace(
            footholds=[platform, wall],
            _by_id={1: platform, 2: wall},
            ropes=[], ladders=[], body_half_w=0.0,
            annotations_version=0, down_jump=None,
        )
        graph = NavGraph(md, step_len=50.0)

        node = graph.nearest(50.0, 90.0)

        self.assertEqual(graph.nodes[node][2], 1)

    def test_vertical_wall_only_blocks_horizontal_foothold_on_same_layer(self):
        platform = {"id": 1, "x1": 0.0, "y1": 100.0,
                    "x2": 100.0, "y2": 100.0, "prev": 0, "next": 0,
                    "layer": 2}
        wall = {"id": 2, "x1": 100.0, "y1": 0.0,
                "x2": 100.0, "y2": 110.0, "prev": 0, "next": 2,
                "layer": 0}
        md = SimpleNamespace(
            footholds=[platform, wall],
            _by_id={1: platform, 2: wall},
            ropes=[], ladders=[], body_half_w=22.0,
            annotations_version=0, down_jump=None,
        )
        g = NavGraph(md, step_len=20.0, body_half_w=22.0)
        self.assertEqual(g._wall_sides(platform), (False, False))
        self.assertEqual(g._stand_bounds(platform), (0.0, 100.0))
        wall["layer"] = 2
        self.assertEqual(g._wall_sides(platform), (False, True))
        self.assertEqual(g._stand_bounds(platform), (0.0, 78.0))


class DownJumpOverlayTests(unittest.TestCase):
    def test_allowed_terrain_is_green_and_blocked_part_is_red(self):
        md = _md(10, {"max_drop": 600.0,
                      "spans": [_span(40, 60, can=True),
                                _span(70, 90, can=False)]})
        frame = np.zeros((120, 120, 3), dtype=np.uint8)
        geo = {"foothold": md.footholds[:1], "rope": [], "ladder": []}
        frame = Overlay(_FakeLocator(md)).draw(
            frame, geo=geo, show_climb=False, show_path=False, alpha=1.0)
        red = frame[100, 80]
        green_default = frame[100, 20]
        green = frame[100, 50]
        self.assertGreater(int(red[2]), int(red[1]) + 100)
        self.assertGreater(int(green_default[1]), int(green_default[2]) + 100)
        self.assertGreater(int(green[1]), int(green[2]) + 100)

    def test_gap_between_allowed_spans_is_not_painted_red(self):
        md = _md(10, {"max_drop": 600.0,
                      "spans": [_span(20, 40), _span(60, 80)]})
        frame = np.zeros((120, 120, 3), dtype=np.uint8)
        geo = {"foothold": md.footholds[:1], "rope": [], "ladder": []}
        frame = Overlay(_FakeLocator(md)).draw(
            frame, geo=geo, show_climb=False, show_path=False, alpha=1.0)
        gap = frame[100, 50]
        self.assertGreater(int(gap[1]), int(gap[2]) + 100)

    def test_map_forbidden_draws_red_terrain(self):
        md = _md(10, {"map_forbidden": True, "max_drop": 600.0,
                      "spans": [_span(40, 60)]})
        frame = np.zeros((120, 120, 3), dtype=np.uint8)
        geo = {"foothold": md.footholds[:1], "rope": [], "ladder": []}
        frame = Overlay(_FakeLocator(md)).draw(
            frame, geo=geo, show_climb=False, show_path=False, alpha=1.0)
        red = frame[100, 50]
        self.assertGreater(int(red[2]), int(red[1]) + 100)


if __name__ == "__main__":
    unittest.main()
