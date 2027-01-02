import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from nav import MapData, NavGraph
from nav import mapdata
from nav.navgraph import rope_side_launch_dx


def _make_map(root):
    ann = {
        "format": "test", "version": 2, "map_id": 999999999,
        "name": "rope side test", "street_name": "test",
        "fullmap": {"minx": 0, "miny": 0, "s": 1,
                    "w": 1000, "h": 1000},
        "footholds": [
            {"id": 1, "world": [400, 500, 500, 500],
             "prev": 0, "next": 0, "layer": 0},
            {"id": 2, "world": [400, 800, 500, 800],
             "prev": 0, "next": 3, "layer": 0},
            {"id": 3, "world": [500, 800, 700, 812],
             "prev": 2, "next": 0, "layer": 0},
        ],
        "ladders_ropes": [
            {"type": "rope", "world": [495, 520, 765], "bbox_pad": 7},
        ],
        "portals": [], "life_points": [], "npcs": [],
    }
    d = root / "999999999"
    d.mkdir(parents=True)
    (d / "annotations.json").write_text(
        json.dumps(ann, ensure_ascii=False), encoding="utf-8")
    return d


class RopeSideJumpGraphTest(unittest.TestCase):
    def test_rope_launch_distance_follows_rope_height(self):
        low = rope_side_launch_dx(
            25.0, up=77.0, air_speed=128.126, airtime=0.557,
            max_dx=100.0, dxmax=68.5888)
        high = rope_side_launch_dx(
            65.0, up=77.0, air_speed=128.126, airtime=0.557,
            max_dx=100.0, dxmax=68.5888)
        too_high = rope_side_launch_dx(
            77.0, up=77.0, air_speed=128.126, airtime=0.557,
            max_dx=100.0, dxmax=68.5888)

        self.assertGreater(low, 0.0)
        self.assertGreater(high, low,
                           "绳底越高，上升到该高度需要的时间越长，起跳点可相应更远")
        self.assertLess(high, 25.0,
                        "当前标定下高绳也不能退回到固定的 100px 最远边缘")
        self.assertEqual(too_high, 0.0,
                         "绳底超过角色最大跳高时不能生成可抓绳距离")

    def test_side_ground_can_jump_directly_onto_rope(self):
        with tempfile.TemporaryDirectory() as tmp:
            _make_map(Path(tmp))
            with patch.object(mapdata, "DATA_DIR", Path(tmp)):
                md = MapData("999999999")
            graph = NavGraph(md, jump_up=77, jump_up_dx=78,
                             jump_dx=68.5888, rope_anchor=True,
                             jump_air_speed=128.126,
                             jump_airtime=0.557, rope_jump_dx=100)

            ids, acts, _cost = graph.path((633.3333333333333, 808.0),
                                          (450.0, 500.0))
            self.assertIsNotNone(ids)
            climb_i = acts.index("climb")
            self.assertGreater(climb_i, 0,
                               "应先把起跳点收近到绳底附近，不直接走回绳正下方")
            climb_start = graph.nodes[ids[climb_i]]
            self.assertLessEqual(abs(climb_start[0] - 495.0), 10.0,
                                 "绳底离地 35px 时起跳点应贴近动态公式结果")

            side_edges = [
                graph.nodes[a][0] for (a, b), info
                in graph._climb_by_ids.items()
                if abs(info.get("x", 0) - 495) < 1
                and a not in (info.get("bot"), info.get("top"))
                and b == info.get("top")
            ]
            self.assertTrue(any(abs(x - 495.0) <= 10.0
                                for x in side_edges))
            self.assertNotIn(566.6666666666666, side_edges,
                             "明显超过高度公式范围的节点不能连侧跳边")
            self.assertNotIn(700.0, side_edges)


if __name__ == "__main__":
    unittest.main()
