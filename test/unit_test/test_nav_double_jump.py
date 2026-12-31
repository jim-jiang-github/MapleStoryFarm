# -*- coding: utf-8 -*-
"""二段跳规划与按键时序回归。"""
import unittest

from nav.mapdata import MapData
from nav.navgraph import NavGraph
from nav.pilot import Pilot


def _double_jump_map():
    md = MapData.__new__(MapData)
    lower = {"id": 1, "x1": 0.0, "y1": 100.0, "x2": 100.0, "y2": 100.0,
             "prev": 0, "next": 0, "layer": 1}
    upper = {"id": 2, "x1": 200.0, "y1": 50.0, "x2": 300.0, "y2": 50.0,
             "prev": 0, "next": 0, "layer": 1}
    md.map_id = 1
    md.footholds = [lower, upper]
    md._by_id = {1: lower, 2: upper}
    md.ropes = []
    md.ladders = []
    md.body_half_w = 0.0
    return md


class DoubleJumpGraphTest(unittest.TestCase):
    def test_double_jump_edge_is_only_added_when_enabled(self):
        md = _double_jump_map()
        start, goal = (100.0, 100.0), (200.0, 50.0)
        normal = NavGraph(md, jump_up=78.0, jump_dx=50.0)
        self.assertIsNone(normal.path(start, goal)[0])

        graph = NavGraph(md, jump_up=78.0, jump_dx=50.0,
                         double_jump=True, double_jump_dx=190.0)
        ids, acts, _cost = graph.path(start, goal)
        self.assertIsNotNone(ids)
        self.assertTrue(graph.path_ok(ids, acts))
        steps = graph.steps(ids, acts, start_xy=start, goal_xy=goal)
        jump = next(step for step in steps if step["action"] == "jump")
        self.assertEqual(jump["air_jumps"], 2)
        self.assertTrue(jump["feasible"])
        self.assertGreaterEqual(jump["dx_max"] - abs(jump["dx"]), 12.0)

    def test_level_gap_can_use_double_jump_from_platform_edge(self):
        md = MapData.__new__(MapData)
        left = {"id": 1, "x1": 0.0, "y1": 100.0, "x2": 100.0, "y2": 100.0,
                "prev": 0, "next": 0, "layer": 1}
        right = {"id": 2, "x1": 144.0, "y1": 100.0, "x2": 244.0, "y2": 100.0,
                 "prev": 0, "next": 0, "layer": 1}
        md.map_id = 1
        md.footholds = [left, right]
        md._by_id = {1: left, 2: right}
        md.ropes = []
        md.ladders = []
        md.body_half_w = 0.0

        normal = NavGraph(md, jump_up=78.0, jump_dx=50.0,
                          land_inset=20.0)
        self.assertIsNone(normal.path((100.0, 100.0), (244.0, 100.0))[0])

        graph = NavGraph(md, jump_up=78.0, jump_dx=50.0,
                         double_jump=True, double_jump_dx=190.0,
                         land_inset=20.0)
        ids, acts, _cost = graph.path((100.0, 100.0), (244.0, 100.0))
        self.assertEqual(acts[0], "jump")
        steps = graph.steps(ids, acts, start_xy=(100.0, 100.0),
                            goal_xy=(244.0, 100.0))
        self.assertEqual(steps[0]["air_jumps"], 2)


class DoubleJumpPilotTest(unittest.TestCase):
    class Recorder:
        def __init__(self):
            self.events = []

        def __call__(self, name, down):
            self.events.append((name, bool(down)))

    def test_pilot_holds_direction_and_presses_jump_twice(self):
        send = self.Recorder()
        pilot = Pilot(send)
        step = {
            "action": "jump", "from": [100.0, 100.0],
            "to": [200.0, 50.0], "dx": 100.0, "dy": -50.0, "dir": 1,
            "air_jumps": 2, "takeoff_edge": False, "takeoff_wall": False,
        }
        pilot.set_plan([step])
        pilot.begin((100.0, 100.0))
        for k in range(10):
            pilot.tick((108.0 + 4.0 * k, 95.0 - 5.0 * k), 0.033)

        downs = []
        jump_held = False
        for index, event in enumerate(send.events):
            if event[0] != "jump":
                continue
            if event[1] and not jump_held:
                downs.append(index)
            jump_held = event[1]
        self.assertEqual(len(downs), 2)
        self.assertTrue(any(event == ("right", True)
                            for event in send.events[:downs[0]]),
                        send.events)

    def test_climb_gun_top_dismounts_toward_next_step(self):
        send = self.Recorder()
        pilot = Pilot(send)
        climb = {
            "action": "climb", "from": [2185.0, 1935.0],
            "to": [2185.0, 1725.0], "dx": 0.0, "dy": -210.0,
            "dir": 0, "rope_x": 2185.0, "rope": [1727.0, 1922.0],
            "climb_dir": "up", "need_jump": False, "height": 195.0,
        }
        walk = {
            "action": "walk", "from": [2185.0, 1725.0],
            "to": [2220.0, 1725.0], "dx": 35.0, "dy": 0.0, "dir": 1,
        }
        pilot.set_plan([climb, walk])
        pilot.begin((2185.0, 1743.0))
        for _ in range(25):
            pilot.tick((2185.0, 1743.0), 0.033)

        downs = [name for name, down in send.events if down]
        self.assertIn("jump", downs)
        self.assertIn("right", downs)
        jump_i = send.events.index(("jump", True))
        self.assertFalse(any(event == ("up", True)
                             for event in send.events[jump_i:]), send.events)


if __name__ == "__main__":
    unittest.main()
