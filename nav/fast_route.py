# -*- coding: utf-8 -*-
"""经真机连续验证的快速路线。

这里只描述路线适用区域和执行参数。真正的按键状态机在 :class:`nav.pilot.Pilot`
中执行，因此网页手动寻路、CLI 自动寻路和离线模拟共用同一个动作。
"""
from __future__ import annotations


MAP_WARRIOR_ROCK = 102000000

# 102000000：地面右侧绳梯 → 绳顶中间平台 → 左上方平台。
WARRIOR_ROCK_ROUTE = {
    "ground_y": 1935.0,
    "start_x_min": 1600.0,
    "start_x_max": 2125.0,
    "approach_x": 2125.0,
    "rope_x": 2185.0,
    "rope_top_y": 1725.0,
    "rope_release_x": 2140.0,
    "platform_y": 1725.0,
    "upper_y": 1665.0,
    "upper_x_min": 1777.0,
    "upper_x_max": 2093.0,
    "goal_x_min": 1777.0,
    # 起跳和落地期间持续向左；比自然落点更靠右的目标需要转身，不能塞进
    # 这个单向跨平台动作。留给普通 A* 从落点步过去。
    "goal_x_max": 2058.0,
    # 绳顶站定即开始左跑。30Hz 画面位置会滞后，不能在快贴边时才按画面
    # 坐标临时算时间；从首次站定起持续左跑，在预定时刻直接发跳。
    "jump_after_sec": 0.405,
    "jump_hold_sec": 0.34,
}


def build_fast_route_step(map_id, start, goal):
    """起点和目标命中已验证区域时，返回一个连续组合动作。"""
    try:
        map_number = int(map_id)
        sx, sy = float(start[0]), float(start[1])
        gx, gy = float(goal[0]), float(goal[1])
    except (TypeError, ValueError, IndexError):
        return None
    if map_number != MAP_WARRIOR_ROCK:
        return None
    r = WARRIOR_ROCK_ROUTE
    if abs(sy - r["ground_y"]) > 25.0:
        return None
    if not (r["start_x_min"] <= sx <= r["start_x_max"]):
        return None
    if abs(gy - r["upper_y"]) > 15.0:
        return None
    if not (r["goal_x_min"] <= gx <= r["goal_x_max"]):
        return None
    return {
        "action": "fast_route",
        "from": [round(sx, 1), round(sy, 1)],
        "to": [round(gx, 1), round(gy, 1)],
        "dx": round(gx - sx, 1),
        "dy": round(gy - sy, 1),
        "dir": 1 if gx > sx else -1,
        "route": dict(r),
    }


def fast_route_cost(step, climb_cost=1.9):
    """把组合动作折算成 A* 成本，让规划器能与普通细步骤比较。"""
    r = step["route"]
    sx = float(step["from"][0])
    gx = float(step["to"][0])
    ground_run = abs(float(r["approach_x"]) - sx)
    rope_height = (float(r["ground_y"])
                   - float(r["platform_y"]))
    climb = rope_height * max(0.0, float(climb_cost))
    platform_cross = max(0.0, float(r["rope_x"])
                         - float(r["upper_x_max"]))
    finish = abs(gx - 2050.0)
    return ground_run + climb + platform_cross + finish


def iter_fast_route_edges(map_id, nodes, climb_cost=1.9):
    """产出 (源节点, 目标节点, step, cost)，供 NavGraph 安装组合边。"""
    r = WARRIOR_ROCK_ROUTE
    sources = []
    targets = []
    for index, node in enumerate(nodes):
        try:
            x, y = float(node[0]), float(node[1])
        except (TypeError, ValueError, IndexError):
            continue
        if (abs(y - r["ground_y"]) <= 25.0
                and r["start_x_min"] <= x <= r["start_x_max"]):
            sources.append((index, x, y))
        if (abs(y - r["upper_y"]) <= 15.0
                and r["goal_x_min"] <= x <= r["goal_x_max"]):
            targets.append((index, x, y))
    for source, sx, sy in sources:
        for target, gx, gy in targets:
            step = build_fast_route_step(map_id, (sx, sy), (gx, gy))
            if step is not None:
                yield source, target, step, fast_route_cost(step, climb_cost)
