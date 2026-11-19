# -*- coding: utf-8 -*-
"""导航图：把 530 段 foothold + 15 条绳梯变成可 A* 搜索的图。

节点 = 每段地面按 45px 采样出的落脚点 (x, y, foothold_id)。
边   = 4 种动作，cost 已含"动作代价"，A* 才会优先走平地而不是乱跳：
    walk  同一段/相邻(prev-next)段上的水平行走
    jump  跳到更高的平台（有限高度与水平距离）
    drop  从平台边缘往下落
    climb 沿绳索/梯子上下，连通上下两层地面
"""
from __future__ import annotations

import heapq
import math
from collections import defaultdict

# ---- 运动学参数（世界像素，按怀旧服手感调） -------------------------------
SAMPLE = 45.0          # 地面采样间距
WALK_COST = 1.0        # 平地每像素
JUMP_UP = 135.0        # 最大上跳高度
JUMP_DX = 175.0        # 上跳最大水平距离
JUMP_COST = 60.0       # 起跳固定代价
DROP_MAX = 520.0       # 最大主动下落高度
DROP_DX = 165.0        # 下落允许水平偏移
DROP_COST = 30.0
CLIMB_TOL_X = 20.0     # 绳梯 x 吸附容差
CLIMB_TOL_Y = 34.0     # 绳梯端点吸附到地面节点的容差
CLIMB_COST = 2.2       # 爬绳每像素（比走路慢）
CELL = 200.0           # 空间网格，避免 O(n²) 找跳/落邻居


class NavGraph:
    def __init__(self, md):
        self.md = md
        self.nodes = []                    # [(x, y, fid)]
        self.edges = []                    # [ {to: (cost, action)} ]
        self.by_fid = defaultdict(list)
        self.grid = defaultdict(list)      # (cx,cy) -> [node ids]
        self._build()

    def _add(self, x, y, fid):
        i = len(self.nodes)
        self.nodes.append((x, y, fid))
        self.edges.append({})
        self.by_fid[fid].append(i)
        self.grid[(int(x // CELL), int(y // CELL))].append(i)
        return i

    def _link(self, i, j, cost, action, both=False):
        if i == j:
            return
        e = self.edges[i]
        if j not in e or cost < e[j][0]:
            e[j] = (cost, action)
        if both:
            e2 = self.edges[j]
            if i not in e2 or cost < e2[i][0]:
                e2[i] = (cost, action)

    def _near(self, x, y, rx, ry):
        """取矩形邻域内的节点 id。"""
        cx0, cx1 = int((x - rx) // CELL), int((x + rx) // CELL)
        cy0, cy1 = int((y - ry) // CELL), int((y + ry) // CELL)
        out = []
        for cx in range(cx0, cx1 + 1):
            for cy in range(cy0, cy1 + 1):
                out.extend(self.grid.get((cx, cy), ()))
        return out

    def _build(self):
        md = self.md
        # 1) 采样 + 段内行走边
        for s in md.footholds:
            fid = int(s["id"])
            x1, y1, x2, y2 = s["x1"], s["y1"], s["x2"], s["y2"]
            n = max(1, int(math.ceil(math.hypot(x2 - x1, y2 - y1) / SAMPLE)))
            ids = [self._add(x1 + (x2 - x1) * k / n, y1 + (y2 - y1) * k / n, fid)
                   for k in range(n + 1)]
            for a, b in zip(ids, ids[1:]):
                c = math.hypot(self.nodes[b][0] - self.nodes[a][0],
                               self.nodes[b][1] - self.nodes[a][1]) * WALK_COST
                self._link(a, b, c, "walk", both=True)

        # 2) prev/next 相邻地面段端点接起来（连续地面）
        for s in md.footholds:
            nxt = int(s.get("next", 0))
            if not nxt or nxt not in md._by_id:
                continue
            t = md._by_id[nxt]
            ax, ay, bx, by = s["x2"], s["y2"], t["x1"], t["y1"]
            if math.hypot(bx - ax, by - ay) > 45:
                continue
            A = self.by_fid.get(int(s["id"]), [])
            B = self.by_fid.get(nxt, [])
            if not A or not B:
                continue
            ia = min(A, key=lambda i: math.hypot(self.nodes[i][0] - ax, self.nodes[i][1] - ay))
            ib = min(B, key=lambda i: math.hypot(self.nodes[i][0] - bx, self.nodes[i][1] - by))
            self._link(ia, ib, max(1.0, math.hypot(bx - ax, by - ay)), "walk", both=True)

        # 3) 绳梯：把两端吸附到最近地面节点，连双向边
        self.climb_edges = []
        for kind, r in [("rope", x) for x in md.ropes] + [("ladder", x) for x in md.ladders]:
            x, ya, yb = r["x"], min(r["y1"], r["y2"]), max(r["y1"], r["y2"])
            top = self._snap(x, ya)
            bot = self._snap(x, yb)
            if top is None or bot is None or top == bot:
                continue
            cost = (yb - ya) * CLIMB_COST + 25.0
            self._link(top, bot, cost, "climb", both=True)
            self.climb_edges.append((kind, x, ya, yb, top, bot))

        # 4) 跳 / 落：空间网格找候选，只在"不同地面段"之间连
        for i, (x, y, fid) in enumerate(self.nodes):
            for j in self._near(x, y, max(JUMP_DX, DROP_DX), max(JUMP_UP, DROP_MAX)):
                if j <= i:
                    continue
                x2, y2, fid2 = self.nodes[j]
                if fid2 == fid:
                    continue
                dx, dy = abs(x2 - x), y2 - y          # dy>0 = 目标更低
                if dy < -JUMP_UP or dy > DROP_MAX:
                    continue
                if dy < 0:                            # 往上跳
                    if dx > JUMP_DX:
                        continue
                    cost = math.hypot(dx, dy) + JUMP_COST
                    self._link(i, j, cost, "jump", both=True)  # 跳上去也能跳回来/落下
                else:                                  # 往下落（单向）
                    if dx > DROP_DX or dy < 12:
                        continue
                    cost = dy * 0.35 + dx * 0.5 + DROP_COST
                    self._link(i, j, cost, "drop")
        self.stats = {
            "nodes": len(self.nodes),
            "edges": sum(len(e) for e in self.edges),
            "climb": len(self.climb_edges),
        }

    def _snap(self, x, y, tol_x=CLIMB_TOL_X, tol_y=CLIMB_TOL_Y):
        """找绳梯端点附近可站立的地面节点。"""
        cand = self._near(x, y, tol_x + CELL, tol_y + CELL)
        best, score = None, 1e18
        for i in cand:
            nx, ny, _ = self.nodes[i]
            if abs(nx - x) > tol_x or abs(ny - y) > tol_y:
                continue
            sc = abs(nx - x) + abs(ny - y) * 0.5
            if sc < score:
                best, score = i, sc
        return best

    # ---- A* --------------------------------------------------------------
    def nearest(self, wx, wy):
        """世界坐标 -> 最近节点 id。"""
        cand = self._near(wx, wy, CELL * 3, CELL * 3)
        if not cand:
            cand = range(len(self.nodes))
        return min(cand, key=lambda i: (self.nodes[i][0] - wx) ** 2
                   + (self.nodes[i][1] - wy) ** 2 * 1.3)

    def path(self, start_xy, goal_xy):
        """A*。返回 (node_ids, actions, total_cost)；不可达返回 (None, None, inf)。"""
        s = self.nearest(*start_xy)
        g = self.nearest(*goal_xy)
        if s == g:
            return [s], [], 0.0
        gx, gy, _ = self.nodes[g]

        def heur(i):
            x, y, _ = self.nodes[i]
            return math.hypot(x - gx, y - gy) * 0.9

        dist = {s: 0.0}
        prev = {}
        pq = [(heur(s), 0.0, s)]
        seen = set()
        while pq:
            _, d, i = heapq.heappop(pq)
            if i in seen:
                continue
            seen.add(i)
            if i == g:
                break
            for j, (c, act) in self.edges[i].items():
                nd = d + c
                if nd < dist.get(j, float("inf")):
                    dist[j] = nd
                    prev[j] = (i, act)
                    heapq.heappush(pq, (nd + heur(j), nd, j))
        if g not in dist:
            return None, None, float("inf")
        ids, acts = [g], []
        cur = g
        while cur != s:
            p, act = prev[cur]
            acts.append(act)
            ids.append(p)
            cur = p
        ids.reverse(); acts.reverse()
        return ids, acts, dist[g]

    def describe(self, ids, acts):
        """把节点+动作压成人类可读的步骤（合并连续 walk）。"""
        if not ids:
            return []
        out = []
        for k, act in enumerate(acts or []):
            a, b = self.nodes[ids[k]], self.nodes[ids[k + 1]]
            out.append({"action": act, "from": (round(a[0]), round(a[1])),
                        "to": (round(b[0]), round(b[1])),
                        "dx": round(b[0] - a[0]), "dy": round(b[1] - a[1])})
        return out
