"""Conservative fusion of independent camera, nameplate and minimap observations."""

import math
import time


class PositionFusion:
    # These are safety limits, not calibrated statistical error bounds.
    MAX_OCCLUSION = 1.0
    MAX_MINI_DISAGREEMENT = 48.0

    def __init__(self):
        self.position = None
        self.last_mini = None
        self.last_precise = None
        self.last_time = None

    def reset(self):
        self.position = self.last_mini = self.last_precise = self.last_time = None

    def update(self, mini, name, camera, now=None):
        now = time.monotonic() if now is None else now
        mini_pos = (
            mini.get("world")
            if mini.get("ok")
            and mini.get("conf", 0) >= 0.55
            and not mini.get("dot_held")
            else None
        )
        anchor = (
            name.get("screen") if name.get("ok") and name.get("fresh", True) else None
        )
        matrix = camera.get("M") if camera.get("independent") else None
        precise = None
        if anchor is not None and matrix is not None:
            x, y = anchor
            precise = [
                matrix[0][0] * x + matrix[0][1] * y + matrix[0][2],
                matrix[1][0] * x + matrix[1][1] * y + matrix[1][2],
            ]
        if precise is not None and mini_pos is not None:
            if math.dist(precise, mini_pos) <= self.MAX_MINI_DISAGREEMENT:
                self.position = precise
                self.last_mini = list(mini_pos)
                self.last_precise = now
                self.last_time = now
                return {
                    "position": precise,
                    "source": "name_camera",
                    "safe": True,
                    "reason": "名牌和独立镜头定位一致",
                    "age": 0.0,
                }
            self.reset()
            return {
                "position": list(mini_pos),
                "source": "minimap",
                "safe": False,
                "reason": "名牌与小地图坐标不一致",
                "age": None,
            }
        if (
            mini_pos is not None
            and self.position is not None
            and self.last_mini is not None
            and self.last_precise is not None
            and matrix is not None
        ):
            age = now - self.last_precise
            dt = now - self.last_time
            if (
                dt < 0
                or dt > 0.5
                or math.dist(mini_pos, self.last_mini) > 20 + 250 * dt
            ):
                self.reset()
                return {
                    "position": list(mini_pos),
                    "source": "minimap",
                    "safe": False,
                    "reason": "小地图位移异常或采样间隔过长",
                    "age": None,
                }
            self.position = [
                self.position[i] + mini_pos[i] - self.last_mini[i] for i in range(2)
            ]
            self.last_mini = list(mini_pos)
            self.last_time = now
            if age <= self.MAX_OCCLUSION:
                return {
                    "position": list(self.position),
                    "source": "minimap_delta",
                    "safe": True,
                    "reason": "名牌暂时丢失，使用小地图位移",
                    "age": round(age, 2),
                }
        self.reset()
        return {
            "position": list(mini_pos) if mini_pos is not None else None,
            "source": "minimap" if mini_pos is not None else "none",
            "safe": False,
            "reason": "缺少可信的名牌或镜头定位",
            "age": None,
        }
