# -*- coding: utf-8 -*-
"""名牌定位使用的校准常量。

真正的名牌匹配已经统一到角色自己的 chartpl.png（webui/vision/charfinder.py）。
这里只保留寻路把「名牌中心」换算成人物中心时需要的默认偏移和参考牌高，
不再读取 nav/data/nameplate.png，也不再维护全局模板匹配器。
"""
from __future__ import annotations

# 名牌中心 -> 人物中心的默认偏移（屏幕像素，y 向下为正）。
# 现在 chartpl.png 框的是完整名字牌，水平中心已经对准人物中心，
# 横向不再额外右移；旧值 26 会让黄叉和人物锚点稳定偏右。
NAME_DX = 0.0
NAME_DY = -75.0

# 外部人物锚点按「实际牌高 / (REF_TPL_H * REF_SCALE)」缩放上面的偏移。
# 这两个值是标定常数，不依赖模板文件存在。
REF_SCALE = 0.88
REF_TPL_H = 18
