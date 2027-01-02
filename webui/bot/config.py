# -*- coding: utf-8 -*-
"""挂机配置：默认值、取值范围清洗（clamp_cfg）、读写 botconf.json。"""
from __future__ import annotations

import json

from infra import jsonstore
from infra import paths as apppaths
from inputs import keymap


CONF_FILE = apppaths.data_file("botconf.json")

# 红药/蓝药各 3 格；链、阈值、冷却都按这个长度。
POT_SLOTS = 3

# 打怪模式目录：前端下拉框直接读这份列表，以后新增模式只需在这里加一项
# （并在 brain.py 实现对应分支或配置组合），不需要改下拉框代码。
# cfg 是选中该模式时写进 botconf 的配置补丁；label/desc 用于界面显示。
BOT_MODES = (
    {"id": "fixed", "label": "定点挂机", "group": "base",
     "desc": "原地不动，只对技能范围内的目标左右转向攻击",
     "cfg": {"bot_mode": "fixed"}},
    {"id": "area_classic", "label": "经典范围", "group": "area",
     "desc": "在两条竖线之间机械左右往返，撞边或卡住才掉头；黄点失效后短暂沿用旧墙",
     "cfg": {"bot_mode": "area", "area_style": "classic"}},
    {"id": "area_smart", "label": "智能范围", "group": "area",
     "desc": "按左右怪物密度选边、贴边无怪提前折返、短距贴近，带预测制动与保守封边",
     "cfg": {"bot_mode": "area", "area_style": "smart"}},
)
BOT_MODE_IDS = tuple(m["id"] for m in BOT_MODES)


def bot_mode_id(cfg):
    """把当前配置映射成下拉框的模式 id（兼容老配置与旧 patrol 值）。"""
    c = cfg or {}
    if c.get("bot_mode") == "fixed":
        return "fixed"
    return "area_classic" if c.get("area_style") == "classic" else "area_smart"


# 技能顺序就是使用顺序；数量不设上限。
# Buff 不参与目标判定：挂机时按间隔释放；到期后每隔 100ms 连按 5 次，
# HP/MP 下限满足才开始。
BUFF_DFLT = {"key": "", "interval_ms": 60000, "hp_min_pct": 0.0, "mp_min_pct": 0.0}
# 自定义按键：数量不限。当前先支持“发送一次按键”，以后增加动作时沿用同一结构。
CUSTOM_KEY_ACTIONS = ("send_once",)
CUSTOM_KEY_DFLT = {"name": "", "key": "", "action": "send_once"}
# 拾取按键间隔固定，不再允许角色配置覆盖。
PICK_INTERVAL_MS = 200
# 范围挂机没设活动范围时的默认边界：小地图最左到最右（归一化 HUD X）。
DEFAULT_MM_ZONE = [0.0, 0.0, 1.0, 1.0]


# ---------------- 配置 ----------------
DEFAULTS = {
    "on": False,
    # 自动回血/回魔的兼容总开关：只控制 HP / MP，不控制拾取。
    "auto_supplies": False,
    "auto_hp": False,           # 自动识别 HP 并按血药链补血
    "auto_mp": False,           # 自动识别 MP 并按蓝药链补魔
    "hp_pct": 40.0,      # 血低于这个百分比就喝药
    "pot_sec": 3.0,      # 旧版蓝药间隔，仅兼容老配置；现在红蓝都按每格阈值 + 独立冷却
    "pot_key": "pot8",   # 旧版红药主键；只有 pot_chain 全空时才退回它
    "pot_chain": ["", "", ""],
    # ↑ 界面上的红药完整顺序（从左到右）
    "pot_thresholds": [40.0, 40.0, 40.0],
    # ↑ 每格红药的血量阈值（%）。按界面顺序逐格判断；血量≤阈值就按该格；0=关闭。
    "mp_pct": 30.0,      # 旧版全局蓝线；老配置没有 mp_thresholds 时继承它
    "mp_key": "pot9",    # 旧版蓝药主键；只有 mp_chain 全空时才退回它
    "mp_chain": ["", "", ""],
    # ↑ 界面上的蓝药完整顺序（从左到右）
    "mp_thresholds": [30.0, 30.0, 30.0],
    # ↑ 每格蓝药的蓝量阈值（%）。按界面顺序逐格判断；蓝量≤阈值就按该格；0=关闭。
    "jump_key": "AltLeft",      # 跳跃键（跳放连招用）
    # 走动时连续跳跃：挂机移动且四周没怪 / 怪不在攻击范围内时，边走边按跳。
    "move_jump": False,
    "move_jump_ms": 900,        # 两次点跳的间隔（毫秒），400~3000；默认对齐起跳落地节奏
    "pick_key": "KeyZ",         # 拾取键
    # 掉落检测拾取：默认关闭，沿用原来的「全程按拾取键」。
    # 开启后只在人物走到掉落物上/旁边时按拾取键，且要求 YOLO 检测已开启。
    "pick_detect": False,
    "party_key": "KeyP",        # 打开/关闭社区功能面板的组队键
    "all_chat_key": "KeyT",     # 游戏内对所有人说话的按键
    "ability_key": "KeyS",      # 打开/关闭角色能力面板，启动挂机时读取速度/跳跃力
    "party_leave_below": 2,      # 队伍有效人数连续多少分钟小于等于此值时自动退出
    "party_leave_minutes": 2,    # 自动退队持续时间（分钟，1~30）
    "mobile_key": "",            # 手机快捷按钮发送的快捷键，空 = 未设置
    "mobile_key_label": "快捷",  # 手机快捷按钮显示文字
    "custom_keys": [],           # 自定义按键：[{key, action}]，旧 mobile_key 会自动迁移
    "reconnect_server": "蓝蜗牛", # 断线重连后默认选择的服务器
    "reconnect_channel": 1,      # 断线重连后默认选择的频道（1~20）
    "reconnect_account": 1,      # 断线重连登录时选择第几个已保存账号（1~5）
    "revive_mode": "town",       # 死亡复活：town=回城(取消)，here=原地(确定)
    "switch_channel": 1,         # 游戏内切换频道的目标频道（1~30）
    "switch_channel_human_mouse": True,  # 切换频道时是否模拟人鼠标移动
    # 技能列表：数量不限，顺序 = 技能使用顺序（面板上拖动排序）。
    #   key    快捷键（KeyboardEvent.code 名，空 = 还没录，决策时跳过）
    #   type   aoe 群攻 / single 单体：保留为技能类型标记，不再抢列表顺序
    #   dir    方向，只有两种：center 以人物为中心（左右对称，人物两侧都打，
    #          出手前不用转身）/ front 正前方（从人物身体中心往前伸，只打面前
    #          那半边，出手前先转身对正）。两种都跟着人物朝向翻。
    #   ground 地面攻击范围 [左, 右, 上, 下]：相对人物身体中心的像素偏移。
    #          center 恒有 左=右（面板上只填「宽」，宽/2 就是每一边）；front 恒有
    #          左=0（面板上填的「宽」就是从人物中心往前多少）。这里存的是规范
    #          形态，面板只是换了个更不容易填反的说法。
    #   jump   可跳放（空中施放）；jrect 跳放范围：怪在 jrect 内、ground 外
    #          就按下面的 jump_delay_ms 顺序打连招
    #   jump_delay_ms  两次按键的间隔（毫秒，可正可负）：
    #                  负数 = 先跳，绝对值毫秒后放技能；
    #                  正数 = 先放技能，毫秒后再跳；0 = 同一轮触发。
    #                  旧配置缺省 -100，沿用原来的「跳 → 100ms → 技能键」。
    #   cd_ms  这个技能自己的冷却（毫秒），照游戏里的技能 CD 填。0 = 不单独
    #          限（只吃 150ms 的按键防抖底线）。没转好的技能顺延到列表里
    #          下一个转好了的技能，不干站着挨打。
    #   single_slow    攻击范围内只有 1 只怪时，是否拉长这个技能的出手间隔
    #   single_slow_ms 上面的间隔（毫秒），200~2000；只对这一个技能生效
    #   mp_min_pct  这个技能的最低魔法百分比。当前蓝量 >= 它才允许放；
    #              0 = 不限制（老配置就是这个行为）。
    "skills": [
        {"key": "ControlLeft", "type": "single", "dir": "front",
         "ground": [0, 100, 21, 21],
         "jump": False, "jump_delay_ms": -100,
         "jrect": [0, 100, 200, 60], "cd_ms": 0, "enabled": True,
         "single_slow": False, "single_slow_ms": 600, "mp_min_pct": 0},
    ],
    # Buff 列表：数量不限。每个只有 4 个参数，不需要坐标/范围/朝向。
    #   key          快捷键，空 = 不启用
    #   interval_ms  释放间隔，1000~3600000ms；默认 60s
    #   hp_min_pct   当前血量 >= 它才释放，0 = 不限制
    #   mp_min_pct   当前魔法 >= 它才释放，0 = 不限制
    "buffs": [],
    "pick": True,        # 挂机运行时自动拾取；每次启动挂机都会打开
    "pick_ms": PICK_INTERVAL_MS, # 拾取按键间隔（固定 200 毫秒）
    # 走位逻辑由 bot_mode 唯一控制：
    #   fixed = 原地不动，只对技能范围内的目标左右转向攻击
    #   area  = 范围：在 mm_zone 两条竖线之间追怪，无怪时左右往返
    # 范围模式没设 mm_zone 时，默认两条竖线覆盖整张小地图，之后可在界面上拖动。
    "bot_mode": "area",
    # 范围模式的具体算法：smart = 密度选边 + 提前折返 + 预测制动；
    # classic = 原来的机械往返 + 黄点失效短暂沿用旧墙。
    "area_style": "smart",
    # 下面两项只用于读取旧配置；运行时行为统一由 bot_mode 决定。
    "move": True,
    "patrol": False,
    "dy_tol": 150,       # 纵向容差：目标候选带在技能范围并集之下再扩这么多（像素）
    "base_w": 0,
    # ↑ 技能范围是按「画面宽度 = base_w」量的基准（0 = 未知，1:1 用）。
    #   技能够得着的距离在游戏世界里是固定的，像素尺寸却 ∝ 渲染分辨率：换窗口
    #   大小、换系统缩放（游戏是 DPI-unaware，会被 Windows 位图拉伸）、RDP 重连
    #   都会改这个宽度。运行时长按 base_w 等比换算，打怪范围才不会缩水或超伸。
    "input": "auto",     # 全局键鼠出口：auto 有硬件用硬件 / hid 只认硬件 /
                         # soft 只用软件输入（需管理员）
    "hid_port": "",      # 硬件串口，留空自动扫描（CH9329 通常挂在 CH343 那个口上）
    # 小地图范围：mm_zone 保留四位格式以兼容旧配置，但只用 x1/x2 做左右
    # 边界，坐标就是导航识别出的小地图 HUD 内的归一化 X，y1/y2 固定为 0/1。
    # 没设范围时，范围挂机默认用 DEFAULT_MM_ZONE（整张小地图宽）。
    # 黄点直接取导航定位结果，不再单独保存小地图框。
    "mm_zone": [],
    # 范围挂机定时回到固定点（吃牧师每分钟的 Buff）：
    # togo_x 是小地图 HUD 内的归一化 X，0=最左、1=最右；黄线标出这个位置。
    "togo_enabled": False,
    "togo_x": 0.5,
    "togo_interval": 60,   # 每隔多少秒回点一次（1~3600）
    "togo_stay": 10,       # 到达后停留多少秒（0~300）
    # 范围模式效率与边界安全（旧配置自动补默认值；关掉 area_smart_turn 即回旧往返）
    "area_smart_turn": True,       # 按左右可达怪密度选边、靠近边界无怪提前折返
    "area_edge_margin_u": 0.10,    # 距安全边线这个比例内且前方无怪就提前掉头
    "area_turn_hysteresis": 1.5,   # 换向所需的分数优势，防止左右来回抽风
    "area_approach_px": 80,        # 技能带外这么近的可达怪，短距离贴近再打
    "area_brake_margin_u": 0.03,   # 额外内缩的制动余量（HUD 宽度占比）
    "area_predict_sec": 0.30,      # 按住方向时按实测速度预测这么久后的黄点
    "area_stale_wall_sec": 1.2,    # 黄点丢失后最后确认的边界墙继续封锁的秒数
    "area_return_margin_u": 0.03,  # 越界回程要回到安全线内侧这么多才恢复自由巡逻
    "area_fail_closed": True,      # 黄点失效时保守封锁朝外侧，避免低帧率下继续越界
}

# 字符串型配置的合法取值，非法就退回默认，免得写进一个谁都不认识的模式
# 药水键兼容旧的 pot8/pot9/pot0（VK 名），新的都用 KeyboardEvent.code 名
_KEY_NAMES = tuple(keymap.CODE_VK) + keymap.POT_KEYS
ENUMS = {"pot_key": _KEY_NAMES, "mp_key": _KEY_NAMES,
         "jump_key": tuple(keymap.CODE_VK),
         "pick_key": tuple(keymap.CODE_VK),
         "ability_key": tuple(keymap.CODE_VK),
         "party_key": tuple(keymap.CODE_VK),
         "all_chat_key": tuple(keymap.CODE_VK),
         "reconnect_server": ("蓝蜗牛", "蘑菇仔", "绿水晶",
                              "漂漂猪", "小白兔", "红螃蟹"),
         "revive_mode": ("town", "here"),
         "bot_mode": ("fixed", "area", "patrol"),
         "area_style": ("classic", "smart"),
         "input": ("auto", "hid", "soft")}

CLAMP = {
    "hp_pct": (10.0, 95.0),
    "mp_pct": (10.0, 95.0),
    "pot_sec": (0.5, 30.0),
    "dy_tol": (40, 400),
    "move_jump_ms": (400, 3000),
    "base_w": (0, 8192),
    "party_leave_below": (1, 6),
    "party_leave_minutes": (1, 30),
    "togo_x": (0.0, 1.0),
    "togo_interval": (1, 3600),
    "togo_stay": (0, 300),
    "area_edge_margin_u": (0.0, 0.30),
    "area_turn_hysteresis": (1.0, 3.0),
    "area_approach_px": (0, 300),
    "area_brake_margin_u": (0.0, 0.15),
    "area_predict_sec": (0.0, 1.0),
    "area_stale_wall_sec": (0.2, 5.0),
    "area_return_margin_u": (0.0, 0.15),
    "reconnect_channel": (1, 20),
    "reconnect_account": (1, 5),
    "switch_channel": (1, 30),
}


def _clamp_rect4(v, dflt):
    """[左,右,上,下] 四个偏移：坏值退回默认，范围钳到 0~600px。"""
    if not isinstance(v, (list, tuple)) or len(v) != 4:
        return list(dflt)
    out = []
    for x, d in zip(v, dflt):
        try:
            x = float(x)
        except (TypeError, ValueError):
            x = float(d)
        out.append(round(min(600.0, max(0.0, x)), 1))
    return out


SK_DIRS = ("center", "front")


def norm_skill_rect(rect, d):
    """把 [左,右,上,下] 收成这个方向的唯一形态（都是「人物朝右」时量的）。

    center（以人物为中心）：左右必须相等，取大的一边对称展开。面板上只让人填
    「宽」，宽 / 2 就是每一边。
    front（正前方）：左恒为 0，从人物身体中心往前量，身后那块不吃这个框。

    以前左、右是两个独立数字，面板上填 左15 右191 说是「身前」，画出来却是
    ±191（身前又按 max 对称展开了），看着就像填反了。
    """
    l, r, u, dn = (float(x) for x in rect)
    if d == "front":
        return [0.0, max(l, r), u, dn]
    h = max(l, r)
    return [h, h, u, dn]


def _skill_dir(raw_dir, rect):
    """方向取值：只认 center / front，旧配置按语义猜一个最接近的。

    旧版有两个值：both（左右）和 front（身前）。旧 both 里左右相等的其实是
    「以人物为中心」（全方位），左右不等的（比如左0 右140）其实是只打身前那
    半边 = 正前方。旧 front 一律按正前方。
    """
    d = raw_dir
    if d in ("left", "right"):
        return "front"          # 更早的版本还有固定单边：语义最接近正前方
    if d == "both":
        return "front" if abs(float(rect[0]) - float(rect[1])) > 1.0 else "center"
    if d in SK_DIRS:
        return d
    return "center"


def _clamp_skills(v, dflt, legacy_slow=False, legacy_slow_ms=600):
    """技能列表：逐项校验并按输入顺序保留，数量不设上限。

    单怪降频现在是每个技能自己的属性。老配置把它放在全局，这里只让旧技能
    继承一次全局值；保存后的配置不再保留那两个全局字段。
    """
    base = dflt[0]
    out = []
    if isinstance(v, list):
        for raw_skill in v:
            if not isinstance(raw_skill, dict):
                continue
            s = dict(raw_skill)
            if "single_slow" not in s:
                s["single_slow"] = legacy_slow
            if "single_slow_ms" not in s:
                s["single_slow_ms"] = legacy_slow_ms
            key = s.get("key")
            g = _clamp_rect4(s.get("ground"), base["ground"])
            d = _skill_dir(s.get("dir"), g)
            try:                              # CD 是毫秒数：0~30000，非法退 0
                cd = int(min(30000, max(0, float(s.get("cd_ms") or 0))))
            except (TypeError, ValueError):
                cd = 0
            try:                              # 单怪降频：200~2000ms，非法退 600
                slow_ms = int(round(min(2000.0, max(200.0,
                    float(s.get("single_slow_ms", base["single_slow_ms"]))))))
            except (TypeError, ValueError):
                slow_ms = base["single_slow_ms"]
            try:                              # 最低蓝量：0~100%，非法退 0（不限制）
                mp_min = round(min(100.0, max(0.0, float(s.get("mp_min_pct") or 0))), 1)
            except (TypeError, ValueError):
                mp_min = 0.0
            try:                              # 跳放延迟：-3000~3000ms，旧配置退 -100
                jump_delay = int(round(min(3000.0, max(-3000.0,
                    float(s.get("jump_delay_ms", base["jump_delay_ms"]))))))
            except (TypeError, ValueError):
                jump_delay = base["jump_delay_ms"]
            out.append({
                "key": key if key in keymap.CODE_VK else "",
                "type": s.get("type") if s.get("type") in ("aoe", "single") else "aoe",
                "dir": d,
                "ground": norm_skill_rect(g, d),
                "jump": bool(s.get("jump")),
                "jump_delay_ms": jump_delay,
                "jrect": norm_skill_rect(_clamp_rect4(s.get("jrect"), base["jrect"]), d),
                "cd_ms": cd,
                "enabled": bool(s.get("enabled", True)),
                "single_slow": bool(s.get("single_slow")),
                "single_slow_ms": slow_ms,
                "mp_min_pct": mp_min,
            })
    return out


def _clamp_buffs(v, dflt):
    """Buff 列表：逐项校验，数量不限，顺序保留；空键仍保留方便界面编辑。"""
    base = BUFF_DFLT
    out = []
    if isinstance(v, list):
        for b in v:
            if not isinstance(b, dict):
                continue
            key = b.get("key")
            try:                              # 间隔 1~3600 秒，非法退 60 秒
                interval = float(b.get("interval_ms", base["interval_ms"]))
            except (TypeError, ValueError):
                interval = base["interval_ms"]
            if interval != interval or interval <= 0:
                interval = base["interval_ms"]
            interval = int(round(min(3600000.0, max(1000.0, interval))))

            def pct(name):
                try:
                    value = float(b.get(name) or 0)
                except (TypeError, ValueError):
                    return 0.0
                return 0.0 if value != value else round(min(100.0, max(0.0, value)), 1)

            out.append({
                "key": key if key in keymap.CODE_VK else "",
                "interval_ms": interval,
                "hp_min_pct": pct("hp_min_pct"),
                "mp_min_pct": pct("mp_min_pct"),
            })
    return out


def _clamp_custom_keys(v):
    """自定义按键列表：保留顺序；未知按键和动作退回空键/默认动作。"""
    out = []
    if not isinstance(v, list):
        return out
    for item in v:
        if not isinstance(item, dict):
            continue
        key = str(item.get("key") or "").strip()
        action = str(item.get("action") or CUSTOM_KEY_DFLT["action"]).strip()
        name = " ".join(str(item.get("name") or "").split())[:24]
        out.append({
            "name": name,
            "key": key if key in keymap.CODE_VK else "",
            "action": action if action in CUSTOM_KEY_ACTIONS else CUSTOM_KEY_DFLT["action"],
        })
    return out

def _clamp_rect01(v, dflt):
    """归一化矩形 [x1,y1,x2,y2]：4 个 0~1、自动排好 x1<x2 / y1<y2，太窄不要。
    坏值退回 dflt（mm_zone 传 [] = 未设置范围，范围模式会补成整张小地图）。"""
    if isinstance(v, list) and len(v) == 4:
        try:
            xs = sorted((float(v[0]), float(v[2])))
            ys = sorted((float(v[1]), float(v[3])))
            r = [xs[0], ys[0], xs[1], ys[1]]       # 存储格式 [x1,y1,x2,y2]
            if all(0.0 <= t <= 1.0 for t in r) and xs[1] - xs[0] > 0.02:
                return [round(t, 3) for t in r]
        except (TypeError, ValueError):
            pass
    return list(dflt) if dflt else []


def clamp_cfg(raw):
    """整理一份配置：非法值退回默认，数值钳到合理区间。"""
    raw = dict(raw or {})
    # 旧配置（单一攻击键 + 距离/高度/跳跃高度）自动换成第一个技能，行为不变
    if "skills" not in raw:
        rp = float(raw.get("range_px", 100.0) or 100.0)
        rh = float(raw.get("range_h", 120.0) or 120.0)
        jr = float(raw.get("jump_reach", 140.0) or 140.0)
        raw["skills"] = [{
            "key": raw.get("atk_key") or "ControlLeft",
            "type": "aoe",
            "dir": raw.get("range_side") or "center",   # 旧值由 _clamp_skills 归类
            "ground": [rp, rp, rh / 2.0, rh / 2.0],
            "jump": True,
            "jrect": [rp, rp, rh / 2.0 + jr, rh / 2.0],
        }]
    raw = dict(raw or {})
    # 升级兼容：全局单怪降频迁移到每张技能卡；新配置里不再有这两个全局键。
    legacy_single_slow = bool(raw.get("single_slow", False))
    legacy_single_slow_ms = raw.get("single_slow_ms", 600)
    missing_pot_thresholds = "pot_thresholds" not in raw
    missing_mp_thresholds = "mp_thresholds" not in raw
    missing_bot_mode = "bot_mode" not in raw
    missing_custom_keys = "custom_keys" not in raw
    missing_auto_hp = "auto_hp" not in raw
    missing_auto_mp = "auto_mp" not in raw
    out = dict(DEFAULTS)
    for k, dv in DEFAULTS.items():
        if k not in raw:
            continue
        v = raw[k]
        if k == "skills":
            out[k] = _clamp_skills(v, dv,
                                   legacy_single_slow, legacy_single_slow_ms)
            continue
        if k == "buffs":
            out[k] = _clamp_buffs(v, dv)
            continue
        if k == "custom_keys":
            out[k] = _clamp_custom_keys(v)
            continue
        if k == "mm_zone":
            zone = _clamp_rect01(v, [])
            out[k] = [zone[0], 0.0, zone[2], 1.0] if zone else []
            continue
        if k == "mobile_key":
            key = str(v or "").strip()
            out[k] = key if key in keymap.CODE_VK else ""
            continue
        if k == "mobile_key_label":
            label = str(v or "").strip()
            out[k] = label[:12] if label else "快捷"
            continue
        if k in ("pot_thresholds", "mp_thresholds"):
            vals = []
            if isinstance(v, list):
                for x in v[:POT_SLOTS]:
                    try:
                        n = float(x)
                    except (TypeError, ValueError):
                        n = 0.0
                    vals.append(0.0 if n != n else round(min(95.0, max(0.0, n)), 1))
            out[k] = vals + [0.0] * (POT_SLOTS - len(vals))
            continue
        if isinstance(dv, bool):
            out[k] = bool(v)
        elif isinstance(dv, list):
            # 药水键链（红/蓝）：最多跟默认一样长，只收认识的键名，不认识的清空
            n = len(dv)
            if isinstance(v, list):
                out[k] = [x if (x == "" or x in keymap.CODE_VK or x in keymap.VK) else ""
                          for x in (str(s).strip() for s in v)][:n]
                out[k] += [""] * (n - len(out[k]))
        elif isinstance(dv, str):
            if k == "hid_port":
                out[k] = str(v or "").strip().upper()[:16]
            else:
                out[k] = v if v in ENUMS.get(k, ()) else dv
        else:
            try:
                v = float(v)
            except (TypeError, ValueError):
                continue
            if v != v:                      # NaN
                continue
            lo, hi = CLAMP.get(k, (dv, dv))
            out[k] = round(min(hi, max(lo, v)), 2)
    # 老配置迁移：旧巡逻和范围挂机现在统一成“范围”。
    if missing_bot_mode:
        if raw.get("patrol"):
            out["bot_mode"] = "area"
        elif raw.get("mm_zone"):
            out["bot_mode"] = "area"
        else:
            out["bot_mode"] = "fixed"
    if out["bot_mode"] == "patrol":
        out["bot_mode"] = "area"
        # 旧 patrol 配置迁到范围模式时沿用原来的机械往返，别突然换成智能算法
        if "area_style" not in raw:
            out["area_style"] = "classic"
    if out["bot_mode"] == "area" and not out["mm_zone"] and not raw.get("mm_zone"):
        # 没设范围时默认以小地图最左/最右为界；显式传了非法范围仍按空处理。
        out["mm_zone"] = list(DEFAULT_MM_ZONE)
    out["patrol"] = False
    # 老配置没有这个键：原来挂机开着就必定喝药/拾取，升级后保持这个行为。
    if "auto_supplies" not in raw:
        out["auto_supplies"] = bool(raw.get("on", False))
    if missing_auto_hp:
        out["auto_hp"] = bool(out["auto_supplies"])
    if missing_auto_mp:
        out["auto_mp"] = bool(out["auto_supplies"])
    if "auto_hp" in raw or "auto_mp" in raw:
        out["auto_supplies"] = bool(out["auto_hp"] or out["auto_mp"])
    if missing_pot_thresholds:
        out["pot_thresholds"] = [out["hp_pct"]] * POT_SLOTS
    if missing_mp_thresholds:
        out["mp_thresholds"] = [out["mp_pct"]] * POT_SLOTS
    if missing_custom_keys:
        # 旧界面只有一个 mobile_key；升级后收进新列表，原行为保持不变。
        legacy_key = out.get("mobile_key") or ""
        out["custom_keys"] = ([{"name": "", "key": legacy_key, "action": "send_once"}]
                              if legacy_key else [])
    for k in ("dy_tol", "base_w", "move_jump_ms", "party_leave_below", "party_leave_minutes",
              "togo_interval", "togo_stay",
              "area_approach_px",
              "reconnect_channel", "reconnect_account"):   # 像素/人数/频道/账号：整数更好读
        out[k] = int(out[k])
    out["pick_ms"] = PICK_INTERVAL_MS
    return out


def load_cfg():
    if CONF_FILE.exists():
        try:
            return clamp_cfg(json.loads(CONF_FILE.read_text(encoding="utf-8")))
        except Exception as e:  # noqa: BLE001
            print(f"[bot] 读取 {CONF_FILE.name} 失败，用默认值: {e}")
    return dict(DEFAULTS)


def save_cfg(cfg):
    try:
        jsonstore.write_json(CONF_FILE, cfg)
    except Exception as e:  # noqa: BLE001
        print(f"[bot] 写 {CONF_FILE.name} 失败: {e}")
