# -*- coding: utf-8 -*-
"""bot.py 的决策用例：不发真按键，用记录器代替 sender，逐帧喂状态看按下什么。"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "webui"))
import bot  # noqa: E402

CHAR = [600, 300, 660, 320]          # 人物名字牌：中心 (630, 310)
# 技能/跳/拾取的键现在在面板上可配，断言一律从 DEFAULTS 取，别写死
ATK = bot.DEFAULTS["skills"][0]["key"]   # ControlLeft
JUMP = bot.DEFAULTS["jump_key"]          # AltLeft
PICK = bot.DEFAULTS["pick_key"]          # KeyZ
calls = []

# 决策用例沿用旧的全向跳放技能作固定夹具；出厂默认值的变更在 [0] 单独断言。
TEST_SKILL = {
    "key": ATK, "type": "aoe", "dir": "center",
    "ground": [100, 100, 60, 60],
    "jump": True, "jump_delay_ms": -100,
    "jrect": [100, 100, 200, 60], "cd_ms": 0,
    "single_slow": False, "single_slow_ms": 600, "mp_min_pct": 0,
}


def recorder(name, down):
    calls.append((name, down))


def make(monsters=(), hp=100.0, mp=None, fg=True, char=CHAR, mode="patrol"):
    b = bot.Bot(get_state=lambda: {"fg": fg, "hp": hp, "mp": mp, "char": char,
                                   "monsters": list(monsters)}, sender=recorder)
    b.cfg = dict(bot.DEFAULTS)
    b.cfg["skills"] = [dict(TEST_SKILL, ground=list(TEST_SKILL["ground"]),
                            jrect=list(TEST_SKILL["jrect"]))]
    b.cfg["bot_mode"] = mode       # 旧走位用例默认沿用原来的追怪/巡逻行为
    b.cfg["on"] = True              # 这些用例直接调 _step，按挂机运行态验证决策
    b.cfg["auto_supplies"] = True   # 同时打开自动补给，覆盖原有喝药/拾取断言
    return b


def step(b, now=None, **kw):
    st = {"fg": kw.get("fg", True), "hp": kw.get("hp", 100.0),
          "mp": kw.get("mp"), "char": kw.get("char", CHAR),
          "size": kw.get("size"),
          "monsters": kw.get("monsters", list(kw.get("m", []))),
          "dot": kw.get("dot"), "view": kw.get("view"),
          "hud": kw.get("hud")}
    b.get_state = lambda: st
    calls.clear()
    b._step(b.cfg, now=now)
    return list(calls)


def down_keys(c):
    # 拾取键是每帧都可能按的，跟其它动作不冲突；除专门测拾取的用例，这里都剔掉
    return [n for n, d in c if d and n != PICK]


def up_keys(c):
    return [n for n, d in c if not d and n != PICK]


def settle(b, ms=200):
    """把「上一次转身」的时间往前推，模拟已经等够了（不用真 sleep）。"""
    b._t_turn -= ms / 1000.0


ok = 0
fail = 0


def check(title, cond, detail=""):
    global ok, fail
    if cond:
        ok += 1
        print(f"  ok   {title}")
    else:
        fail += 1
        print(f"  FAIL {title}  {detail}")


print("[0] 出厂默认值（和面板/README 必须一致）")
check("血线默认 40%", bot.DEFAULTS["hp_pct"] == 40.0, bot.DEFAULTS["hp_pct"])
sk0 = bot.DEFAULTS["skills"][0]
check("默认技能 1 个、键 ControlLeft", sk0["key"] == "ControlLeft", sk0)
check("默认单体、正前方、宽100 上21 下21",
      sk0["type"] == "single" and sk0["dir"] == "front"
      and sk0["ground"] == [0, 100, 21, 21], sk0)
check("默认不跳放", not sk0["jump"], sk0["jrect"])
check("默认跳放延迟 -100ms（先跳后放技能）",
      sk0["jump_delay_ms"] == -100, sk0["jump_delay_ms"])
check("喝药间隔默认 3.0s", bot.DEFAULTS["pot_sec"] == 3.0, bot.DEFAULTS["pot_sec"])
check("放技能间隔已移除（节奏由各技能 CD 管）", "atk_ms" not in bot.DEFAULTS,
      bot.DEFAULTS.get("atk_ms"))
check("喝药键默认 8", bot.DEFAULTS["pot_key"] == "pot8", bot.DEFAULTS["pot_key"])

print("[1] 怪在攻击距离内 → 先转身，同一帧不出手")
b = make()
mon = [{"name": "Stump", "box": [690, 300, 750, 360], "conf": 0.9}]   # 中心 720，dx=90
c = step(b, m=mon)
# 第一帧还不知道朝向：只点一下右方向转身，Ctrl 留到下一帧
check("第一帧只转身", down_keys(c) == ["right"], c)
check("转身键随即抬起（不会一直按住走过去）", up_keys(c) == ["right"], c)
check("状态是转身朝目标", b.snapshot()[1]["act"] == "转身朝目标", b.snapshot()[1])

print("[1b] 刚转完身的那一帧仍然不打（等游戏把朝向渲染出来）")
c = step(b, m=mon)
check("这一帧不出手", ATK not in down_keys(c), c)
check("状态是等朝向生效", b.snapshot()[1]["act"] == "等朝向生效", b.snapshot()[1])

print("[1c] 过了转身等待期（100ms）才按技能键")
settle(b)
c = step(b, m=mon)
check("这一帧按了技能键", down_keys(c) == [ATK], c)
check("状态是放技能", b.snapshot()[1]["act"] == f"放技能 {bot.brain.keymap._key_label(ATK)}",
      b.snapshot()[1])

print("[2] 攻击冷却：紧接着再来一帧不应重复攻击")
c = step(b, m=mon)
check("这一帧没攻击", ATK not in down_keys(c), c)
check("状态是等冷却", b.snapshot()[1]["act"] == "等冷却", b.snapshot()[1])

print("[3] 怪在左边、距离内 → 先左转，等朝向生效再打")
b = make()
left_mon = [{"name": "Snail", "box": [510, 300, 570, 360], "conf": 0.8}]  # 中心 540, dx=-90
c = step(b, m=left_mon)
check("第一帧点左方向", down_keys(c) == ["left"], c)
settle(b)
c = step(b, m=left_mon)
check("第二帧才攻击", down_keys(c) == [ATK], c)

print("[3b] 重新拿回焦点后朝向记忆作废：第一帧必须重新转身")
b = make()
step(b, fg=False)                    # 失焦一轮
c = step(b, m=mon)                   # 回到前台
check("回前台第一帧先转身", down_keys(c) == ["right"], c)

print("[4] 怪在范围外 → 按住右方向走过去，不攻击")
b = make()
c = step(b, m=[{"name": "Stump", "box": [940, 300, 1000, 360], "conf": 0.9}])   # 中心 970, dx=340
check("按住 right", down_keys(c) == ["right"] and up_keys(c) == [], c)
check("状态是走向目标", b.snapshot()[1]["act"] == "走向目标", b.snapshot()[1])

b_walk = b
print("[4b] 高蓝技能不可用时，不耗蓝近程技能仍会继续接近目标")
narrow_sk = {"key": "KeyA", "type": "single", "dir": "center",
             "ground": [0, 20, 40, 40], "jump": False,
             "jrect": [0, 20, 120, 40], "cd_ms": 0, "mp_min_pct": 0}
wide_mp_sk = {"key": "KeyB", "type": "single", "dir": "center",
              "ground": [0, 500, 100, 100], "jump": False,
              "jrect": [0, 500, 200, 100], "cd_ms": 0, "mp_min_pct": 25}
b = make(mode="patrol")
b.cfg["skills"] = [narrow_sk, wide_mp_sk]
b._was_fg = True
c = step(b, now=50.0, mp=10.0, m=[{"name": "Stump", "box": [940, 300, 1000, 360],
                                   "conf": 0.9}])
check("低蓝时高蓝技能虽罩住怪，近程技能仍推动人物向右接近",
      "right" in down_keys(c), c)
check("状态是走向目标而不是蓝量等待",
      b.snapshot()[1]["act"] == "走向目标", b.snapshot()[1])

print("[4b2] 所有技能都不可释放时，才在技能框内原地等待")
narrow_mp_sk = dict(narrow_sk, mp_min_pct=25)
b = make(mode="patrol")
b.cfg["skills"] = [narrow_mp_sk, wide_mp_sk]
b._was_fg = True
c = step(b, now=50.0, mp=10.0, m=[{"name": "Stump", "box": [940, 300, 1000, 360],
                                   "conf": 0.9}])
check("没有任何可释放技能时不往右穿过去", "right" not in down_keys(c), c)
check("状态提示蓝量不足", "蓝量不足" in b.snapshot()[1]["act"],
      b.snapshot()[1])

print("[4c] MP 短暂丢失时沿用最近有效值，继续使用高蓝技能")
b = make(mode="patrol")
b.cfg["skills"] = [narrow_sk, wide_mp_sk]
b._was_fg = True
step(b, now=60.0, mp=80.0, m=[])
c = step(b, now=60.2, mp=None, m=[{"name": "Stump", "box": [940, 300, 1000, 360],
                                   "conf": 0.9}])
check("0.2 秒内沿用 80% MP → 高蓝技能正常出手", "KeyB" in down_keys(c), c)
c = step(b, now=61.0, mp=None, m=[{"name": "Stump", "box": [940, 300, 1000, 360],
                                   "conf": 0.9}])
check("超过 0.6 秒后高蓝技能停用，但近程技能仍继续接近",
      "right" in down_keys(c), c)
b = b_walk

print("[5] 进入范围后松开方向键")
c = step(b, m=[{"name": "Stump", "box": [690, 300, 750, 360], "conf": 0.9}])
check("右方向先松开", up_keys(c)[0] == "right", c)
check("然后攻击", ATK in down_keys(c), c)

print("[6] 纵向差距过大（上下层）→ 不把它当目标")
b = make()
c = step(b, m=[{"name": "Stump", "box": [740, 600, 800, 660], "conf": 0.9}])   # dy≈325
check("不攻击上层怪", ATK not in down_keys(c), c)
check("去巡逻/守株待兔", ("巡逻" in b.snapshot()[1]["act"]
      or b.snapshot()[1]["act"] == "守株待兔"), b.snapshot()[1])

print("[6b] 头顶差得不多的怪 → 跳放：跳 → 100ms → 技能键（两侧技能不转身，直接跳）")
b = make()
top_mon = [{"name": "Snail", "box": [690, 130, 750, 190], "conf": 0.8}]   # 怪底 190，离攻击区顶 2.5px
c = step(b, now=100.0, m=top_mon)
check("起跳那一帧只按跳键（不 sleep 卡循环）", down_keys(c) == [JUMP], c)
check("没按方向（两侧技能跳放不转身，老行为）",
      not any(k in ("left", "right") for k in down_keys(c)), c)
check("状态是起跳", b.snapshot()[1]["act"].startswith("起跳"), b.snapshot()[1])
c = step(b, now=100.05, m=top_mon)
check("空中 100ms 未到：不出招也不干别的", down_keys(c) == [], c)
c = step(b, now=100.25, m=top_mon)
check("到点续招按技能键", down_keys(c) == [ATK], c)
check("状态是跳放", b.snapshot()[1]["act"] == f"跳放 {bot.brain.keymap._key_label(ATK)}",
      b.snapshot()[1])
c = step(b, now=100.5, m=top_mon)
check("跳跃冷却内不再跳", (JUMP, True) not in c, c)

print("[6b2] 跳放延迟为正 → 先放技能，再补跳")
b = make()
b.cfg["skills"] = [{**TEST_SKILL, "jump_delay_ms": 150}]
c = step(b, now=200.0, m=top_mon)
check("正数那一帧先按技能键", down_keys(c) == [ATK], c)
check("状态说明还要补跳", "准备补跳" in b.snapshot()[1]["act"], b.snapshot()[1])
c = step(b, now=200.1, m=top_mon)
check("150ms 未到：不补跳", down_keys(c) == [], c)
c = step(b, now=200.2, m=top_mon)
check("到点后补跳", down_keys(c) == [JUMP], c)
check("补跳后跳跃冷却从按键时开始", (now_jump := b._t_jump) == 200.2, now_jump)

print("[6b3] 跳放延迟为负 → 先跳，再放技能（自定义间隔）")
b = make()
b.cfg["skills"] = [{**TEST_SKILL, "jump_delay_ms": -250}]
c = step(b, now=300.0, m=top_mon)
check("负数那一帧先按跳键", down_keys(c) == [JUMP], c)
c = step(b, now=300.15, m=top_mon)
check("250ms 未到：不放技能", down_keys(c) == [], c)
c = step(b, now=300.3, m=top_mon)
check("到点后放技能", down_keys(c) == [ATK], c)

print("[6b4] 跳放延迟为 0 → 同一轮触发技能和跳")
b = make()
b.cfg["skills"] = [{**TEST_SKILL, "jump_delay_ms": 0}]
c = step(b, now=400.0, m=top_mon)
check("技能和跳在同一轮按出", down_keys(c) == [ATK, JUMP], c)
down_at = [i for i, (name, down) in enumerate(c) if down and name in (ATK, JUMP)]
up_at = [i for i, (name, down) in enumerate(c) if not down and name in (ATK, JUMP)]
check("两个键全部按下后才开始松开", max(down_at) < min(up_at), c)
check("没有留下待续连招", b._jcast is None, b._jcast)

print("[6c] 头顶差太多的怪（超出跳跃判定框）→ 根本不进决策，去巡逻")
b = make()
high_mon = [{"name": "Snail", "box": [690, 0, 750, 40], "conf": 0.8}]    # 怪底 40 < 候选带顶 52.5
c = step(b, m=high_mon)
check("不跳不出手", (JUMP, True) not in c and ATK not in down_keys(c), c)
check("状态去巡逻了", ("巡逻" in b.snapshot()[1]["act"]
      or b.snapshot()[1]["act"] == "守株待兔"), b.snapshot()[1])

print("[6d] 正下方下一层的怪 → 当成可接近目标，走过去（可能掉到下一层）")
b = make()
low_mon = [{"name": "Snail", "box": [690, 320, 750, 380], "conf": 0.8}]  # 怪顶 320 > 攻击区底 312.5
c = step(b, m=low_mon)
check("不出手不跳", ATK not in down_keys(c) and (JUMP, True) not in c, c)
check("按方向走过去", "right" in down_keys(c), c)
check("状态是走向下方目标", b.snapshot()[1]["act"] == "走向下方目标", b.snapshot()[1])

print("[7] 血低于 40% → 喝 8")
b = make(mode="fixed")
t = 100.0
c = step(b, now=t, hp=30.0)
check("按 8 且不干别的", down_keys(c)[0] == "pot8"
      and not any(k in down_keys(c) for k in ("ControlLeft", "right")), c)

print("[8] 红药同一格按下后冷却 1 秒")
c = step(b, now=t + 0.95, hp=35.0)
check("同一格不到 1 秒不重复喝", "pot8" not in down_keys(c), c)
c = step(b, now=t + 1.05, hp=35.0)
check("同一格满 1 秒后重新判断并喝药", "pot8" in down_keys(c), c)
check("血药计数按格累加", b.snapshot()[1]["pot_counts"][0] == 2,
      b.snapshot()[1]["pot_counts"])
b.reset_pot_counts()
check("清零后血药计数归零", b.snapshot()[1]["pot_counts"] == [0, 0, 0],
      b.snapshot()[1]["pot_counts"])

b_mp = make(mode="fixed")
b_mp.cfg["mp_chain"] = ["Key9", "", ""]
b_mp.cfg["mp_thresholds"] = [50.0, 0.0, 0.0]
c = step(b_mp, now=300.0, hp=100.0, mp=40.0)
check("蓝药按阈值按下", "Key9" in down_keys(c), c)
check("蓝药计数按格累加", b_mp.snapshot()[1]["mpot_counts"][0] == 1,
      b_mp.snapshot()[1]["mpot_counts"])
b_mp.reset_pot_counts()
check("清零后蓝药计数归零", b_mp.snapshot()[1]["mpot_counts"] == [0, 0, 0],
      b_mp.snapshot()[1]["mpot_counts"])

print("[9] 血量读不到（None）→ 不瞎按")
b = make()
c = step(b, hp=None)
check("没按药", not any(k.startswith("pot") for k in down_keys(c)), c)

print("[10] 拾取默认全程按 Z")
b = make()
c = step(b)
check("按了拾取键", PICK in [n for n, d in c if d], c)
b.cfg["pick"] = False
c = step(b)
check("关掉后不按拾取键", PICK not in [n for n, d in c if d], c)

print("[11] 失焦 → 立刻松开按住的键，且不发任何按键")
b = make()
step(b, m=[{"name": "Stump", "box": [940, 300, 1000, 360], "conf": 0.9}])   # 先按住 right
c = step(b, fg=False, m=[{"name": "Stump", "box": [940, 300, 1000, 360], "conf": 0.9}])
check("松开了 right", ("right", False) in c, c)
check("没有新的按下", down_keys(c) == [], c)
check("状态提示不在前台", b.snapshot()[1]["act"] == "游戏不在前台", b.snapshot()[1])

print("[12] 没识别到人物 → 松键、不乱按")
b = make()
c = step(b, char=None)
check("不按方向/攻击", not any(k in ("left", "right", ATK) for k in down_keys(c)), c)
check("状态是找不到人物", b.snapshot()[1]["act"] == "找不到人物", b.snapshot()[1])

print("[13] 三种挂机模式：定点站桩、范围内找怪、全图巡逻")
b = make(mode="fixed")
c = step(b)
check("定点：无怪时不发方向键", down_keys(c) == [], c)
check("定点：状态是定点守候", "定点守候" in b.snapshot()[1]["act"], b.snapshot()[1])
b.cfg["skills"] = [dict(TEST_SKILL, dir="center")]
b._face = 1
b._was_fg = True
c = step(b, m=[{"name": "Stump", "box": [690, 300, 750, 360], "conf": 0.9}])
check("定点：攻击范围内的怪照常出手", ATK in down_keys(c), c)
b_side = make(mode="fixed")
b_side.cfg["skills"] = [dict(TEST_SKILL, dir="front")]
b_side._face = 1
b_side._was_fg = True
t_side = time.time()
c = step(b_side, now=t_side,
         m=[{"name": "Behind", "box": [560, 300, 620, 360], "conf": 0.9}])
check("定点：怪在反方向时跳起后转身并跳放、不在地面追走",
      (JUMP, True) in c and ("left", True) in c
      and ATK in down_keys(c) and "right" not in down_keys(c), c)
c = step(b_side, now=t_side + 0.2,
         m=[{"name": "Behind", "box": [560, 300, 620, 360], "conf": 0.9}])
check("定点：转身后攻击反方向的怪",
      b_side._face == -1 and ATK in down_keys(c), (b_side._face, c))
c = step(b, m=[{"name": "Stump", "box": [1100, 300, 1160, 360], "conf": 0.9}])
check("定点：范围外的怪不会带着人物追过去", not any(k in down_keys(c) for k in ("left", "right")), c)
check("定点：范围外目标有明确状态", "定点模式" in b.snapshot()[1]["act"], b.snapshot()[1])

b2 = make(mode="area")
b2.cfg["mm_zone"] = [0.2, 0.0, 0.8, 1.0]
b2._patrol_dir = 1
c = step(b2, dot=[0.5, 0.5])
check("范围：有黄点时在范围内按住一个方向找怪", b2._held in (-1, 1) and down_keys(c) in (["left"], ["right"]), c)
d = b2._held
for _ in range(3):
    step(b2, dot=[0.5, 0.5])
check("范围：方向持续到撞墙才翻", b2._held == d, (d, b2._held))
c = step(b2, dot=None)
check("范围：黄点丢失后停住等定位", b2._held == 0 and ("right", False) in c, (b2._held, c))
check("范围：黄点丢失状态明确", "黄点丢失" in b2.snapshot()[1]["act"], b2.snapshot()[1])

b3 = make(mode="area")
c = step(b3, dot=[0.5, 0.5])
check("范围：没圈范围时不移动", not any(k in down_keys(c) for k in ("left", "right")), c)
check("范围：提示先圈范围", "请先圈定活动范围" in b3.snapshot()[1]["act"], b3.snapshot()[1])

print("[14] 配置钳位")
cfg = bot.clamp_cfg({"hp_pct": 300, "pot_sec": 0,
                     "pot_key": "zzz", "pick": 0})
check("hp_pct 钳到 95", cfg["hp_pct"] == 95.0, cfg)
check("pot_sec 钳到 0.5", cfg["pot_sec"] == 0.5, cfg)
check("非法药键退回默认", cfg["pot_key"] == "pot8", cfg)
check("pick 转布尔", cfg["pick"] is False, cfg)
check("挂机模式非法值退回默认范围", bot.clamp_cfg({"bot_mode": "walk"})["bot_mode"] == "area")
old_patrol = bot.clamp_cfg({"patrol": True})
check("旧巡逻开关迁移成范围巡逻", old_patrol["bot_mode"] == "area")
check("旧巡逻默认整张地图范围", old_patrol["mm_zone"] == [0.0, 0.0, 1.0, 1.0])
check("旧保存范围迁移成范围模式",
      bot.clamp_cfg({"patrol": False, "mm_zone": [0.2, 0, 0.8, 1]})["bot_mode"] == "area")
check("旧无范围配置迁移成定点模式",
      bot.clamp_cfg({"patrol": False, "mm_zone": []})["bot_mode"] == "fixed")

sc = bot.clamp_cfg({"skills": [{"key": "Nope", "type": "zzz",
                                "ground": [9999, -5, "x", 60],
                                "jump": 1, "jrect": [1, 2]}]})["skills"][0]
check("非法技能键清空", sc["key"] == "", sc)
check("非法类型退回 aoe", sc["type"] == "aoe", sc)
check("ground 逐项钳位（坏值退默认，center 再收成左右相等）",
      sc["ground"] == [600.0, 600.0, 21.0, 60.0], sc["ground"])
check("jrect 不是 4 个数退回默认",
      sc["jrect"] == bot.norm_skill_rect(bot.DEFAULTS["skills"][0]["jrect"],
                                         "center"), sc["jrect"])
check("旧配置缺少跳放延迟时补 -100ms",
      sc["jump_delay_ms"] == -100, sc["jump_delay_ms"])
jd_cfg = bot.clamp_cfg({"skills": [{"jump_delay_ms": -5000},
                                   {"jump_delay_ms": 5000},
                                   {"jump_delay_ms": 0}]})["skills"]
check("跳放延迟正负都保留并钳到 ±3000ms",
      [s["jump_delay_ms"] for s in jd_cfg] == [-3000, 3000, 0], jd_cfg)
check("技能数量不设上限且保留顺序",
      len(bot.clamp_cfg({"skills": [{"key": "KeyA"}] * 20})["skills"]) == 20)
check("旧配置（atk_key+距离/高度）自动换成第一个技能",
      bot.clamp_cfg({"atk_key": "KeyX", "range_px": 80, "range_h": 100,
                     "jump_reach": 120})["skills"] ==
      [{"key": "KeyX", "type": "aoe", "dir": "center", "ground": [80.0, 80.0, 50.0, 50.0],
        "jump": True, "jump_delay_ms": -100, "jrect": [80.0, 80.0, 170.0, 50.0],
        "cd_ms": 0, "enabled": True, "single_slow": False, "single_slow_ms": 600,
        "mp_min_pct": 0}])
check("旧配置 range_side=front 带进 dir",
      bot.clamp_cfg({"atk_key": "KeyX", "range_side": "front"})["skills"][0]["dir"] == "front")
check("乱写的 dir 退回 center",
      bot.clamp_cfg({"skills": [{"key": "KeyA", "dir": "up"}]})["skills"][0]["dir"] == "center")
check("旧值 left/right 迁移成 front（没有固定单边的技能）",
      bot.clamp_cfg({"skills": [{"key": "KeyA", "dir": "left"},
                                {"key": "KeyB", "dir": "right"}]})["skills"]
      == [{"key": "KeyA", "type": "aoe", "dir": "front",
           "ground": [0.0, 100.0, 21.0, 21.0], "jump": False, "jump_delay_ms": -100,
           "jrect": [0.0, 100.0, 200.0, 60.0], "cd_ms": 0, "enabled": True,
           "single_slow": False, "single_slow_ms": 600, "mp_min_pct": 0},
          {"key": "KeyB", "type": "aoe", "dir": "front",
           "ground": [0.0, 100.0, 21.0, 21.0], "jump": False, "jump_delay_ms": -100,
           "jrect": [0.0, 100.0, 200.0, 60.0], "cd_ms": 0, "enabled": True,
           "single_slow": False, "single_slow_ms": 600, "mp_min_pct": 0}])


def _dir_of(ground, d):
    return bot.clamp_cfg({"skills": [{"key": "KeyA", "dir": d, "ground": ground}]})["skills"][0]


check("旧 both + 左右相等 → 归类成 center（就是「以人物为中心」）",
      _dir_of([150, 150, 60, 60], "both")["dir"] == "center")
check("旧 both + 左右不等（左0 右140）→ 归类成 front（只打身前那半边）",
      _dir_of([0, 140, 55, 31], "both") ==
      {"key": "KeyA", "type": "aoe", "dir": "front", "ground": [0.0, 140.0, 55.0, 31.0],
       "jump": False, "jump_delay_ms": -100, "jrect": [0.0, 100.0, 200.0, 60.0],
       "cd_ms": 0, "enabled": True, "single_slow": False, "single_slow_ms": 600,
       "mp_min_pct": 0})
check("center 存成规范形态：左右相等（取大的一边）",
      _dir_of([20, 200, 55, 31], "center")["ground"] == [200.0, 200.0, 55.0, 31.0])
check("front 存成规范形态：左恒为 0",
      _dir_of([30, 200, 55, 31], "front")["ground"] == [0.0, 200.0, 55.0, 31.0])
check("技能列表允许清空（= 不攻击，只喝药拾取）",
      bot.clamp_cfg({"skills": []})["skills"] == [])

print("[15] 失焦只在第一轮松键，之后不再重复发抬起")
b = make()
step(b, m=[{"name": "Stump", "box": [940, 300, 1000, 360], "conf": 0.9}])   # 按住 right
c1 = step(b, fg=False)
c2 = step(b, fg=False)
check("第一轮松开 right", ("right", False) in c1, c1)
check("第二轮一个事件都没有（不会每隔 20ms 空发抬起，按住 Ctrl 打字不会被打断）",
      c2 == [], c2)

print("[16] 本来就没按键时失焦也不发任何抬起")
b = make()
c = step(b, fg=False)
check("没有抬起事件", c == [], c)

print("[17] skill_rects：偏移矩形以人物身体中心为原点（默认技能 = 老攻击区域）")
g, j = bot.skill_rects(TEST_SKILL, CHAR)
check("地面框：中心 ± 左右100 / 上下60（和老 range_px=100 × range_h=120 一致）",
      g == [530.0, 192.5, 730.0, 312.5], g)
check("跳放框：上边扩到 200（= 老上下60 + jump_reach 140）",
      j == [530.0, 52.5, 730.0, 312.5], j)
g2, j2 = bot.skill_rects({"key": "KeyA", "type": "single", "dir": "center",
                          "ground": [180, 180, 60, 60],
                          "jump": False, "jrect": [0, 0, 0, 0]}, CHAR)
check("以人物为中心：框两侧对称（宽 = 左+右 = 360）",
      g2 == [450.0, 192.5, 810.0, 312.5], g2)
check("跳放关了就没有第二个框", j2 is None, j2)
g3, _ = bot.skill_rects({"key": "KeyA", "type": "single", "dir": "front",
                         "ground": [180, 180, 60, 60],
                         "jump": False, "jrect": [0, 0, 0, 0]}, CHAR)
check("正前方：只从人物身体中心往前伸 180，身后那块不算",
      g3 == [630.0, 192.5, 810.0, 312.5], g3)

print("[17b] 正前方：框随朝向整体镜像（左恒为 0，不许塌成窄条）")
ASYM = {"key": "KeyA", "type": "single", "dir": "front",
        "ground": [30, 170, 60, 60], "jump": False, "jrect": [0, 0, 0, 0]}
ga, _ = bot.skill_rects(ASYM, CHAR, 1)
check("朝右：从人物中心往右 170（存的左30 被收成左0）",
      ga == [630.0, 192.5, 800.0, 312.5], ga)
gb, _ = bot.skill_rects(ASYM, CHAR, -1)
check("朝左：整体镜像到左边 170（不是砍成 30px 窄条）",
      gb == [460.0, 192.5, 630.0, 312.5], gb)
gc, _ = bot.skill_rects(ASYM, CHAR, 0)
check("朝向还没读到 → 按朝右画，不再偷偷对称展开",
      gc == [630.0, 192.5, 800.0, 312.5], gc)
_, gj = bot.skill_rects({**ASYM, "jump": True, "jrect": [20, 260, 100, 60]}, CHAR, -1)
check("跳放框同样镜像", gj == [370.0, 152.5, 630.0, 312.5], gj)

print("[17c] 方向=正前方也不许僵住：框一样跟着朝向翻（用户实测「朝左框不动」）")
BOTH_ASYM = {"key": "KeyX", "type": "single", "dir": "front",
             "ground": [0, 140, 55, 31], "jump": True, "jrect": [0, 153, 103, 42]}
br_, _ = bot.skill_rects(BOTH_ASYM, CHAR, 1)
check("朝右：只往右边伸 140（左0 右140，原样）",
      br_ == [630.0, 197.5, 770.0, 283.5], br_)
bl_, _ = bot.skill_rects(BOTH_ASYM, CHAR, -1)
check("朝左：整体镜像，只往左边伸 140（以前这里是死的，框永远在右边）",
      bl_ == [490.0, 197.5, 630.0, 283.5], bl_)
bu_, bju = bot.skill_rects(BOTH_ASYM, CHAR, 0)
check("朝向未知：照原样（按朝右画，不当成两边都够）",
      bu_ == [630.0, 197.5, 770.0, 283.5], bu_)
check("跳放框同理（这一帧朝向未知，也按朝右）",
      bju == [630.0, 149.5, 783.0, 294.5], bju)
bs_, _ = bot.skill_rects({**BOTH_ASYM, "dir": "center", "ground": [120, 120, 55, 31]}, CHAR, -1)
check("左右对称的框镜像前后完全一样（翻不翻看不出来，也没副作用）",
      bs_ == [510.0, 197.5, 750.0, 283.5], bs_)

print("[17d] 方向=左右 + 单边框：判定框跟着朝向走（画到哪就打到哪）")
MONR = [{"name": "Snail", "box": [700, 240, 760, 280], "conf": 0.8}]   # 右边
MONL = [{"name": "Snail", "box": [500, 240, 560, 280], "conf": 0.8}]   # 左边
def bot_facing(face):
    """造一个「已经站稳、朝向已知、刚对正过」的 bot。

    第一轮会重置朝向，先暖一轮；再把 t_turn 摆到 t_atk 之后（calibrated），
    免掉正前方技能「每刀前重新对正」那一下转身——那个行为 [19] 单独测。
    """
    b = make()
    b.cfg["skills"] = [BOTH_ASYM]
    step(b, now=4000.0, m=[])          # 暖一轮：吃掉「刚拿回焦点」的朝向复位
    b._face = face
    b._t_turn, b._t_atk = 4000.0, 3999.0
    return b


c = step(bot_facing(1), now=5000.0, m=MONR)
check("朝右：右边那只在框里 → 直接出手（正面技能框在右，不用再转身）",
      down_keys(c) == ["KeyX"], c)
c = step(bot_facing(1), now=5000.0, m=MONL)
check("朝右：左边那只在框外 → 不打它，先朝它走", "KeyX" not in down_keys(c), c)
c = step(bot_facing(-1), now=5000.0, m=MONL)
check("朝左：框镜到左边 → 左边那只出手", "KeyX" in down_keys(c), c)
c = step(bot_facing(-1), now=5000.0, m=MONR)
check("朝左：右边那只反而够不着了（框在哪边就打哪边）",
      "KeyX" not in down_keys(c), c)

FWD_SK = {"key": "KeyA", "type": "single", "dir": "front",
          "ground": [0, 180, 60, 60], "jump": False, "jrect": [0, 180, 200, 60]}
right_mon = [{"name": "Snail", "box": [690, 300, 750, 360], "conf": 0.8}]
print("[18] 正前方：框跟着朝向走，回头够得到就先转身打")
b = bot_facing(-1)                       # 已经站稳、面朝左
b.cfg["skills"] = [FWD_SK]
c = step(b, now=5000.0, m=left_mon)
check("面朝左 + 怪在左边 → 直接出 KeyA", down_keys(c) == ["KeyA"], c)
c = step(b, now=6000.0, m=right_mon)
check("面朝左 + 怪在背后但技能长度够 → 先转身回头",
      "KeyA" not in down_keys(c) and "right" in down_keys(c), c)
check("状态是转身朝目标", b.snapshot()[1]["act"] == "转身朝目标", b.snapshot()[1])
settle(b)
c = step(b, now=6000.3, m=right_mon)
check("转身后回头打背后那只", "KeyA" in down_keys(c), c)

print("[19] 正前方每刀前重新对正（记忆说朝对了也要再点一次）")
b = bot_facing(-1)
b.cfg["skills"] = [FWD_SK]
t = 5000.0
c = step(b, now=t, m=left_mon)
check("先出技能", down_keys(c) == ["KeyA"], c)
c = step(b, now=t + 0.1, m=left_mon)          # 150ms 防抖底线内 = 冷却中
check("冷却中不重复转身", down_keys(c) == [], c)
c = step(b, now=t + 0.4, m=left_mon)          # 底线过了
check("冷却好了先重新对正", down_keys(c) == ["left"], c)
c = step(b, now=t + 0.55, m=left_mon)
check("对正之后才出技能", down_keys(c) == ["KeyA"], c)

print("[20] 正前方 + 头顶的怪：没对正先转身，对正了才跳放")
b = bot_facing(-1)
b.cfg["skills"] = [{**FWD_SK, "jump": True}]
top_left = [{"name": "Snail", "box": [540, 130, 600, 190], "conf": 0.8}]
b._t_atk = 5000.0                    # 刚出过手 = 记忆里的朝向没被确认过
c = step(b, now=5000.0, m=top_left)
check("先转身对正（别跳起来打反方向）", down_keys(c) == ["left"], c)
c = step(b, now=5000.02, m=top_left)
check("转身后先等朝向生效，不立刻起跳", JUMP not in down_keys(c), c)
settle(b)
b._t_atk = 0.0                       # 已经对正过
c = step(b, now=5000.3, m=top_left)
check("对正后起跳", down_keys(c) == [JUMP], c)
c = step(b, now=5000.5, m=top_left)
check("空中到点续招技能键", down_keys(c) == ["KeyA"], c)

print("[20b] 定点正前方技能：跳起后 100ms 再点方向，不在地面转身")
b = make(mode="fixed")
b.cfg["skills"] = [{**FWD_SK, "jump": True}]
b._t_atk = 4998.0                    # 冷却已好，但朝向未校准
c = step(b, now=5000.0, m=top_left)
keys = down_keys(c)
check("定点跳放：先跳、空中点方向、再接技能", keys == [JUMP, "left", "KeyA"], c)
check("定点空中转向后朝向已校准", b._face == -1, b._face)
c = step(b, now=5000.02, m=top_left)
keys = down_keys(c)
check("校准后不重复转向或重复跳放", not keys, c)

b = make(mode="fixed")
b.cfg["skills"] = [FWD_SK]           # 站放也要用空中转向
b._t_atk = 4998.0
c = step(b, now=5000.0, m=MONL)
keys = down_keys(c)
check("定点站放：也是跳起后点方向，不在地面挪位置", keys == [JUMP, "left"], c)

print("[21] 技能按列表排列顺序使用，类型只是标记")
b = make()
b.cfg["skills"] = [
    {"key": "KeyS", "type": "single", "ground": [200, 200, 60, 60],
     "jump": False, "jrect": [200, 200, 120, 60]},
    {"key": "KeyD", "type": "aoe", "ground": [200, 200, 60, 60],
     "jump": False, "jrect": [200, 200, 120, 60]},
]
two = [{"name": "A", "box": [690, 300, 750, 360], "conf": 0.9},
       {"name": "B", "box": [520, 300, 580, 360], "conf": 0.9}]
c = step(b, m=two)
settle(b)
c = step(b, m=two)
check("两只怪 → 用列表第一个 KeyS", down_keys(c) == ["KeyS"], c)
one = [two[0]]
c = step(b, m=one)
check("目标换到另一边 → 先转身（face=-1 → 右）", down_keys(c) == ["right"], c)
settle(b)
b._t_atk -= 1.0                     # 拨开冷却
c = step(b, m=one)
check("单只怪 → 单体 KeyS", down_keys(c) == ["KeyS"], c)

print("[21b] 同类型按列表顺序：第一个群攻先用")
b = make()
b.cfg["skills"] = [
    {"key": "KeyQ", "type": "aoe", "ground": [200, 200, 60, 60],
     "jump": False, "jrect": [200, 200, 120, 60]},
    {"key": "KeyD", "type": "aoe", "ground": [200, 200, 60, 60],
     "jump": False, "jrect": [200, 200, 120, 60]},
]
c = step(b, m=one)
settle(b)
c = step(b, m=one)
check("排在前面的 KeyQ 先用", down_keys(c) == ["KeyQ"], c)

print("[21c] 前面的技能罩不到、后面的罩得到 → 用后面的（按排列顺序顺延）")
b = make()
b.cfg["skills"] = [
    {"key": "KeyQ", "type": "aoe", "ground": [0, 40, 60, 60],        # 只盖右边 40px
     "jump": False, "jrect": [0, 40, 120, 60]},
    {"key": "KeyD", "type": "aoe", "ground": [200, 200, 60, 60],
     "jump": False, "jrect": [200, 200, 120, 60]},
]
far_left = [{"name": "C", "box": [460, 300, 520, 360], "conf": 0.9}]   # 中心 490，dx=-140
c = step(b, m=far_left)
settle(b)
c = step(b, m=far_left)
check("第一个技能够不着 → 用第二个 KeyD", down_keys(c) == ["KeyD"], c)

print("[21d] 站放优先：跳放框里有更多怪，也先站着打（两个框重叠时同理）")
b = make()
b.cfg["skills"] = [
    # 能站放：地面框盖住身边这只；它的跳放框也盖着头顶那两只（两框重叠）
    {"key": "KeyS", "type": "single", "ground": [200, 200, 60, 60],
     "jump": True, "jrect": [400, 400, 320, 60]},
    # 只能跳放：地面框罩不到任何东西
    {"key": "KeyD", "type": "aoe", "ground": [0, 0, 40, 40],
     "jump": True, "jrect": [400, 400, 320, 60]},
]
near = [{"name": "N", "box": [690, 300, 750, 360], "conf": 0.9}]
top = [{"name": "T1", "box": [560, 120, 620, 180], "conf": 0.9},
       {"name": "T2", "box": [660, 120, 720, 180], "conf": 0.9}]
step(b, m=near + top)
settle(b)
c = step(b, m=near + top)
check("有站放机会 → 站着放 KeyS，不起跳", down_keys(c) == ["KeyS"], c)
check("状态写的是放技能，不是跳放",
      b.snapshot()[1]["act"] == f"放技能 {bot.brain.keymap._key_label('KeyS')}", b.snapshot()[1])

print("[21e] 一个技能都站放不了 → 这才轮到跳放")
b = make()
b.cfg["skills"] = [
    {"key": "KeyS", "type": "single", "ground": [0, 0, 40, 40],
     "jump": False, "jrect": [0, 0, 0, 0]},
    {"key": "KeyD", "type": "aoe", "ground": [0, 0, 40, 40],
     "jump": True, "jrect": [400, 400, 320, 60]},
]
c = step(b, now=100.0, m=top)
check("所有地面框都空 → 起跳（KeyD 走空中段）", down_keys(c) == [JUMP], c)
c = step(b, now=100.2, m=top)
check("到点空中放 KeyD", down_keys(c) == ["KeyD"], c)

print("[21d] 技能没录按键 → 跳过，不算候选")
b = make()
b.cfg["skills"] = [
    {"key": "", "type": "aoe", "ground": [500, 500, 200, 200],
     "jump": False, "jrect": [500, 500, 300, 200]},
    {"key": "KeyD", "type": "aoe", "ground": [200, 200, 60, 60],
     "jump": False, "jrect": [200, 200, 120, 60]},
]
c = step(b, m=one)
settle(b)
c = step(b, m=one)
check("没键的技能被跳过，用 KeyD", down_keys(c) == ["KeyD"], c)

print("[21f] 技能自己的 CD：单体没转好 → 群攻补位；全在 CD → 等CD 不空转")
b = make()
b.cfg["skills"] = [
    {"key": "KeyS", "type": "single", "ground": [200, 200, 60, 60],
     "jump": False, "jrect": [200, 200, 120, 60], "cd_ms": 2000},
    {"key": "KeyD", "type": "aoe", "ground": [200, 200, 60, 60],
     "jump": False, "jrect": [200, 200, 120, 60], "cd_ms": 1000},
]
step(b, now=100.0, m=one)                 # 第一帧转身
c = step(b, now=100.2, m=one)             # 转完 → 单体先出手
check("单体转好 → 先用 KeyS", down_keys(c) == ["KeyS"], c)
c = step(b, now=100.8, m=one)             # KeyS 在 CD（到 102.2）→ KeyD 补位
check("单体在 CD → 群攻 KeyD 补位", down_keys(c) == ["KeyD"], c)
check("状态是放技能 KeyD",
      b.snapshot()[1]["act"] == f"放技能 {bot.brain.keymap._key_label('KeyD')}", b.snapshot()[1])
c = step(b, now=101.5, m=one)             # KeyS 到 102.2 / KeyD 到 101.8，全在 CD
check("全在 CD → 不出技能", down_keys(c) == [], c)
check("状态报等CD", b.snapshot()[1]["act"].startswith("等CD"), b.snapshot()[1]["act"])
c = step(b, now=102.3, m=one)             # KeyS 转好 → 回到单体
check("CD 转好 → 回到 KeyS", down_keys(c) == ["KeyS"], c)

print("[21g] 跳放也吃技能 CD：CD 里不重复起跳")
b = make()
b.cfg["skills"] = [
    {"key": "KeyS", "type": "single", "ground": [0, 0, 40, 40],
     "jump": False, "jrect": [0, 0, 0, 0], "cd_ms": 0},
    {"key": "KeyD", "type": "aoe", "ground": [0, 0, 40, 40],
     "jump": True, "jrect": [400, 400, 320, 60], "cd_ms": 5000},
]
c = step(b, now=100.0, m=top)
check("第一次正常起跳", down_keys(c) == [JUMP], c)
c = step(b, now=100.2, m=top)              # 空中到点 → 续招
check("到点续招 KeyD", down_keys(c) == ["KeyD"], c)
c = step(b, now=101.2, m=top)              # 跳跃冷却过了，但 KeyD 的 CD 没到
check("技能 CD 里不起跳", down_keys(c) == [], c)
check("状态报等CD", b.snapshot()[1]["act"].startswith("等CD"), b.snapshot()[1]["act"])

print("[21h] cd_ms 落库钳位：非法退 0、越界压 30000")
cdcfg = bot.clamp_cfg({"skills": [
    {"key": "KeyA", "cd_ms": "abc"},
    {"key": "KeyB", "cd_ms": 99999},
]})
check("非法字符串 → 0", cdcfg["skills"][0]["cd_ms"] == 0, cdcfg["skills"][0])
check("超过 30000 压到 30000", cdcfg["skills"][1]["cd_ms"] == 30000,
      cdcfg["skills"][1])
oldcfg = bot.clamp_cfg({"skills": [{"key": "KeyA"}]})
check("老配置没写 cd_ms → 补 0（行为不变）", oldcfg["skills"][0]["cd_ms"] == 0,
      oldcfg["skills"][0])

print("[22] 红药每格独立冷却：高血档刚喝过，低血档仍能紧急升级")
pot_presses = lambda c: [n for n, d in c if d and (n.startswith("pot") or n in ("KeyA", "KeyS", "KeyD"))]
b = make(hp=65.0)
b.cfg["pot_chain"] = ["KeyA", "", "KeyD"]
b.cfg["pot_thresholds"] = [30.0, 0.0, 70.0]
t = 100.0
c = step(b, now=t, hp=65.0)
check("65%：按第三格 KeyD", pot_presses(c) == ["KeyD"], pot_presses(c))
c = step(b, now=t + 0.05, hp=25.0)
check("KeyD 冷却中，25% 仍立刻按第一格 KeyA", pot_presses(c) == ["KeyA"], pot_presses(c))
c = step(b, now=t + 0.95, hp=25.0)
check("两格各自冷却中，不重复喝", pot_presses(c) == [], pot_presses(c))
c = step(b, now=t + 1.05, hp=25.0)
check("第一格满 1 秒后从第一格重新判断并喝 KeyA", pot_presses(c) == ["KeyA"], pot_presses(c))

print("[22b] 第一格冷却时不会继续把后面满足阈值的药连喝一遍")
b1 = make(hp=25.0)
b1.cfg["pot_chain"] = ["KeyA", "KeyS", "KeyD"]
b1.cfg["pot_thresholds"] = [30.0, 50.0, 70.0]
t1 = 150.0
c = step(b1, now=t1, hp=25.0)
check("低血先按第一格 KeyA", pot_presses(c) == ["KeyA"], pot_presses(c))
c = step(b1, now=t1 + 0.2, hp=25.0)
check("第一格冷却中，不继续按第二格 KeyS", pot_presses(c) == [], pot_presses(c))
c = step(b1, now=t1 + 0.8, hp=20.0)
check("第一格仍冷却，不继续按第二、三格", pot_presses(c) == [], pot_presses(c))
c = step(b1, now=t1 + 1.05, hp=20.0)
check("第一格冷却结束后回到第一格", pot_presses(c) == ["KeyA"], pot_presses(c))

print("[23] 同一档内血量回升也继续按，不再要求「涨回来才算生效」")
b2 = make(hp=40.0)
b2.cfg["pot_chain"] = ["KeyA", "KeyS", ""]
b2.cfg["pot_thresholds"] = [30.0, 50.0, 0.0]
t2 = 200.0
step(b2, now=t2, hp=40.0)
c = step(b2, now=t2 + 0.95, hp=42.0)
check("1 秒冷却内不重复按 KeyS", pot_presses(c) == [], pot_presses(c))
c = step(b2, now=t2 + 1.05, hp=42.0)
check("冷却结束且还在 50% 档内 → 再按 KeyS", pot_presses(c) == ["KeyS"], pot_presses(c))

print("[24] 备用药水键的配置清洗")
check("只收认识的键", bot.clamp_cfg({"pot_chain": ["KeyA", "BadKey", "F5"]})["pot_chain"]
      == ["KeyA", "", "F5"],
      bot.clamp_cfg({"pot_chain": ["KeyA", "BadKey", "F5"]})["pot_chain"])
check("超过 3 格截断", len(bot.clamp_cfg({"pot_chain": ["KeyA"] * 9})["pot_chain"]) == 3)
check("默认全空", bot.DEFAULTS["pot_chain"] == ["", "", ""])
check("蓝药链同样清洗", bot.clamp_cfg({"mp_chain": ["KeyZ", "BadKey"]})["mp_chain"]
      == ["KeyZ", "", ""],
      bot.clamp_cfg({"mp_chain": ["KeyZ", "BadKey"]})["mp_chain"])
check("界面药水链是完整顺序，不再拼旧主键",
      b._pot_chain({"pot_key": "pot8", "pot_chain": ["Digit5", "Digit6", "Digit7"]})
      == ["Digit5", "Digit6", "Digit7"])
check("老配置没有药水链才退回 pot_key",
      b._pot_chain({"pot_key": "pot9", "pot_chain": ["", "", ""]}) == ["pot9"])
check("蓝药链同理",
      [e[1] for e in b._mp_entries({"mp_key": "pot9", "mp_chain":
                                    ["Digit9", "Digit0", "Minus"],
                                    "mp_pct": 30.0, "mp_thresholds": []})]
      == ["Digit9", "Digit0", "Minus"])

print("[24b] 红药每格独立血线：最低血量的药放第一格")
b4 = make(hp=65.0)
b4.cfg["pot_chain"] = ["KeyA", "KeyS", "KeyD"]
b4.cfg["pot_thresholds"] = [30.0, 50.0, 70.0]
t4 = 500.0
c = step(b4, now=t4, hp=65.0)
check("65%：前两格跳过 → 按 70% 档 KeyD", pot_presses(c) == ["KeyD"], pot_presses(c))
c = step(b4, now=t4 + 2.2, hp=45.0)
check("45%：第一格跳过 → 按 50% 档 KeyS", pot_presses(c) == ["KeyS"], pot_presses(c))
c = step(b4, now=t4 + 4.4, hp=25.0)
check("25%：第一格命中 → 按最强档 KeyA", pot_presses(c) == ["KeyA"], pot_presses(c))
c = step(b4, now=t4 + 6.6, hp=80.0)
check("80%：三格全跳过", pot_presses(c) == [], pot_presses(c))

print("[24c] 完全按格位顺序判断，不按阈值大小重新排序")
b5 = make(hp=45.0)
b5.cfg["pot_chain"] = ["KeyA", "KeyS", "KeyD"]
b5.cfg["pot_thresholds"] = [60.0, 40.0, 50.0]
c = step(b5, now=700.0, hp=45.0)
check("第一格阈值先到就按 KeyA", pot_presses(c) == ["KeyA"], pot_presses(c))

b6 = make(hp=80.0)
b6.cfg["pot_chain"] = ["", "KeyS", ""]
b6.cfg["pot_thresholds"] = [95.0, 85.0, 0.0]
c = step(b6, now=800.0, hp=80.0)
check("空键那格即使填了阈值也跳过", pot_presses(c) == ["KeyS"], pot_presses(c))

check("pot_thresholds 按 3 格补齐/裁剪/钳位",
      bot.clamp_cfg({"pot_thresholds": [70, 50, -3, 120, 9]})["pot_thresholds"]
      == [70.0, 50.0, 0.0],
      bot.clamp_cfg({"pot_thresholds": [70, 50, -3, 120, 9]})["pot_thresholds"])
check("非法阈值全部归零",
      bot.clamp_cfg({"pot_thresholds": ["x", None, ""]})["pot_thresholds"]
       == [0.0, 0.0, 0.0])
check("老配置没写阈值时继承原血线",
      bot.clamp_cfg({"hp_pct": 35})["pot_thresholds"] == [35.0] * 3,
      bot.clamp_cfg({"hp_pct": 35})["pot_thresholds"])

print("[25] 蓝药每格独立蓝线：和红药同规则")
mp_presses = lambda c: [n for n, d in c if d and (n.startswith("pot") or n in ("KeyM", "KeyN", "KeyD"))]
b3 = make(hp=50.0, mp=65.0)
b3.cfg["mp_chain"] = ["KeyM", "KeyN", "KeyD"]
b3.cfg["mp_thresholds"] = [30.0, 50.0, 70.0]
t3 = 300.0
c = step(b3, now=t3, hp=50.0, mp=65.0)
check("65%：前两格跳过 → 按 70% 档 KeyD", mp_presses(c) == ["KeyD"], mp_presses(c))
c = step(b3, now=t3 + 2.2, hp=50.0, mp=45.0)
check("45%：第一格跳过 → 按 50% 档 KeyN", mp_presses(c) == ["KeyN"], mp_presses(c))
c = step(b3, now=t3 + 4.4, hp=50.0, mp=25.0)
check("25%：第一格命中 → 按最强档 KeyM", mp_presses(c) == ["KeyM"], mp_presses(c))
c = step(b3, now=t3 + 6.6, hp=50.0, mp=80.0)
check("80%：三格全跳过", mp_presses(c) == [], mp_presses(c))

print("[25b] 蓝药按顺序判断、空格跳过、每格独立冷却")
b7 = make(hp=50.0, mp=45.0)
b7.cfg["mp_chain"] = ["", "KeyN", "KeyD"]
b7.cfg["mp_thresholds"] = [95.0, 50.0, 40.0]
c = step(b7, now=700.0, hp=50.0, mp=45.0)
check("第一格没按键 → 跳到第二格 KeyN", mp_presses(c) == ["KeyN"], mp_presses(c))

b8 = make(hp=50.0, mp=45.0)
b8.cfg["mp_chain"] = ["KeyM", "KeyN", ""]
b8.cfg["mp_thresholds"] = [60.0, 40.0, 0.0]
c = step(b8, now=800.0, hp=50.0, mp=45.0)
check("不按阈值大小重排：第一格先命中就按 KeyM", mp_presses(c) == ["KeyM"], mp_presses(c))

b9 = make(hp=50.0, mp=25.0)
b9.cfg["mp_chain"] = ["KeyM", "KeyN", ""]
b9.cfg["mp_thresholds"] = [30.0, 50.0, 0.0]
t9 = 900.0
step(b9, now=t9, hp=50.0, mp=25.0)
c = step(b9, now=t9 + 0.5, hp=50.0, mp=25.0)
check("第一格 1 秒冷却内不连按", mp_presses(c) == [], mp_presses(c))
c = step(b9, now=t9 + 1.05, hp=50.0, mp=25.0)
check("冷却结束仍低蓝 → 再按 KeyM", mp_presses(c) == ["KeyM"], mp_presses(c))
c = step(b9, now=t9 + 2.1, hp=50.0, mp=45.0)
check("第一格跳过 → 命中第二格 KeyN", mp_presses(c) == ["KeyN"], mp_presses(c))

check("mp_thresholds 按 3 格补齐/裁剪/钳位",
      bot.clamp_cfg({"mp_thresholds": [70, 50, -3, 120, 9]})["mp_thresholds"]
      == [70.0, 50.0, 0.0],
      bot.clamp_cfg({"mp_thresholds": [70, 50, -3, 120, 9]})["mp_thresholds"])
check("非法蓝药阈值全部归零",
      bot.clamp_cfg({"mp_thresholds": ["x", None, ""]})["mp_thresholds"]
       == [0.0, 0.0, 0.0])
check("老配置没写阈值时继承原蓝线",
      bot.clamp_cfg({"mp_pct": 35})["mp_thresholds"] == [35.0] * 3,
      bot.clamp_cfg({"mp_pct": 35})["mp_thresholds"])

print("[26] 朝向跟观察到的位移走（手动走两步，框也要跟着翻）")
b = make(mode="fixed")               # 定点无怪：bot 自己一个键都不发
step(b, now=100.0, m=[])
check("静止开局 face=0（不知道朝哪）", b.snapshot()[1]["face"] == 0, b.snapshot()[1])
moved_r = [CHAR[0] + 30, CHAR[1], CHAR[2] + 30, CHAR[3]]
step(b, now=100.1, m=[], char=moved_r)
check("手动右移 30px → face=1", b.snapshot()[1]["face"] == 1, b.snapshot()[1])
step(b, now=100.2, m=[], char=[moved_r[0] + 3, CHAR[1], moved_r[2] + 3, CHAR[3]])
check("±3px 匹配抖动不翻面", b.snapshot()[1]["face"] == 1, b.snapshot()[1])
moved_l = [CHAR[0] - 60, CHAR[1], CHAR[2] - 60, CHAR[3]]
step(b, now=100.3, m=[], char=moved_l)
check("手动左移 → face=-1", b.snapshot()[1]["face"] == -1, b.snapshot()[1])
step(b, now=100.4, m=[], char=moved_l)   # 原地不动：face 保持 -1
check("原地不动 face 不变", b.snapshot()[1]["face"] == -1, b.snapshot()[1])
b._reset_face()
step(b, now=100.5, m=[], char=moved_l)
check("复位后从当前位移重新攒（face=0）", b.snapshot()[1]["face"] == 0, b.snapshot()[1])
step(b, now=100.6, m=[], char=[moved_l[0] - 15, CHAR[1], moved_l[2] - 15, CHAR[3]])
check("复位后继续左移 → 又是 face=-1", b.snapshot()[1]["face"] == -1, b.snapshot()[1])

print("[27] 人物识别不到 → 不再拿画面中心当假锚点打，往走丢的反方向走回来")
b = make()
c = step(b, m=[{"name": "Stump", "box": [1150, 300, 1210, 360], "conf": 0.9}],
         char=CHAR, size=(1280, 720))     # 怪在右边远处 → 按住 right 追过去
check("丢失前正在往右走", b._held == 1, b._held)
c = step(b, now=20.0, m=[{"name": "Stump", "box": [1150, 300, 1210, 360], "conf": 0.9}],
         char=None, size=(1280, 720))     # 人往右走丢了
check("反方向（left）走回来", down_keys(c) == ["left"], c)
check("不拿假锚点出手", ATK not in down_keys(c), c)
check("状态写明在找回", "丢定位" in b.snapshot()[1]["act"], b.snapshot()[1])
c = step(b, now=20.5, m=[], char=None, size=(1280, 720))
check("还没找回就继续往左走", b._held == -1, b._held)
c = step(b, now=22.2, m=[], char=None, size=(1280, 720))
check("两秒没找回来 → 掉头往另一边找", b._held == 1, b._held)
b.cfg["bot_mode"] = "fixed"          # 找回人物后停走，避免巡逻方向覆盖观测朝向
c = step(b, now=22.3, m=[], char=CHAR, size=(1280, 720))
check("认回人后清掉丢失状态", b._lost_since is None and b._last_cx == 630,
      (b._lost_since, b._last_cx))

# 站着打时丢的（被击退/手动跑出去）：没按方向键，按最后认到的位置猜方向
b3 = make()
step(b3, m=[{"name": "Stump", "box": [700, 300, 760, 360], "conf": 0.9}],
     char=CHAR, size=(1280, 720))        # 站着打：_held 应为 0
check("站着打时没按方向键", b3._held == 0, b3._held)
step(b3, m=[], char=None, size=(1280, 720))
check("站着丢 → 最后位置在中线左边，往右（中间）走", b3._held == 1, b3._held)

b2 = make(mode="fixed")
step(b2, now=10.0, m=[], char=CHAR)                    # 真人：观测锚点立在 630
step(b2, now=10.1, m=[], char=None, size=(1280, 720))  # 丢定位：锚点应作废
step(b2, now=10.2, m=[], char=[CHAR[0] - 500, CHAR[1], CHAR[2] - 500, CHAR[3]])
check("找回真人后不把中心→真人的跳变当位移翻面（锚点已清）",
      b2.snapshot()[1]["face"] == 0, b2.snapshot()[1])
step(b2, now=10.3, m=[], char=[CHAR[0] - 515, CHAR[1], CHAR[2] - 515, CHAR[3]])
check("之后真人继续左移才翻面", b2.snapshot()[1]["face"] == -1, b2.snapshot()[1])
print("[27b] 画面尺寸也没有（窗口没了）→ 还是老的停手行为")
b = make()
c = step(b, m=[{"name": "Stump", "box": [700, 300, 760, 360], "conf": 0.9}],
         char=None, size=None)
check("不按方向/攻击", not any(k in ("left", "right", ATK) for k in down_keys(c)), c)
check("状态是找不到人物", b.snapshot()[1]["act"] == "找不到人物", b.snapshot()[1])
print("[27c] 移动关着时丢定位 → 不盲走，站着等识别恢复")
b4 = make()
b4.cfg["move"] = False
step(b4, m=[], char=CHAR, size=(1280, 720))
step(b4, m=[], char=None, size=(1280, 720))
check("不按方向键", b4._held == 0, b4._held)
check("状态写明站着等", "站着等" in b4.snapshot()[1]["act"], b4.snapshot()[1])

print("\n[28] 换分辨率 / 换系统缩放：技能范围按基准宽度等比换算")
SK_B = {"key": ATK, "type": "aoe", "dir": "both",
        "ground": [100, 100, 60, 60], "jump": False}
b = make(mode="fixed")
b.cfg = bot.clamp_cfg({**b.cfg, "base_w": 1366, "skills": [SK_B]})
check("clamp_cfg 保留 base_w", b.cfg["base_w"] == 1366, b.cfg.get("base_w"))
check("base_w 非法值归 0（当未知处理）",
      bot.clamp_cfg({"base_w": -5})["base_w"] == 0)
g1, _ = bot.skill_rects(b.cfg["skills"][0], CHAR)
check("画面宽度 = base_w 时范围原样（±100 → 200 宽）",
      round(g1[2] - g1[0]) == 200, g1)
g2, _ = bot.skill_rects(b.cfg["skills"][0], CHAR, k=1.5)
check("画面宽了 1.5 倍后范围等比放大（±150 → 300 宽）",
      round(g2[2] - g2[0]) == 300 and abs(bot.geometry._cx(g2) - bot.geometry._cx(g1)) < 1e-9, g2)
check("skill_scale 按当前画面宽度算系数",
      abs(bot.skill_scale(b.cfg, (2049, 1152)) - 1.5) < 1e-6,
      bot.skill_scale(b.cfg, (2049, 1152)))
check("没有画面尺寸（窗口没了）时退回 1:1",
      bot.skill_scale(b.cfg, None) == 1.0 and bot.skill_scale(b.cfg, (0, 0)) == 1.0)
check("base_w 未知（老配置）时也是 1:1，行为不变",
      bot.skill_scale({"base_w": 0}, (2049, 1152)) == 1.0)

# 同一只怪：1366 基准下框只到 ±100（够不着），2049 画面下 ±150（够得着）
M_FAR = [{"name": "Stump", "box": [740, 290, 780, 320], "conf": 0.9}]
c = step(b, m=M_FAR, size=(1366, 768))
check("1366 画面下 250px 外的怪在框外 → 不出手", ATK not in down_keys(c), down_keys(c))
c = step(b, m=M_FAR, size=(2049, 1152))
check("2049 画面下同一只怪进框 → 先按右转身",
      "right" in down_keys(c), down_keys(c))
settle(b)
c = step(b, m=M_FAR, size=(2049, 1152))
check("转身等待结束 → 出手（范围跟着放大）",
      ATK in down_keys(c), down_keys(c))

print("\n[30.5] 全图巡逻：贴边或长时间没推进都要掉头")
b = make(mode="patrol")
b.cfg["mm_zone"] = [0.2, 0.0, 0.8, 1.0]   # 巡逻必须忽略旧范围
b._patrol_dir = 1
c = step(b, m=[], size=(1366, 768), dot=[0.95, 0.5], now=1000.0)
check("巡逻忽略旧范围：黄点贴右边缘 → 立即掉头往左", "left" in down_keys(c), c)

b = make(mode="patrol")
b._patrol_dir = -1
c = step(b, m=[], size=(1366, 768), dot=[0.05, 0.5], now=1000.0)
check("黄点贴左边缘 → 立即掉头往右", "right" in down_keys(c), c)

b = make(mode="patrol")
b._patrol_dir = 1
t0 = 1000.0
c = step(b, m=[], size=(1366, 768), dot=[0.5, 0.5], now=t0)
check("黄点没到边缘：先继续往右", "right" in down_keys(c), c)
c = step(b, m=[], size=(1366, 768), dot=[0.5, 0.5], now=t0 + 1.0)
check("卡住未满掉头时间：继续往右", b._held == 1, (c, b._held))
c = step(b, m=[], size=(1366, 768), dot=[0.5, 0.5], now=t0 + 1.6)
check("卡住超过 1.5s：自动掉头往左", "left" in down_keys(c), c)

print("\n[31] 小地图限位：黄点贴边 = 出界方向封死（世界坐标的绝对墙）")
Z = [0.2, 0.0, 0.8, 1.0]                 # 允许活动 20%~80%
check("_mm_inside：黄点在矩形内", bot.geometry._mm_inside(Z, [0.5, 0.5]))
check("_mm_inside：黄点在矩形左侧外",
      not bot.geometry._mm_inside(Z, [0.05, 0.5]))
check("_mm_inside：纵向不影响左右范围",
      bot.geometry._mm_inside([0.2, 0.2, 0.8, 0.8], [0.5, 0.05]))
check("_mm_inside：没范围或黄点丢失",
      not bot.geometry._mm_inside([], [0.5, 0.5])
      and not bot.geometry._mm_inside(Z, None))
check("_mm_return_dir：左侧越界 → 往右回范围",
      bot.geometry._mm_return_dir(Z, [0.05, 0.5]) == 1)
check("_mm_return_dir：右侧越界 → 往左回范围",
      bot.geometry._mm_return_dir(Z, [0.95, 0.5]) == -1)
check("_mm_return_dir：范围内不强制回头",
      bot.geometry._mm_return_dir(Z, [0.5, 0.5]) is None)

# 范围线约束整个人物：黄点中心左右各让出半个身位，合计扣掉一个身位宽度。
body_view = [0.1, 0.0, 0.9, 1.0]
body_hud = [0, 0, 1366, 768]
body_margin = bot.geometry._mm_body_margin_u(
    CHAR, bot.DEFAULTS, body_view, (1366, 768), body_hud)
check("身位余量按人物身体半宽换算", abs(body_margin - 27.0 / 1366.0) < 1e-6,
      body_margin)
safe_zone = bot.geometry._mm_center_zone(Z, body_margin)
check("范围左右各扣半个身位",
      abs(safe_zone[0] - (0.2 + body_margin)) < 1e-9
      and abs(safe_zone[2] - (0.8 - body_margin)) < 1e-9, safe_zone)
check("触达安全线立即要求回程",
      bot.geometry._mm_return_dir(safe_zone, [safe_zone[0], 0.5]) == 1
      and bot.geometry._mm_return_dir(safe_zone, [safe_zone[2], 0.5]) == -1)
check("安全线内侧不提前回程",
      bot.geometry._mm_return_dir(safe_zone, [safe_zone[0] + 1e-4, 0.5]) is None
      and bot.geometry._mm_return_dir(safe_zone, [safe_zone[2] - 1e-4, 0.5]) is None)
check("_mm_block：中间不拦", bot.geometry._mm_block(Z, [0.5, 0.5]) is None,
      bot.geometry._mm_block(Z, [0.5, 0.5]))
check("_mm_block：接近左边界但还在范围内不拦",
      bot.geometry._mm_block(Z, [0.21, 0.5]) is None,
      bot.geometry._mm_block(Z, [0.21, 0.5]))
check("_mm_block：到达左边界 → 封左",
      bot.geometry._mm_block(Z, [0.2, 0.5]) == -1,
      bot.geometry._mm_block(Z, [0.2, 0.5]))
check("_mm_block：接近右边界但还在范围内不拦",
      bot.geometry._mm_block(Z, [0.79, 0.5]) is None,
      bot.geometry._mm_block(Z, [0.79, 0.5]))
check("_mm_block：到达右边界 → 封右",
      bot.geometry._mm_block(Z, [0.8, 0.5]) == 1,
      bot.geometry._mm_block(Z, [0.8, 0.5]))
check("_mm_block：没圈范围不拦", bot.geometry._mm_block([], [0.99, 0.5]) is None)
check("_mm_block：黄点丢了不拦", bot.geometry._mm_block(Z, None) is None)

# 怪在右边够得着：黄点已在右墙 → 不追，转扫范围
b = make(mode="area")
b.cfg["mm_zone"] = Z
b._patrol_dir = 1                        # 范围本来要往右
far_r = [{"name": "Stump", "box": [1100, 300, 1160, 360], "conf": 0.9}]
c = step(b, m=far_r, size=(1366, 768), dot=[0.8, 0.5])
check("黄点贴右墙：不往右追", "right" not in down_keys(c), c)
check("目标被当不存在", b.snapshot()[1].get("target") == "", b.snapshot()[1])
check("转成扫范围往回走（不是干站着）", "left" in down_keys(c), c)
# 范围外的怪（画面能看到但小地图已经在范围线外）要直接当没看见。
# view=[0.1,...,0.9]：画面右侧的怪映射到小地图 u≈0.86，超出 Z 的 0.8。
b_out = make(mode="area")
b_out.cfg["mm_zone"] = Z
b_out._patrol_dir = -1
outside = [{"name": "Stump", "box": [1260, 300, 1320, 360], "conf": 0.9}]
c = step(b_out, m=outside, size=(1366, 768), dot=[0.5, 0.5],
         view=[0.1, 0.0, 0.9, 1.0], hud=[0, 0, 1366, 768])
check("范围外怪不追（不往右走）", "right" not in down_keys(c), c)
check("范围外怪不显示目标", b_out.snapshot()[1].get("target") == "",
      b_out.snapshot()[1])
check("范围外怪按巡逻方向继续往左", "left" in down_keys(c), c)
check("屏幕 X 正确映射到小地图 u",
      abs(bot.geometry._mini_u_from_screen(
          [0.1, 0.0, 0.9, 1.0], 683, 1366,
          hud=[0, 0, 1366, 768]) - 0.5) < 1e-6)
check("范围过滤保留范围内怪",
      bot.geometry._area_mobs(outside, Z, [0.1, 0, 0.4, 1], (1366, 768),
                              hud=[0, 0, 1366, 768]) == outside)
check("范围过滤剔除范围外怪",
      bot.geometry._area_mobs(outside, Z, [0.1, 0, 0.9, 1], (1366, 768),
                              hud=[0, 0, 1366, 768]) == [])
far_left = [{"name": "Stump", "box": [20, 300, 80, 360], "conf": 0.9}]
check("反方向的圈外怪不保留",
      bot.geometry._area_mobs(far_left, Z, [0.1, 0, 0.9, 1], (1366, 768),
                              hud=[0, 0, 1366, 768]) == [])
# 调试包回归：view 是整帧归一化，HUD 只占左上角一小块；怪物必须换算到
# 与 mm_zone 同一坐标系，不能按整帧坐标直接过滤掉。
dbg_zone = [0.385, 0.0, 0.663, 1.0]
dbg_view = [0.0261, 0.1431, 0.0886, 0.2056]
dbg_hud = [6, 72, 184, 175]
dbg_mob = [{"name": "Stump", "box": [844.6, 621.6, 939.0, 672.4], "conf": 0.9}]
dbg_u = bot.geometry._mini_u_from_screen(
    dbg_view, bot.geometry._cx(dbg_mob[0]["box"]), 1366, hud=dbg_hud)
check("调试包坐标系怪物换算到 HUD 范围",
      dbg_u is not None and 0.4 < dbg_u < 0.55, dbg_u)
check("调试包坐标系怪物不被过滤",
      bot.geometry._area_mobs(dbg_mob, dbg_zone, dbg_view, (1366, 768),
                              hud=dbg_hud) == dbg_mob)
b_dbg = make(mode="area")
b_dbg.cfg["mm_zone"] = dbg_zone
b_dbg._was_fg = True
b_dbg._face = 1
near_dbg = [{"name": "Stump", "box": [700, 210, 760, 270], "conf": 0.9}]
c = step(b_dbg, m=near_dbg, size=(1366, 768), dot=[0.5, 0.5],
         view=dbg_view, hud=dbg_hud)
check("调试包坐标系怪物仍可攻击", ATK in down_keys(c), c)
# 黄点丢了：停住等定位，不追怪、不出技能、不朝外盲走。
b2 = make(mode="area")
b2.cfg["mm_zone"] = Z
c = step(b2, m=far_r, size=(1366, 768), dot=None)
check("范围：黄点丢了不追怪", b2._held == 0 and ATK not in down_keys(c), (b2._held, c))
check("范围：黄点丢了状态明确", "黄点丢失" in b2.snapshot()[1]["act"], b2.snapshot()[1])
b2.cfg["mm_zone"] = Z
c = step(b2, m=[], size=(1366, 768), dot=[0.5, 0.95])
check("范围：黄点纵向出框仍可左右巡逻", b2._held == 1 and "right" not in up_keys(c), (b2._held, c))
b3 = make(mode="area")
b3.cfg["mm_zone"] = Z
b3._patrol_dir = 1
reachable_r = [{"name": "Near", "box": [690, 300, 750, 360], "conf": 0.9}]
c = step(b3, m=reachable_r, size=(1366, 768), dot=[0.95, 0.5])
check("范围：右侧越界有怪时优先往回走", "left" in down_keys(c), c)
check("范围：右侧越界时不继续攻击", ATK not in down_keys(c), c)
check("范围：右侧越界目标已清空", b3.snapshot()[1].get("target") == "",
      b3.snapshot()[1])
check("范围：右侧触边回程状态明确", "到达边界" in b3.snapshot()[1]["act"],
      b3.snapshot()[1])
settle(b3)
c = step(b3, m=reachable_r, size=(1366, 768), dot=[0.95, 0.5])
check("范围：右侧越界下一帧继续按住回程方向", b3._held == -1, (c, b3._held))
check("范围：右侧越界下一帧仍不攻击", ATK not in down_keys(c), c)
b3_back = make(mode="area")
b3_back.cfg["mm_zone"] = Z
b3_back._patrol_dir = 1
c = step(b3_back, m=[], size=(1366, 768), dot=[0.95, 0.5])
check("范围：越界且无怪时直接往回走", "left" in down_keys(c), c)
check("范围：触边回走有明确状态", "到达边界" in b3_back.snapshot()[1]["act"],
      b3_back.snapshot()[1])
b4 = make(mode="area")
b4.cfg["mm_zone"] = Z
b4._patrol_dir = -1
c = step(b4, m=reachable_r, size=(1366, 768), dot=[0.05, 0.5])
check("范围：左侧越界有怪时同样优先往回走", "right" in down_keys(c), c)
check("范围：左侧越界时不继续攻击", ATK not in down_keys(c), c)
b5 = make(mode="area")
b5.cfg["mm_zone"] = Z
b5._patrol_dir = 1
c = step(b5, m=[], char=None, size=(1366, 768), dot=[0.5, 0.5])
check("范围：名字牌短暂丢失时仍按黄点左右往返", "right" in down_keys(c), c)

# 扫范围撞小地图墙：立刻掉头
b = make(mode="area")
b.cfg["mm_zone"] = Z
b._patrol_dir = -1                       # 往左扫，黄点已贴左墙
c = step(b, m=[], size=(1366, 768), dot=[0.15, 0.5])
check("扫范围撞小地图左墙 → 这一帧不按 left", "left" not in down_keys(c), c)
check("扫的方向翻过来了", b._patrol_dir == 1, b._patrol_dir)
c = step(b, m=[], size=(1366, 768), dot=[0.15, 0.5])
check("下一帧往右巡逻", b._held == 1, b._held)

# 巡逻不带范围限制：整张地图仍然可以追。
b = make(mode="patrol")
c = step(b, m=far_r, size=(1366, 768), dot=[0.99, 0.5])
check("巡逻：没有活动范围墙，照常往右追", "right" in down_keys(c), c)

# clamp：坏值/顺序自动整理
check("mm_zone 乱序自动整理", bot.clamp_cfg({"mm_zone": [0.8, 1, 0.2, 0]})["mm_zone"]
      == [0.2, 0.0, 0.8, 1.0], bot.clamp_cfg({"mm_zone": [0.8, 1, 0.2, 0]})["mm_zone"])
check("mm_zone 非法 → 空（关）", bot.clamp_cfg({"mm_zone": "x"})["mm_zone"] == [])
check("mm_zone 太窄 → 空（关）", bot.clamp_cfg({"mm_zone": [0.4, 0, 0.41, 1]})["mm_zone"] == [])

# 扫范围：没有定时换向这回事了，方向只看边（扫到边才掉头）
b = make(mode="area")
b.cfg["mm_zone"] = Z
b._patrol_dir = 1                        # 往右扫，黄点在范围中间
c = step(b, m=[], size=(1366, 768), dot=[0.5, 0.5], now=time.time())
check("范围开着：方向不变继续往右扫", b._patrol_dir == 1, b._patrol_dir)
check("范围开着：还是按着 right", "right" in down_keys(c), c)
# 黄点丢了（None）：停住等定位，不慌乱翻方向
b2 = make(mode="area")
b2.cfg["mm_zone"] = Z
b2._patrol_dir = 1
c2 = step(b2, m=[], size=(1366, 768), dot=None, now=time.time())
check("黄点丢了：停住且方向不乱翻", b2._held == 0 and b2._patrol_dir == 1,
      (b2._held, b2._patrol_dir))
# 定点模式：站住等怪
b3 = make(mode="fixed")
b3._patrol_dir = 1
c3 = step(b3, m=[], size=(1366, 768), dot=[0.5, 0.5], now=time.time())
check("没圈范围：站住等怪，不乱走", b3._held == 0 and down_keys(c3) == [],
      (b3._held, c3))

print("[单怪降频] 只有一只怪时拉长出手间隔")
b = make()
one = [{"name": "Stump", "box": [690, 300, 750, 360], "conf": 0.9}]
sk = dict(b.cfg["skills"][0])
sk["dir"] = "center"                  # 两侧技能：省掉转身等待，直接看出手节奏
sk["single_slow"] = True
sk["single_slow_ms"] = 600
b.cfg["skills"] = [sk]
b._face = 1                           # 目标在右，先记住朝向，跳过转身那一步
b._was_fg = True                      # 别被「重新拿回焦点」逻辑清掉朝向
c = step(b, now=1000.0, m=one)
check("第一发正常出手", ATK in down_keys(c), c)
check("状态标出单怪降频", "单怪降频" in b.snapshot()[1]["act"], b.snapshot()[1])
c = step(b, now=1000.3, m=one)
check("600ms 内不出第二发", ATK not in down_keys(c), c)
c = step(b, now=1000.7, m=one)
check("过了降频间隔再出手", ATK in down_keys(c), c)

print("[单怪降频] 多只怪时不降频")
b = make()
two = [{"name": "Stump", "box": [690, 300, 750, 360], "conf": 0.9},
       {"name": "Snail", "box": [700, 300, 760, 360], "conf": 0.8}]
sk = dict(b.cfg["skills"][0])
sk["dir"] = "center"
sk["single_slow"] = True
sk["single_slow_ms"] = 600
b.cfg["skills"] = [sk]
b._face = 1
b._was_fg = True
c = step(b, now=1000.0, m=two)
check("群怪第一发出手", ATK in down_keys(c), c)
c = step(b, now=1000.3, m=two)
check("群怪 300ms 后照常出手（只吃 ATK_GAP_MS）", ATK in down_keys(c), c)

print("[开关拆分] 自动补给在挂机关闭时独立运行")
b = make(hp=30.0, mp=20.0)
b.cfg["on"] = False
b.cfg["auto_supplies"] = True
b._was_fg = True
c = step(b, now=900.0, hp=30.0, mp=20.0, m=MONR)
pressed = {n for n, d in c if d}
check("挂机关闭仍按红药和蓝药，但不会拾取", {"pot8", "pot9"} <= pressed and PICK not in pressed, c)
check("挂机关闭不会攻击或走位",
      not any(n in pressed for n in (ATK, JUMP, "left", "right")), c)
check("状态显示自动补给中", b.snapshot()[1]["act"] == "自动补给中", b.snapshot()[1])

print("[开关拆分] 挂机开启自动带补给，关闭挂机不影响补给开关")
b = make()
b.cfg["on"] = False
b.cfg["auto_supplies"] = False
b.cfg["pick"] = False
b._ensure_thread = lambda: None
b.set_on(True, save=False)
check("开启挂机同步打开自动补给和拾取",
      b.cfg["on"] and b.cfg["auto_supplies"] and b.cfg["pick"], b.cfg)
b.set_on(False, save=False)
check("关闭挂机后自动补给保持开启",
      not b.cfg["on"] and b.cfg["auto_supplies"], b.cfg)

b.set_on(True, save=False)
b.set_auto_supplies(False, save=False)
check("挂机中不能关闭自动补给", b.cfg["auto_supplies"] is True, b.cfg)
b.set_on(False, save=False)

b.cfg["auto_supplies"] = False
b.cfg["pick"] = False
b.set_auto_supplies(True, save=False)
check("可以在挂机关闭时单独打开自动补给，拾取不受影响",
      not b.cfg["on"] and b.cfg["auto_supplies"] and not b.cfg["pick"], b.cfg)

print("[启动下绳] 定点不按方向也不跳，范围保留下绳")
b = make(mode="fixed")
b.cfg["on"] = False
b._ensure_thread = lambda: None
calls.clear()
b.set_on(True, save=False)
check("定点启动不发方向键或跳跃键",
      not any(n in ("left", "right", JUMP) for n, _ in calls), calls)
b.set_on(False, save=False)

b = make(mode="area")
b.cfg["on"] = False
b._ensure_thread = lambda: None
calls.clear()
b.set_on(True, save=False)
pressed = {n for n, down in calls if down}
check("范围启动仍按一侧方向键并跳",
      JUMP in pressed and bool(pressed & {"left", "right"}), calls)
b.set_on(False, save=False)

print("[32] Buff：到期连按 5 次，并遵守间隔和 HP/MP 下限")
b = make(mode="fixed")
b.cfg["buffs"] = [{"key": "KeyQ", "interval_ms": 60000,
                   "hp_min_pct": 0, "mp_min_pct": 0}]
c = step(b, now=1.0, hp=100.0, mp=100.0)
check("到点释放第一次 Buff", "KeyQ" in down_keys(c), c)
c = step(b, now=1.05, hp=100.0, mp=100.0)
check("距离上一次不足 100ms 不发送", "KeyQ" not in down_keys(c), c)
repeats = []
for press_time in (1.1, 1.2, 1.3, 1.4):
    c = step(b, now=press_time, hp=100.0, mp=100.0)
    repeats.append("KeyQ" in down_keys(c))
check("之后每隔 100ms 再按一次，总计 5 次", repeats == [True] * 4, repeats)
c = step(b, now=1.5, hp=100.0, mp=100.0)
check("连续 5 次结束后停止重发", "KeyQ" not in down_keys(c), c)
c = step(b, now=61.0, hp=100.0, mp=100.0)
check("满间隔后再次开始 5 次释放", "KeyQ" in down_keys(c), c)

b = make(mode="fixed")
b.cfg["buffs"] = [{"key": "KeyE", "interval_ms": 1000,
                   "hp_min_pct": 50, "mp_min_pct": 60}]
c = step(b, now=10.0, hp=49.0, mp=100.0)
check("血量低于下限不放 Buff", "KeyE" not in down_keys(c), c)
c = step(b, now=10.0, hp=50.0, mp=59.0)
check("魔法低于下限不放 Buff", "KeyE" not in down_keys(c), c)
c = step(b, now=10.0, hp=50.0, mp=60.0)
check("HP/MP 都满足才释放", "KeyE" in down_keys(c), c)
c = step(b, now=10.1, hp=100.0, mp=100.0)
check("已经开始连发后 100ms 再次发送", "KeyE" in down_keys(c), c)
for press_time in (10.2, 10.3, 10.4):
    c = step(b, now=press_time, hp=100.0, mp=100.0)
    check("连发按 100ms 间隔继续", "KeyE" in down_keys(c), c)
c = step(b, now=10.5, hp=100.0, mp=100.0)
check("5 次连发完成后、间隔未到不重复", "KeyE" not in down_keys(c), c)

b = make(mode="fixed")
b.cfg["on"] = False
b.cfg["auto_supplies"] = True
b.cfg["buffs"] = [{"key": "KeyQ", "interval_ms": 1000,
                   "hp_min_pct": 0, "mp_min_pct": 0}]
c = step(b, now=1.0, hp=100.0, mp=100.0)
check("挂机关闭时只开自动补给不释放 Buff", "KeyQ" not in down_keys(c), c)

b = make(mode="fixed")
b.cfg["on"] = False
b.cfg["auto_supplies"] = False
b.cfg["buffs"] = [{"key": "KeyQ", "interval_ms": 1000,
                   "hp_min_pct": 0, "mp_min_pct": 0}]
c = step(b, now=1.0, hp=100.0, mp=100.0)
check("挂机关闭时不释放 Buff", "KeyQ" not in down_keys(c), c)

b = make()
b.cfg["on"] = False
b.cfg["auto_supplies"] = False
b.cfg["buffs"] = [{"key": "KeyQ", "interval_ms": 1000,
                   "hp_min_pct": 0, "mp_min_pct": 0}]
started = []
b._ensure_thread = lambda: started.append(True)
b.ensure_active()
check("仅配置 Buff 不启动决策线程", started == [], started)
b.cfg["on"] = True
b.ensure_active()
check("挂机运行时启动决策线程", started == [True], started)

print("[32b] Buff 配置钳位")
bc = bot.clamp_cfg({"buffs": [
    {"key": "Nope", "interval_ms": 0, "hp_min_pct": 999, "mp_min_pct": -5},
    {"key": "KeyQ", "interval_ms": 99999999, "hp_min_pct": 20.55, "mp_min_pct": 30},
]})["buffs"]
check("非法 Buff 键清空", bc[0]["key"] == "", bc[0])
check("非法间隔退默认 60s", bc[0]["interval_ms"] == 60000, bc[0])
check("血量/魔法百分比钳到 0~100",
      bc[0]["hp_min_pct"] == 100.0 and bc[0]["mp_min_pct"] == 0.0, bc[0])
check("间隔钳到 1~3600s", bc[1]["interval_ms"] == 3600000, bc[1])
check("百分比保留 1 位小数", bc[1]["hp_min_pct"] == 20.6, bc[1])
check("Buff 数量不设上限",
      len(bot.clamp_cfg({"buffs": [{"key": "KeyQ"}] * 20})["buffs"]) == 20)

print("\n[33] 范围边界回归：映射失效不追、边界不朝外按、越界丢黄点仍回程")
check("范围：缺少 view 时丢弃怪物，避免失效开放",
      bot.geometry._area_mobs(
          far_r, Z, None, (1366, 768), hud=[0, 0, 1366, 768]) == [])
check("范围：缺少 hud 时丢弃怪物，避免失效开放",
      bot.geometry._area_mobs(
          far_r, Z, [0.1, 0, 0.9, 1], (1366, 768), hud=None) == [])
check("范围：怪物缺少可映射框时丢弃",
      bot.geometry._area_mobs(
          [{"name": "bad"}], Z, [0.1, 0, 0.9, 1], (1366, 768),
          hud=[0, 0, 1366, 768]) == [])

# 身体边缘刚触到范围线：先回程，不先转身攻击旁边的怪。
b = make(mode="area")
b.cfg["mm_zone"] = Z
b.cfg["skills"] = [FWD_SK]
b._patrol_dir = 1
b._was_fg = True
b._face = 1
safe_touch = bot.geometry._mm_center_zone(
    Z, bot.geometry._mm_body_margin_u(
        CHAR, b.cfg, body_view, (1366, 768), body_hud))
c = step(b, m=right_mon, size=(1366, 768), dot=[safe_touch[2], 0.5],
         view=body_view, hud=body_hud, now=2500.0)
check("身位触达右安全线：立即往左回程",
      "left" in down_keys(c) and "right" not in down_keys(c), c)
check("身位触达安全线：不先攻击旁边的怪", "KeyA" not in down_keys(c), c)
check("身位触达安全线：状态明确",
      "到达边界" in b.snapshot()[1]["act"], b.snapshot()[1])

# 黄点接近右墙但仍在范围内时，允许朝右转身，未到边界不强制回头。
zone_wall_r = [0.35, 0.0, 0.8, 1.0]
b = make(mode="area")
b.cfg["mm_zone"] = zone_wall_r
b.cfg["skills"] = [FWD_SK]
b._patrol_dir = 1
b._was_fg = True
b._face = -1
c = step(b, m=right_mon, size=(1366, 768), dot=[0.78, 0.5],
         view=[0.3, 0.0, 1.0, 1.0], hud=[0, 0, 1366, 768], now=5000.0)
check("范围：贴边仍在范围内允许朝右转身", "right" in down_keys(c), c)
check("范围：转身帧不出手", "KeyA" not in down_keys(c), c)
check("范围：未到边界打完继续原方向", b._patrol_dir == 1, (c, b._patrol_dir))
settle(b)
c = step(b, m=right_mon, size=(1366, 768), dot=[0.78, 0.5],
         view=[0.3, 0.0, 1.0, 1.0], hud=[0, 0, 1366, 768], now=5000.2)
check("范围：贴边范围内可以打右侧怪", "KeyA" in down_keys(c), c)
check("范围：出手后松开 right", b._held == 0, (c, b._held))

# 左边界内侧对称。
zone_wall_l = [0.05, 0.0, 0.5, 1.0]
b = make(mode="area")
b.cfg["mm_zone"] = zone_wall_l
b.cfg["skills"] = [FWD_SK]
b._patrol_dir = -1
b._was_fg = True
b._face = 1
c = step(b, m=left_mon, size=(1366, 768), dot=[0.075, 0.5],
         view=[-0.1, 0.0, 0.7, 1.0], hud=[0, 0, 1366, 768], now=5000.0)
check("范围：贴边仍在范围内允许朝左转身", "left" in down_keys(c), c)
check("范围：转身帧不出手", "KeyA" not in down_keys(c), c)
check("范围：未到边界打完继续原方向", b._patrol_dir == -1, (c, b._patrol_dir))
settle(b)
c = step(b, m=left_mon, size=(1366, 768), dot=[0.075, 0.5],
         view=[-0.1, 0.0, 0.7, 1.0], hud=[0, 0, 1366, 768], now=5000.2)
check("范围：贴边范围内可以打左侧怪", "KeyA" in down_keys(c), c)

# 上一帧还在范围中间并按住往右，下一帧贴右墙时必须立刻松开 right。
b = make(mode="area")
b.cfg["mm_zone"] = Z
b._patrol_dir = 1
step(b, m=[], size=(1366, 768), dot=[0.5, 0.5], now=2000.0)
check("范围：中间帧先按住 right", b._held == 1, b._held)
c = step(b, m=[], size=(1366, 768), dot=[0.85, 0.5], now=2000.02)
check("范围：贴墙后释放残留 right", ("right", False) in c and "right" not in down_keys(c), c)
check("范围：贴墙后改按 left 回程", b._held == -1, (c, b._held))

# 正前方技能按住方向键等朝向时，下一帧撞墙也必须中断并反向。
b = make(mode="area")
b.cfg["mm_zone"] = Z
b.cfg["skills"] = [FWD_SK]
b._patrol_dir = 1
b._was_fg = True
b._face = 0
c = step(b, m=right_mon, size=(1366, 768), dot=[0.5, 0.5],
         view=[0.1, 0.0, 0.9, 1.0], hud=[0, 0, 1366, 768], now=3000.0)
check("范围：正前方技能转身时按住 right", b._held == 1, (c, b._held))
c = step(b, m=right_mon, size=(1366, 768), dot=[0.85, 0.5],
         view=[0.1, 0.0, 0.9, 1.0], hud=[0, 0, 1366, 768], now=3000.02)
check("范围：等待朝向期间贴墙会松开 right", ("right", False) in c and "right" not in down_keys(c), c)
check("范围：等待朝向期间贴墙会反向走", b._held == -1, (c, b._held))
check("范围：等待朝向期间贴墙不会继续出手", "KeyA" not in down_keys(c), c)

# 已确认右侧越界后黄点丢失：沿用左移方向，超时后定时折返继续巡逻。
b = make(mode="area")
b.cfg["mm_zone"] = Z
c = step(b, m=[], size=(1366, 768), dot=[0.95, 0.5], now=4000.0)
check("范围：右侧越界立即向左", "left" in down_keys(c) and b._held == -1, (c, b._held))
c = step(b, m=[], size=(1366, 768), dot=None, now=4001.0)
check("范围：越界后黄点丢失仍保持向左",
      b._held == -1 and "left" not in up_keys(c), (c, b._held))
check("范围：黄点丢失回程状态明确", "到达边界" in b.snapshot()[1]["act"], b.snapshot()[1])
c = step(b, m=[], size=(1366, 768), dot=None, now=4003.2)
check("范围：黄点丢失回程超时后停住等定位",
      b._held == 0 and b._patrol_dir == -1, (c, b._held, b._patrol_dir))

# 左侧对称。
b = make(mode="area")
b.cfg["mm_zone"] = Z
c = step(b, m=[], size=(1366, 768), dot=[0.05, 0.5], now=5000.0)
c = step(b, m=[], size=(1366, 768), dot=None, now=5001.0)
check("范围：左侧越界后黄点丢失仍保持向右",
      b._held == 1 and "right" not in up_keys(c), (c, b._held))

# 黄点重新确认回到范围内后，不能继续把旧的回程方向当成越界。
b = make(mode="area")
b.cfg["mm_zone"] = Z
step(b, m=[], size=(1366, 768), dot=[0.95, 0.5], now=6000.0)
step(b, m=[], size=(1366, 768), dot=[0.5, 0.5], now=6001.0)
c = step(b, m=[], size=(1366, 768), dot=None, now=6002.0)
check("范围：回圈内后清掉旧回程缓存并停住等定位",
      b._diag.get("return_dir") is None and b._held == 0,
      (c, b._held, b._diag.get("return_dir")))

# 没有黄点也没有确认缓存时，停住等定位，绝不盲放技能或盲走。
b = make(mode="area")
b.cfg["mm_zone"] = Z
b.cfg["skills"] = [FWD_SK]
b._was_fg = True
c = step(b, m=right_mon, size=(1366, 768), dot=None,
         view=[0.1, 0.0, 0.9, 1.0], hud=[0, 0, 1366, 768], now=7000.0)
check("范围：未知边界时停住且不盲放技能",
      b._held == 0 and "KeyA" not in down_keys(c), (c, b._held))

print("\n[34] 范围边界概率越界：黄点失效不清空、连招等待段绕过边界")
# 贴到边界后黄点丢失：最后确认的墙继续封住外侧，且立即松手。
b = make(mode="area")
b.cfg["mm_zone"] = Z
b._patrol_dir = 1
c = step(b, m=[], size=(1366, 768), dot=[0.8, 0.5], now=8000.0)
check("范围：贴边时已确认右侧墙", b._diag.get("mm_wall") == 1, b._diag)
c = step(b, m=[], size=(1366, 768), dot=None, now=8000.1)
check("范围：黄点刚丢失时仍封外侧", "right" not in down_keys(c), c)
check("范围：黄点丢失后继续巡逻", b._held == -1, (c, b._held))
check("范围：短暂沿用最后确认的墙", b._diag.get("mm_wall") == 1, b._diag)

# 低帧率/高延迟下黄点可能连续丢几帧：超过盲走窗口后仍保守封住最后确认的外侧，
# 只放行往回走，避免越界后继续朝外按方向；拿到新的可信黄点才解锁。
c = step(b, m=[], size=(1366, 768), dot=None, now=8001.0)
check("范围：黄点长时间丢失仍保守封住外侧", b._diag.get("mm_wall") == 1, b._diag)
check("范围：保守封边时仍允许短暂向内退回", b._held == -1, b._held)
c = step(b, m=[], size=(1366, 768), dot=None, now=8003.2)
check("范围：向内盲走超时后停住等定位", b._held == 0, b._held)
c = step(b, m=[], size=(1366, 768), dot=[0.5, 0.5], now=8001.1)
check("范围：新黄点回到安全区后解锁旧墙", b._diag.get("mm_wall") is None, b._diag)

# 连招等待段必须受范围控制：黄点丢失时松手，且不能继续续招。
b = make(mode="area")
b.cfg["mm_zone"] = Z
b._held = 1
b._down.add("right")
b._jcast = ("skill", ATK, 9000.2)
c = step(b, m=[], size=(1366, 768), dot=None, now=9000.3)
check("范围：连招等待期间黄点丢失松手", b._held == 0 and ("right", False) in c, (c, b._held))
check("范围：连招等待期间黄点丢失不续招", ATK not in down_keys(c), c)
check("范围：黄点丢失时取消连招", b._jcast is None, b._jcast)
check("范围：连招取消后停住", b._held == 0, (c, b._held))

# 已越界时直接取消连招，下一帧进入回程。
b = make(mode="area")
b.cfg["mm_zone"] = Z
b._jcast = ("skill", ATK, 9100.2)
c = step(b, m=[], size=(1366, 768), dot=[0.95, 0.5], now=9100.3)
check("范围：越界时取消连招", b._jcast is None, b._jcast)
check("范围：越界时不补放技能", ATK not in down_keys(c), c)
c = step(b, m=[], size=(1366, 768), dot=[0.95, 0.5], now=9100.32)
check("范围：取消连招后正常回程", "left" in down_keys(c), c)

print("\n[35] 范围无怪巡逻：黄点不推进时掉头，不再原地顶住")
b = make(mode="area")
b.cfg["mm_zone"] = Z
b._patrol_dir = 1
c = step(b, m=[], size=(1366, 768), dot=[0.5, 0.5], now=1000.0)
check("范围无怪：先按巡逻方向走", "right" in down_keys(c) and b._held == 1,
      (c, b._held))
c = step(b, m=[], size=(1366, 768), dot=[0.5, 0.5], now=1000.2)
check("范围无怪：短暂无推进不乱翻", b._held == 1, (c, b._held))
c = step(b, m=[], size=(1366, 768), dot=[0.5, 0.5], now=1001.7)
check("范围无怪：长时间卡住后掉头", "left" in down_keys(c) and b._held == -1,
      (c, b._held))
check("范围无怪：掉头状态明确", "掉头搜索" in b.snapshot()[1]["act"],
      b.snapshot()[1])

b = make(mode="area")
b.cfg["mm_zone"] = Z
b._patrol_dir = 1
step(b, m=[], size=(1366, 768), dot=[0.5, 0.5], now=2000.0)
c = step(b, m=[], size=(1366, 768), dot=[0.53, 0.5], now=2001.7)
check("范围无怪：黄点持续推进时保持方向", b._held == 1 and "right" not in up_keys(c),
      (c, b._held))

b = make(mode="area")
b.cfg["mm_zone"] = Z
b._patrol_dir = 1
step(b, m=[], size=(1366, 768), dot=[0.5, 0.5], now=3000.0)
c = step(b, m=[], size=(1366, 768), dot=[0.46, 0.5], now=3000.2)
check("范围无怪：实际往反方向走时立刻掉头",
      "left" in down_keys(c) and b._held == -1, (c, b._held))

b = make(mode="area")
b.cfg["mm_zone"] = Z
step(b, m=[], size=(1366, 768), dot=[0.95, 0.5], now=4000.0)
c = step(b, m=[], size=(1366, 768), dot=[0.95, 0.5], now=4002.0)
check("范围越界：回程不会被当成卡住", b._held == -1 and "left" not in up_keys(c),
      (c, b._held))


print("\n[36] 范围模式：能打到的怪优先，技能未就绪时原地等")
b = make(mode="area")
b.cfg["mm_zone"] = Z
b.cfg["skills"] = [{**FWD_SK, "cd_ms": 5000}]
b._face = 1
b._was_fg = True
b._patrol_dir = -1
b._t_atk = 15000.0
b._t_sk["KeyA"] = 15000.0
b._t_turn = 15000.1  # 朝向已经对正，排除转身动作
cd_view = [0.1, 0.0, 0.9, 1.0]
cd_hud = [0, 0, 1366, 768]
c = step(b, m=right_mon, size=(1366, 768), dot=[0.5, 0.5],
         view=cd_view, hud=cd_hud, now=15000.4)
check("范围：范围内的怪即使技能在 CD 也认作目标",
      b._diag.get("cand_keys") == ["KeyA"], b._diag.get("cand_keys"))
check("范围：技能在 CD 中站住等怪",
      b._held == 0 and not any(k in down_keys(c) for k in ("left", "right")),
      (c, b._held))
check("范围：技能未就绪时保持巡逻方向", b._patrol_dir == -1, b._patrol_dir)
check("范围：技能未就绪状态显示等CD", "等CD" in b.snapshot()[1]["act"],
      b.snapshot()[1])
c = step(b, m=right_mon, size=(1366, 768), dot=[0.5, 0.5],
         view=cd_view, hud=cd_hud, now=15017.0)
check("范围：等 CD 不误判巡逻卡住", b._patrol_dir == -1 and b._held == 0,
      (c, b._held, b._patrol_dir))

print("\n[37] 范围卡住：内部按键状态失同步时重新按下同一个方向")
b = make(mode="area")
b.cfg["mm_zone"] = Z
b._patrol_dir = -1
b._held = -1
b._down.clear()                       # 内部以为 left 还按着，游戏实际没收到
b._patrol_last_u = 0.8                # 到达右边界，掉头会被边界挡回 left
b._patrol_stall_since = 1000.0
c = step(b, m=[], size=(1366, 768), dot=[0.8, 0.5], now=1002.0)
check("范围卡住：重新发出 left 按下", "left" in down_keys(c), c)
check("范围卡住：最终方向仍是 left", b._held == -1 and b._patrol_dir == -1,
      (b._held, b._patrol_dir))
check("范围卡住：状态标明重新按方向", "重新按方向" in b.snapshot()[1]["act"],
      b.snapshot()[1])
check("范围卡住：诊断记录实际按键状态",
      b._diag.get("held") == -1 and b._diag.get("patrol_dir") == -1, b._diag)
c = step(b, m=[], size=(1366, 768), dot=[0.8, 0.5], now=1002.1)
check("范围卡住：下一帧不重复补按", "left" not in down_keys(c), c)

b = make(mode="area")
b.cfg["mm_zone"] = Z
b._patrol_dir = 1
b._held = 1
b._down.clear()
b._patrol_stall_since = 1000.0
c = step(b, m=[], size=(1366, 768), dot=None, now=1002.0)
check("黄点丢失超时：不再盲目重新发方向键",
      not any(k in ("left", "right") for k in down_keys(c)), c)
check("黄点丢失超时：方向保持不变", b._patrol_dir == 1, b._patrol_dir)

print("\n[38] 范围战斗优先：打怪停顿不改变巡逻方向")
b = make(mode="area")
b.cfg["mm_zone"] = Z
b.cfg["skills"] = [FWD_SK]
b._patrol_dir = -1
b._held = -1
b._face = 1
b._was_fg = True
b._t_turn = 0.0
b._t_atk = 0.0
b._t_sk["KeyA"] = 0.0
area_view = [0.1, 0.0, 0.9, 1.0]
area_hud = [0, 0, 1366, 768]
c = step(b, m=right_mon, size=(1366, 768), dot=[0.5, 0.5],
         view=area_view, hud=area_hud, now=5000.0)
check("范围打怪：怪物进入技能框", b._diag.get("cand_keys") == ["KeyA"],
      b._diag.get("cand_keys"))
check("范围打怪：巡逻方向仍向左", b._patrol_dir == -1, b._patrol_dir)
c = step(b, m=right_mon, size=(1366, 768), dot=[0.5, 0.5],
         view=area_view, hud=area_hud, now=5001.7)
check("范围打怪：攻击停顿不触发掉头", b._patrol_dir == -1, (c, b._patrol_dir))
c = step(b, m=right_mon, size=(1366, 768), dot=[0.5, 0.5],
         view=area_view, hud=area_hud, now=5003.4)
check("范围打怪：连续攻击仍保持巡逻方向", b._patrol_dir == -1,
      (c, b._patrol_dir))
c = step(b, m=[], size=(1366, 768), dot=[0.5, 0.5],
         view=area_view, hud=area_hud, now=5004.5)
check("范围打怪：清完怪后继续原巡逻方向",
      b._patrol_dir == -1 and b._held == -1 and "left" in down_keys(c),
      (c, b._held, b._patrol_dir))

b = make(mode="area")
b.cfg["mm_zone"] = Z
b._patrol_dir = -1
b._held = -1
b._patrol_stall_since = 6000.0
b._jcast = ("skill", "KeyA", 6002.0)
c = step(b, m=[], size=(1366, 768), dot=[0.5, 0.5], now=6001.7)
check("跳放等待：不把等待当巡逻卡住", b._patrol_dir == -1, (c, b._patrol_dir))

print("\n[39] 范围边界回归：蓝量不够不站住，范围外怪不追")

# 技能框罩得住但蓝量不够：范围模式继续巡逻，不原地等蓝。
b = make(mode="area")
b.cfg["mm_zone"] = Z
b.cfg["skills"] = [wide_mp_sk]
b._patrol_dir = 1
b._was_fg = True
c = step(b, m=[{"name": "Stump", "box": [850, 300, 910, 360], "conf": 0.9}],
         size=(1366, 768), dot=[0.5, 0.5], view=area_view, hud=area_hud,
         mp=10.0, now=7000.0)
check("范围：蓝量不够时不站着等", "right" in down_keys(c) and b._held == 1,
      (c, b._held))
check("范围：蓝量不够时状态不是等蓝", "蓝量不足" not in b.snapshot()[1]["act"],
      b.snapshot()[1])
check("范围：蓝量不够时巡逻方向不变", b._patrol_dir == 1, b._patrol_dir)

# 范围外的怪先被过滤：不追、不打，继续原巡逻方向。
b = make(mode="area")
b.cfg["mm_zone"] = Z
b._patrol_dir = 1
outside = [{"name": "Stump", "box": [1240, 300, 1300, 360], "conf": 0.9}]
c = step(b, m=outside, size=(1366, 768), dot=[0.5, 0.5],
         view=area_view, hud=area_hud, now=8000.0)
check("范围：范围外怪被过滤", b._diag.get("filtered_monster_count") == 0,
      b._diag.get("filtered_monster_count"))
check("范围：范围外怪不追不打",
      "right" in down_keys(c) and "走向目标" not in b.snapshot()[1]["act"], c)
check("范围：范围外怪不改巡逻方向", b._patrol_dir == 1, b._patrol_dir)

print("\n[40] 范围回头打：面朝左但右侧怪在技能长度内 → 先转身打，巡逻方向不变")
b = make(mode="area")
b.cfg["mm_zone"] = Z
b.cfg["skills"] = [FWD_SK]
b._patrol_dir = -1
b._held = -1
b._face = -1
b._was_fg = True
b._t_turn = 10000.0
b._t_atk = 9999.0
c = step(b, m=right_mon, size=(1366, 768), dot=[0.5, 0.5],
         view=area_view, hud=area_hud, now=10000.0)
check("范围回头打：背后怪进反向技能框", b._diag.get("cand_keys") == ["KeyA"],
      b._diag.get("cand_keys"))
check("范围回头打：先按 right 转身", "right" in down_keys(c) and "left" not in down_keys(c), c)
check("范围回头打：这一帧不提前出手", "KeyA" not in down_keys(c), c)
check("范围回头打：原巡逻方向保持向左", b._patrol_dir == -1, b._patrol_dir)
check("范围回头打：状态显示转身", b.snapshot()[1]["act"] == "转身朝目标", b.snapshot()[1])
settle(b)
c = step(b, m=right_mon, size=(1366, 768), dot=[0.5, 0.5],
         view=area_view, hud=area_hud, now=10000.3)
check("范围回头打：转身后出技能", "KeyA" in down_keys(c), c)
check("范围回头打：出手后松开方向键", b._held == 0, (c, b._held))
check("范围回头打：巡逻方向仍是向左", b._patrol_dir == -1, b._patrol_dir)
c = step(b, m=[], size=(1366, 768), dot=[0.5, 0.5],
         view=area_view, hud=area_hud, now=10001.0)
check("范围回头打：清完怪继续向左巡逻",
      "left" in down_keys(c) and b._held == -1 and b._patrol_dir == -1,
      (c, b._held, b._patrol_dir))

# 人物接近右边界但仍在范围内时，反向框罩住右侧怪仍可先转身打。
b = make(mode="area")
b.cfg["mm_zone"] = Z
b.cfg["skills"] = [FWD_SK]
b._patrol_dir = 1
b._was_fg = True
b._face = -1
c = step(b, m=right_mon, size=(1366, 768), dot=[0.775, 0.5],
         view=[0.1, 0.0, 0.9, 1.0], hud=area_hud, now=11000.0)
check("范围回头打：贴边仍在范围内允许朝右转身", "right" in down_keys(c), c)
check("范围回头打：转身帧不出手", "KeyA" not in down_keys(c), c)
check("范围回头打：未到边界打完继续原方向", b._patrol_dir == 1, (c, b._patrol_dir))
settle(b)
c = step(b, m=right_mon, size=(1366, 768), dot=[0.775, 0.5],
         view=[0.1, 0.0, 0.9, 1.0], hud=area_hud, now=11000.2)
check("范围回头打：贴边仍在范围内可以打右侧怪", "KeyA" in down_keys(c), c)

# 黄点真的越出范围线时，即使技能框罩住怪也不能朝外转身。
b = make(mode="area")
b.cfg["mm_zone"] = Z
b.cfg["skills"] = [FWD_SK]
b._patrol_dir = 1
b._was_fg = True
b._face = -1
c = step(b, m=right_mon, size=(1366, 768), dot=[0.95, 0.5],
         view=[0.1, 0.0, 0.9, 1.0], hud=area_hud, now=12000.0)
check("范围回头打：真越界时不朝外转身",
      "right" not in down_keys(c) and "KeyA" not in down_keys(c), c)
check("范围回头打：真越界立即往回走", b._held == -1, (c, b._held))

print("\n[40b] 范围外怪：技能够得到就能打，人物不追出去")

# 人物在范围中间，怪的小地图横坐标已在右边界外，但技能框罩得住：允许攻击。
b = make(mode="area")
b.cfg["mm_zone"] = Z
b.cfg["skills"] = [wide_mp_sk]
b._patrol_dir = 1
b._face = 1
b._was_fg = True
outside_reachable = [{"name": "Stump", "box": [1070, 300, 1130, 360],
                      "conf": 0.9}]
c = step(b, m=outside_reachable, size=(1366, 768), dot=[0.5, 0.5],
         view=[0.0, 0.0, 1.0, 1.0], hud=area_hud, mp=100.0, now=9000.0)
check("范围外怪仍被标成范围外", b._diag.get("outside_monster_count") == 1,
      b._diag.get("outside_monster_count"))
check("范围外怪只要技能罩得住就是候选",
      b._diag.get("cand_keys") == ["KeyB"], b._diag.get("cand_keys"))
check("范围外怪可以攻击", "KeyB" in down_keys(c), c)
check("攻击范围外怪不会追出范围", b._held == 0 and b._patrol_dir == 1,
      (c, b._held, b._patrol_dir))

print("\n[40c] 禁用技能：不出招，也不影响其它技能")
near_monster = [{"name": "Stump", "box": [690, 300, 750, 360], "conf": 0.9}]
b = make(mode="fixed")
b.cfg["skills"] = [dict(TEST_SKILL, enabled=True)]
b._was_fg = True
b._face = 1
settle(b)
c = step(b, m=near_monster, now=9100.0)
check("启用时正常出手", ATK in down_keys(c), c)
b.cfg["skills"][0]["enabled"] = False
c = step(b, m=near_monster, now=9200.0)
check("禁用后不出手", ATK not in down_keys(c), c)
check("禁用后不进候选", b._diag.get("cand_keys") == [], b._diag.get("cand_keys"))
check("旧配置没有 enabled 视为启用",
      bot.config.clamp_cfg({"skills": [{"key": ATK}]})["skills"][0]["enabled"] is True)

print("\n[41] 范围模式效率与防越界：密度选边、提前折返、短距贴近、预测制动")
area_view = [0.1, 0.0, 0.9, 1.0]
area_hud = [0, 0, 1366, 768]
right_far = [{"name": "Stump", "box": [820, 250, 880, 310], "conf": 0.9}]
left_near = [{"name": "Stump", "box": [390, 250, 450, 310], "conf": 0.9}]
b = make(mode="area")
b.cfg["mm_zone"] = Z
b._patrol_dir = -1
c = step(b, m=right_far, size=(1366, 768), dot=[0.5, 0.5],
         view=area_view, hud=area_hud, now=10000.0)
check("右侧怪多：原往左巡逻改为往右", b._patrol_dir == 1 and "right" in down_keys(c),
      (b._patrol_dir, c))
check("密度选边状态明确", "按怪物分布" in b.snapshot()[1]["act"],
      b.snapshot()[1]["act"])

b = make(mode="area")
b.cfg["mm_zone"] = Z
b._patrol_dir = -1
c = step(b, m=left_near + right_far, size=(1366, 768), dot=[0.5, 0.5],
         view=area_view, hud=area_hud, now=10000.0)
check("密度优势不足迟滞：保持原巡逻方向", b._patrol_dir == -1 and "left" in down_keys(c),
      (b._patrol_dir, c))

b = make(mode="area")
b.cfg["mm_zone"] = Z
b._patrol_dir = 1
c = step(b, m=[], size=(1366, 768), dot=[0.74, 0.5], now=10100.0)
check("靠近边界且前方无怪：提前折返不等撞墙",
      b._patrol_dir == -1 and "left" in down_keys(c), (b._patrol_dir, c))
check("提前折返状态明确", "提前折返" in b.snapshot()[1]["act"],
      b.snapshot()[1]["act"])

right_close = [{"name": "Stump", "box": [760, 250, 820, 310], "conf": 0.9}]
b = make(mode="area")
b.cfg["mm_zone"] = Z
b._patrol_dir = 1
c = step(b, m=right_close, size=(1366, 768), dot=[0.5, 0.5],
         view=area_view, hud=area_hud, now=10200.0)
check("技能带外很近的怪：短距离贴近", "right" in down_keys(c), c)
check("贴近状态明确", "短距离贴近" in b.snapshot()[1]["act"],
      b.snapshot()[1]["act"])

b = make(mode="area")
b.cfg["mm_zone"] = Z
b._patrol_dir = 1
step(b, m=[], size=(1366, 768), dot=[0.50, 0.5], now=10300.00)
step(b, m=[], size=(1366, 768), dot=[0.58, 0.5], now=10300.02)
c = step(b, m=[], size=(1366, 768), dot=[0.62, 0.5], now=10300.04)
check("预测制动：真实黄点尚未越线就先松朝外键",
      "right" not in down_keys(c) and b._diag.get("mm_wall") == 1
      and b._diag.get("pred_dot", [0])[0] > 0.75,
      (c, b._diag.get("mm_wall"), b._diag.get("pred_dot")))

print("\n[42] 打怪模式分类：经典范围 / 智能范围 / 运行中动态切换")
ids = [m["id"] for m in bot.config.BOT_MODES]
check("模式目录包含定点、经典范围、智能范围",
      ids == ["fixed", "area_classic", "area_smart"], ids)
check("模式 id 从配置映射到下拉值",
      bot.config.bot_mode_id({"bot_mode": "area", "area_style": "classic"}) == "area_classic"
      and bot.config.bot_mode_id({"bot_mode": "area", "area_style": "smart"}) == "area_smart"
      and bot.config.bot_mode_id({"bot_mode": "fixed"}) == "fixed")

b = make(mode="area")
b.cfg["mm_zone"] = Z
b.cfg["area_style"] = "classic"
b._patrol_dir = -1
c = step(b, m=right_far, size=(1366, 768), dot=[0.5, 0.5],
         view=area_view, hud=area_hud, now=10400.0)
check("经典范围：不按密度选边", b._patrol_dir == -1 and "left" in down_keys(c),
      (b._patrol_dir, c))
b = make(mode="area")
b.cfg["mm_zone"] = Z
b.cfg["area_style"] = "classic"
b._patrol_dir = 1
c = step(b, m=[], size=(1366, 768), dot=[0.74, 0.5], now=10400.0)
check("经典范围：不在靠近边界时提前折返", b._patrol_dir == 1 and "right" in down_keys(c),
      (b._patrol_dir, c))

b = make(mode="area")
b.cfg["mm_zone"] = Z
b._patrol_dir = -1
step(b, m=right_far, size=(1366, 768), dot=[0.5, 0.5],
     view=area_view, hud=area_hud, now=10500.0)
check("切换前：智能范围已按密度转向", b._patrol_dir == 1, b._patrol_dir)
b.cfg = bot.config.clamp_cfg(dict(b.cfg, area_style="classic"))
b._patrol_dir = -1
b._smart_left, b._smart_right = 2.0, 0.0
b._area_speed_u_s = 0.5
b.update_cfg({"area_style": "classic"}, save=False)
check("动态切换后：密度分和速度预测清零",
      b._smart_left == 0 and b._area_speed_u_s == 0, (b._smart_left, b._area_speed_u_s))
c = step(b, m=right_far, size=(1366, 768), dot=[0.5, 0.5],
         view=area_view, hud=area_hud, now=10500.2)
check("动态切到经典范围：立即按经典策略走",
      b._patrol_dir == -1 and "left" in down_keys(c), (b._patrol_dir, c))
step(b, m=[], size=(1366, 768), dot=[0.8, 0.5], now=10500.4)
step(b, m=[], size=(1366, 768), dot=None, now=10501.0)
check("经典范围：黄点丢失 0.5s 后旧墙失效（fail-open）",
      b._diag.get("mm_wall") is None, b._diag.get("mm_wall"))

print("\n通过 {} / {}".format(ok, ok + fail))
sys.exit(1 if fail else 0)
