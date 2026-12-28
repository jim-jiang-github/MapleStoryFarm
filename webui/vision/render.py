# -*- coding: utf-8 -*-
"""画面叠加与编码：人物标记、技能范围框、JPEG 编码。"""
import time

import cv2
import numpy as np

from runtime import botrun
from runtime import uistate
from vision import charfinder
from vision import detector
from vision import statusbars
import bot as botmod
import settings


CHAR_COLOR = (255, 200, 0)      # BGR 天蓝，和识别框（绿/红/怪种色）都区分得开


BOT_RANGE_ON = (0, 190, 255)    # BGR 橙黄：挂机在跑
BOT_RANGE_OFF = (0, 140, 210)   # 暗一档的橙：挂机关着也画——灰色在岩石背景上
                                # 根本看不见，之前就吃过这个亏（框“凭空消失”）
BOT_JUMP_ON = (255, 210, 0)     # BGR 青：跳放框。跟地面框区分开色，两块重叠时
BOT_JUMP_OFF = (205, 170, 0)    # 也一眼看得出哪条框是哪套范围。


def _dash(img, p1, p2, color, thick=1, seg=9):
    """画虚线：cv2 没有现成的虚线，按长度切段画。"""
    x1, y1 = p1
    x2, y2 = p2
    n = int(max(abs(x2 - x1), abs(y2 - y1)) / (seg * 2)) + 1
    for i in range(n):
        t0 = 2 * i / (2 * n)
        t1 = (2 * i + 1) / (2 * n)
        cv2.line(img, (int(x1 + (x2 - x1) * t0), int(y1 + (y2 - y1) * t0)),
                 (int(x1 + (x2 - x1) * t1), int(y1 + (y2 - y1) * t1)),
                 color, thick, cv2.LINE_AA)


def draw_skill_ranges(img, box):
    """把每个技能的攻击范围画在人物旁边：地面框实线、跳放框虚线。

    框 = 人物身体中心 ± [左,右,上,下] 偏移（bot.skill_rects 换算），bot 出手
    就是按这些矩形与怪物框求交判断的——所见即所打。标签 SK1/SK2… 对应面板
    技能列表的顺序（= 技能使用顺序），带 J 的是跳放框（怪在里面但不在实线框里
    时会跳起来放）。最多画 6 个，再多糊成一团。

    面板上点选了某张卡（UI 状态 skill_focus）就**只画那一张**：调范围的时候
    几层框叠在一起根本分不清哪条是自己拖的那条。选中只是显示过滤，bot 打击
    照旧看全部技能——别把这两件事混了。

    蓝量不够的技能不画。选中的那张恰好放不出来时，预览退到「可释放技能里
    排序第一」的那张，避免画面上还挂着 SK2 看着像马上能打，实际按出去没反应。

    方向（dir）只有两种：以人物为中心（左右对称）、正前方（从人物身体中心
    往前）。框本身**永远跟着朝向翻**：框是「朝右时」的形态，人物朝左就整体
    镜像（见 bot.skill_rects）。对称的框翻不翻看着一样，正前方的框才会明显
    换边——挂机关着、手动走路时也一样。朝向还没读到（0）就按朝右画。
    """
    cfg, st = botrun.game_bot.snapshot()
    skills = [s for s in (cfg.get("skills") or [])
              if s.get("key") and s.get("enabled", True)]
    if not skills:
        return img
    # 面板上点选的那个技能：画面上只画它这一个（地面实线 + 跳放虚线），调范围
    # 时不会被别的技能的框盖住。没选中（-1）或者那个技能已经删了 → 照旧全画。
    raw = cfg.get("skills") or []
    # 预览直接读当前蓝量。挂机完全关着时 bot 状态不刷新，拿 game_bot 的
    # status.mp 会看到旧值，技能可用性就会和画面上真实血蓝条对不上。
    with statusbars.bar_lock:
        bar_vals = statusbars.bar_state["values"]
        bar_valid = statusbars.bar_state.get("valid", {})
        mp = bar_vals.get("mp") if bar_valid.get("mp", True) else None
    usable = [i for i, sk in enumerate(raw)
              if sk.get("key") and sk.get("enabled", True)
              and botrun.game_bot._skill_mp_ok(sk, mp)]
    with uistate.ui_lock:
        focus = int(uistate.ui_state.get("skill_focus", -1))
    focus = focus if 0 <= focus < len(raw) else -1
    # 面板上的编号是「配置里的第几张卡」（没设键位的那张也算一张），所以按原始
    # 下标遍历、只跳过没键位的——不然面板写着 SK2、画面上却标 SK1。
    if focus >= 0:
        order = [focus] if focus in usable else usable[:1]
    else:
        order = usable
    on = cfg["on"]
    color = BOT_RANGE_ON if on else BOT_RANGE_OFF
    h, w = img.shape[:2]
    face = int(st.get("face") or 0)
    if not on:
        # 挂机关着的时候 bot 不跑，它那份朝向停在上一次不动了：改用在找人线程里
        # 一直观测到的朝向（observe_face），这样你手动按方向键走，框也会跟着翻。
        with charfinder.char_lock:
            face = int(charfinder.char_state["face"] or 0)
    k = botmod.skill_scale(cfg, (w, h))   # 和 bot 决策用同一个系数，所见即所打
    for i in order[:6]:
        sk = raw[i]
        if not sk.get("key"):
            continue                       # 没录键位的卡画不出东西，跳过但保留编号
        # 箭头只给「不对称的框」看：正前方的框朝左朝右是两个位置，标个方向
        # 才知道现在画的是哪一边。以人物为中心的框翻不翻一模一样，标了反而吵。
        g0 = sk.get("ground") or (0, 0, 0, 0)
        asym = abs(float(g0[0]) - float(g0[1])) > 1.0
        arrow = ""
        if asym:
            arrow = " <-" if face < 0 else " ->"
        tag = f"SK{i + 1}"
        # 判定框和 bot 用同一份（朝向镜像/对称展开都在这一个函数里，
        # 画的和打的永远不会对不上）
        g, j = botmod.skill_rects(sk, box, face, k)
        rects = [(False, g)] + ([(True, j)] if j else [])
        for is_jump, rc in rects:
            x1, y1 = max(2, int(rc[0])), max(2, int(rc[1]))
            x2, y2 = min(w - 3, int(rc[2])), min(h - 3, int(rc[3]))
            if x2 - x1 < 6 or y2 - y1 < 6:
                continue                   # 贴边/太扁就别画成一坨
            thick = 2 if (on and not is_jump) else 1
            # 跳放框换个颜色：和地面框同色时两块叠在一起分不清哪条是哪条，
            # 调范围的时候根本看不出改的是哪个。
            jcol = BOT_JUMP_ON if on else BOT_JUMP_OFF
            rc_col = jcol if is_jump else color
            if is_jump:
                _dash(img, (x1, y1), (x2, y1), rc_col, thick)
                _dash(img, (x1, y2), (x2, y2), rc_col, thick)
                _dash(img, (x1, y1), (x1, y2), rc_col, thick)
                _dash(img, (x2, y1), (x2, y2), rc_col, thick)
            else:
                cv2.rectangle(img, (x1, y1), (x2, y2), rc_col, thick, cv2.LINE_AA)
            label = tag + ("J" if is_jump else "") + arrow
            (tw_, th_), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
            tx = max(4, min(x1 + 4, w - tw_ - 6))
            ty = y1 - 4 if y1 - 4 > th_ else y2 + th_ + 4
            cv2.rectangle(img, (tx - 3, ty - th_ - 3), (tx + tw_ + 3, ty + 2), detector.TXT_BG, -1)
            cv2.putText(img, label, (tx, ty - 1), cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                        rc_col, 1, cv2.LINE_AA)
    return img


def overlay_char(img):
    """把人物标记画到画面上（原地修改并返回）。

    人物用和怪物同款的识别框样式：由名字牌框推导出身体框，整框框住人物本体，
    顶上挂 ME 标签（分数即模板匹配置信度）。名字牌本身再画个 1px 细框，方便
    确认模板匹配到的到底是哪块像素。以前的「小框 + 箭头指向身体」不要了——
    框直接盖住身体就不需要箭头再指一遍。
    """
    with charfinder.char_lock:
        box = charfinder.char_state["box"]
        score = charfinder.char_state["score"]
        ts = charfinder.char_state["ts"]
    if box is None or ts <= 0 or time.time() - ts > charfinder.CHAR_LOST_AFTER:
        # 识别不到人物：ME 标记和技能范围都不画。锚点造假的活（画面中心
        # 假锚点）已经不干了——bot 此时在往识别区中间走等人回来，不出手，
        # 画个框只会让人误以为还在按那个位置打。
        return img
    h, w = img.shape[:2]
    # 名字牌细框（1px）：模板实际命中的位置，标定/换图时用来肉眼核对
    px1, py1, px2, py2 = (int(v) for v in box)
    cv2.rectangle(img, (max(1, px1 - 2), max(1, py1 - 2)),
                  (min(w - 2, px2 + 2), min(h - 2, py2 + 2)), CHAR_COLOR, 1)
    b = botmod.char_body_box(box)
    x1, y1 = max(1, int(b[0])), max(1, int(b[1]))
    x2, y2 = min(w - 2, int(b[2])), min(h - 2, int(b[3]))
    tag = f"ME {score:.2f}"
    (tw_, th_), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
    ty = y1 - 6 if y1 - 6 > th_ else y2 + th_ + 6
    cv2.rectangle(img, (x1 - 4, ty - th_ - 4), (x1 - 4 + tw_ + 4, ty + 2), detector.TXT_BG, -1)
    cv2.putText(img, tag, (x1 - 2, ty - 1), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                CHAR_COLOR, 1, cv2.LINE_AA)
    # 技能攻击范围：挂在人物标记上一起画，所以手机上看到的就是后台真正用的那个距离
    try:
        draw_skill_ranges(img, box)
    except Exception:  # noqa: BLE001
        pass                     # 画不画得出来都不该影响推流
    return img


def annotations_only(drawn, base):
    """只留标注：drawn 里和底图 base 不一样的像素保留，其余抹黑。

    各种叠加层（识别框、人物标记、状态条框、地形线）都是直接画在游戏画面上的，
    与其给每个画图函数加「画到空画布」的分支，不如画完后和底图比一遍——
    以后新增的叠加层自动生效。尺寸对不上（切分辨率的瞬间）就原样返回。
    """
    if base is None or base.shape != drawn.shape:
        return drawn
    diff = cv2.absdiff(drawn, base)
    mask = cv2.bitwise_or(diff[:, :, 0], diff[:, :, 1])
    mask = cv2.bitwise_or(mask, diff[:, :, 2])
    mask = cv2.threshold(mask, 0, 255, cv2.THRESH_BINARY)[1]
    return cv2.bitwise_and(drawn, drawn, mask=mask)


def encode(frame, width=None, quality=settings.JPEG_QUALITY):
    h, w = frame.shape[:2]
    if width and w > width:
        frame = cv2.resize(frame, (width, int(h * width / w)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return buf.tobytes() if ok else b""


def overlay_cursor(img, nx, ny):
    """在预览帧上画一个白底黑边的鼠标指针，位置使用归一化坐标。"""
    if not hasattr(img, "shape") or len(img.shape) < 2:
        return img
    h, w = img.shape[:2]
    x = int(round(max(0.0, min(1.0, float(nx))) * max(0, w - 1)))
    y = int(round(max(0.0, min(1.0, float(ny))) * max(0, h - 1)))
    scale = max(0.8, min(1.6, w / 900.0))
    shape = np.array([
        [0, 0], [0, 18], [4.5, 13.5], [8.2, 21],
        [11.4, 19.5], [7.8, 12.2], [13.5, 11.8],
    ], dtype=np.float32)
    pts = np.rint(shape * scale + (x, y)).astype(np.int32)
    pts[:, 0] = np.clip(pts[:, 0], 0, max(0, w - 1))
    pts[:, 1] = np.clip(pts[:, 1], 0, max(0, h - 1))
    thickness = max(2, int(round(4 * scale)))
    cv2.polylines(img, [pts], True, (0, 0, 0), thickness, cv2.LINE_AA)
    cv2.fillPoly(img, [pts], (255, 255, 255), cv2.LINE_AA)
    return img


def encode_annotations_only(drawn, base, width=None, quality=settings.JPEG_QUALITY):
    """先按推流宽度缩图，再做标注差分，避免每帧对 1366×768 全图做逐像素比较。"""
    if width and drawn.shape[1] > width:
        h, w = drawn.shape[:2]
        nh = max(1, int(h * width / w))
        drawn = cv2.resize(drawn, (width, nh), interpolation=cv2.INTER_AREA)
        if base is not None and base.shape == (h, w, 3):
            base = cv2.resize(base, (width, nh), interpolation=cv2.INTER_AREA)
    return encode(annotations_only(drawn, base), None, quality)
