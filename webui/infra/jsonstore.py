# -*- coding: utf-8 -*-
"""JSON 配置的读写基元：各功能的配置文件都经这里落盘。

以前 masks / bars / navdbg 各写了一遍「写临时文件再替换」，其余几份配置
（botconf / detconf / charconf / ui）是直接覆盖写——写到一半断电或被杀，
留下的半截 JSON 下次启动读不出来，配置就回到默认值。统一成一处之后全部
是原子写。

清洗 / 默认值仍由各功能自己负责（每份配置的字段和取值范围都不一样），
这里只管「读出来」和「完整地写进去」。
"""
from __future__ import annotations

import json
import os
from pathlib import Path


def read_json(path, default=None):
    """读 JSON；文件不存在或内容损坏时返回 default（不抛异常）。"""
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def write_json(path, data, indent=2):
    """原子写：先写同目录的临时文件再 os.replace，不会留下半截 JSON。

    失败时抛 OSError，由调用方决定是提示用户还是忽略。
    """
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=indent),
                   encoding="utf-8")
    os.replace(tmp, path)
