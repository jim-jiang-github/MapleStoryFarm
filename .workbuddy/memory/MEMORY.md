# MapleStoryFarm 项目长期记忆

## 用户约定（必须遵守）

- 改完代码**立刻 git commit**，中文信息，前缀 `feat:/fix:/style:/refactor:/memory:`；
  分支 `dev`，只本地提交不 push（除非用户要求）。
- 改完 webui/ 必须跑 `tools/test_headless.py` 全绿；改 nav/ 另跑
  `tools/test_nav_autopilot.py`。一律用 `C:\Python312\python.exe`（内置 3.13 缺依赖）。
  改了 navdebug/后端要提醒：重启管理员服务 + 浏览器 **Ctrl+F5**。
- `webui/bars.json`、`masks.json` 是跟踪文件，改动一起提交。
- **改 config 的 keys 元组 / navdbg.html 文案时，务必搜一遍自测里的死字符串断言**
  （`"climb_cost")`、`"drop_through")` 等多次踩坑；keys 断言已改逐键 in 验证）。
- bat：`navdbg_admin.bat`/`go_top.bat` 必须全 ASCII + CRLF（S9 断言）；
  旧 `以管理员启动.bat` 是 GBK 编码，**别用 Edit 改**。

## 架构要点

- `webui/server.py`：FastAPI + mss 抓屏，只留 MJPEG `/stream`（H.264/HLS 已砍，
  别引回）；`/` 302 到 `/m`（`?full=1` 强开）。血条 % 由后端给，前端只钳位。
- **游戏是管理员进程 → 服务必须管理员**（server.py `__main__` 自动
  `ensure_admin()` UAC 提权，`MAPLE_HEADLESS=1` 跳过），否则 SendInput 被
  UIPI 静默丢弃。窗口最小化/失焦没帧、读数≈0。`navdebug` 的
  `state()` 暴露 admin/sender_err。
- 按键出口 `bot.Sender`：默认管理员软件注入（CH9329 板已不应答退役）；
  hid-retry 绝不能放按键路径。`go_top.bat`/`nav_autorun_admin.bat` UAC 自提权。
- 定位链：MinimapLocator → Locator(ORB) → 优先 NamePlate
  （`nav/data/nameplate.png`「煎饼1987」模板匹配）；`player_world` 是人物中心，
  `anchor_dy=96` 还原脚底；**调纵向对齐优先改 name_dy，不是 anchor_dy**。
- `nav/wincap.py` 故意不 import `webui/server.py`（一 import 就开抓屏线程）。
- 调试服务在跑可 `curl 127.0.0.1:8765/api/navdbg/state` 拿 feet/step_i/
  last_res/pilot_trace 排查，不用等用户截图。

## 自动寻路 nav/（参数判据族）

- `NavGraph` 判据：`jump_dx_limit`（椭圆包络 + min_up + 垂直豁免）、
  `jump_up_for`（垂直/斜跳双峰值上限）、`jump_shape`（姿态约束）、
  `jump_safety`（规划余量）、`land_inset`/`drop_dx`/`drop_through`/
  `rope_jump_dx`/`rope_anchor`、`takeoff_inset`（起跳点离端点余量：
  **只加软代价不硬禁**，硬禁 ≥8px 会让 13~23px 窄台整图不可达）。
  **离线默认全旧行为零回归；单步页与 go_top.bat 用真机值
  78/105/58/30/20/safety12/tinset12/shape 开**。
- **跳跃姿态严格两档（2026-11-21，提交 060147c/afccdac）**：规划路线只走
  **正垂直(|dx|≤4) / 正45°(||dx|-rise|≤6)**，不要 30° 斜跳、歪 12px 伪垂直。
  `jump_shape_strict()` 管连边；`jump_shape()` 宽判据（vert12 / diag 斜率带
  0.50~1.80 / hop rise≤40 / flat / None）只管执行闸门与画面 `SHAPE!`
  （真机站位偏差需容差）。**关键：`_add_shape_anchors()` 按目标平台可站
  落点反推精确起跳点，xs/xt 都插进采样序列**（类似 rope_anchor），否则
  固定 40 网格凑不出 0/45°、A* 会绕 100+ 步；`SHAPE_LAND_INSET=0.8` 对
  姿态落点放宽内缩、锚点反推同系数（窄平台差 1~2px 就卡断短路线）。
  真机 15步→18步 cost 1001→982，两跳 (40,-42.6)/(0,-76.7)。页面勾选
  `jumpshape`、CLI `--jump-shape`。
- 真机标定：垂直跳峰值 ~78px、水平跨 ≤105px、斜跳峰值 ~58、min_up=30。
  trial1~4 轨迹在 `.image/nav/go_top/`（gitignore）留作重放基线**别删**；
  改控制逻辑前先用 `track.jsonl` 重放验证假设（曾凭猜测改动被重放证伪回退）。
- 执行层：Pilot（cruise 连续巡航、在线测速 speed_brake、walk_lead/jump_lead、
  **跳板边缘保护（提交 4790ddf + 0c3eb26）**：`NavGraph.steps()` 把
  `edge_lo/edge_hi`（平台 x 范围）与 `to_jump` **写进 step 本身**——别再用
  `plan[i+1]` 判断下一步动作，巡航分段/单步页会让它恒 False（踩过坑）；
  跳板接近步紧容差 + 取消越线捷径；`edge_slow`（默认 60px）贴边改短脉冲
  点按降速微调（note 标 S）；jump 步起跳前 `jump_align`（默认 10px）预对齐，
  已越过起跳点立刻起跳绝不走回头路；`_cruise_span` 把跳板前最后一个
  walk 拆出单独成段、先校对归零再微调；`takeoff_inset`（默认 12）把
  起跳点离端点 <12 的 jump 标 `takeoff_edge`，navdebug **禁止它快续**、
  强制松键站稳再跳（真机「快续 2px 进 JUMP 滑出端点」事故），
  爬绳对齐锁存/绳底悬空补跳 0.7s、drop through/漂移）+ AutoRunner +
  navdebug（快续 CHAIN_ANY_DEV、`_plan_reusable`、振荡防护、微步活锁 3 层
  修复、卡死/落点跑偏自动纠错重规划、执行轨迹 pilot.trace）。**speed_brake
  离线必须 0**（SimWorld 无惯性）。
- 「参数没效果/还是掉下去」先 `curl 127.0.0.1:8765/api/navdbg/state` 看
  pilot_trace + log，确认事故发生在哪个 action，别急着调参数值。
- 诚实边界：离线仿真只证明控制自洽，**不是像素级游戏物理**；真机参数必须真机
  试跑校准。绳底悬空排查：live state 看 keys/up + need_jump + rised。
- 自测基线（2026-11-22 末）：headless **318 ok**、nav_autopilot **218 ok**
  （N24 takeoff_inset 全绿，0 fail）。「要参数不要那么贴边」先离线验证硬约束：
  硬禁 ≥8px 会 inf，正解是软代价 + 执行兜底。

## 其他

- `ScreenTrackerApp/`（用户自加测谎仪用）未提交，**别动**；`lie_detector_assets/`
  是客户端解包的测谎图集（详见 2026-11-17 日志）。
- `webui/navdbg.json` 在 DATA_DIR（gitignore），缺键由 `_merge_saved` 补默认。
- 详细过程查 `.workbuddy/memory/YYYY-MM-DD.md`。
