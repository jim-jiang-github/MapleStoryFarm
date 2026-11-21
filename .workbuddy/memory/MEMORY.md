# MapleStoryFarm 项目长期记忆

## 用户约定（必须遵守）

- **每次改动完代码就立刻 `git commit` 一次**，不要攒着等用户说"提交"。
  提交信息用中文，前缀沿用 `feat:` / `fix:` / `style:` / `refactor:` / `memory:`。
  分支是 `dev`，只在本地提交，不主动 push（除非用户要求）。
- **每次改完 webui/ 都跑 `python tools/test_headless.py`，提交前必须全绿**
  （无头全链路自测：合成画面+假YOLO+录音按键，~30s，不依赖游戏/模型/硬件，
  不碰仓库真实配置——数据被 MAPLE_DATA_DIR 指到临时目录）。
  改 nav/ 另跑 `tools/test_nav_autopilot.py`（已挂进 test_headless 的 S8）。
  一律用 `C:\Python312\python.exe`（内置 3.13 缺 uvicorn/fastapi/mss/win32）。
- 运行时数据文件 `webui/bars.json`、`webui/masks.json` 是被跟踪的，改动一起提交。
- 改完 `webui/index.html` 后，页面有热更新；提醒用户 **Ctrl+F5** 强刷。

## 架构要点

- `webui/server.py`：FastAPI + mss 抓屏。`/stream`（MJPEG，本地 30fps）、
  `/api/snapshot`（单张，手机 /m 用）、`/api/stats`、`/api/bars`、`/api/motion`。
- 页面分工：`webui/index.html` 本地（带屏蔽区编辑、标定）、`webui/m.html` 手机省流版；
  公网访问 `/` 会 302 到 `/m`（`?full=1` 强开主页面）。
- 血条量测：`measure_bar` → `slot_bounds` 找整条槽当分母；`%` 由后端给，
  前端只钳位不要再乘 100。
- 已彻底砍掉 H.264 / HLS / MSE 那条链路，只留 MJPEG。别再引回来。
- 抓屏前提：游戏窗口必须在前台且可见，否则读数会接近 0（`/api/window/focus` 可前置）。
- **游戏进程以管理员身份运行**：普通权限的服务无法 `ShowWindow(SW_RESTORE)` 还原它的
  窗口（UIPI 拦），只能手动点任务栏；要做自动还原就得用管理员身份起服务。
  窗口最小化时 `IsIconic=1`、rect(-32000,-32000)、client 0×0，一切叠加层都不画（没帧）。
- 按键出口 `bot.Sender`：auto/hid 扫不到 CH9329 就自动回落 `SendInput`，重连在
  后台 `hid-retry` 线程（**绝不能放按键路径**，`find_port` 每个口要 0.25s）。
  `Sender("soft")` 在 soft 模式下不扫串口/不起重连，还会检查 SendInput 返回值。
- **默认出口已改成管理员软件注入**（2026-11-20，提交 `7a35a80`）：CH9329 小板
  后来不应答（COM5 在但 `find_port()=None`），用户拍板换方案。游戏是管理员进程，
  普通权限服务的 `SendInput` 被 UIPI 静默丢弃 → **服务本身必须管理员**。
  一键脚本都 UAC 自提权：`go_top.bat`（真机自动跑，默认 `--input soft`）、
  `navdbg_admin.bat`（以管理员起 WebUI 服务，供 `/navdbg` 单步页用）。
  **2026-11-20 起 `webui/server.py` 自己也提权**：`__main__` 在确认要起服务后
  调 `ensure_admin()`，非管理员自动 `ShellExecuteW(runas)` 重启自己并带
  `--elevated` 防死循环；`MAPLE_HEADLESS=1` 跳过（自测不弹 UAC）、frozen exe
  兼容、已是管理员不重复弹。所以**任何一种启动方式**（`启动预览.bat`、
  `python webui/server.py`、双击 exe、`navdbg_admin.bat`）都会得到管理员服务，
  不再必须记专门的 bat。启动横幅打印 `admin -> YES/NO` 与带 `?k=token` 的地址。
  `need_elevation()` 是纯判定函数，自测可直接调。
  `webui/navdebug.py` 的 `step()`/`_make_sender` 双重预检，非管理员直接拦住并提示；
  `state()` 暴露 `admin`/`sender_err`，页面顶部显示权限。
  旧 `以管理员启动.bat` 是 GBK/ANSI 编码，**别用 Edit 改它**（会破坏中文文件名）。
- CH9329 历史记录（现在不默认用）：串口端 `COM5` CH343 `1A86:55D3`，
  HID 端 `VID_1A86&PID_E12A` 被系统当成真 USB 键盘 → 普通权限即可发键，不用 UAC。
  坑：`find_port()` 返回 None 不一定是芯片不应答 —— 旧预览服务的 hid-retry 线程
  会独占 COM5（`PermissionError 13`），`probe()` 又吞异常。这次两条都排除了
  （串口能开、服务没占），就是芯片没应答。
- `ScreenTrackerApp/`（用户自加，用来过测谎仪小游戏）：框选区域→YOLO( best_ft3.pt,
  white_shape/vortex/bg_shape 三类)→150Hz 弹簧鼠标平滑跟随；配套 tools/lie_sim.py
  （合成素材）与 tools/lie_survey.py（真实录像巡检）。截至 2026-11-17 这些文件
  尚未 git 提交，用户说"只是告知"，不要主动动它。
- `lie_detector_assets/`：从本机客户端（Unity 版，`mxdclassic/Maplestory_Classic_Data/
  StreamingAssets/aa/w/`）解包的谎言探测仪 UI 图集 figureTrackingLieDetector_0.png
  （2048²，数字/开始/成功/失败动画帧，56 帧矩形数据在 .tmp_sim/lie_asset_rects.json）
  + 背景 tile + wzjson 结构 dump + 绿色瞄准镜光标 green_cursor_icon.png（38x38，
  GameObject 名字叫 "17"，同 bundle 有 normal/mouseOver/pressed 37x37 光标三状态；
  测谎小游戏会把鼠标换成这个光标）。客户端 UI 是 SpriteSheet/CN/UI 组，
  音效在 Sound/MiniGame/figureTrackingLieDetector/（FSB，未导出）。
  对话框说明文字不在资源里（运行时下发），窗口九宫格皮肤在 atlas bundle 的
  无分组 Sprite（nw/ne/sw/se 9x9 + n/s/e/w + c）。

### 自动寻路 `nav/`（2026-11-20 落地，提交 4f22314 / d9e0bdc）
- 数据 `nav/data/102000000/`（全景/小地图 canvas/map.json/minimap.json），
  世界坐标与全景像素 1:1。两级定位：`MinimapLocator`（HUD 小地图 1:1 模板匹配
  黄点→粗世界坐标）→ `Locator`（全景局部跟踪，冷启动 ORB）→ `CharPlate`
  （蓝色称号牌精定位人物）→ `NavPipeline.update(frame)` 给 `player_world`。
- **`player_world` 是人物中心/黄点，比脚底高约 96px**；NavGraph 节点是脚底坐标，
  规划前用 `anchor_dy=96` 还原。这个值是标定值，真机上线前用 `--once` 的
  `feet_ground_gap` 校准（站稳时应≈0）。
- `NavGraph`：foothold 采样节点 + walk/jump/drop/climb 边；15/15 绳梯连通，
  `jump_feasible` 椭圆物理包络只连跳得上的边；`steps()` 出结构化步骤。
  `graph.path()` 从右下角到 `top_goal()` 可达。
- `Pilot`（steps→按键状态机，`_apply` 集合差只发变化、Alt 短脉冲、落稳即完成）
  + `AutoRunner`（依赖注入 observe/send/fg/focus，失焦/丢失即 `release_all`，
  jump/climb/drop 后从实际位置滚动重规划）+ `SimWorld`（离线抛物线假游戏，
  与规划器椭圆模型互为独立校验）。离线 7 组鲁棒性全部 `reached`。
- **`nav/wincap.py` 故意不 import `webui/server.py`**（那模块一 import 就开抓屏
  线程/FastAPI app/写真实配置）。真机入口 `tools/nav_autorun.py` 三模式：
  `--once` 单帧校准（NavPipeline 必须 `quiet=True` 否则 stdout 被 `[nav]` 打印
  污染成非 JSON）、`--dry-run` 纯离线、真机（管理员 + `fg()` 前台闸门 +
  退出补 HID 全零帧）。一键启动：`go_top.bat`（UAC 自提权，默认 `--input soft`
  管理员软件注入，写 `track.jsonl`+叠图+`report.json` 到 `.image/nav/go_top/`）；
  `nav_autorun_admin.bat` 同样 UAC 提权但可自己传参（`--input` 默认也已改成 soft）。
- **`nav/minilocator.py` HUD 自适应**：标定基于 1368×800，真机窗口 1366×768 时
  HUD 面板会整体上移约 30px 且边框从粉红变蓝白 → `_find_hud` 失败 → 写死参考框
  框到主画面 → conf 0.95→0.17 → 只能退化 ORB。修法：`_auto_hud` 用「1:1 匹配置信」
  滑窗找回内容区（±40px）+缓存，`_box_conf` 在 reprobe 时复核缓存框避免每帧全扫。
  真机帧 conf 回到 0.964、稳态 ~1ms/帧。改这段务必跑 test_nav_autopilot 的 N8。
- 诚实边界：离线仿真证明控制软件自洽，**不是像素级游戏物理**。2026-11-20
  四次真机试跑（`.image/nav/go_top/trial1~4`，gitignore）均未到顶：爬升
  423/270/20/219px，分别暴露爬绳 x 抖动、绳顶硬等规划端点、卡 `x≈1343`
  跳不上去的台阶（43 次重规划原地打转）。据此加了爬绳对齐锁存/运行时补跳/
  站稳即完成、失焦 `focus_lost`、**只看 x 的** `no_progress` 停机（提交 64e180c）。
  **下一步要校准真实跳跃物理**：`jump_feasible` 椭圆包络、空中方向键时序、
  Alt 脉冲时长、平台端点与跳跃边方向。真机 `trial*` 轨迹留作重放基线，别删。
- **跳跃物理已可校准**（提交 7d10dd5）：`NavGraph(md, jump_up=...)` /
  `tools/nav_autorun.py --jump-up`；默认 120 是离线标定，真机实测单跳峰值只有
  **78px**。`--jump-up 78` 真机爬升 284px（min_y 1648，优于默认 219px/1713），
  但仍卡下一级台阶；`--anchor-dy 153` 补定位 57px 偏差反而更差（78px），别再试。
  顺带修了双向 jump 边只查正向、漏查反向（往上跳）可行性的真 bug。
  **改控制逻辑前务必先用录下的 `.image/nav/go_top/*/track.jsonl` 重放验证假设**
  —— 曾凭摘要猜「跳跃顶点误判落地」，加了 strict_landing 后离线回归 13 项，
  重放证伪后已全部回退。
- **水平跳距也必须独立校准**（提交 2f03ca5）：`JUMP_DX=165` 曾写死且与
  `jump_up` 解耦 → 只把 `jump_up` 调到 42 时 dy≈0 平跳仍放行 177px，连出
  `dx=-149,dy=-1` 这种真机跳不到的边（用户截图）。真机轨迹统计：**水平从未
  成功跨过 >105px**。现 `NavGraph(md, jump_up=, jump_dx=)` 双参数、
  `jump_dx_limit()` 是连边 / steps 的 `dx_max` / 画面判断框共用的唯一判据；
  离线默认仍 120/165（零回归），**单步页与 go_top.bat 用真机值 78/105**。
  可达性实测 up=42/dx=105 仍有 93~125 步到顶端，不会规划成不可达。
  单步页青蓝框 = 以当前脚底为原点的跳跃可及范围，目的点超框变红
  `OUT OF REACH` + `NEED dx/dy LIM=`；改跳跃参数立即重建图并自动重规划。
- **落点内缩 / 最小起跳高度 / 名字牌精定位**（提交 6c95a0a）：
  `NavGraph(md, jump_up=, jump_dx=, jump_min_up=, land_inset=)` 四参数。
  `jump_min_up`（真机 30，离线 0）拒绝 `0<rise<min_up` 的矮台阶跳（跳跃是固定
  腾空高度，会越过）；夹紧到 `jump_up/2`，否则低上限时可行区间被压空、不可达。
  `land_inset`（真机 20，离线 0）要求 jump/drop 落点离平台端点有内缩，
  短平台放宽到中点；**双向 jump 边要单独复核反向落点**（both=True 会绕过）。
  `steps()` 带 `land_inset`/`land_safe`。四参数全开时边数 45149→11603 仍可达，
  离线仿真 min_y 1497→-311（改善）。
  人物定位改用 **`nav/data/nameplate.png`（「煎饼1987」55x18）模板匹配**：
  `NamePlate` 多尺度 TM_CCOEFF_NORMED + 局部 ROI + 锁定尺度，稳态 <1ms；
  `pipeline` 优先 nameplate → CharPlate → 小地图。名字牌→人物中心偏移
  `NAME_DX=26/NAME_DY=-75` 按匹配尺度归一化，页面 `name_dx/name_dy/name_on` 可调。
  **调人物纵向对齐优先改 name_dy，不是 anchor_dy**（两者解耦：name_* 给人物中心，
  anchor_dy 把中心还原成脚底）。蓝色称号牌在组队时会认错人，别再当首选基准。
- **一格标定长度 / 提前松键量**（提交 f8e8adf）：真机「点一次下一步实际比标定的
  一格长一点点」。`NavGraph(md, step_len=)`（默认 `SAMPLE=40`）改节点密度/每步 dx/
  目的点间距，config 改它会重建图 + `replan()`；`Pilot(send, tol={"walk_lead": x})`
  把提前量加到 `arrive_x`（提前松键抵消惯性过冲），下一步即生效、不重建图；
  `AutoRunner(..., walk_lead=)` 透传，`--step-len/--walk-lead` 进 `report.json`；
  页面顶部「一格」显示 `step_len / +walk_lead`。离线默认 40/0 零回归，
  `go_top.bat` 与单步页默认也是 `40/0`。
- `navdbg_admin.bat` 现在透传参数（`%*`，空参 `--default` 占位）、查 Python 依赖
  （numpy/cv2/win32gui/fastapi/uvicorn/mss）、横幅提示带 `?k=` 的地址与端口顺延；
  改它必须保持**全 ASCII + CRLF**（S9 有断言）。server.py 只有 `--open` 与
  `PREVIEW_PORT` 环境变量，**没有 `--port` 开关**。

### WebUI 单步调试页 `/navdbg`（2026-11-20，提交 2cfc5f2）
- `webui/navdebug.py` + `webui/navdbg.html`；`server.py` 只 `bind(grabber, encode,
  bring_to_front)` + `include_router`，**不反向 import server、不额外开抓屏线程**。
  首页右下角有入口（改了 index.html 要提醒 Ctrl+F5）。
- 后台 20Hz 抓帧→定位→标注 JPEG；A* 拆 steps，**路线按步骤分色**（已完成暗绿、
  当前步亮黄线+黄圈箭头、后续红+淡紫节点，不再整条画红）；`Overlay` 只画地形/
  绳梯（`show_path=False`），路径由 `navdebug._annotate` 按 steps 逐段画。图例里
  绳索/梯子颜色是 BGR→RGB 修正过的（原来写反成黄/蓝）。
  点「下一步」**先自动 `bring_to_front()` 并等 `is_foreground` 变 True 再执行**
  （前台切换是异步的，不等会让 `_tick` 第一帧就判失焦松键）；前置失败给提示让人
  手动点任务栏。只执行一个 step，跑完/stuck 立刻松键回 idle，不会自动连跑。
- 安全：默认 `input=none` 只读（要真动就在页面切 **软件注入 soft**）、只在游戏前台
  发键、失焦/定位丢失/**页面 2.5s 没轮询**都 `release_all`；`MAPLE_HEADLESS=1`
  不启后台线程。cv2 画中文会方框 → 图上文字全英文。
  **软件注入要求服务是管理员**：普通权限下 `step()` 直接拦住并提示，顶部「权限」
  显示红色「普通（注入会被拦）」；`state()` 有 `admin`/`sender_err`。现在
  `server.py` 启动自动 UAC 提权，`navdbg_admin.bat` 只是兜底之一，不是唯一入口。
- 默认 `jump_up=78`（与 go_top.bat 校准一致），参数可在页面改并写进 cfg。
  真机验证：conf≈0.968、38 步、标注 JPEG ~173KB、心跳自动停机。
  `tools/test_headless.py`：171 ok / 0 fail（S9/S10 放全文件末尾，避免 monkeypatch
  `nav.wincap` 扰动 S3/S4 后台线程按帧推进的时序 —— 放 S1 会偶发挂不同断言）。
  S4「朝左框」断言因后台线程覆写 `game_bot._status["face"]` 仍偶发，已加重采样
  加固（连跑 3 次全绿）。

### 斜跳峰值上限 / 绳梯锚点（2026-11-21 收尾提交 `eb79b78`）
- `NavGraph(md, jump_up_dx=, rope_anchor=)`：`jump_up_for(dx, up, up_dx)` 是
  唯一判据，|dx|≤`VERTICAL_JUMP_DX`(12) 的垂直跳用 `jump_up`，斜跳用更低的
  `jump_up_dx`（真机垂直跳峰值 ~76px，按住方向键的斜跳必然更低；
  `None` = 旧行为，离线零回归）。连边/双向复核/`steps()`/`reach()`/`_validate`
  全接入；单步页默认 58（夹紧 10..jump_up），CLI `--jump-up-dx`。
- `rope_anchor`：绳梯底/顶端在地面的精确落点按 foothold 补进采样序列
  （<6px 合并），路径正好走到绳子底下停住再爬，不受 `step_len` 网格偏移影响；
  默认关、**单步页默认开**，CLI `--rope-anchor`。`inset` 改用弧长 t 算，语义不变。
- 页面有 `jumpupdx` / `ropeanchor`、竖线橙色 `DXUP` 刻度；`config` 重建 keys
  含两个新参数，`_diagnose` 会建议「放开 jump_up_dx 到垂直上限」。
  **改 `config` 的 keys 元组务必搜一遍自测里的死字符串断言** —— 本次残留
  `'"climb_cost")'` 挂了 1 条，已改成验证 keys/old/rebuild/replan 四处。
- 自测最新基线：headless **248 ok / 0 fail**、nav_autopilot **149 ok / 0 fail**（N15）。
- 改了 `webui/navdebug.py` + `navdbg.html` → 重启管理员服务（UAC 用户点）+
  浏览器 **Ctrl+F5**；`navdbg.json` 缺的新键由 `_merge_saved` 补默认值。

### 斜跳上绳 rope_jump_dx + 来回振荡修复（2026-11-21，提交 7661116 / 565eb64）
- **振荡修复**：单步页自动寻路「两步间来回踏步」三根因——每步都整条 A*、
  快续距离含 y（feet 与节点纵向恒差 30px 使快续永不触发）、无振荡防护。
  改成 walk→walk 沿用旧路线（AutoRunner 同款）、快续只看 x（y 差 60px
  容差）、重规划方向交替+无净推进自动停机。
- **rope_jump_dx 斜跳上绳**：`NavGraph(rope_jump_dx=)` 给绳底同段地面
  离绳 ≤ 该值的节点连**只向上** climb 边（rise ≤ jump_up_for(d)-8 才连，
  代价 +30+0.2d）；Pilot climb 阶段 1 在 (16, 该值] 区间 `_rope_jump_grab`
  （朝绳方向+上+跳，净上升>20 锁存），阶段 2 补跳也朝绳推方向。
  单步页默认 60（夹 0..160，0=旧行为），状态条 RJ 字段，全链路接线。
- 测试识别抓绳边用 `a not in (info["bot"], info["top"])` 过滤（绳顶吸附
  节点 x 也可能偏绳 x 几像素，别用「x≠绳x」判断）；keys 断言已改成逐键
  in 验证，再加键不会再挂死字符串。
- 自测新基线：headless **255 ok / 0 fail**、nav_autopilot **157 ok / 0 fail**（N16）。

### 连续巡航 / 在线测速 / step_len 降级（2026-11-21，提交 `9b8a409`）
- **step_len 只是 A* 内部网格密度**，不再是「真机走一格多长」的标定项；
  执行层走路步长与它解耦。用户不用再调它（调太大节点变稀仍会断链）。
- **cruise（默认开）**：单步页自动寻路把连续同向 walk 合并成段，一次交给
  Pilot；Pilot 段内换步**不松方向键**（`_control` 里用下一步 dir 保持），
  段末（跳/爬/落/拐弯/终点）才松键 settling。`_cruise_span` 按
  action+dir 合并，dir=0 接缝不合并；`_tick` 段内 `step_done` 只同步
  `step_i = _cruise_start + pilot.i`，不 halt；段末 `plan_done` 一次推进
  整段步数。关 `cruise` = 旧行为一键回退。
- **在线测速**：Pilot 0.45s 滑窗（≥4 帧、SPEED_MAX=600 挡传送）只在
  平地 walk 且按住左右时采，`arrive_x = ARRIVE_X + walk_lead +
  speed*speed_brake`。状态条 `V:`、参数栏「实测速度 xx px/s」、
  `state()` 的 speed/cruise/cruise_n。`--speed-brake` / `--cruise` 进
  CLI 与 go_top.bat，report.json 记录。
- **⚠️ 诚实边界**：SimWorld 松键即停无惯性，`speed_brake=0.10` 离线会
  `no_progress`（起跳点偏后）；`cruise=True + brake=0` 仍 reached（791 帧
  优于旧 820）。speed_brake 只在真机启用、离线默认 0，**真机值必须真机
  试跑校准**，别用离线结果判定。页面/CLI 默认 0.10，走不到位调小或调 0。
- 自测最新基线：headless **268 ok / 0 fail**、nav_autopilot **168 ok / 0 fail**（N17）。

### 微步桥接活锁（2026-11-21，提交 `f20b8d5`）
- 微型桥接 walk（近邻节点 Δ≤几 px）一帧就「完成」→ 下一步是跳/爬/落时
  不满足 walk→walk 快续 → 校对 → 整条重规划又生成同一微步 → step_i 归零，
  后续动作永远执行不到。旧振荡防护只认方向交替，防不住同向循环。
- 三层修复（navdebug.py）：① 快续 `CHAIN_ANY_DEV=12` 任意动作（微步衔接）；
  ② `_plan_reusable(feet, nxt)` 沿用判定放宽到任意动作（walk 45px / 其他 20px /
  y 60px）；③ 连续 3 次重规划生成「feet 已在其 to 上」的零作用微步 → 停机提示。
- **复现教训**：离线建图在该处只有单节点、复现不出微步计划 —— 用户服务
  可能跑旧代码。排查真机问题先确认服务重启到最新，再对图。
- 自测基线：headless **273 ok / 0 fail**、nav_autopilot **168 ok / 0 fail**。

### 斜落漂移 drop_dx + 下穿软平台 drop_through（2026-11-21，提交 `7f19b1d`）
- **drop_dx_limit(dy) 唯一判据**：漂移 ∝ sqrt(高度)，drop_dx = 下落
  DROP_REF_H=120px 高度时按住方向键漂移的距离；None = 旧行为恒定
  DROP_DX=90（离线零回归）。端点斜落边 |dx| ≤ limit(dy)；下穿边从任意
  节点连正下方（|dx|≤36）仅当 drop_through。_near 搜索框半径要罩住
  limit(DROP_MAX)。
- steps() 的 drop 步带 `through`（from 非 _endpoint_nodes 即下穿），
  Pilot据此分派：through=原地按住下+0.15s 后点跳（0.55s 补跳）；
  常规=走出边缘方向+下空中漂移。
- 页面 drop_dx 默认 90（夹 0..400，0=旧行为）、下穿默认开；状态条 DD
  字段；重建 keys 含两者；CLI --drop-dx/--drop-through。
- 测试踩坑：Pilot 键名 "jump"（非 "alt"）；_control 直调前先 set_plan
  初始化 _y0；模拟下落 y 必须最终停住否则 _y_stable 永假。
- 自测基线：headless **274 ok / 0 fail**、nav_autopilot **175 ok / 0 fail**（N18）。
