# MapleStoryFarm 项目长期记忆

## 用户约定（必须遵守）

- **每次改动完代码就立刻 `git commit` 一次**，不要攒着等用户说"提交"。
  提交信息用中文，前缀沿用 `feat:` / `fix:` / `style:` / `refactor:` / `memory:`。
  分支是 `dev`，只在本地提交，不主动 push（除非用户要求）。
- **每次改完 webui/ 都跑 `python tools/test_headless.py`，提交前必须全绿**
  （无头全链路自测：合成画面+假YOLO+录音按键，~30s，不依赖游戏/模型/硬件，
  不碰仓库真实配置——数据被 MAPLE_DATA_DIR 指到临时目录）。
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
  软件注入必须与游戏同级权限，否则 `SendInput` 被 UIPI 丢弃 —— 没小板时用
  根目录 `以管理员启动.bat` 起服务。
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
