# 给代码 Agent 的项目指南

本文件与 AI 工具厂商无关，适用于支持 `AGENTS.md` 的 Agent。修改前请先阅读相关代码：
项目正在逐步重构，并非所有模块都已经符合目标架构。

## 项目用途

MapleStoryFarm 是运行在 Windows 上的 FastAPI WebUI：抓取游戏或模拟画面，识别画面内容，
并可发送键盘、鼠标输入。改动时优先保护输入安全和用户已有配置，不要为了结构整齐而改变行为。

## 目录与入口

| 路径 | 职责 |
| --- | --- |
| `启动.bat`、`scripts\` | 面向用户的启动、调试、环境安装和打包入口。 |
| `webui\server.py` | 生产环境的应用装配、路由注册和启动顺序。 |
| `webui\web\app.py`、`webui\web\routes\` | FastAPI 应用创建、访问控制和 HTTP 接口。 |
| `webui\capture\` | Windows 窗口查找、抓屏及调试画面。 |
| `webui\vision\` | 人物、怪物、小地图、状态条识别和画面标注。 |
| `webui\bot\`、`webui\runtime\botrun.py` | 挂机决策，以及决策与状态、输入的运行时连接。 |
| `webui\inputs\` | 软件注入、硬件 HID 和虚拟机输入出口。 |
| `webui\runtime\` | 运行时协调，包括挂机、导航与测谎。 |
| `webui\navui\`、`nav\` | 导航调试界面、规划、定位和地图处理；地图数据缺失时导航可停用。 |
| `webui\infra\` | 路径、角色配置、生命周期等基础设施。 |
| `webui\index.html`、`webui\static\` | 主页及已提取的前端资源；`m.html` 是手机页。 |
| `lie_detector\`、`lie_detector_assets\` | 测谎跟踪、训练、评估及资源。 |
| `mapdata\` | 导航地图数据；新检出的仓库不一定包含本地地图。 |
| `tools\`、`tests\` | 本地工具、模拟器与自动化测试。 |
| `build_exe.py`、`build_simulator.py` | 服务与模拟器的 PyInstaller 打包脚本。 |

## 设计思路与约束

- 保持单进程。优先使用职责明确的小服务、构造函数注入和统一装配入口；不要让业务代码
  自行查找全局依赖容器。纯计算逻辑不必为了形式强行包装成服务。
- `webui\server.py` 装配 FastAPI 应用和 `ApplicationServices` 生命周期。仅导入或构造
  应用不能启动抓屏、后台线程或连接输入设备。资源由生命周期按顺序启动、逆序关闭；
  改动时验证重复启停及启动失败清理。模型预热和设备操作可能耗时，关闭失败要明确报错。
- `webui\infra\profile_service.py` 通过注入的仓库、上下文、停止和重载接口编排角色操作；
  `profile_wiring.py` 装配现有适配器，`profile_runtime.py` 协调参与者。其他模块仍有
  全局状态和直接导入：这是当前实现，不代表已经完成全项目解耦。
- 保持角色数据隔离和切换行为：切换前停止自动任务，停机超时不得加载新角色；保留失败
  回滚及回滚失败的明确报错。切换角色或重启服务后不得自动恢复挂机输入。
- 后台运行依赖线程、锁和角色切换协调。修改时保持状态所有权和同步语义；避免新增对其他
  模块私有锁和可变内部状态的访问，逐步迁移到状态拥有者提供的快照和注入接口。
- 真实输入可能影响正在运行的游戏：保留前台与权限检查，停止时释放按键，自动测试使用
  替身。未获用户同意，不要在真实游戏或物理设备上执行操作。
- `webui\defaults\` 是受版本管理的配置模板。角色运行数据位于数据根目录的
  `profiles\<id>\`；可用 `MAPLE_DATA_DIR` 隔离。未经明确要求，不改变现有数据、迁移、
  API 响应或启动脚本的兼容行为。
- 拆分前端资源时，同步维护资源路由、`/api/ver` 和 `build_exe.py` 的打包收集，并分别
  验证源码与打包路径。

## 验证方式

使用项目 `.venv`；导入运行时模块的测试要使用临时 `MAPLE_DATA_DIR`，不能指向用户正在
使用的配置。以下是在仓库根目录运行的 PowerShell 示例：

```powershell
$env:PYTHONUTF8 = '1'
.\.venv\Scripts\python.exe -m unittest discover -s tests -p test_lifecycle.py
.\.venv\Scripts\python.exe -m unittest discover -s tests -p test_profiles.py
.\.venv\Scripts\python.exe -m unittest discover -s tests -p test_lie_capture.py
node --test tests\test_profile_panel.js
```

`tests\test_bot.py` 和 `tests\test_navfeature.py` 是独立脚本，不是 `unittest` 模块。
`tests\test_headless.py` 覆盖更广的模拟流程，运行前先检查依赖和执行行为。真实游戏、
HID、GPU、抓屏性能及 exe 打包效果仍需设备验证；明确报告失败和未运行的检查。
