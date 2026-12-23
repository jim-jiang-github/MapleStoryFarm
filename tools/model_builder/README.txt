使用方法
--------
1. 把训练好的 best.pt 放到本文件夹，和「一键生成模型.bat」同级。
2. 双击「一键生成模型.bat」。
3. 等脚本跑完，会在本文件夹生成五个目录：
   amd_gpu / nvidia_gpu / cpu / cpu_fast / intel_gpu
4. 把五个目录复制到对应模型的目录：
   怪物检测：%%APPDATA%%\MapleStoryFarm\resources\models\monster_detector\
   测谎模型：%%APPDATA%%\MapleStoryFarm\resources\models\lie_detector\
5. 重启 WebUI 服务。

说明
----
- 可用于怪物检测、测谎等 Ultralytics YOLO .pt 权重。
- 输入尺寸从 .pt 内记录的 imgsz 自动读取，不需要手动传 --imgsz。
- amd_gpu、nvidia_gpu 直接复制原始 PyTorch 权重，只改 model.json 的推理设备。
- cpu、cpu_fast 是 OpenVINO INT8，使用 calibration 目录里的游戏截图做校准。
- cpu_fast 的尺寸按源尺寸自动缩放并对齐到 32 的倍数。
- intel_gpu 是 OpenVINO FP16。
- 本文件夹只能有一个 .pt 文件；脚本不会读取子目录里的 .pt。
- 测谎模型可把代表性测谎画面放到 calibration\lie_detector；怪物模型可放到 calibration\monster_detector。
- 没有专用目录时会使用 calibration 根目录里的图片。

环境依赖
--------
需要 Python 3.12，并安装项目依赖中的 ultralytics、torch、openvino、nncf。
脚本优先使用 `py -3.12`，没有时回退到 PATH 里的 `python`。
