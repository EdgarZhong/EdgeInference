"""
项目默认路径与运行常量。

本文件是仓库中“所有默认硬编码路径”的唯一归口位置。

设计约束：
- 与项目运行相关的默认仓库路径、权重路径、素材根目录，都只允许出现在这里。
- 其他 Python 模块一律通过 `huiyan_demo.config.load_demo_config()` 读取这些值，不再各自写死路径。
- 若项目迁移到其他机器或目录，优先修改本文件，而不是分散修改多个脚本。

说明：
- 这里保留的是“作者机器上的默认值”，便于当前项目直接运行。
- 若你将仓库推到云端或发给其他人，别人只需要改这一份文件即可完成本地适配。
"""

from __future__ import annotations

from pathlib import Path


# 当前演示仓库根目录。
# 这里以本文件位置反推出仓库根目录，避免再写一份本仓库自己的绝对路径。
PROJECT_ROOT = Path(__file__).resolve().parents[2]


# 外部训练仓库根目录。
# 该仓库中包含改造版 Ultralytics、训练权重、以及 `data_croped/` 配对图像数据。
EXTERNAL_REPO_ROOT = Path(r"D:/Code/DeepLearning/YOLO-Fusion-UA-Lite")


# 默认模型权重。
# 当前仍然指向比赛使用的双模态 OBB 权重。
DEFAULT_WEIGHTS = EXTERNAL_REPO_ROOT / "models" / "_tracked" / "attention_exp" / "Exp-C_SimAM" / "weights" / "best.pt"


# 默认素材根目录。
# 该目录只存放当前整理后的 curated 素材清单，不再使用旧的 `assets/samples/`。
DEFAULT_SAMPLES_DIR = PROJECT_ROOT / "assets" / "samples_curated"


# 默认模型输入尺寸。
# 与当前双模态 OBB 模型的训练尺寸保持一致。
DEFAULT_INPUT_WIDTH = 640
DEFAULT_INPUT_HEIGHT = 512


# 默认推理阈值。
DEFAULT_CONF = 0.25
DEFAULT_IOU = 0.75


# 默认设备策略。
# `auto` 表示运行时自动在 `cuda:0` 与 `cpu` 之间选择。
DEFAULT_DEVICE = "auto"


# 默认窗口标题。
DEFAULT_WINDOW_TITLE = "慧眼双眸演示系统 MVP"

