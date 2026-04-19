"""
项目配置读取模块。

本模块的职责很单一：
- 从统一的 Python 默认配置文件读取演示系统配置；
- 解析项目根目录、外部模型仓库路径、默认素材目录等稳定参数；
- 为其他模块提供统一的、类型化的配置对象。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from huiyan_demo import path_defaults


@dataclass(slots=True)
class DemoConfig:
    """
    演示系统配置对象。

    字段说明：
- `project_root`：当前演示仓库根目录。
- `external_repo_root`：外部训练仓库根目录。
- `default_weights`：默认模型权重路径。
- `default_samples_dir`：本仓库内默认示例素材目录。
- `input_width` / `input_height`：模型输入尺寸。
- `default_conf` / `default_iou`：默认推理阈值。
- `device`：设备配置，支持 `auto` / `cpu` / `0` 等形式。
- `window_title`：主窗口标题。
    """

    project_root: Path
    external_repo_root: Path
    default_weights: Path
    default_samples_dir: Path
    input_width: int
    input_height: int
    default_conf: float
    default_iou: float
    device: str
    window_title: str

    @property
    def config_path(self) -> Path:
        """
        返回默认路径配置文件路径，便于界面或日志显示。
        """
        return self.project_root / "src" / "huiyan_demo" / "path_defaults.py"


def load_demo_config(project_root: Path | None = None) -> DemoConfig:
    """
    读取并解析演示系统配置。

    说明：
- 当前实现不再依赖 JSON，而是直接从 `path_defaults.py` 读取所有默认值。
- `project_root` 仍保留为可选参数，便于测试或外部脚本显式指定仓库根目录。
    """
    root = (project_root or path_defaults.PROJECT_ROOT).resolve()

    return DemoConfig(
        project_root=root,
        external_repo_root=path_defaults.EXTERNAL_REPO_ROOT.resolve(),
        default_weights=path_defaults.DEFAULT_WEIGHTS.resolve(),
        default_samples_dir=path_defaults.DEFAULT_SAMPLES_DIR.resolve(),
        input_width=int(path_defaults.DEFAULT_INPUT_WIDTH),
        input_height=int(path_defaults.DEFAULT_INPUT_HEIGHT),
        default_conf=float(path_defaults.DEFAULT_CONF),
        default_iou=float(path_defaults.DEFAULT_IOU),
        device=str(path_defaults.DEFAULT_DEVICE),
        window_title=str(path_defaults.DEFAULT_WINDOW_TITLE),
    )
