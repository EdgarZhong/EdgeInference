"""
演示系统内部使用的数据模型定义。

这里不放任何 UI 逻辑，只定义运行时和界面之间传递的结构化对象。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List

import numpy as np


@dataclass(slots=True)
class DetectionItem:
    """
    单个检测目标的数据结构。

    字段说明：
- `class_id` / `class_name`：类别编号与名称。
- `confidence`：置信度。
- `xywhr`：OBB 的中心点、宽高、旋转角。
- `poly_rgb` / `poly_ir`：分别映射到 RGB / IR 当前画面的四点多边形坐标。
    """

    class_id: int
    class_name: str
    confidence: float
    xywhr: List[float]
    poly_rgb: List[List[float]]
    poly_ir: List[List[float]]


@dataclass(slots=True)
class FramePair:
    """
    一对同步帧的路径描述。
    """

    rgb_path: Path
    ir_path: Path
    index: int


@dataclass(slots=True)
class SampleAsset:
    """
    演示素材描述对象。

    `asset_type` 约定：
- `image_pair`：静态图片对。
- `sequence`：同步帧序列。
    """

    asset_id: str
    display_name: str
    asset_type: str
    frame_pairs: List[FramePair]
    fps: int = 30
    source_dir: Path | None = None

    def frame_count(self) -> int:
        """
        返回素材帧数；静态图片对视为 1 帧。
        """
        return len(self.frame_pairs)


@dataclass(slots=True)
class InferenceTask:
    """
    异步推理请求对象。
    """

    asset_id: str
    frame_index: int
    rgb_frame: np.ndarray
    ir_frame: np.ndarray
    conf: float
    iou: float


@dataclass(slots=True)
class InferenceResult:
    """
    单帧推理结果对象。
    """

    asset_id: str
    frame_index: int
    rgb_frame: np.ndarray
    ir_frame: np.ndarray
    detections: List[DetectionItem] = field(default_factory=list)
    total_count: int = 0
    class_counts: Dict[str, int] = field(default_factory=dict)
    elapsed_ms: float = 0.0

