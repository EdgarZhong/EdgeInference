"""
双模态 OBB 推理运行时封装。

关键设计：
- 继续复用外部训练仓库中的改造版 Ultralytics。
- 只在本仓库负责双图读取、6 通道拼接、结果解析与坐标映射。
- 不修改外部仓库源码，避免比赛阶段引入额外不可控风险。
"""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np

from huiyan_demo.config import DemoConfig
from huiyan_demo.models import DetectionItem, InferenceResult, InferenceTask


def ensure_bgr3(image: np.ndarray) -> np.ndarray:
    """
    将输入图像标准化为 3 通道 BGR。
    """
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if image.ndim == 3 and image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    return image


def scale_polygon(polygon: np.ndarray, scale_x: float, scale_y: float) -> List[List[float]]:
    """
    将模型输入尺度下的多边形坐标映射回目标图像尺度。
    """
    scaled = polygon.astype(np.float32).copy()
    scaled[:, 0] *= float(scale_x)
    scaled[:, 1] *= float(scale_y)
    return scaled.tolist()


class DualModalObbRuntime:
    """
    双模态 OBB 运行时。

    使用方式：
- 初始化时加载外部模型与运行环境。
- 调用 `infer_task()` 执行单帧推理。
    """

    def __init__(self, config: DemoConfig):
        self.config = config
        self._bootstrap_external_repo()

        # 这里延迟导入外部依赖，确保在补充 `sys.path` 之后读取的是外部仓库自带版本。
        import torch
        from ultralytics import YOLO
        from ultralytics.utils import ops

        self.torch = torch
        self.ops = ops
        self.device = self._resolve_device()
        self.model = YOLO(self.config.default_weights.as_posix())
        self.model.to(self.device)
        self.names: Dict[int, str] = dict(getattr(self.model.model, "names", getattr(self.model, "names", {})))

    def _bootstrap_external_repo(self) -> None:
        """
        将外部训练仓库与其 `ultralytics-8.2` 源码目录加入 `sys.path`。
        """
        external_root = self.config.external_repo_root.resolve()
        ultra_dir = external_root / "ultralytics-8.2"

        for path in (ultra_dir, external_root):
            path_str = path.as_posix()
            if path_str not in sys.path:
                sys.path.insert(0, path_str)

    def _resolve_device(self) -> str:
        """
        解析用户配置的设备字符串。
        """
        raw = self.config.device.strip().lower()
        if raw == "auto":
            return "cuda:0" if self.torch.cuda.is_available() else "cpu"
        if raw.isdigit():
            return f"cuda:{raw}"
        return raw

    def _prepare_tensor(self, rgb_frame: np.ndarray, ir_frame: np.ndarray) -> Tuple[np.ndarray, np.ndarray, "torch.Tensor"]:
        """
        将一对输入图像转换为模型可直接推理的 6 通道张量。

        处理步骤：
- 统一修正到 3 通道 BGR。
- 保留原始图像副本，供后续绘制使用。
- 缩放到模型固定输入尺寸。
- 转换为 RGB 通道顺序后，在通道维拼接为 6 通道。
- 最终整理为 `B, C, H, W` 的浮点张量。
        """
        rgb_bgr = ensure_bgr3(rgb_frame)
        ir_bgr = ensure_bgr3(ir_frame)

        input_size = (self.config.input_width, self.config.input_height)
        rgb_resized = cv2.resize(rgb_bgr, input_size, interpolation=cv2.INTER_LINEAR)
        ir_resized = cv2.resize(ir_bgr, input_size, interpolation=cv2.INTER_LINEAR)

        # 模型训练与 Ultralytics 高层预测逻辑都基于 RGB 通道顺序；这里显式转换，避免通道语义错乱。
        rgb_rgb = cv2.cvtColor(rgb_resized, cv2.COLOR_BGR2RGB)
        ir_rgb = cv2.cvtColor(ir_resized, cv2.COLOR_BGR2RGB)

        fused = np.concatenate([rgb_rgb, ir_rgb], axis=2)
        fused = fused.transpose(2, 0, 1).astype(np.float32) / 255.0
        tensor = self.torch.from_numpy(fused).unsqueeze(0).to(self.device)
        # 自定义模型结构未必暴露 `fp16` 标记，因此以真实参数 dtype 为准判断是否需要转半精度。
        model_dtype = next(self.model.model.parameters()).dtype
        tensor = tensor.half() if model_dtype == self.torch.float16 else tensor.float()
        return rgb_bgr, ir_bgr, tensor

    def infer_task(self, task: InferenceTask) -> InferenceResult:
        """
        执行单帧推理，并返回结构化结果。
        """
        started_at = time.perf_counter()
        rgb_bgr, ir_bgr, tensor = self._prepare_tensor(task.rgb_frame, task.ir_frame)

        detections: List[DetectionItem] = []
        class_counts: Dict[str, int] = {}

        # 这里不再调用高层 `model.predict()`，因为其内部 warmup 默认写死 3 通道，会与双模态模型冲突。
        # 我们直接执行底层前向，再复用 Ultralytics 的旋转框 NMS 与坐标规整逻辑。
        with self.torch.inference_mode():
            raw_preds = self.model.model(tensor)
            if isinstance(raw_preds, (list, tuple)):
                raw_preds = raw_preds[0]

            preds = self.ops.non_max_suppression(
                raw_preds,
                float(task.conf),
                float(task.iou),
                agnostic=False,
                max_det=300,
                nc=len(self.names),
                classes=None,
                rotated=True,
            )

        pred = preds[0] if preds else None

        if pred is not None and len(pred) > 0:
            rboxes = self.ops.regularize_rboxes(self.torch.cat([pred[:, :4], pred[:, -1:]], dim=-1))
            polys = self.ops.xywhr2xyxyxyxy(rboxes).detach().cpu().numpy()
            scores = pred[:, 4].detach().cpu().numpy()
            classes = pred[:, 5].detach().cpu().numpy().astype(int)
            xywhr = rboxes.detach().cpu().numpy()

            rgb_h, rgb_w = rgb_bgr.shape[:2]
            ir_h, ir_w = ir_bgr.shape[:2]
            rgb_scale_x = rgb_w / float(self.config.input_width)
            rgb_scale_y = rgb_h / float(self.config.input_height)
            ir_scale_x = ir_w / float(self.config.input_width)
            ir_scale_y = ir_h / float(self.config.input_height)

            for index in range(len(polys)):
                class_id = int(classes[index])
                class_name = self.names.get(class_id, str(class_id))
                poly = polys[index]

                item = DetectionItem(
                    class_id=class_id,
                    class_name=class_name,
                    confidence=float(scores[index]),
                    xywhr=[float(value) for value in xywhr[index].tolist()],
                    poly_rgb=scale_polygon(poly, rgb_scale_x, rgb_scale_y),
                    poly_ir=scale_polygon(poly, ir_scale_x, ir_scale_y),
                )
                detections.append(item)
                class_counts[class_name] = class_counts.get(class_name, 0) + 1

        elapsed_ms = (time.perf_counter() - started_at) * 1000.0
        return InferenceResult(
            asset_id=task.asset_id,
            frame_index=task.frame_index,
            rgb_frame=rgb_bgr,
            ir_frame=ir_bgr,
            detections=detections,
            total_count=len(detections),
            class_counts=class_counts,
            elapsed_ms=elapsed_ms,
        )
