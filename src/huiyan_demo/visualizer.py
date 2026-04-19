"""
检测结果可视化模块。

该模块负责：
- 在 RGB / IR 图像上绘制更高可读性的多边形框与标签；
- 将 OpenCV 的 BGR 图像转换为 Qt 可显示的 `QPixmap`。
"""

from __future__ import annotations

from typing import Dict, Iterable, Tuple

import cv2
import numpy as np
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtCore import Qt

from huiyan_demo.models import DetectionItem


CLASS_COLOR_PALETTE = [
    (54, 179, 126),
    (232, 177, 60),
    (77, 141, 255),
    (226, 92, 125),
    (111, 214, 233),
]


def get_class_color(class_id: int) -> Tuple[int, int, int]:
    """
    根据类别编号返回稳定颜色。
    """
    return CLASS_COLOR_PALETTE[class_id % len(CLASS_COLOR_PALETTE)]


def draw_detections(image: np.ndarray, detections: Iterable[DetectionItem], use_ir_polygon: bool = False) -> np.ndarray:
    """
    在图像上绘制检测结果。

    参数：
- `use_ir_polygon=True` 时使用 `poly_ir`，否则使用 `poly_rgb`。
    """
    canvas = image.copy()
    height, width = canvas.shape[:2]
    scale_ref = max(1.0, min(height, width) / 512.0)
    line_width = max(3, int(round(4 * scale_ref)))
    font_scale = max(0.62, 0.68 * scale_ref)
    font_thickness = max(1, int(round(2 * scale_ref)))
    shadow_thickness = font_thickness + 2

    for item in detections:
        polygon = item.poly_ir if use_ir_polygon else item.poly_rgb
        points = np.array(polygon, dtype=np.int32).reshape(-1, 2)
        color = get_class_color(item.class_id)

        cv2.polylines(canvas, [points], isClosed=True, color=color, thickness=line_width, lineType=cv2.LINE_AA)

        # 标签位置使用多边形左上角附近，保留纯文字形式，避免半透明底板遮挡目标区域。
        x = int(points[:, 0].min())
        y = int(points[:, 1].min())
        label = f"{item.class_name} {item.confidence:.2f}"
        (text_w, text_h), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, font_thickness)
        text_x = max(4, min(x, width - text_w - 8))
        text_y = max(text_h + 6, y - 6)

        # 先绘制深色描边，再绘制彩色文字，兼顾投影场景下的对比度和无遮挡需求。
        cv2.putText(
            canvas,
            label,
            (text_x, text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (12, 16, 22),
            shadow_thickness,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            label,
            (text_x, text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            color,
            font_thickness,
            cv2.LINE_AA,
        )
    return canvas


def build_stats_text(total_count: int, class_counts: Dict[str, int], elapsed_ms: float) -> str:
    """
    将统计信息整理为便于界面显示的文本。
    """
    lines = [
        f"目标总数：{total_count}",
        f"推理耗时：{elapsed_ms:.1f} ms",
        "分类计数：",
    ]
    if not class_counts:
        lines.append("- 无检测目标")
    else:
        for class_name, count in sorted(class_counts.items(), key=lambda item: item[0]):
            lines.append(f"- {class_name}: {count}")
    return "\n".join(lines)


def image_to_pixmap(image_bgr: np.ndarray, max_width: int, max_height: int) -> QPixmap:
    """
    将 OpenCV 的 BGR 图像转换为适合 Qt 标签显示的 `QPixmap`。
    """
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    height, width = rgb.shape[:2]
    bytes_per_line = width * 3
    image = QImage(rgb.data, width, height, bytes_per_line, QImage.Format.Format_RGB888)
    pixmap = QPixmap.fromImage(image)
    return pixmap.scaled(max_width, max_height, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
