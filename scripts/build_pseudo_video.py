"""
同步伪视频素材生成脚本。

设计目标：
- 输入一对已经配对的 RGB / IR 静态图片。
- 对两张图片施加完全一致的几何变换，输出同步帧序列。
- 可选导出为两条 MP4，便于直接录屏或外部播放器查看。

该脚本是方案 A 的离线素材制作入口，不参与演示系统运行时的在线生成。
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Tuple

import cv2
import numpy as np


def ensure_bgr3(image: np.ndarray) -> np.ndarray:
    """
    确保输入图像为 3 通道 BGR。

    说明：
- 若读入的是灰度图，则复制为 3 通道，避免后续仿射变换与编码阶段出现通道数不一致。
- 若已经是 3 通道图像，则直接返回原图。
    """
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    return image


def build_affine_matrix(
    width: int,
    height: int,
    frame_index: int,
    frame_count: int,
    move_x: float,
    move_y: float,
    scale_amp: float,
    rotate_amp: float,
    drift_x: float,
    drift_y: float,
    move_x_freq: float,
    move_y_freq: float,
    scale_freq: float,
    rotate_freq: float,
    phase_x: float,
    phase_y: float,
    phase_scale: float,
    phase_rotate: float,
) -> np.ndarray:
    """
    为指定帧生成一个平滑变化的仿射矩阵。

    参数策略：
- 使用正弦曲线驱动平移、缩放与旋转，保证首尾过渡自然。
- 所有帧共享同一套公式，使 RGB 与 IR 在几何上严格同步。
    """
    # 使用归一化时间参数构造平滑运动；`base_phase` 落在 [0, 2pi]。
    progress = frame_index / max(frame_count - 1, 1)
    base_phase = 2.0 * math.pi * progress

    # 平移采用“低频摆动 + 线性漂移”的组合，更接近航拍镜头缓慢扫过场景的感觉。
    tx = move_x * math.sin(base_phase * move_x_freq + phase_x) + drift_x * (progress - 0.5)
    ty = move_y * math.cos(base_phase * move_y_freq + phase_y) + drift_y * (progress - 0.5)

    # 缩放与旋转同样允许独立频率和相位，避免每段素材都表现成同一套镜头轨迹。
    scale = 1.0 + scale_amp * math.sin(base_phase * scale_freq + phase_scale)
    angle = rotate_amp * math.sin(base_phase * rotate_freq + phase_rotate)

    center = (width / 2.0, height / 2.0)
    matrix = cv2.getRotationMatrix2D(center, angle, scale)
    matrix[0, 2] += tx
    matrix[1, 2] += ty
    return matrix


def warp_frame(image: np.ndarray, matrix: np.ndarray, size: Tuple[int, int]) -> np.ndarray:
    """
    对单帧图像执行仿射变换，空白区域使用反射边界填充。

    说明：
- 反射填充比纯黑边更适合演示场景，可避免画面边缘突然出现明显黑带。
    """
    return cv2.warpAffine(
        image,
        matrix,
        size,
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT_101,
    )


def write_video(video_path: Path, frames_dir: Path, fps: int) -> None:
    """
    将帧目录编码为 MP4 文件。

    约定：
- 仅处理目录下按文件名排序后的 `.png` 文件。
- 使用 `mp4v` 编码，兼顾 Windows 环境下的可用性与依赖简单度。
    """
    frame_paths = sorted(frames_dir.glob("*.png"))
    if not frame_paths:
        raise FileNotFoundError(f"未在 {frames_dir.as_posix()} 中找到可写入视频的 PNG 帧。")

    first = cv2.imread(frame_paths[0].as_posix(), cv2.IMREAD_COLOR)
    if first is None:
        raise RuntimeError(f"无法读取首帧：{frame_paths[0].as_posix()}")

    height, width = first.shape[:2]
    writer = cv2.VideoWriter(
        video_path.as_posix(),
        cv2.VideoWriter_fourcc(*"mp4v"),
        float(fps),
        (width, height),
    )
    try:
        for frame_path in frame_paths:
            frame = cv2.imread(frame_path.as_posix(), cv2.IMREAD_COLOR)
            if frame is None:
                raise RuntimeError(f"编码视频时读取帧失败：{frame_path.as_posix()}")
            writer.write(frame)
    finally:
        writer.release()


def main() -> int:
    """
    脚本主入口。
    """
    parser = argparse.ArgumentParser(description="从一对 RGB / IR 静态图片生成同步伪视频素材包。")
    parser.add_argument("--rgb", type=str, required=True, help="RGB 静态图片路径")
    parser.add_argument("--ir", type=str, required=True, help="IR 静态图片路径")
    parser.add_argument("--output-dir", type=str, required=True, help="素材包输出目录，例如 assets/samples_curated/case01")
    parser.add_argument("--name", type=str, default="", help="素材名称；为空时默认使用输出目录名")
    parser.add_argument("--fps", type=int, default=30, help="输出帧率，默认 30")
    parser.add_argument("--seconds", type=float, default=6.0, help="伪视频时长（秒），默认 6 秒")
    parser.add_argument("--move-x", type=float, default=24.0, help="水平平移最大像素，默认 24")
    parser.add_argument("--move-y", type=float, default=16.0, help="垂直平移最大像素，默认 16")
    parser.add_argument("--scale-amp", type=float, default=0.04, help="缩放振幅，默认 0.04")
    parser.add_argument("--rotate-amp", type=float, default=2.0, help="旋转角度振幅，单位度，默认 2")
    parser.add_argument("--drift-x", type=float, default=0.0, help="整体水平漂移总量，默认 0")
    parser.add_argument("--drift-y", type=float, default=0.0, help="整体垂直漂移总量，默认 0")
    parser.add_argument("--move-x-freq", type=float, default=1.0, help="水平摆动频率系数，默认 1.0")
    parser.add_argument("--move-y-freq", type=float, default=0.8, help="垂直摆动频率系数，默认 0.8")
    parser.add_argument("--scale-freq", type=float, default=0.6, help="缩放频率系数，默认 0.6")
    parser.add_argument("--rotate-freq", type=float, default=0.5, help="旋转频率系数，默认 0.5")
    parser.add_argument("--phase-x", type=float, default=0.0, help="水平摆动相位偏移，默认 0")
    parser.add_argument("--phase-y", type=float, default=0.0, help="垂直摆动相位偏移，默认 0")
    parser.add_argument("--phase-scale", type=float, default=0.0, help="缩放相位偏移，默认 0")
    parser.add_argument("--phase-rotate", type=float, default=0.0, help="旋转相位偏移，默认 0")
    parser.add_argument("--export-mp4", action="store_true", help="同时导出 RGB / IR 两条 MP4")
    args = parser.parse_args()

    rgb_path = Path(args.rgb)
    ir_path = Path(args.ir)
    output_dir = Path(args.output_dir)
    rgb_out_dir = output_dir / "rgb"
    ir_out_dir = output_dir / "ir"

    rgb_out_dir.mkdir(parents=True, exist_ok=True)
    ir_out_dir.mkdir(parents=True, exist_ok=True)

    rgb_image = cv2.imread(rgb_path.as_posix(), cv2.IMREAD_COLOR)
    ir_image = cv2.imread(ir_path.as_posix(), cv2.IMREAD_UNCHANGED)
    if rgb_image is None:
        raise FileNotFoundError(f"无法读取 RGB 图片：{rgb_path.as_posix()}")
    if ir_image is None:
        raise FileNotFoundError(f"无法读取 IR 图片：{ir_path.as_posix()}")

    rgb_image = ensure_bgr3(rgb_image)
    ir_image = ensure_bgr3(ir_image)

    # 若 RGB 与 IR 原始尺寸不一致，则统一缩放到 RGB 尺寸，便于同步生成和后续推理。
    rgb_height, rgb_width = rgb_image.shape[:2]
    if ir_image.shape[:2] != (rgb_height, rgb_width):
        ir_image = cv2.resize(ir_image, (rgb_width, rgb_height), interpolation=cv2.INTER_LINEAR)

    frame_count = max(1, int(round(float(args.fps) * float(args.seconds))))
    frame_size = (rgb_width, rgb_height)

    for frame_index in range(frame_count):
        matrix = build_affine_matrix(
            width=rgb_width,
            height=rgb_height,
            frame_index=frame_index,
            frame_count=frame_count,
            move_x=float(args.move_x),
            move_y=float(args.move_y),
            scale_amp=float(args.scale_amp),
            rotate_amp=float(args.rotate_amp),
            drift_x=float(args.drift_x),
            drift_y=float(args.drift_y),
            move_x_freq=float(args.move_x_freq),
            move_y_freq=float(args.move_y_freq),
            scale_freq=float(args.scale_freq),
            rotate_freq=float(args.rotate_freq),
            phase_x=float(args.phase_x),
            phase_y=float(args.phase_y),
            phase_scale=float(args.phase_scale),
            phase_rotate=float(args.phase_rotate),
        )
        rgb_frame = warp_frame(rgb_image, matrix, frame_size)
        ir_frame = warp_frame(ir_image, matrix, frame_size)

        frame_name = f"{frame_index + 1:06d}.png"
        cv2.imwrite((rgb_out_dir / frame_name).as_posix(), rgb_frame)
        cv2.imwrite((ir_out_dir / frame_name).as_posix(), ir_frame)

    meta = {
        "name": args.name or output_dir.name,
        "fps": int(args.fps),
        "frame_count": frame_count,
        "width": rgb_width,
        "height": rgb_height,
        "rgb_source": rgb_path.as_posix(),
        "ir_source": ir_path.as_posix(),
        "transform": {
            "move_x": float(args.move_x),
            "move_y": float(args.move_y),
            "scale_amp": float(args.scale_amp),
            "rotate_amp": float(args.rotate_amp),
            "drift_x": float(args.drift_x),
            "drift_y": float(args.drift_y),
            "move_x_freq": float(args.move_x_freq),
            "move_y_freq": float(args.move_y_freq),
            "scale_freq": float(args.scale_freq),
            "rotate_freq": float(args.rotate_freq),
            "phase_x": float(args.phase_x),
            "phase_y": float(args.phase_y),
            "phase_scale": float(args.phase_scale),
            "phase_rotate": float(args.phase_rotate),
        },
    }
    (output_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    if args.export_mp4:
        write_video(output_dir / "rgb.mp4", rgb_out_dir, int(args.fps))
        write_video(output_dir / "ir.mp4", ir_out_dir, int(args.fps))

    print(f"已生成伪视频素材包：{output_dir.as_posix()}，帧数={frame_count}，fps={args.fps}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
