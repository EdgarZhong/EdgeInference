"""
本地示例素材扫描与加载模块。

职责边界：
- 负责从本仓库默认素材目录 `assets/samples_curated/` 或用户指定目录中识别可用素材。
- 负责将目录结构转换为 `SampleAsset` / `FramePair`。
- 不承担任何推理、绘制或 UI 刷新职责。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import List

from huiyan_demo.models import FramePair, SampleAsset


SUPPORTED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp"}


def _list_images(directory: Path) -> List[Path]:
    """
    列出目录中受支持的图像文件，并按文件名排序。
    """
    return sorted(
        [path for path in directory.iterdir() if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS]
    )


def _build_sequence_asset(case_dir: Path) -> SampleAsset | None:
    """
    从包含 `rgb/` 与 `ir/` 子目录的目录构建同步序列素材。
    """
    rgb_dir = case_dir / "rgb"
    ir_dir = case_dir / "ir"
    if not rgb_dir.is_dir() or not ir_dir.is_dir():
        return None

    rgb_frames = _list_images(rgb_dir)
    ir_frames = _list_images(ir_dir)
    if not rgb_frames or not ir_frames:
        return None

    pair_count = min(len(rgb_frames), len(ir_frames))
    frame_pairs = [
        FramePair(rgb_path=rgb_frames[index], ir_path=ir_frames[index], index=index)
        for index in range(pair_count)
    ]

    meta_path = case_dir / "meta.json"
    meta = {}
    if meta_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))

    return SampleAsset(
        asset_id=case_dir.resolve().as_posix(),
        display_name=str(meta.get("name", case_dir.name)),
        asset_type="sequence",
        frame_pairs=frame_pairs,
        fps=int(meta.get("fps", 30)),
        source_dir=case_dir,
    )


def _build_image_pair_asset(case_dir: Path) -> SampleAsset | None:
    """
    从包含单对静态图片的目录构建静态素材。

    识别规则：
- 优先查找 `rgb.*` 与 `ir.*` 命名的文件。
    """
    rgb_candidate = None
    ir_candidate = None
    for path in case_dir.iterdir():
        if not path.is_file() or path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            continue
        lower_name = path.stem.lower()
        if lower_name.startswith("rgb"):
            rgb_candidate = path
        elif lower_name.startswith("ir"):
            ir_candidate = path

    if rgb_candidate is None or ir_candidate is None:
        return None

    return SampleAsset(
        asset_id=case_dir.resolve().as_posix(),
        display_name=case_dir.name,
        asset_type="image_pair",
        frame_pairs=[FramePair(rgb_path=rgb_candidate, ir_path=ir_candidate, index=0)],
        fps=1,
        source_dir=case_dir,
    )


def discover_sample_assets(samples_dir: Path) -> List[SampleAsset]:
    """
    扫描指定目录下的所有本地示例素材。
    """
    if not samples_dir.exists():
        return []

    assets: List[SampleAsset] = []
    for case_dir in sorted([path for path in samples_dir.iterdir() if path.is_dir()]):
        asset = _build_sequence_asset(case_dir)
        if asset is None:
            asset = _build_image_pair_asset(case_dir)
        if asset is not None:
            assets.append(asset)
    return assets


def build_asset_from_sequence_dir(sequence_dir: Path) -> SampleAsset:
    """
    从用户选择的目录即时构造序列素材。
    """
    asset = _build_sequence_asset(sequence_dir)
    if asset is None:
        raise FileNotFoundError(f"目录不符合素材包结构：{sequence_dir.as_posix()}")
    return asset


def build_asset_from_image_pair(rgb_path: Path, ir_path: Path) -> SampleAsset:
    """
    从用户手动选择的一对图片构造临时静态素材。
    """
    return SampleAsset(
        asset_id=f"{rgb_path.resolve().as_posix()}|{ir_path.resolve().as_posix()}",
        display_name=f"临时图片对：{rgb_path.stem}",
        asset_type="image_pair",
        frame_pairs=[FramePair(rgb_path=rgb_path, ir_path=ir_path, index=0)],
        fps=1,
        source_dir=rgb_path.parent,
    )


def build_asset_from_case_dir(case_dir: Path) -> SampleAsset:
    """
    从单个案例目录构造素材对象。

    支持两类目录：
- 静态图片对目录：包含 `rgb.*` 与 `ir.*`
- 同步序列目录：包含 `rgb/` 与 `ir/`
    """
    asset = _build_sequence_asset(case_dir)
    if asset is None:
        asset = _build_image_pair_asset(case_dir)
    if asset is None:
        raise FileNotFoundError(f"目录不符合素材案例结构：{case_dir.as_posix()}")
    return asset
