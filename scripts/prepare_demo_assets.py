"""
一键准备演示系统本地示例素材。

设计目标：
- 不要求用户手动挑选单张图片。
- 直接从外部训练仓库的数据集中复制若干配对图到本仓库 `assets/samples_curated/`。
- 同时生成少量同步伪视频素材包，供演示系统开箱即用。

使用方式：
- 默认直接读取 `src/huiyan_demo/path_defaults.py` 中声明的外部仓库路径与素材根目录。
- 执行后会在 `assets/samples_curated/` 下建立若干 `static_*` 与 `sequence_*` 示例目录。
"""

from __future__ import annotations

import argparse
import random
import shutil
import sys
from datetime import datetime
from pathlib import Path


def _bootstrap_src_path(project_root: Path) -> None:
    """
    将 `src/` 目录加入 `sys.path`，便于复用项目内部配置模块。
    """
    src_dir = project_root / "src"
    if str(src_dir) not in sys.path:
        sys.path.insert(0, str(src_dir))


def _copy_file(src: Path, dst: Path) -> None:
    """
    复制单个文件，并确保目标父目录存在。
    """
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def _stem_to_int(path: Path) -> int:
    """
    将形如 `00026.jpg` 的文件名 stem 转为整数编号。
    """
    return int(path.stem)


def _archive_case_dir(project_root: Path, case_dir: Path) -> None:
    """
    将旧案例目录整体移动到 `.archive/`。

    说明：
- 遵守“不删除文件”的约束。
- 每次归档都附带时间戳，避免重名覆盖。
    """
    if not case_dir.exists():
        return
    archive_root = project_root / ".archive" / "assets_samples"
    archive_root.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    archived_dir = archive_root / f"{case_dir.name}_{timestamp}"
    shutil.move(case_dir.as_posix(), archived_dir.as_posix())


def _archive_generated_case_dirs(project_root: Path, samples_root: Path) -> None:
    """
    将 `assets/samples/` 下所有既有的自动生成案例统一归档。

    说明：
- 只处理 `static_*` 与 `sequence_*` 命名的案例目录。
- 这样可以确保每次重建后，样例集合严格服从当前脚本规则，不会混入旧批次数据。
    """
    if not samples_root.exists():
        return
    for case_dir in sorted(samples_root.iterdir()):
        if not case_dir.is_dir():
            continue
        if case_dir.name.startswith("static_") or case_dir.name.startswith("sequence_"):
            _archive_case_dir(project_root, case_dir)


def _build_static_case(project_root: Path, samples_root: Path, case_name: str, rgb_path: Path, ir_path: Path) -> None:
    """
    生成一个静态图片对案例目录。
    """
    case_dir = samples_root / case_name
    _archive_case_dir(project_root, case_dir)
    case_dir.mkdir(parents=True, exist_ok=True)
    _copy_file(rgb_path, case_dir / f"rgb{rgb_path.suffix.lower()}")
    _copy_file(ir_path, case_dir / f"ir{ir_path.suffix.lower()}")


def _build_sequence_case(
    project_root: Path,
    samples_root: Path,
    case_name: str,
    rgb_path: Path,
    ir_path: Path,
    seconds: float,
    fps: int,
    motion: dict[str, float],
) -> None:
    """
    调用现有伪视频生成逻辑生成一个同步序列案例。
    """
    from build_pseudo_video import main as pseudo_main

    case_dir = samples_root / case_name
    _archive_case_dir(project_root, case_dir)
    args = [
        "build_pseudo_video.py",
        "--rgb",
        rgb_path.as_posix(),
        "--ir",
        ir_path.as_posix(),
        "--output-dir",
        case_dir.as_posix(),
        "--name",
        case_name,
        "--fps",
        str(fps),
        "--seconds",
        str(seconds),
        "--move-x",
        str(motion["move_x"]),
        "--move-y",
        str(motion["move_y"]),
        "--scale-amp",
        str(motion["scale_amp"]),
        "--rotate-amp",
        str(motion["rotate_amp"]),
        "--drift-x",
        str(motion["drift_x"]),
        "--drift-y",
        str(motion["drift_y"]),
        "--move-x-freq",
        str(motion["move_x_freq"]),
        "--move-y-freq",
        str(motion["move_y_freq"]),
        "--scale-freq",
        str(motion["scale_freq"]),
        "--rotate-freq",
        str(motion["rotate_freq"]),
        "--phase-x",
        str(motion["phase_x"]),
        "--phase-y",
        str(motion["phase_y"]),
        "--phase-scale",
        str(motion["phase_scale"]),
        "--phase-rotate",
        str(motion["phase_rotate"]),
    ]

    original_argv = sys.argv[:]
    try:
        sys.argv = args
        pseudo_main()
    finally:
        sys.argv = original_argv


def main() -> int:
    """
    主入口：
- 从训练集随机抽取 30 个静态案例。
- 使用指定编号集合生成 4 个动态案例。
    """
    parser = argparse.ArgumentParser(description="为演示系统自动准备本地静态示例与伪视频素材。")
    parser.add_argument("--static-count", type=int, default=30, help="静态案例数量，默认 30")
    parser.add_argument("--fps", type=int, default=30, help="伪视频帧率，默认 30")
    parser.add_argument("--seconds", type=float, default=4.0, help="伪视频时长，默认 4 秒")
    parser.add_argument("--seed", type=int, default=20260415, help="随机种子，默认 20260415")
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parents[1]
    _bootstrap_src_path(project_root)

    from huiyan_demo.config import load_demo_config

    config = load_demo_config(project_root)
    samples_root = config.default_samples_dir
    samples_root.mkdir(parents=True, exist_ok=True)
    _archive_generated_case_dirs(project_root, samples_root)

    rgb_dir = config.external_repo_root / "data_croped" / "train" / "trainimg"
    ir_dir = config.external_repo_root / "data_croped" / "train" / "trainimgr"

    rgb_candidates = sorted(list(rgb_dir.glob("*.jpg")) + list(rgb_dir.glob("*.png")))
    if not rgb_candidates:
        raise FileNotFoundError(f"未在 {rgb_dir.as_posix()} 中找到可用 RGB 图片。")

    paired = []
    for rgb_path in rgb_candidates:
        ir_path = ir_dir / rgb_path.name
        if ir_path.exists():
            paired.append((rgb_path, ir_path))

    if not paired:
        raise FileNotFoundError(f"未在 {ir_dir.as_posix()} 中找到与 RGB 同名配对的 IR 图片。")

    rng = random.Random(int(args.seed))
    paired_by_id = {_stem_to_int(rgb_path): (rgb_path, ir_path) for rgb_path, ir_path in paired}

    # 动态素材固定选取 26、76、111，加上 44-51 中按随机种子挑出的 1 张。
    random_video_id = rng.choice(list(range(44, 52)))
    sequence_ids = [26, random_video_id, 76, 111]
    for seq_id in sequence_ids:
        if seq_id not in paired_by_id:
            raise FileNotFoundError(f"训练集中缺少动态素材所需编号：{seq_id:05d}")

    # 静态素材从剩余样本中随机抽取，确保不会和动态素材重叠。
    static_pool_ids = [sample_id for sample_id in paired_by_id.keys() if sample_id not in set(sequence_ids)]
    static_count = max(0, min(int(args.static_count), len(static_pool_ids)))
    selected_static_ids = sorted(rng.sample(static_pool_ids, static_count))

    # 四个动态案例使用四套不同的“航拍镜头”参数，避免轨迹机械重复。
    motion_presets = [
        {
            "move_x": 26.0,
            "move_y": 8.0,
            "scale_amp": 0.028,
            "rotate_amp": 0.55,
            "drift_x": 16.0,
            "drift_y": -8.0,
            "move_x_freq": 0.52,
            "move_y_freq": 0.34,
            "scale_freq": 0.24,
            "rotate_freq": 0.18,
            "phase_x": 0.10,
            "phase_y": 0.60,
            "phase_scale": 0.25,
            "phase_rotate": 0.40,
        },
        {
            "move_x": 12.0,
            "move_y": 20.0,
            "scale_amp": 0.048,
            "rotate_amp": 0.40,
            "drift_x": -10.0,
            "drift_y": 12.0,
            "move_x_freq": 0.38,
            "move_y_freq": 0.66,
            "scale_freq": 0.31,
            "rotate_freq": 0.22,
            "phase_x": 1.10,
            "phase_y": 0.35,
            "phase_scale": 0.55,
            "phase_rotate": 0.18,
        },
        {
            "move_x": 18.0,
            "move_y": 10.0,
            "scale_amp": 0.065,
            "rotate_amp": 0.85,
            "drift_x": 8.0,
            "drift_y": 4.0,
            "move_x_freq": 0.70,
            "move_y_freq": 0.28,
            "scale_freq": 0.42,
            "rotate_freq": 0.27,
            "phase_x": 0.45,
            "phase_y": 1.35,
            "phase_scale": 0.10,
            "phase_rotate": 0.70,
        },
        {
            "move_x": 10.0,
            "move_y": 14.0,
            "scale_amp": 0.034,
            "rotate_amp": 1.00,
            "drift_x": -14.0,
            "drift_y": -6.0,
            "move_x_freq": 0.46,
            "move_y_freq": 0.50,
            "scale_freq": 0.20,
            "rotate_freq": 0.34,
            "phase_x": 1.55,
            "phase_y": 0.90,
            "phase_scale": 0.38,
            "phase_rotate": 1.05,
        },
    ]

    # 先生成静态案例，保证 UI 列表里会出现足够多的静态演示素材。
    for index, sample_id in enumerate(selected_static_ids):
        rgb_path, ir_path = paired_by_id[sample_id]
        case_name = f"static_{index + 1:02d}_{rgb_path.stem}"
        _build_static_case(project_root, samples_root, case_name, rgb_path, ir_path)

    # 再生成指定编号的动态案例，每个案例都绑定一套不同镜头轨迹参数。
    for offset, sample_id in enumerate(sequence_ids):
        rgb_path, ir_path = paired_by_id[sample_id]
        case_name = f"sequence_{offset + 1:02d}_{rgb_path.stem}"
        _build_sequence_case(
            project_root=project_root,
            samples_root=samples_root,
            case_name=case_name,
            rgb_path=rgb_path,
            ir_path=ir_path,
            seconds=float(args.seconds),
            fps=int(args.fps),
            motion=motion_presets[offset],
        )

    print(
        "示例素材准备完成："
        f"static={static_count}，"
        f"sequence={len(sequence_ids)}，"
        f"random_sequence_id={random_video_id:05d}，"
        f"seed={args.seed}，"
        f"根目录={samples_root.as_posix()}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
