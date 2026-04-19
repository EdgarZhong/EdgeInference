"""
本脚本用于在未安装本地包的情况下，直接从仓库根目录启动演示系统。

设计原因：
- 当前仓库以比赛 MVP 为目标，不强制要求先执行 `pip install -e .`。
- 通过在脚本内部补充 `src/` 到 `sys.path`，即可直接运行 `huiyan_demo` 包。
"""

from __future__ import annotations

import sys
from pathlib import Path


def main() -> int:
    """
    追加源码目录到 `sys.path`，然后调用包内主入口。
    """
    root = Path(__file__).resolve().parents[1]
    src_dir = root / "src"
    if str(src_dir) not in sys.path:
        sys.path.insert(0, str(src_dir))

    from huiyan_demo.app import run_demo

    return run_demo()


if __name__ == "__main__":
    raise SystemExit(main())

