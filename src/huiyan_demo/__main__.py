"""
包级启动入口。
"""

from __future__ import annotations

from huiyan_demo.app import run_demo


def main() -> int:
    """
    直接调用应用主入口。
    """
    return run_demo()


if __name__ == "__main__":
    raise SystemExit(main())

