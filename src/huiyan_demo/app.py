"""
应用启动模块。

该模块负责：
- 创建 `QApplication`
- 应用全局样式
- 构建并展示主窗口
"""

from __future__ import annotations

import sys

from PySide6.QtWidgets import QApplication

from huiyan_demo.config import load_demo_config
from huiyan_demo.ui.main_window import MainWindow


APP_STYLESHEET = """
QWidget {
    background: #11161d;
    color: #eef2f6;
    font-family: "Microsoft YaHei UI";
    font-size: 14px;
}
QFrame#Panel {
    background: #18212c;
    border: 1px solid #243141;
    border-radius: 14px;
}
QFrame#ImageCard {
    background: #0f151c;
    border: 1px solid #243141;
    border-radius: 12px;
}
QLabel#TitleLabel {
    font-size: 24px;
    font-weight: 700;
    color: #f7fbff;
}
QLabel#StatusLabel {
    color: #8ec9ff;
    padding-bottom: 4px;
}
QLabel#SectionTitle {
    font-size: 16px;
    font-weight: 700;
    color: #f5f8fb;
}
QLabel#ImageCaption {
    font-size: 15px;
    font-weight: 700;
    color: #d9e4ef;
    padding: 10px 14px 6px 14px;
}
QLabel#ImagePixmapLabel {
    background: #0d1218;
    border: none;
    border-top: 1px solid #1b2633;
    color: #92a7bd;
    padding: 8px;
}
QPushButton {
    background: #213248;
    border: 1px solid #304760;
    border-radius: 10px;
    padding: 10px 12px;
}
QPushButton:hover {
    background: #29405a;
}
QPushButton:pressed {
    background: #1a2a3b;
}
QListWidget, QPlainTextEdit, QDoubleSpinBox, QSpinBox {
    background: #0d1218;
    border: 1px solid #2e4054;
    border-radius: 10px;
    padding: 6px;
}
"""


def run_demo() -> int:
    """
    启动演示系统。
    """
    config = load_demo_config()

    app = QApplication.instance() or QApplication(sys.argv)
    app.setApplicationName("慧眼双眸演示系统")
    app.setStyleSheet(APP_STYLESHEET)

    window = MainWindow(config)
    window.show()
    return app.exec()
