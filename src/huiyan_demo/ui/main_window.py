"""
演示系统主窗口。

实现原则：
- 以 PySide6 原生控件为主，不引入额外 UI 框架。
- 通过少量样式表控制视觉统一性，满足“简洁、稳重、可录屏”的目标。
- 所有复杂逻辑尽量回收到清晰的方法中，降低比赛期间维护成本。
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import QTimer, Qt
from PySide6.QtGui import QCloseEvent
from PySide6.QtWidgets import (
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QPlainTextEdit,
    QSpinBox,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from huiyan_demo.config import DemoConfig
from huiyan_demo.models import InferenceResult, InferenceTask, SampleAsset
from huiyan_demo.sample_loader import (
    build_asset_from_case_dir,
    discover_sample_assets,
)
from huiyan_demo.visualizer import build_stats_text, draw_detections, image_to_pixmap
from huiyan_demo.worker import InferenceWorker


class MainWindow(QMainWindow):
    """
    应用主窗口。
    """

    def __init__(self, config: DemoConfig):
        """
        初始化主窗口、界面状态与后台线程。
        """
        super().__init__()
        self.config = config

        # 运行时状态字段集中管理，避免在界面代码中散落隐式状态。
        self.assets: list[SampleAsset] = []
        self.samples_root_dir: Path = self.config.default_samples_dir
        self.current_asset: SampleAsset | None = None
        self.current_frame_index: int = 0
        self.current_rgb_frame: np.ndarray | None = None
        self.current_ir_frame: np.ndarray | None = None
        self.latest_result: InferenceResult | None = None

        self.setWindowTitle(self.config.window_title)
        self.resize(1520, 920)

        self.frame_timer = QTimer(self)
        self.frame_timer.timeout.connect(self._on_frame_tick)

        self.worker = InferenceWorker(self.config)
        self.worker.status_changed.connect(self._on_worker_status_changed)
        self.worker.error_occurred.connect(self._on_worker_error)
        self.worker.result_ready.connect(self._on_inference_result)

        self._build_ui()
        self._load_assets_from_root(self.samples_root_dir)
        self.worker.start()

    def _build_ui(self) -> None:
        """
        构建主窗口界面。
        """
        central = QWidget(self)
        self.setCentralWidget(central)

        root_layout = QVBoxLayout(central)
        root_layout.setContentsMargins(18, 18, 18, 18)
        root_layout.setSpacing(12)

        title_label = QLabel("慧眼双眸 · 双模态 OBB 演示系统")
        title_label.setObjectName("TitleLabel")
        root_layout.addWidget(title_label)

        self.model_status_label = QLabel("模型状态：等待加载")
        self.model_status_label.setObjectName("StatusLabel")
        root_layout.addWidget(self.model_status_label)

        root_layout.addWidget(self._build_top_image_panel(), 1)
        root_layout.addWidget(self._build_bottom_dashboard())

    def _build_bottom_left_panel(self) -> QWidget:
        """
        构建下方面板左侧的素材区。
        """
        panel = QFrame()
        panel.setObjectName("Panel")
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(14, 14, 14, 14)
        layout.setSpacing(10)

        layout.addWidget(self._build_section_title("素材目录"))

        self.sample_list = QListWidget()
        self.sample_list.itemSelectionChanged.connect(self._on_sample_selection_changed)
        layout.addWidget(self.sample_list, 1)

        self.samples_root_label = QLabel(f"当前素材根目录：{self.samples_root_dir.as_posix()}")
        self.samples_root_label.setWordWrap(True)
        layout.addWidget(self.samples_root_label)

        self.open_assets_dir_button = QPushButton("选择素材目录")
        self.open_assets_dir_button.clicked.connect(self._choose_assets_directory)
        layout.addWidget(self.open_assets_dir_button)
        return panel

    def _build_bottom_center_panel(self) -> QWidget:
        """
        构建下方面板中部的控制区。
        """
        panel = QFrame()
        panel.setObjectName("Panel")
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(14, 14, 14, 14)
        layout.setSpacing(10)

        layout.addWidget(self._build_section_title("播放与推理"))

        self.play_pause_button = QPushButton("播放")
        self.play_pause_button.clicked.connect(self._toggle_playback)
        layout.addWidget(self.play_pause_button)

        self.reset_button = QPushButton("重置到首帧")
        self.reset_button.clicked.connect(self._reset_current_asset)
        layout.addWidget(self.reset_button)

        form = QFormLayout()
        form.setLabelAlignment(Qt.AlignmentFlag.AlignLeft)

        self.conf_spin = QDoubleSpinBox()
        self.conf_spin.setRange(0.01, 0.99)
        self.conf_spin.setSingleStep(0.05)
        self.conf_spin.setValue(self.config.default_conf)
        form.addRow("置信度阈值", self.conf_spin)

        self.iou_spin = QDoubleSpinBox()
        self.iou_spin.setRange(0.01, 0.99)
        self.iou_spin.setSingleStep(0.05)
        self.iou_spin.setValue(self.config.default_iou)
        form.addRow("NMS IoU", self.iou_spin)

        self.fps_spin = QSpinBox()
        self.fps_spin.setRange(1, 60)
        self.fps_spin.setValue(30)
        form.addRow("播放 FPS", self.fps_spin)

        layout.addLayout(form)
        return panel

    def _build_top_image_panel(self) -> QWidget:
        """
        构建上方双画面大展示区。
        """
        panel = QFrame()
        panel.setObjectName("Panel")
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(14, 14, 14, 14)
        layout.setSpacing(8)

        image_splitter = QSplitter(Qt.Orientation.Horizontal)
        image_splitter.setChildrenCollapsible(False)

        self.rgb_view = self._build_image_card("RGB 画面")
        self.ir_view = self._build_image_card("IR 画面")

        image_splitter.addWidget(self.rgb_view)
        image_splitter.addWidget(self.ir_view)
        image_splitter.setSizes([760, 760])
        layout.addWidget(image_splitter, 1)
        return panel

    def _build_bottom_right_panel(self) -> QWidget:
        """
        构建下方面板右侧的信息与图例区。
        """
        panel = QFrame()
        panel.setObjectName("Panel")
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(14, 14, 14, 14)
        layout.setSpacing(10)

        layout.addWidget(self._build_section_title("状态与图例"))

        self.asset_label = QLabel("当前素材：未选择")
        self.mode_label = QLabel("当前模式：-")
        self.frame_label = QLabel("当前帧：-")
        self.play_label = QLabel("播放状态：停止")
        self.latency_label = QLabel("最近推理时长：-")

        for widget in (self.asset_label, self.mode_label, self.frame_label, self.play_label, self.latency_label):
            widget.setWordWrap(True)
            layout.addWidget(widget)

        self.stats_text = QPlainTextEdit()
        self.stats_text.setReadOnly(True)
        self.stats_text.setPlainText("等待推理结果...")
        layout.addWidget(self.stats_text, 1)
        return panel

    def _build_bottom_dashboard(self) -> QWidget:
        """
        构建下方信息与控制总面板。
        """
        container = QWidget()
        layout = QSplitter(Qt.Orientation.Horizontal, container)
        layout.setChildrenCollapsible(False)
        layout.addWidget(self._build_bottom_left_panel())
        layout.addWidget(self._build_bottom_center_panel())
        layout.addWidget(self._build_bottom_right_panel())
        layout.setSizes([430, 340, 430])

        wrapper = QVBoxLayout(container)
        wrapper.setContentsMargins(0, 0, 0, 0)
        wrapper.addWidget(layout)
        container.setMaximumHeight(290)
        container.setMinimumHeight(240)
        return container

    def _build_section_title(self, text: str) -> QLabel:
        """
        构建区域标题标签。
        """
        label = QLabel(text)
        label.setObjectName("SectionTitle")
        return label

    def _build_image_card(self, title: str) -> QWidget:
        """
        构建单个图像展示卡片。
        """
        container = QFrame()
        container.setObjectName("ImageCard")
        layout = QVBoxLayout(container)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        title_label = QLabel(title)
        title_label.setObjectName("ImageCaption")
        layout.addWidget(title_label)

        label = QLabel()
        label.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignHCenter)
        label.setMinimumSize(360, 320)
        label.setObjectName("ImagePixmapLabel")
        layout.addWidget(label, 1)
        return container

    def _load_assets_from_root(self, samples_dir: Path) -> None:
        """
        扫描指定素材根目录，并刷新列表。
        """
        self.samples_root_dir = samples_dir
        self.samples_root_label.setText(f"当前素材根目录：{samples_dir.as_posix()}")
        self.assets = discover_sample_assets(samples_dir)
        self.sample_list.clear()
        for asset in self.assets:
            item = QListWidgetItem(f"{asset.display_name}  [{asset.asset_type}]")
            item.setData(Qt.ItemDataRole.UserRole, asset)
            self.sample_list.addItem(item)
        if self.assets:
            self.sample_list.setCurrentRow(0)

    def _on_sample_selection_changed(self) -> None:
        """
        当用户在列表中切换素材时，激活该素材并刷新首帧。
        """
        items = self.sample_list.selectedItems()
        if not items:
            return
        asset = items[0].data(Qt.ItemDataRole.UserRole)
        if isinstance(asset, SampleAsset):
            self._activate_asset(asset)

    def _activate_asset(self, asset: SampleAsset) -> None:
        """
        激活指定素材。
        """
        self.frame_timer.stop()
        self.play_pause_button.setText("播放")
        self.current_asset = asset
        self.current_frame_index = 0
        self.latest_result = None

        self.asset_label.setText(f"当前素材：{asset.display_name}")
        self.mode_label.setText(f"当前模式：{asset.asset_type}")
        self.fps_spin.setValue(max(1, int(asset.fps)))
        self.play_label.setText("播放状态：停止")

        self._load_current_frame(submit_inference=True)

    def _choose_assets_directory(self) -> None:
        """
        让用户选择素材目录。

        支持两种情况：
- 选中单个案例目录：立即加载该案例。
- 选中素材根目录：扫描其下所有案例并刷新列表。
        """
        directory = QFileDialog.getExistingDirectory(
            self,
            "选择素材目录",
            self.samples_root_dir.as_posix() if self.samples_root_dir.exists() else self.config.project_root.as_posix(),
        )
        if not directory:
            return

        selected_dir = Path(directory)
        try:
            asset = build_asset_from_case_dir(selected_dir)
            self._activate_asset(asset)
        except Exception as exc:
            assets = discover_sample_assets(selected_dir)
            if not assets:
                QMessageBox.critical(
                    self,
                    "素材目录错误",
                    f"{selected_dir.as_posix()}\n既不是单个案例目录，也不包含可扫描案例。\n\n原始错误：{exc}",
                )
                return
            self._load_assets_from_root(selected_dir)

    def _toggle_playback(self) -> None:
        """
        切换播放与暂停状态。
        """
        if self.current_asset is None:
            QMessageBox.information(self, "提示", "请先选择素材。")
            return
        if self.current_asset.asset_type != "sequence":
            QMessageBox.information(self, "提示", "当前素材是静态图片对，不需要播放。")
            return

        if self.frame_timer.isActive():
            self.frame_timer.stop()
            self.play_pause_button.setText("播放")
            self.play_label.setText("播放状态：暂停")
            return

        interval_ms = max(1, int(round(1000.0 / max(1, self.fps_spin.value()))))
        self.frame_timer.start(interval_ms)
        self.play_pause_button.setText("暂停")
        self.play_label.setText(f"播放状态：运行中 ({self.fps_spin.value()} FPS)")

    def _reset_current_asset(self) -> None:
        """
        重置当前素材到首帧并触发一次推理。
        """
        if self.current_asset is None:
            return
        self.frame_timer.stop()
        self.play_pause_button.setText("播放")
        self.play_label.setText("播放状态：停止")
        self.current_frame_index = 0
        self._load_current_frame(submit_inference=True)

    def _on_frame_tick(self) -> None:
        """
        播放定时器回调。

        逻辑：
- 每次只推进一帧。
- 读取当前帧并立即刷新画面。
- 同时把当前帧提交给后台推理线程。
        """
        if self.current_asset is None or self.current_asset.asset_type != "sequence":
            return
        self.current_frame_index = (self.current_frame_index + 1) % max(1, self.current_asset.frame_count())
        self._load_current_frame(submit_inference=True)

    def _load_current_frame(self, submit_inference: bool) -> None:
        """
        读取当前素材的当前帧，并根据需要提交推理。
        """
        if self.current_asset is None or not self.current_asset.frame_pairs:
            return
        frame_pair = self.current_asset.frame_pairs[self.current_frame_index]

        rgb = cv2.imread(frame_pair.rgb_path.as_posix(), cv2.IMREAD_UNCHANGED)
        ir = cv2.imread(frame_pair.ir_path.as_posix(), cv2.IMREAD_UNCHANGED)
        if rgb is None or ir is None:
            QMessageBox.critical(self, "读取失败", f"无法读取帧：\n{frame_pair.rgb_path}\n{frame_pair.ir_path}")
            return

        self.current_rgb_frame = self._normalize_display_frame(rgb)
        self.current_ir_frame = self._normalize_display_frame(ir)
        self.frame_label.setText(f"当前帧：{self.current_frame_index + 1} / {self.current_asset.frame_count()}")
        self._render_current_frame()

        if submit_inference:
            self._submit_current_frame_for_inference()

    def _submit_current_frame_for_inference(self) -> None:
        """
        将当前帧提交给后台推理线程。
        """
        if self.current_asset is None or self.current_rgb_frame is None or self.current_ir_frame is None:
            return

        task = InferenceTask(
            asset_id=self.current_asset.asset_id,
            frame_index=self.current_frame_index,
            rgb_frame=self.current_rgb_frame.copy(),
            ir_frame=self.current_ir_frame.copy(),
            conf=float(self.conf_spin.value()),
            iou=float(self.iou_spin.value()),
        )
        self.worker.submit(task)

    def _on_worker_status_changed(self, message: str) -> None:
        """
        接收后台线程状态消息。
        """
        self.model_status_label.setText(f"模型状态：{message}")

    def _on_worker_error(self, message: str) -> None:
        """
        接收后台线程错误消息。
        """
        self.model_status_label.setText("模型状态：异常")
        QMessageBox.critical(self, "后台线程错误", message)

    def _on_inference_result(self, result: object) -> None:
        """
        处理后台线程返回的推理结果。
        """
        if not isinstance(result, InferenceResult):
            return
        if self.current_asset is None:
            return
        if result.asset_id != self.current_asset.asset_id:
            return

        self.latest_result = result
        self.latency_label.setText(f"最近推理时长：{result.elapsed_ms:.1f} ms")
        self.stats_text.setPlainText(
            build_stats_text(
                total_count=result.total_count,
                class_counts=result.class_counts,
                elapsed_ms=result.elapsed_ms,
            )
        )
        self._render_current_frame()

    def _render_current_frame(self) -> None:
        """
        根据当前画面与最近一次推理结果刷新显示。

        注意：
- 为了保持播放流畅，这里默认允许“结果略滞后于画面”。
- 若结果与当前帧相差过大，则回退为纯原图，避免框明显错位。
        """
        if self.current_rgb_frame is None or self.current_ir_frame is None:
            return

        rgb_canvas = self.current_rgb_frame.copy()
        ir_canvas = self.current_ir_frame.copy()

        if self.latest_result is not None and self.current_asset is not None:
            frame_gap = abs(self.latest_result.frame_index - self.current_frame_index)
            can_overlay = (
                self.current_asset.asset_type == "image_pair"
                or frame_gap <= 3
            )
            if can_overlay:
                rgb_canvas = draw_detections(rgb_canvas, self.latest_result.detections, use_ir_polygon=False)
                ir_canvas = draw_detections(ir_canvas, self.latest_result.detections, use_ir_polygon=True)

        rgb_pixmap = image_to_pixmap(
            rgb_canvas,
            max_width=max(360, self._image_label(self.rgb_view).width() - 10),
            max_height=max(320, self._image_label(self.rgb_view).height() - 10),
        )
        ir_pixmap = image_to_pixmap(
            ir_canvas,
            max_width=max(360, self._image_label(self.ir_view).width() - 10),
            max_height=max(320, self._image_label(self.ir_view).height() - 10),
        )
        self._image_label(self.rgb_view).setPixmap(rgb_pixmap)
        self._image_label(self.ir_view).setPixmap(ir_pixmap)

    def _normalize_display_frame(self, image: np.ndarray) -> np.ndarray:
        """
        将读入图像统一整理为适合界面显示的 3 通道 BGR。
        """
        if image.ndim == 2:
            return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        if image.ndim == 3 and image.shape[2] == 4:
            return cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
        return image

    def _image_label(self, container: QWidget) -> QLabel:
        """
        从图像卡片容器中取回实际承载像素图的标签。
        """
        label = container.findChild(QLabel, "ImagePixmapLabel")
        if label is None:
            raise RuntimeError("未找到图像显示标签。")
        return label

    def resizeEvent(self, event) -> None:  # type: ignore[override]
        """
        窗口尺寸变化时重新按当前控件大小缩放图像。
        """
        super().resizeEvent(event)
        self._render_current_frame()

    def closeEvent(self, event: QCloseEvent) -> None:
        """
        关闭窗口前停止后台线程与定时器。
        """
        self.frame_timer.stop()
        self.worker.stop()
        self.worker.wait(3000)
        super().closeEvent(event)
