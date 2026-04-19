"""
异步推理线程。

设计目标：
- 模型只在后台线程加载一次。
- UI 线程只提交最新任务，不等待推理完成。
- 队列最多保留一个待处理任务，以实现“丢旧帧、保最新”的实时演示策略。
"""

from __future__ import annotations

import queue
import threading

from PySide6.QtCore import QThread, Signal

from huiyan_demo.config import DemoConfig
from huiyan_demo.models import InferenceResult, InferenceTask
from huiyan_demo.runtime import DualModalObbRuntime


class InferenceWorker(QThread):
    """
    后台推理线程。
    """

    status_changed = Signal(str)
    error_occurred = Signal(str)
    result_ready = Signal(object)

    def __init__(self, config: DemoConfig):
        """
        初始化后台线程与单槽任务队列。
        """
        super().__init__()
        self.config = config
        self._queue: queue.Queue[InferenceTask | None] = queue.Queue(maxsize=1)
        self._stop_event = threading.Event()

    def submit(self, task: InferenceTask) -> None:
        """
        提交新的推理任务。

        行为约定：
- 若队列中已有旧任务但尚未处理，则直接丢弃旧任务，保留最新一帧。
        """
        if self._stop_event.is_set():
            return
        try:
            self._queue.get_nowait()
        except queue.Empty:
            pass
        try:
            self._queue.put_nowait(task)
        except queue.Full:
            # 理论上在先清空后再写入时不会进入这里；保留兜底逻辑，避免异常外泄到 UI 线程。
            pass

    def stop(self) -> None:
        """
        请求线程退出。
        """
        self._stop_event.set()
        try:
            self._queue.put_nowait(None)
        except queue.Full:
            pass

    def run(self) -> None:
        """
        后台线程主循环。
        """
        try:
            self.status_changed.emit("正在加载模型...")
            runtime = DualModalObbRuntime(self.config)
            self.status_changed.emit(f"模型已加载：{self.config.default_weights.name} | 设备={runtime.device}")
        except Exception as exc:
            self.error_occurred.emit(f"模型加载失败：{exc}")
            return

        while not self._stop_event.is_set():
            try:
                task = self._queue.get(timeout=0.1)
            except queue.Empty:
                continue

            if task is None:
                break

            try:
                result: InferenceResult = runtime.infer_task(task)
                self.result_ready.emit(result)
            except Exception as exc:
                self.error_occurred.emit(f"推理失败：{exc}")
