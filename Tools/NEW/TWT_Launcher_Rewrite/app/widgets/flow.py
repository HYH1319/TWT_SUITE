"""工作流相关控件：工作流列表行与步骤卡片（带时间轴）。"""
from __future__ import annotations

from PyQt5.QtCore import QPoint, QRectF, Qt, pyqtSignal
from PyQt5.QtGui import QColor, QFont, QPainter, QPen
from PyQt5.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QVBoxLayout,
    QWidget,
)

from .. import theme
from ..models import (
    STATUS_DONE,
    STATUS_LABELS,
    STATUS_OBJECT_NAMES,
    STATUS_PENDING,
    STATUS_RUNNING,
    STATUS_SKIPPED,
    Workflow,
    WorkflowStep,
)
from .common import ElidedLabel, make_button, make_label


class WorkflowRow(QWidget):
    """左侧工作流列表项。"""

    clicked = pyqtSignal(str)
    double_clicked = pyqtSignal(str)

    def __init__(self, workflow: Workflow, active: bool = False, parent=None) -> None:
        super().__init__(parent)
        self.workflow_id = workflow.id
        self.setObjectName("WorkflowRow")
        self.setAttribute(Qt.WA_StyledBackground, True)
        self.setAttribute(Qt.WA_Hover, True)
        self.setProperty("active", "true" if active else "false")
        self.setCursor(Qt.PointingHandCursor)
        self.setFixedHeight(theme.scale(68))

        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 9, 12, 9)
        layout.setSpacing(5)

        top = QHBoxLayout()
        top.setSpacing(6)
        if workflow.builtin:
            pin = QLabel("内置")
            pin.setProperty("role", "tag")
            top.addWidget(pin)
        name = ElidedLabel(workflow.name, "flowName")
        top.addWidget(name, 1)
        layout.addLayout(top)

        bottom = QHBoxLayout()
        bottom.setSpacing(8)
        bar = QProgressBar()
        bar.setRange(0, 100)
        bar.setValue(workflow.progress)
        bar.setTextVisible(False)
        bar.setFixedHeight(theme.scale(6))
        bar.setToolTip(f"已完成 {workflow.done_count}/{len(workflow.steps)} 步")
        bottom.addWidget(bar, 1)
        percent = make_label(f"{workflow.progress}%", "cardMeta")
        percent.setFixedWidth(theme.scale(32))
        bottom.addWidget(percent)
        layout.addLayout(bottom)

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.LeftButton:
            self.clicked.emit(self.workflow_id)
        super().mousePressEvent(event)

    def mouseDoubleClickEvent(self, event) -> None:
        if event.button() == Qt.LeftButton:
            self.double_clicked.emit(self.workflow_id)
        super().mouseDoubleClickEvent(event)


class StepCard(QWidget):
    """时间轴上的单个步骤卡片。"""

    launch_clicked = pyqtSignal(int)
    done_clicked = pyqtSignal(int)
    skip_clicked = pyqtSignal(int)
    reset_clicked = pyqtSignal(int)
    context_requested = pyqtSignal(str, QPoint)
    hint_toggled = pyqtSignal(bool)

    def __init__(
        self,
        index: int,
        step: WorkflowStep,
        status: str = STATUS_PENDING,
        base_path: str = "",
        hint_expanded: bool = True,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.index = index
        self.step = step
        self.status = status
        self.base_path = base_path
        self.hint_expanded = hint_expanded
        self.setObjectName("StepCard")
        self.setAttribute(Qt.WA_StyledBackground, True)
        self.setProperty("state", status)
        self.setMinimumHeight(theme.scale(148))
        self.setCursor(Qt.ArrowCursor)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(theme.scale(58), theme.scale(15), theme.scale(16), theme.scale(13))
        layout.setSpacing(7)

        title_row = QHBoxLayout()
        title_row.setSpacing(8)
        title = make_label(f"{index + 1}. {step.title}", "stepTitle", wrap=True)
        title_row.addWidget(title, 1)
        self.status_label = make_label(STATUS_LABELS.get(status, "待执行"))
        self.status_label.setProperty("role", STATUS_OBJECT_NAMES.get(status, "PillPending"))
        title_row.addWidget(self.status_label, 0, Qt.AlignTop)
        layout.addLayout(title_row)

        hint_row = QHBoxLayout()
        hint_row.setSpacing(8)
        hint_column = QVBoxLayout()
        hint_column.setSpacing(2)
        self.hint_label = make_label(step.hint, "hint", wrap=True)
        self.hint_summary = ElidedLabel(step.hint, "hint")
        self.hint_summary.setFixedHeight(theme.scale(20))
        hint_column.addWidget(self.hint_label)
        hint_column.addWidget(self.hint_summary)
        hint_row.addLayout(hint_column, 1)
        self.hint_button = make_button("收起提示", "link", height=22, width=64)
        self.hint_button.setToolTip("展开或收起本步骤的操作提示")
        self.hint_button.clicked.connect(self._toggle_hint)
        hint_row.addWidget(self.hint_button, 0, Qt.AlignTop)
        layout.addLayout(hint_row)

        path_label = ElidedLabel(step.path, "path")
        layout.addWidget(path_label)

        bottom = QHBoxLayout()
        bottom.setSpacing(8)

        self.launch_button = make_button("▶  启动程序", "primary", height=30)
        self.launch_button.setMinimumWidth(108)
        self.launch_button.clicked.connect(lambda: self.launch_clicked.emit(self.index))
        bottom.addWidget(self.launch_button)

        self.done_button = make_button("✓  完成本步", "ghost", height=30)
        self.done_button.setMinimumWidth(100)
        self.done_button.clicked.connect(lambda: self.done_clicked.emit(self.index))
        bottom.addWidget(self.done_button)

        self.skip_button = make_button("跳过", "ghost", height=30)
        self.skip_button.setMinimumWidth(60)
        self.skip_button.clicked.connect(lambda: self.skip_clicked.emit(self.index))
        bottom.addWidget(self.skip_button)

        self.reset_button = make_button("重置", "ghost", height=30)
        self.reset_button.setMinimumWidth(60)
        self.reset_button.clicked.connect(lambda: self.reset_clicked.emit(self.index))
        bottom.addWidget(self.reset_button)

        bottom.addStretch(1)

        if step.note:
            note = make_label(step.note, "tag")
            bottom.addWidget(note)

        layout.addLayout(bottom)

        self._apply_status(status, emit=False)
        self._apply_hint_state()

    # ------------------------------------------------------------------ 提示
    def _toggle_hint(self) -> None:
        self.hint_expanded = not self.hint_expanded
        self._apply_hint_state()
        self.hint_toggled.emit(self.hint_expanded)

    def set_hint_expanded(self, expanded: bool) -> None:
        if self.hint_expanded == expanded:
            return
        self.hint_expanded = expanded
        self._apply_hint_state()

    def _apply_hint_state(self) -> None:
        self.hint_label.setVisible(self.hint_expanded)
        self.hint_summary.setVisible(not self.hint_expanded)
        self.hint_button.setText("收起提示" if self.hint_expanded else "展开提示")
        self.updateGeometry()

    # ------------------------------------------------------------------ 状态
    def _apply_status(self, status: str, emit: bool = True) -> None:
        self.status = status
        self.setProperty("state", status)
        self.status_label.setProperty("role", STATUS_OBJECT_NAMES.get(status, "PillPending"))
        self.status_label.setText(STATUS_LABELS.get(status, "待执行"))
        theme.restyle(self.status_label)
        theme.restyle(self)

        finished = status in (STATUS_DONE, STATUS_SKIPPED)
        self.done_button.setVisible(status != STATUS_DONE)
        self.reset_button.setVisible(status in (STATUS_DONE, STATUS_SKIPPED, STATUS_RUNNING))
        self.skip_button.setVisible(status not in (STATUS_DONE, STATUS_SKIPPED))
        self.launch_button.setText("▶  重新启动" if finished else "▶  启动程序")
        self.update()

    def update_state(self, status: str, base_path: str = "") -> None:
        if base_path:
            self.base_path = base_path
        self._apply_status(status)

    # ------------------------------------------------------------------ 绘制
    def paintEvent(self, event) -> None:
        super().paintEvent(event)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing, True)

        tokens = theme.TOKENS
        center_x = theme.scale(29)
        circle_y = theme.scale(33)
        radius = theme.scale(13)

        done_line = QColor(tokens["success"])
        done_line.setAlpha(115)
        pending_line = QColor(tokens["border"])
        if not self._is_first:
            painter.setPen(QPen(done_line if self._prev_status == STATUS_DONE else pending_line, 2))
            painter.drawLine(center_x, 0, center_x, circle_y - radius - 4)
        if not self._is_last:
            painter.setPen(QPen(done_line if self.status == STATUS_DONE else pending_line, 2))
            painter.drawLine(center_x, circle_y + radius + 4, center_x, self.height())

        status = self.status
        if status == STATUS_RUNNING:
            fill, border, text_color, glyph = tokens["primary"], tokens["primary"], tokens["on_primary"], str(self.index + 1)
        elif status == STATUS_DONE:
            fill, border, text_color, glyph = tokens["success"], tokens["success"], tokens["on_success"], "✓"
        elif status == STATUS_SKIPPED:
            fill, border, text_color, glyph = tokens["warning_soft"], tokens["warning"], tokens["warning"], "–"
        else:
            fill, border, text_color, glyph = tokens["surface"], tokens["border_strong"], tokens["text_faint"], str(self.index + 1)

        painter.setPen(QPen(QColor(border), 2))
        painter.setBrush(QColor(fill))
        painter.drawEllipse(QRectF(center_x - radius, circle_y - radius, radius * 2, radius * 2))

        font = QFont(self.font())
        font.setPixelSize(theme.scale(13) if status != STATUS_DONE else theme.scale(14))
        font.setBold(True)
        painter.setFont(font)
        painter.setPen(QColor(text_color))
        painter.drawText(
            QRectF(center_x - radius, circle_y - radius, radius * 2, radius * 2),
            Qt.AlignCenter,
            glyph,
        )
        painter.end()

    # 由外部在加入布局后设置首尾标记与上一步状态
    _is_first = False
    _is_last = False
    _prev_status = ""

    def set_position(self, first: bool, last: bool, prev_status: str = "") -> None:
        self._is_first = first
        self._is_last = last
        self._prev_status = prev_status
        self.update()

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.RightButton and self.step.path:
            self.context_requested.emit(self.step.path, event.globalPos())
            return
        super().mousePressEvent(event)

    def contextMenuEvent(self, event) -> None:
        super().contextMenuEvent(event)
