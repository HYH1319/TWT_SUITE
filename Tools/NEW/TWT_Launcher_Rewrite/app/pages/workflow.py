"""工作流页面：左侧工作流清单 + 右侧步骤时间轴。"""
from __future__ import annotations

from typing import Callable, List, Optional

from PyQt5.QtCore import QPoint, Qt, pyqtSignal
from PyQt5.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QMenu,
    QMessageBox,
    QProgressBar,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from .. import theme
from ..models import (
    STATUS_PENDING,
    STATUS_SKIPPED,
    Workflow,
)
from ..utils import open_folder
from ..widgets.common import EmptyState, Panel, make_button, make_label
from ..widgets.flow import StepCard, WorkflowRow

PANEL_WIDTH = 286


class WorkflowPage(QWidget):
    """总分结构中的“流程”视图，支持内置标准流与用户自定义流程。"""

    run_step = pyqtSignal(str, str, str)
    notify = pyqtSignal(str)

    def __init__(
        self,
        store,
        launch_callback: Callable[[str, str, str], bool],
        program_provider: Callable[[], list],
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.store = store
        self.launch_callback = launch_callback
        self.program_provider = program_provider
        self.current_id: Optional[str] = None
        self.hint_expanded = bool(store.get_setting("workflow_hint_expanded", True))
        self._rows: dict = {}
        self._step_cards: List[StepCard] = []

        outer = QHBoxLayout(self)
        outer.setContentsMargins(24, 18, 24, 10)
        outer.setSpacing(16)

        outer.addWidget(self._build_list_panel())
        outer.addWidget(self._build_detail_panel(), 1)

        self.reload()

    # ------------------------------------------------------------------ 左侧
    def _build_list_panel(self) -> QWidget:
        panel = Panel(margins=(16, 16, 16, 14), spacing=10)
        panel.setFixedWidth(theme.scale(PANEL_WIDTH))

        crumb = make_label("工作流", "crumb")
        panel.body.addWidget(crumb)

        title_row = QHBoxLayout()
        title_row.setSpacing(8)
        title_row.addWidget(make_label("我的工作流", "pageTitle"))
        title_row.addStretch(1)
        new_button = make_button("＋ 新建", "soft", height=28)
        new_button.setToolTip("创建自定义工作流")
        new_button.clicked.connect(self.create_workflow)
        title_row.addWidget(new_button)
        panel.body.addLayout(title_row)

        panel.body.addWidget(make_label("按顺序编排程序，沉淀可复用的计算链路。", "pageSub", wrap=True))

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.rows_host = QWidget()
        self.rows_layout = QVBoxLayout(self.rows_host)
        self.rows_layout.setContentsMargins(0, 4, 0, 4)
        self.rows_layout.setSpacing(4)
        self.rows_layout.addStretch(1)
        scroll.setWidget(self.rows_host)
        panel.body.addWidget(scroll, 1)

        restore_button = make_button("恢复内置标准流", "ghost", height=30)
        restore_button.setToolTip("若内置“圆形束行波管多频点全周期相速度优化标准流”被删除，可一键恢复")
        restore_button.clicked.connect(self.restore_builtin)
        panel.body.addWidget(restore_button)
        return panel

    # ------------------------------------------------------------------ 右侧
    def _build_detail_panel(self) -> QWidget:
        panel = Panel(margins=(22, 18, 22, 14), spacing=10)
        panel.body.setSpacing(10)

        header = QHBoxLayout()
        header.setSpacing(8)
        title_column = QVBoxLayout()
        title_column.setSpacing(3)
        self.detail_title = make_label("", "pageTitle")
        title_column.addWidget(self.detail_title)
        self.detail_desc = make_label("", "pageSub", wrap=True)
        title_column.addWidget(self.detail_desc)
        header.addLayout(title_column, 1)

        self.edit_button = make_button("编辑", "ghost", height=30)
        self.edit_button.clicked.connect(self.edit_workflow)
        self.duplicate_button = make_button("复制", "ghost", height=30)
        self.duplicate_button.clicked.connect(self.duplicate_workflow)
        self.delete_button = make_button("删除", "danger", height=30)
        self.delete_button.clicked.connect(self.delete_workflow)
        header.addWidget(self.edit_button, 0, Qt.AlignTop)
        header.addWidget(self.duplicate_button, 0, Qt.AlignTop)
        header.addWidget(self.delete_button, 0, Qt.AlignTop)
        panel.body.addLayout(header)

        divider = QFrame()
        divider.setProperty("role", "divider")
        divider.setFixedHeight(1)
        panel.body.addWidget(divider)

        progress_row = QHBoxLayout()
        progress_row.setSpacing(10)
        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setTextVisible(False)
        self.progress_bar.setFixedHeight(theme.scale(8))
        progress_row.addWidget(self.progress_bar, 1)
        self.progress_label = make_label("", "pageSub")
        self.progress_label.setFixedWidth(theme.scale(168))
        progress_row.addWidget(self.progress_label)

        self.reset_button = make_button("重置进度", "ghost", height=28)
        self.reset_button.clicked.connect(self.reset_progress)
        progress_row.addWidget(self.reset_button)

        self.next_button = make_button("完成当前步并继续", "soft", height=28)
        self.next_button.clicked.connect(self.complete_current)
        progress_row.addWidget(self.next_button)
        panel.body.addLayout(progress_row)

        self.steps_scroll = QScrollArea()
        self.steps_scroll.setWidgetResizable(True)
        self.steps_scroll.setFrameShape(QFrame.NoFrame)
        self.steps_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.steps_host = QWidget()
        self.steps_layout = QVBoxLayout(self.steps_host)
        self.steps_layout.setContentsMargins(0, 6, 6, 12)
        self.steps_layout.setSpacing(10)
        self.steps_layout.addStretch(1)
        self.steps_scroll.setWidget(self.steps_host)
        panel.body.addWidget(self.steps_scroll, 1)
        return panel

    # ------------------------------------------------------------------ 刷新
    @property
    def workflows(self) -> List[Workflow]:
        return self.store.workflows

    def current_workflow(self) -> Optional[Workflow]:
        if self.current_id:
            return self.store.workflow_by_id(self.current_id)
        return None

    def _guard_tooltips(self) -> None:
        window = self.window()
        if hasattr(window, "guard_tooltips"):
            window.guard_tooltips(0.8)

    def reload(self, keep: Optional[str] = None) -> None:
        self._guard_tooltips()
        keep = keep or self.current_id
        if keep and self.store.workflow_by_id(keep) is None:
            keep = None
        if keep is None and self.workflows:
            keep = self.workflows[0].id
        self.current_id = keep
        self._rebuild_rows()
        self._rebuild_steps()

    def _rebuild_rows(self) -> None:
        while self.rows_layout.count() > 1:
            item = self.rows_layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.hide()
                widget.deleteLater()
        self._rows = {}
        if not self.workflows:
            self.rows_layout.insertWidget(0, make_label("暂无工作流", "muted"))
            return
        for workflow in self.workflows:
            row = WorkflowRow(workflow, active=workflow.id == self.current_id)
            row.clicked.connect(self.select_workflow)
            row.double_clicked.connect(self.select_workflow)
            self.rows_layout.insertWidget(self.rows_layout.count() - 1, row)
            self._rows[workflow.id] = row

    def _rebuild_steps(self) -> None:
        for card in self._step_cards:
            card.hide()
            card.deleteLater()
        self._step_cards = []
        while self.steps_layout.count() > 1:
            item = self.steps_layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.hide()
                widget.deleteLater()

        workflow = self.current_workflow()
        if workflow is None:
            self.detail_title.setText("工作流")
            self.detail_desc.setText("创建一个工作流，把常用计算流程串起来。")
            self.progress_bar.setValue(0)
            self.progress_label.setText("")
            self.next_button.setEnabled(False)
            self.reset_button.setEnabled(False)
            self.edit_button.setEnabled(False)
            self.duplicate_button.setEnabled(False)
            self.delete_button.setEnabled(False)
            empty = EmptyState(
                "🧭",
                "还没有工作流",
                "点击左侧“＋ 新建”创建自定义工作流，或恢复内置标准流。",
            )
            self.steps_layout.insertWidget(0, empty)
            return

        self.edit_button.setEnabled(True)
        self.duplicate_button.setEnabled(True)
        self.delete_button.setEnabled(not workflow.builtin)
        self.delete_button.setToolTip(
            "内置标准流不可删除；可复制后修改" if workflow.builtin else "删除该工作流"
        )
        self.reset_button.setEnabled(True)
        self.next_button.setEnabled(workflow.current_index >= 0)

        suffix = " · 内置标准流" if workflow.builtin else " · 自定义工作流"
        self.detail_title.setText(workflow.name)
        self.detail_desc.setText(workflow.description + suffix)
        self._update_progress()

        base_path = self.store.base_path
        for index, step in enumerate(workflow.steps):
            card = StepCard(
                index,
                step,
                workflow.status_of(index),
                base_path,
                hint_expanded=self.hint_expanded,
            )
            card.hint_toggled.connect(self._on_hint_toggled)
            card.set_position(
                index == 0,
                index == len(workflow.steps) - 1,
                workflow.status_of(index - 1) if index > 0 else "",
            )
            card.launch_clicked.connect(self.launch_step)
            card.done_clicked.connect(self.mark_step_done)
            card.skip_clicked.connect(self.mark_step_skipped)
            card.reset_clicked.connect(self.mark_step_reset)
            card.context_requested.connect(self._show_path_menu)
            self._step_cards.append(card)
            self.steps_layout.insertWidget(self.steps_layout.count() - 1, card)

        current = workflow.current_index
        if 0 <= current < len(self._step_cards):
            self.steps_scroll.ensureWidgetVisible(self._step_cards[current], 0, 40)

    def _on_hint_toggled(self, expanded: bool) -> None:
        self.hint_expanded = expanded
        self.store.set_setting("workflow_hint_expanded", expanded)
        for card in self._step_cards:
            card.set_hint_expanded(expanded)

    def _update_progress(self) -> None:
        workflow = self.current_workflow()
        if workflow is None:
            return
        self.progress_bar.setValue(workflow.progress)
        if workflow.is_completed:
            self.progress_label.setText("✓ 全部步骤已完成")
        else:
            current = workflow.current_index
            self.progress_label.setText(
                f"第 {current + 1} / {len(workflow.steps)} 步 · 已完成 {workflow.done_count} 步"
            )

    # ------------------------------------------------------------------ 选择
    def select_workflow(self, workflow_id: str) -> None:
        if workflow_id == self.current_id:
            return
        self._guard_tooltips()
        self.current_id = workflow_id
        for wid, row in self._rows.items():
            active = "true" if wid == workflow_id else "false"
            if row.property("active") != active:
                row.setProperty("active", active)
                theme.restyle(row)
        self._rebuild_steps()

    # ------------------------------------------------------------------ 步骤动作
    def launch_step(self, index: int) -> None:
        workflow = self.current_workflow()
        if workflow is None or not (0 <= index < len(workflow.steps)):
            return
        step = workflow.steps[index]
        if self.launch_callback(step.path, step.title, step.hint):
            workflow.mark_running(index)
            self.store.upsert_workflow(workflow)
            self._refresh_workflow_state()
            self._step_cards[index].update_state(workflow.status_of(index))
            self.notify.emit(f"已启动第 {index + 1} 步：{step.title}")

    def mark_step_done(self, index: int) -> None:
        workflow = self.current_workflow()
        if workflow is None:
            return
        workflow.mark_done(index)
        self.store.upsert_workflow(workflow)
        self._refresh_workflow_state()
        self._step_cards[index].update_state(workflow.status_of(index))
        self._focus_current_step()

    def mark_step_skipped(self, index: int) -> None:
        workflow = self.current_workflow()
        if workflow is None:
            return
        workflow.statuses[index] = STATUS_SKIPPED
        self.store.upsert_workflow(workflow)
        self._refresh_workflow_state()
        self._step_cards[index].update_state(workflow.status_of(index))
        self._focus_current_step()

    def mark_step_reset(self, index: int) -> None:
        workflow = self.current_workflow()
        if workflow is None:
            return
        workflow.statuses[index] = STATUS_PENDING
        self.store.upsert_workflow(workflow)
        self._refresh_workflow_state()
        self._step_cards[index].update_state(workflow.status_of(index))

    def complete_current(self) -> None:
        workflow = self.current_workflow()
        if workflow is None:
            return
        current = workflow.current_index
        if current >= 0:
            self.mark_step_done(current)

    def reset_progress(self) -> None:
        workflow = self.current_workflow()
        if workflow is None:
            return
        if not workflow.steps:
            return
        answer = QMessageBox.question(
            self,
            "重置进度",
            f"确定把「{workflow.name}」的全部步骤重置为待执行吗？",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No,
        )
        if answer != QMessageBox.Yes:
            return
        workflow.reset()
        self.store.upsert_workflow(workflow)
        self._refresh_workflow_state()
        for index, card in enumerate(self._step_cards):
            card.update_state(workflow.status_of(index))
        self.notify.emit("已重置工作流进度")

    def _focus_current_step(self) -> None:
        workflow = self.current_workflow()
        if workflow is None:
            return
        current = workflow.current_index
        if 0 <= current < len(self._step_cards):
            self.steps_scroll.ensureWidgetVisible(self._step_cards[current], 0, 40)

    def _refresh_workflow_state(self) -> None:
        self._guard_tooltips()
        workflow = self.current_workflow()
        if workflow is None:
            return
        self._update_progress()
        self.next_button.setEnabled(workflow.current_index >= 0)
        self._rebuild_rows()

    # ------------------------------------------------------------------ 编辑
    def create_workflow(self) -> None:
        from ..dialogs.workflow_editor import WorkflowEditorDialog

        dialog = WorkflowEditorDialog(
            self,
            workflow=None,
            programs=self.program_provider(),
            base_path=self.store.base_path,
        )
        if dialog.exec_():
            workflow = dialog.result_workflow()
            if workflow is None or not workflow.steps:
                return
            self.store.add_workflow(workflow)
            self.reload(keep=workflow.id)
            self.notify.emit("已创建新工作流")

    def edit_workflow(self) -> None:
        from ..dialogs.workflow_editor import WorkflowEditorDialog

        workflow = self.current_workflow()
        if workflow is None:
            return
        dialog = WorkflowEditorDialog(
            self,
            workflow=workflow,
            programs=self.program_provider(),
            base_path=self.store.base_path,
        )
        if dialog.exec_():
            updated = dialog.result_workflow()
            if updated is None:
                return
            updated.builtin = workflow.builtin
            self.store.upsert_workflow(updated)
            self.reload(keep=updated.id)
            self.notify.emit("工作流已保存")

    def duplicate_workflow(self) -> None:
        workflow = self.current_workflow()
        if workflow is None:
            return
        clone = self.store.duplicate_workflow(workflow)
        self.reload(keep=clone.id)
        self.notify.emit("已复制工作流，可自由修改")

    def delete_workflow(self) -> None:
        workflow = self.current_workflow()
        if workflow is None or workflow.builtin:
            return
        answer = QMessageBox.question(
            self,
            "删除工作流",
            f"确定删除「{workflow.name}」吗？该操作不可撤销。",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No,
        )
        if answer != QMessageBox.Yes:
            return
        self.store.remove_workflow(workflow.id)
        self.current_id = None
        self.reload()
        self.notify.emit("工作流已删除")

    def restore_builtin(self) -> None:
        self.store.ensure_default_workflow()
        self.reload()
        self.notify.emit("内置标准流已就绪")

    # ------------------------------------------------------------------ 菜单
    def _show_path_menu(self, path: str, position: QPoint) -> None:
        menu = QMenu(self)
        open_action = menu.addAction("📁  打开程序目录")
        copy_action = menu.addAction("📋  复制程序路径")
        chosen = menu.exec_(position)
        if chosen == open_action:
            try:
                open_folder(path)
            except Exception:
                pass
        elif chosen == copy_action:
            from PyQt5.QtWidgets import QApplication

            QApplication.clipboard().setText(path)
            self.notify.emit("已复制程序路径")
