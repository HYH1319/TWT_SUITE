"""工作流编辑器：新建/编辑工作流与单个步骤。"""
from __future__ import annotations

import os
from typing import List, Optional

from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import (
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from .. import theme
from ..models import STATUS_PENDING, Workflow, WorkflowStep
from ..utils import elide
from ..widgets.common import ElidedLabel, Panel, make_button, make_label
from .batch import ProgramPickerDialog
from .common import BaseDialog


class StepEditDialog(BaseDialog):
    def __init__(
        self,
        step: Optional[WorkflowStep],
        programs: List,
        base_path: str,
        parent=None,
    ) -> None:
        super().__init__(
            "步骤设置" if step else "添加步骤",
            "选择程序，并写清这一步需要用户完成的操作与产出",
            660,
            620,
            parent,
        )
        self.programs = programs
        self.base_path = base_path
        self.set_primary_text("确定")

        panel = self.add_panel()

        panel.body.addWidget(make_label("步骤标题", "hint"))
        self.title_edit = QLineEdit(step.title if step else "")
        self.title_edit.setPlaceholderText("例如：数据前处理 · 生成数据表 A")
        panel.body.addWidget(self.title_edit)

        panel.body.addWidget(make_label("程序路径", "hint"))
        path_row = QHBoxLayout()
        path_row.setSpacing(8)
        self.path_edit = QLineEdit(step.path if step else "")
        self.path_edit.setPlaceholderText("选择 .exe 或从程序库挑选")
        path_row.addWidget(self.path_edit, 1)
        browse = make_button("浏览…", "ghost", height=32, width=74)
        browse.clicked.connect(self._browse)
        path_row.addWidget(browse)
        pick = make_button("从程序库选择", "soft", height=32)
        pick.clicked.connect(self._pick_program)
        path_row.addWidget(pick)
        panel.body.addLayout(path_row)

        panel.body.addWidget(make_label("操作提示（显示在步骤卡片上）", "hint"))
        self.hint_edit = QPlainTextEdit(step.hint if step else "")
        self.hint_edit.setPlaceholderText("提示用户在本步骤中需要输入什么、如何判断完成。")
        self.hint_edit.setFixedHeight(theme.scale(150))
        panel.body.addWidget(self.hint_edit)

        panel.body.addWidget(make_label("产出说明（可选）", "hint"))
        self.note_edit = QLineEdit(step.note if step else "")
        self.note_edit.setPlaceholderText("例如：产出：数据表 A")
        panel.body.addWidget(self.note_edit)
        panel.body.addStretch(1)

    def _browse(self) -> None:
        initial = os.path.dirname(self.path_edit.text()) or self.base_path
        path, _ = QFileDialog.getOpenFileName(self, "选择可执行程序", initial, "可执行程序 (*.exe)")
        if path:
            self.path_edit.setText(path)
            if not self.title_edit.text().strip():
                self.title_edit.setText(os.path.splitext(os.path.basename(path))[0])

    def _pick_program(self) -> None:
        dialog = ProgramPickerDialog(self.programs, parent=self)
        if dialog.exec_() and dialog.chosen is not None:
            self.path_edit.setText(dialog.chosen.path)
            if not self.title_edit.text().strip():
                self.title_edit.setText(dialog.chosen.display_name)

    def _on_primary(self) -> None:
        if not self.title_edit.text().strip():
            QMessageBox.information(self, "提示", "请填写步骤标题。")
            self.title_edit.setFocus()
            return
        if not self.path_edit.text().strip():
            QMessageBox.information(self, "提示", "请选择要启动的程序。")
            return
        self.accept()

    def result_step(self) -> WorkflowStep:
        return WorkflowStep(
            title=self.title_edit.text().strip(),
            path=self.path_edit.text().strip(),
            hint=self.hint_edit.toPlainText().strip(),
            note=self.note_edit.text().strip(),
        )


class WorkflowEditorDialog(BaseDialog):
    def __init__(
        self,
        parent=None,
        workflow: Optional[Workflow] = None,
        programs: Optional[List] = None,
        base_path: str = "",
    ) -> None:
        editing = workflow is not None
        super().__init__(
            "编辑工作流" if editing else "新建工作流",
            "命名工作流并编排步骤；可随时调整顺序与提示文案",
            780,
            720,
            parent,
        )
        self.programs = programs or []
        self.base_path = base_path
        self.workflow = Workflow.from_dict(workflow.as_dict()) if workflow else Workflow(name="", steps=[])
        self._original_signature = self._signature()
        self._rows: List[QWidget] = []
        self.set_primary_text("保存工作流")

        meta_panel = Panel(margins=(18, 16, 18, 16), spacing=10)
        meta_panel.body.addWidget(make_label("工作流名称", "hint"))
        self.name_edit = QLineEdit(self.workflow.name)
        self.name_edit.setPlaceholderText("例如：圆形束行波管多频点全周期相速度优化标准流")
        meta_panel.body.addWidget(self.name_edit)

        meta_panel.body.addWidget(make_label("工作流说明", "hint"))
        self.desc_edit = QPlainTextEdit(self.workflow.description)
        self.desc_edit.setPlaceholderText("说明适用场景与关键判断依据，便于团队成员复用。")
        self.desc_edit.setFixedHeight(theme.scale(64))
        meta_panel.body.addWidget(self.desc_edit)
        self.content.addWidget(meta_panel, 0)

        steps_panel = Panel(margins=(18, 16, 18, 14), spacing=10)
        header = QHBoxLayout()
        header.addWidget(make_label("步骤顺序", "sectionTitle"))
        header.addStretch(1)
        add_button = make_button("＋ 添加步骤", "soft", height=30)
        add_button.clicked.connect(self._add_step)
        header.addWidget(add_button)
        steps_panel.body.addLayout(header)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.steps_host = QWidget()
        self.steps_layout = QVBoxLayout(self.steps_host)
        self.steps_layout.setContentsMargins(0, 2, 4, 4)
        self.steps_layout.setSpacing(8)
        self.steps_layout.addStretch(1)
        scroll.setWidget(self.steps_host)
        steps_panel.body.addWidget(scroll, 1)
        self.content.addWidget(steps_panel, 1)

        self._rebuild_rows()

    # ------------------------------------------------------------------ 步骤行
    def _signature(self):
        return [(step.title, step.path, step.hint, step.note) for step in self.workflow.steps]

    def _rebuild_rows(self) -> None:
        for row in self._rows:
            row.hide()
            row.deleteLater()
        self._rows = []
        while self.steps_layout.count() > 1:
            item = self.steps_layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.hide()
                widget.deleteLater()

        if not self.workflow.steps:
            self.steps_layout.insertWidget(
                0, make_label("还没有步骤，点击右上角“＋ 添加步骤”。", "muted")
            )
            return

        for index, step in enumerate(self.workflow.steps):
            row = QWidget()
            row.setObjectName("Row")
            row.setAttribute(Qt.WA_StyledBackground, True)
            row.setFixedHeight(theme.scale(64))
            row_layout = QHBoxLayout(row)
            row_layout.setContentsMargins(8, 6, 8, 6)
            row_layout.setSpacing(10)

            number = make_label(str(index + 1), "tag")
            number.setAlignment(Qt.AlignCenter)
            number.setFixedSize(theme.scale(24), theme.scale(24))
            row_layout.addWidget(number)

            text = QVBoxLayout()
            text.setSpacing(2)
            title_label = ElidedLabel(step.title, "cardTitle")
            path_label = ElidedLabel(step.path, "path")
            text.addWidget(title_label)
            text.addWidget(path_label)
            row_layout.addLayout(text, 1)

            up = make_button("↑", "icon", height=26, width=26, tooltip="上移")
            up.clicked.connect(lambda _=False, i=index: self._move_step(i, -1))
            down = make_button("↓", "icon", height=26, width=26, tooltip="下移")
            down.clicked.connect(lambda _=False, i=index: self._move_step(i, 1))
            edit = make_button("编辑", "ghost", height=26, width=54)
            edit.clicked.connect(lambda _=False, i=index: self._edit_step(i))
            remove = make_button("删除", "danger", height=26, width=54)
            remove.clicked.connect(lambda _=False, i=index: self._remove_step(i))
            row_layout.addWidget(up)
            row_layout.addWidget(down)
            row_layout.addWidget(edit)
            row_layout.addWidget(remove)

            self.steps_layout.insertWidget(self.steps_layout.count() - 1, row)
            self._rows.append(row)

    # ------------------------------------------------------------------ 动作
    def _add_step(self) -> None:
        dialog = StepEditDialog(None, self.programs, self.base_path, self)
        if dialog.exec_():
            self.workflow.steps.append(dialog.result_step())
            self._rebuild_rows()

    def _edit_step(self, index: int) -> None:
        dialog = StepEditDialog(self.workflow.steps[index], self.programs, self.base_path, self)
        if dialog.exec_():
            self.workflow.steps[index] = dialog.result_step()
            self._rebuild_rows()

    def _remove_step(self, index: int) -> None:
        if 0 <= index < len(self.workflow.steps):
            self.workflow.steps.pop(index)
            self._rebuild_rows()

    def _move_step(self, index: int, delta: int) -> None:
        target = index + delta
        if 0 <= target < len(self.workflow.steps):
            steps = self.workflow.steps
            steps[index], steps[target] = steps[target], steps[index]
            self._rebuild_rows()

    # ------------------------------------------------------------------ 保存
    def _on_primary(self) -> None:
        name = self.name_edit.text().strip()
        if not name:
            QMessageBox.information(self, "提示", "请填写工作流名称。")
            self.name_edit.setFocus()
            return
        if not self.workflow.steps:
            QMessageBox.information(self, "提示", "请至少添加一个步骤。")
            return
        missing = [step for step in self.workflow.steps if step.path and not os.path.exists(step.path)]
        if missing:
            answer = QMessageBox.question(
                self,
                "程序不存在",
                "以下步骤的程序路径不存在，仍要保存吗？\n\n"
                + "\n".join(elide(step.path, 72) for step in missing[:4]),
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.No,
            )
            if answer != QMessageBox.Yes:
                return
        self.accept()

    def result_workflow(self) -> Optional[Workflow]:
        name = self.name_edit.text().strip()
        if not name or not self.workflow.steps:
            return None
        workflow = self.workflow
        workflow.name = name
        workflow.description = self.desc_edit.toPlainText().strip()
        if self._signature() != self._original_signature:
            workflow.statuses = [STATUS_PENDING for _ in workflow.steps]
        workflow.normalize()
        return workflow
