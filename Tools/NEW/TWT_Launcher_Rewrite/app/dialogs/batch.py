"""批量启动与快速启动 / 程序选择对话框。"""
from __future__ import annotations

from typing import List, Optional, Set

from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import (
    QHBoxLayout,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QSpinBox,
)

from .. import theme
from ..models import Program
from ..utils import display_group
from ..widgets.common import make_button, make_label, prepare_program_list
from .common import BaseDialog


class BatchLaunchDialog(BaseDialog):
    def __init__(self, programs: List[Program], parent=None) -> None:
        super().__init__("批量启动", "选择需要同时启动的程序，按设定间隔依次打开", 620, 620, parent)
        self.programs = programs
        self.set_primary_text("批量启动")

        panel = self.add_panel(margins=(16, 14, 16, 14), spacing=10)
        self.search_edit = QLineEdit()
        self.search_edit.setPlaceholderText("筛选程序…")
        self.search_edit.textChanged.connect(self._apply_filter)
        panel.body.addWidget(self.search_edit)

        self.list_widget = QListWidget()
        prepare_program_list(self.list_widget)
        panel.body.addWidget(self.list_widget, 1)

        actions = QHBoxLayout()
        actions.setSpacing(8)
        select_all = make_button("全选", "ghost", height=30)
        select_all.clicked.connect(lambda: self._check_all(True))
        clear_all = make_button("清空", "ghost", height=30)
        clear_all.clicked.connect(lambda: self._check_all(False))
        actions.addWidget(select_all)
        actions.addWidget(clear_all)
        actions.addStretch(1)
        actions.addWidget(make_label("启动间隔", "muted"))
        self.delay_spin = QSpinBox()
        self.delay_spin.setRange(0, 60)
        self.delay_spin.setValue(2)
        self.delay_spin.setSuffix(" 秒")
        self.delay_spin.setFixedWidth(theme.scale(96))
        actions.addWidget(self.delay_spin)
        panel.body.addLayout(actions)

        self._populate(programs)

    def _populate(self, programs: List[Program]) -> None:
        self.list_widget.clear()
        current_tab = None
        for program in programs:
            if program.tab_title != current_tab:
                current_tab = program.tab_title
                header = QListWidgetItem(f"· {current_tab}")
                header.setFlags(Qt.NoItemFlags)
                header.setForeground(Qt.gray)
                self.list_widget.addItem(header)
            item = QListWidgetItem(f"{program.icon}  {program.display_name}"
                                   f"   ·   {display_group(program)}")
            item.setFlags(Qt.ItemIsEnabled | Qt.ItemIsUserCheckable)
            item.setCheckState(Qt.Unchecked)
            item.setData(Qt.UserRole, program.path)
            self.list_widget.addItem(item)

    def _apply_filter(self, text: str) -> None:
        text = text.strip().lower()
        for index in range(self.list_widget.count()):
            item = self.list_widget.item(index)
            path = item.data(Qt.UserRole)
            if not path:
                item.setHidden(bool(text))
                continue
            item.setHidden(bool(text) and text not in item.text().lower())

    def _check_all(self, state: bool) -> None:
        for index in range(self.list_widget.count()):
            item = self.list_widget.item(index)
            if item.data(Qt.UserRole) and not item.isHidden():
                item.setCheckState(Qt.Checked if state else Qt.Unchecked)

    def selected_paths(self) -> List[str]:
        paths = []
        for index in range(self.list_widget.count()):
            item = self.list_widget.item(index)
            if item.data(Qt.UserRole) and item.checkState() == Qt.Checked:
                paths.append(item.data(Qt.UserRole))
        return paths

    def delay_seconds(self) -> int:
        return self.delay_spin.value()

    def _on_primary(self) -> None:
        if not self.selected_paths():
            QMessageBox.information(self, "提示", "请至少选择一个程序。")
            return
        self.accept()


class QuickLaunchDialog(BaseDialog):
    """Ctrl+K 快速搜索并启动。"""

    def __init__(self, library, parent=None) -> None:
        super().__init__("快速启动", "输入名称、分类或功能关键词，回车直接启动", 620, 620, parent)
        self.library = library
        self.chosen: Optional[Program] = None
        self.set_primary_text("启动所选")
        self.cancel_button.setText("取消")

        panel = self.add_panel(margins=(16, 14, 16, 14), spacing=10)
        self.search_edit = QLineEdit()
        self.search_edit.setPlaceholderText("搜索程序…")
        self.search_edit.textChanged.connect(self._refresh)
        self.search_edit.returnPressed.connect(self._launch_current)
        panel.body.addWidget(self.search_edit)

        self.list_widget = QListWidget()
        prepare_program_list(self.list_widget)
        self.list_widget.itemDoubleClicked.connect(lambda _: self._launch_current())
        self.list_widget.itemActivated.connect(lambda _: self._launch_current())
        panel.body.addWidget(self.list_widget, 1)
        self._refresh("")
        self.search_edit.setFocus()

    def _refresh(self, text: str) -> None:
        text = text.strip().lower()
        self.list_widget.clear()
        programs = self.library.programs
        if text:
            programs = [
                program
                for program in programs
                if text in program.display_name.lower()
                or text in program.category.lower()
                or text in program.description.lower()
            ]
        for program in programs:
            item = QListWidgetItem(
                f"{program.icon}  {program.display_name}"
                f"    ·  {display_group(program)}"
            )
            item.setData(Qt.UserRole, program)
            item.setToolTip(program.path)
            self.list_widget.addItem(item)
        if self.list_widget.count():
            self.list_widget.setCurrentRow(0)

    def _launch_current(self) -> None:
        item = self.list_widget.currentItem()
        if item is None:
            return
        self.chosen = item.data(Qt.UserRole)
        self.accept()

    def _on_primary(self) -> None:
        self._launch_current()


class ProgramPickerDialog(BaseDialog):
    """从程序库挑选一个程序（用于工作流步骤）。"""

    def __init__(self, programs: List[Program], exclude: Optional[Set[str]] = None, parent=None) -> None:
        super().__init__("选择程序", "从程序库中选择要加入工作流的程序", 640, 620, parent)
        self.programs = programs
        self.exclude = exclude or set()
        self.chosen: Optional[Program] = None
        self.set_primary_text("添加步骤")

        panel = self.add_panel(margins=(16, 14, 16, 14), spacing=10)
        self.search_edit = QLineEdit()
        self.search_edit.setPlaceholderText("搜索程序…")
        self.search_edit.textChanged.connect(self._refresh)
        self.search_edit.returnPressed.connect(self._on_primary)
        panel.body.addWidget(self.search_edit)
        self.list_widget = QListWidget()
        prepare_program_list(self.list_widget)
        self.list_widget.itemDoubleClicked.connect(lambda _: self._on_primary())
        panel.body.addWidget(self.list_widget, 1)
        self._refresh("")
        self.search_edit.setFocus()

    def _refresh(self, text: str) -> None:
        text = text.strip().lower()
        self.list_widget.clear()
        for program in self.programs:
            if program.path in self.exclude:
                continue
            haystack = f"{program.display_name} {program.category} {program.description}".lower()
            if text and text not in haystack:
                continue
            item = QListWidgetItem(
                f"{program.icon}  {program.display_name}"
                f"    ·  {display_group(program)}"
            )
            item.setData(Qt.UserRole, program)
            item.setToolTip(program.path)
            self.list_widget.addItem(item)
        if self.list_widget.count():
            self.list_widget.setCurrentRow(0)

    def _on_primary(self) -> None:
        item = self.list_widget.currentItem()
        if item is None:
            QMessageBox.information(self, "提示", "请先选择一个程序。")
            return
        self.chosen = item.data(Qt.UserRole)
        self.accept()
