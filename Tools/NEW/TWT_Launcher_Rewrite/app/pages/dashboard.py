"""总览页面：所有面板只创建一次，刷新时只更新内容。"""
from __future__ import annotations

from typing import List

from PyQt5.QtCore import QPoint, Qt, pyqtSignal
from PyQt5.QtWidgets import (
    QGridLayout,
    QHBoxLayout,
    QProgressBar,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from .. import theme
from ..models import Workflow
from ..utils import relative_time
from ..scanner import Library
from ..widgets.cards import ProgramRow
from ..widgets.common import ElidedLabel, Panel, make_button, make_label


class DashboardPage(QWidget):
    launch_requested = pyqtSignal(object)
    context_requested = pyqtSignal(object, QPoint)
    open_workflow = pyqtSignal(str)
    open_tab = pyqtSignal(str)

    def __init__(self, store, parent=None) -> None:
        super().__init__(parent)
        self.store = store
        self.library: Library = Library()
        self._tab_signature: list = []

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.content = QWidget()
        self.content_layout = QVBoxLayout(self.content)
        self.content_layout.setContentsMargins(24, 18, 24, 18)
        self.content_layout.setSpacing(18)
        self.content_layout.addStretch(1)
        scroll.setWidget(self.content)
        outer.addWidget(scroll)

        header = QHBoxLayout()
        header.setSpacing(10)
        title_column = QVBoxLayout()
        title_column.setSpacing(4)
        title_column.addWidget(make_label("总览", "pageTitle"))
        title_column.addWidget(make_label("行波管高频结构计算程序的一站式入口与流程中心", "pageSub"))
        header.addLayout(title_column, 1)
        self.header_hint = make_label("", "pageSub")
        header.addWidget(self.header_hint, 0, Qt.AlignBottom)
        self.content_layout.insertLayout(0, header)

        columns = QHBoxLayout()
        columns.setSpacing(16)
        left = QVBoxLayout()
        left.setSpacing(16)
        right = QVBoxLayout()
        right.setSpacing(16)
        columns.addLayout(left, 3)
        columns.addLayout(right, 2)
        self.content_layout.insertLayout(1, columns)

        self.workflow_panel, self.workflow_body = self._make_panel("工作流", "按步骤推进计算链路")
        self.recent_panel, self.recent_body = self._make_panel("最近使用", "")
        self.favorite_panel, self.favorite_body = self._make_panel("收藏程序", "")
        self.tabs_panel, self.tabs_body = self._make_panel("分类入口", "")
        self.recent_scroll, self.recent_rows, self.recent_empty = self._make_scroll(220)
        self.recent_body.addWidget(self.recent_scroll)
        self.recent_body.addWidget(self.recent_empty)
        self.favorite_scroll, self.favorite_rows, self.favorite_empty = self._make_scroll(200)
        self._recent_widgets = []
        self._favorite_widgets = []
        self._workflow_widgets = []
        self.workflow_rows = QVBoxLayout()
        self.workflow_rows.setContentsMargins(0, 0, 0, 0)
        self.workflow_rows.setSpacing(2)
        self.workflow_body.addLayout(self.workflow_rows)
        self.workflow_empty = make_label("暂无工作流", "pageSub", align=Qt.AlignCenter)
        self.workflow_empty.hide()
        self.workflow_body.addWidget(self.workflow_empty)
        self.more_workflows = make_button("查看全部工作流 →", "soft", height=30)
        self.more_workflows.setFixedWidth(theme.scale(150))
        self.more_workflows.clicked.connect(lambda: self.open_workflow.emit(""))
        more_row = QHBoxLayout()
        more_row.addWidget(self.more_workflows)
        more_row.addStretch(1)
        self.workflow_body.addLayout(more_row)
        self.favorite_body.addWidget(self.favorite_scroll)
        self.favorite_body.addWidget(self.favorite_empty)
        self.tab_buttons = {}
        self._tab_holder = QWidget()
        self.tab_grid = QGridLayout(self._tab_holder)
        self.tab_grid.setContentsMargins(0, 0, 0, 0)
        self.tab_grid.setHorizontalSpacing(8)
        self.tab_grid.setVerticalSpacing(8)
        self.tabs_body.addWidget(self._tab_holder)

        left.addWidget(self.workflow_panel)
        left.addWidget(self.recent_panel)
        left.addStretch(1)
        right.addWidget(self.favorite_panel)
        right.addWidget(self.tabs_panel)
        right.addStretch(1)

    # ------------------------------------------------------------------ 面板骨架
    def _make_panel(self, title: str, hint: str):
        panel = Panel(margins=(18, 16, 18, 14), spacing=8)
        header = QHBoxLayout()
        header.addWidget(make_label(title, "sectionTitle"))
        header.addStretch(1)
        if hint:
            header.addWidget(make_label(hint, "pageSub"))
        panel.body.addLayout(header)
        holder = QWidget()
        body = QVBoxLayout(holder)
        body.setContentsMargins(0, 0, 0, 0)
        body.setSpacing(2)
        panel.body.addWidget(holder, 1)
        return panel, body

    def _clear_body(self, body: QVBoxLayout) -> None:
        while body.count():
            item = body.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.hide()
                widget.deleteLater()
            child = item.layout()
            if child is not None:
                self._clear_body(child)

    def apply_scale(self) -> None:
        self.recent_scroll.setFixedHeight(theme.scale(220))
        self.favorite_scroll.setFixedHeight(theme.scale(200))
        for row in self._workflow_widgets:
            row.bar.setFixedSize(theme.scale(96), theme.scale(6))

    def _make_scroll(self, height: int):
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        scroll.setFixedHeight(theme.scale(height))
        host = QWidget()
        layout = QVBoxLayout(host)
        layout.setContentsMargins(0, 0, 4, 0)
        layout.setSpacing(2)
        layout.addStretch(1)
        scroll.setWidget(host)
        empty = make_label("", "pageSub", align=Qt.AlignCenter)
        empty.hide()
        return scroll, layout, empty

    def _clear_rows(self, layout: QVBoxLayout) -> None:
        while layout.count() > 1:
            item = layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.hide()
                widget.deleteLater()

    # ------------------------------------------------------------------ 刷新
    def refresh(self, library: Library) -> None:
        self.library = library
        self.header_hint.setText(f"{library.total} 个程序 · {len(library.tabs)} 个大标签页")
        self._update_workflows()
        self._update_recent()
        self._update_favorites()
        self._update_tabs()

    def _make_workflow_row(self):
        row = QWidget()
        row.setObjectName("Row")
        row.setAttribute(Qt.WA_StyledBackground, True)
        layout = QHBoxLayout(row)
        layout.setContentsMargins(10, 8, 8, 8)
        layout.setSpacing(10)
        text = QVBoxLayout()
        text.setSpacing(2)
        row.name_label = ElidedLabel("", "flowName")
        row.meta_label = make_label("", "cardMeta")
        text.addWidget(row.name_label)
        text.addWidget(row.meta_label)
        layout.addLayout(text, 1)
        row.bar = QProgressBar()
        row.bar.setRange(0, 100)
        row.bar.setTextVisible(False)
        row.bar.setFixedSize(theme.scale(96), theme.scale(6))
        layout.addWidget(row.bar)
        row.percent_label = make_label("", "cardMeta")
        layout.addWidget(row.percent_label)
        row.button = make_button("打开", "soft", height=28, width=56)
        layout.addWidget(row.button)
        return row

    def _update_workflows(self) -> None:
        workflows: List[Workflow] = self.store.workflows[:3]
        if not workflows:
            for row in self._workflow_widgets:
                row.hide()
            self.workflow_empty.show()
            self.more_workflows.hide()
            return
        self.workflow_empty.hide()
        self.more_workflows.show()
        while len(self._workflow_widgets) < len(workflows):
            row = self._make_workflow_row()
            self.workflow_rows.addWidget(row)
            self._workflow_widgets.append(row)
        for index, workflow in enumerate(workflows):
            row = self._workflow_widgets[index]
            row.name_label.setText(workflow.name)
            done = f"{workflow.done_count}/{len(workflow.steps)} 步已完成"
            if workflow.builtin:
                done += " · 内置标准流"
            row.meta_label.setText(done)
            row.bar.setValue(workflow.progress)
            row.percent_label.setText(f"{workflow.progress}%")
            try:
                row.button.clicked.disconnect()
            except TypeError:
                pass
            row.button.clicked.connect(lambda _=False, wid=workflow.id: self.open_workflow.emit(wid))
            row.show()
        for row in self._workflow_widgets[len(workflows):]:
            row.hide()

    def _update_recent(self) -> None:
        programs = self._programs_by_paths(self.store.recent)
        favorites = {program.path for program in programs if self.store.is_favorite(program.path)}
        if not programs:
            for row in self._recent_widgets:
                row.hide()
            self.recent_scroll.hide()
            self.recent_empty.setText("还没有启动记录")
            self.recent_empty.show()
            return
        self.recent_empty.hide()
        self.recent_scroll.show()
        while len(self._recent_widgets) < len(programs):
            row = ProgramRow(programs[len(self._recent_widgets)], compact=True)
            row.launch_requested.connect(self.launch_requested)
            row.context_requested.connect(self.context_requested)
            self.recent_rows.insertWidget(self.recent_rows.count() - 1, row)
            self._recent_widgets.append(row)
        meta = {}
        for entry in reversed(self.store.history[-40:]):
            meta.setdefault(entry.get("path", ""), relative_time(entry.get("time", "")))
        for index, program in enumerate(programs):
            row = self._recent_widgets[index]
            row.update_program(program, program.path in favorites, meta.get(program.path, ""))
            row.show()
        for row in self._recent_widgets[len(programs):]:
            row.hide()

    def _update_favorites(self) -> None:
        programs = self._programs_by_paths(self.store.favorites)
        favorites = {program.path for program in programs if self.store.is_favorite(program.path)}
        if not programs:
            for row in self._favorite_widgets:
                row.hide()
            self.favorite_scroll.hide()
            self.favorite_empty.setText("还没有收藏；在程序条目上点击 ☆ 收藏")
            self.favorite_empty.show()
            return
        self.favorite_empty.hide()
        self.favorite_scroll.show()
        while len(self._favorite_widgets) < len(programs):
            row = ProgramRow(programs[len(self._favorite_widgets)], compact=True)
            row.launch_requested.connect(self.launch_requested)
            row.context_requested.connect(self.context_requested)
            self.favorite_rows.insertWidget(self.favorite_rows.count() - 1, row)
            self._favorite_widgets.append(row)
        for index, program in enumerate(programs):
            row = self._favorite_widgets[index]
            row.update_program(program, program.path in favorites)
            row.show()
        for row in self._favorite_widgets[len(programs):]:
            row.hide()

    def _update_tabs(self) -> None:
        keys = [(tab.key, tab.title, tab.icon) for tab in self.library.tabs]
        if keys != self._tab_signature:
            self._tab_signature = keys
            while self.tab_grid.count():
                item = self.tab_grid.takeAt(0)
                widget = item.widget()
                if widget is not None:
                    widget.hide()
                    widget.deleteLater()
            self.tab_buttons = {}
            for index, tab in enumerate(self.library.tabs):
                button = make_button(f"{tab.icon}  {tab.title}", "ghost", height=34)
                button.clicked.connect(lambda _=False, key=tab.key: self.open_tab.emit(key))
                self.tab_grid.addWidget(button, index // 2, index % 2)
                self.tab_buttons[tab.key] = button
        for tab in self.library.tabs:
            button = self.tab_buttons.get(tab.key)
            if button is not None:
                button.setText(f"{tab.icon}  {tab.title}")
                button.setToolTip(f"{tab.subtitle}\n{tab.count} 个程序")

    def _programs_by_paths(self, paths: List[str]):
        result = []
        for path in paths:
            program = self.library.lookup(path)
            if program is not None:
                result.append(program)
        return result
