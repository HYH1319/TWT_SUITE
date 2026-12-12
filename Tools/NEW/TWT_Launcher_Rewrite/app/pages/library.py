"""程序库页面：自定义分组行 + ProgramRow 列表（v3.0.0 结构）。"""
from __future__ import annotations

import os
from typing import Dict, List

from PyQt5.QtCore import QPoint, Qt, pyqtSignal
from PyQt5.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from .. import theme
from ..models import LibraryTab, Program
from ..utils import open_folder
from ..widgets.cards import ProgramRow
from ..widgets.common import ElidedLabel, Panel, make_button, make_label

ALL_KEY = ("all", "")


class CategoryRow(QWidget):
    clicked = pyqtSignal(tuple)
    toggled = pyqtSignal(str)

    def __init__(self, key: tuple, title: str, count: int, depth: int = 0,
                 expandable: bool = False, expanded: bool = False, icon: str = "📁", parent=None) -> None:
        super().__init__(parent)
        self.key = key
        self.depth = depth
        self.expandable = expandable
        self.expanded = expanded
        self.active = False
        self.setObjectName("Row")
        self.setAttribute(Qt.WA_StyledBackground, True)
        self.setAttribute(Qt.WA_Hover, True)
        self.setCursor(Qt.PointingHandCursor)
        self.setFixedHeight(theme.scale(36))

        layout = QHBoxLayout(self)
        layout.setContentsMargins(theme.scale(8 + depth * 16), 0, theme.scale(10), 0)
        layout.setSpacing(theme.scale(6))

        self.arrow = QPushButton("▾" if expanded else "▸")
        self.arrow.setProperty("role", "icon")
        self.arrow.setFixedSize(theme.scale(16), theme.scale(16))
        self.arrow.setVisible(expandable)
        self.arrow.clicked.connect(lambda: self.toggled.emit(self.key[1]))
        layout.addWidget(self.arrow)

        self.icon_label = QLabel(icon)
        self.icon_label.setFixedWidth(theme.scale(18))
        self.icon_label.setAlignment(Qt.AlignCenter)
        self.icon_label.setStyleSheet(f"font-size: {theme.scale(13)}px;")
        layout.addWidget(self.icon_label)

        self.title_label = ElidedLabel(title, "rowTitle")
        layout.addWidget(self.title_label, 1)
        self.count_label = make_label(str(count), "cardMeta")
        self.count_label.setFixedWidth(theme.scale(32))
        self.count_label.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        layout.addWidget(self.count_label)

    def apply_scale(self) -> None:
        self.setFixedHeight(theme.scale(36))
        self.layout().setContentsMargins(
            theme.scale(8 + self.depth * 16), 0, theme.scale(10), 0
        )
        self.arrow.setFixedSize(theme.scale(16), theme.scale(16))
        self.icon_label.setFixedWidth(theme.scale(18))
        self.icon_label.setStyleSheet(f"font-size: {theme.scale(13)}px;")
        self.count_label.setFixedWidth(theme.scale(32))

    def update_row(self, title: str, count: int, expanded: bool, expandable: bool = False, icon: str = "📁") -> None:
        self.icon_label.setText(icon)
        self.title_label.setText(title)
        self.count_label.setText(str(count))
        self.expandable = expandable
        self.expanded = expanded
        self.arrow.setVisible(expandable)
        self.arrow.setText("▾" if expanded else "▸")

    def set_active(self, active: bool) -> None:
        self.active = active
        self.setProperty("active", "true" if active else "false")
        self.title_label.setProperty("active", "true" if active else "false")
        for widget in (self, self.title_label):
            theme.restyle(widget)

    def mouseReleaseEvent(self, event) -> None:
        if event.button() == Qt.LeftButton:
            self.clicked.emit(self.key)
        super().mouseReleaseEvent(event)


class LibraryPage(QWidget):
    launch_requested = pyqtSignal(object)
    favorite_toggled = pyqtSignal(object, bool)
    context_requested = pyqtSignal(object, QPoint)

    def __init__(self, tab: LibraryTab, store, parent=None) -> None:
        super().__init__(parent)
        self.tab = tab
        self.store = store
        self.active = ALL_KEY
        self.expanded = set()
        self._seen_prefixes = set()
        self._rows: List[ProgramRow] = []
        self._nav_rows: List[CategoryRow] = []
        self._nav_pool: Dict[tuple, CategoryRow] = {}
        self._group_items: Dict[str, int] = {}

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        splitter = QSplitter(Qt.Horizontal)
        splitter.setHandleWidth(theme.scale(8))
        splitter.setChildrenCollapsible(False)
        layout.addWidget(splitter, 1)

        sidebar = Panel(margins=(12, 12, 12, 12), spacing=8)
        sidebar.setMinimumWidth(theme.scale(230))
        sidebar.setMaximumWidth(theme.scale(330))
        sidebar.body.addWidget(make_label("程序库", "pageSub"))

        self.nav_scroll = QScrollArea()
        self.nav_scroll.setWidgetResizable(True)
        self.nav_scroll.setFrameShape(QScrollArea.NoFrame)
        self.nav_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.nav_host = QWidget()
        self.nav_layout = QVBoxLayout(self.nav_host)
        self.nav_layout.setContentsMargins(0, 0, 4, 0)
        self.nav_layout.setSpacing(2)
        self.nav_layout.addStretch(1)
        self.nav_scroll.setWidget(self.nav_host)
        sidebar.body.addWidget(self.nav_scroll, 1)
        splitter.addWidget(sidebar)

        content = QWidget()
        content_layout = QVBoxLayout(content)
        content_layout.setContentsMargins(theme.scale(20), theme.scale(16), theme.scale(20), 0)
        content_layout.setSpacing(theme.scale(8))

        header = QHBoxLayout()
        text = QVBoxLayout()
        text.setSpacing(3)
        self.title_label = make_label(tab.title, "pageTitle")
        self.subtitle_label = make_label(tab.subtitle, "pageSub")
        text.addWidget(self.title_label)
        text.addWidget(self.subtitle_label)
        header.addLayout(text, 1)
        self.count_label = make_label("", "pageSub")
        header.addWidget(self.count_label, 0, Qt.AlignBottom)
        self.open_button = make_button("打开当前目录", "ghost", height=30, width=112)
        self.open_button.clicked.connect(self.open_current_directory)
        header.addWidget(self.open_button, 0, Qt.AlignBottom)
        content_layout.addLayout(header)

        self.crumb = make_label("", "pageSub")
        content_layout.addWidget(self.crumb)

        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setFrameShape(QScrollArea.NoFrame)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.content = QWidget()
        self.content_layout = QVBoxLayout(self.content)
        self.content_layout.setContentsMargins(0, 0, 8, 16)
        self.content_layout.setSpacing(14)
        self.content_layout.addStretch(1)
        self.scroll.setWidget(self.content)
        content_layout.addWidget(self.scroll, 1)
        splitter.addWidget(content)
        splitter.setSizes([theme.scale(286), theme.scale(900)])

        self.set_tab(tab)

    # ------------------------------------------------------------------ 数据
    def set_tab(self, tab: LibraryTab) -> None:
        self.tab = tab
        self.title_label.setText(tab.title)
        self.subtitle_label.setText(tab.subtitle)
        if self.active != ALL_KEY and self.active[1] not in tab.groups:
            self.active = ALL_KEY
        prefixes = set()
        for path in tab.groups:
            parts = [part for part in path.split("/") if part]
            prefix = ""
            for part in parts:
                prefix = f"{prefix}/{part}" if prefix else part
                prefixes.add(prefix)
        for prefix in prefixes:
            if prefix not in self._seen_prefixes:
                self._seen_prefixes.add(prefix)
                self.expanded.add(prefix)
        self._rebuild_nav()
        self._rebuild_content()

    def update_tab(self, tab: LibraryTab) -> None:
        self.set_tab(tab)

    def _group_paths(self) -> List[str]:
        return sorted(self.tab.groups)

    def _group_count(self, prefix: str) -> int:
        return len([p for p in self.tab.programs if p.group == prefix or p.group.startswith(prefix + "/")])

    def _build_nav(self) -> None:
        # 保留行控件，只更新文字/显隐；刷新和分组切换不再销毁重建
        prefixes = set()
        for path in self._group_paths():
            parts = [part for part in path.split("/") if part]
            prefix = ""
            for part in parts:
                prefix = f"{prefix}/{part}" if prefix else part
                prefixes.add(prefix)
        wanted = {ALL_KEY} | {("group", prefix) for prefix in prefixes}

        for key in list(self._nav_pool):
            if key not in wanted:
                row = self._nav_pool.pop(key)
                row.hide()
                row.deleteLater()

        if ALL_KEY not in self._nav_pool:
            row = CategoryRow(ALL_KEY, "全部程序", self.tab.count, icon="🗂️")
            row.clicked.connect(self._on_nav_clicked)
            self._nav_pool[ALL_KEY] = row
        self._nav_pool[ALL_KEY].update_row("全部程序", self.tab.count, False, False, "🗂️")

        for prefix in sorted(prefixes):
            key = ("group", prefix)
            row = self._nav_pool.get(key)
            if row is None:
                row = CategoryRow(
                    key, prefix.split("/")[-1], self._group_count(prefix),
                    depth=prefix.count("/"), icon="📂" if prefix in self.expanded else "📁",
                )
                row.clicked.connect(self._on_nav_clicked)
                row.toggled.connect(self._toggle_folder)
                self._nav_pool[key] = row
            has_children = any(g.startswith(prefix + "/") for g in self._group_paths())
            row.update_row(
                prefix.split("/")[-1],
                self._group_count(prefix),
                prefix in self.expanded,
                has_children,
                "📂" if prefix in self.expanded else "📁",
            )

        # 重新排列可见行，但 widget 本身不销毁；先全部隐藏，避免折叠后残影重叠
        while self.nav_layout.count() > 1:
            self.nav_layout.takeAt(0)
        for row in self._nav_pool.values():
            row.hide()
        visible = [self._nav_pool[ALL_KEY]]
        for prefix in sorted(prefixes):
            parts = prefix.split("/")
            ancestors = ["/".join(parts[:index]) for index in range(1, len(parts))]
            if any(ancestor not in self.expanded for ancestor in ancestors):
                continue
            visible.append(self._nav_pool[("group", prefix)])
        self._nav_rows = visible
        for row in visible:
            # 必须先 reparent 到布局，再 show；否则会短暂成为顶层窗口
            self.nav_layout.insertWidget(self.nav_layout.count() - 1, row)
            row.show()

    def _rebuild_nav(self) -> None:
        self._build_nav()
        for row in self._nav_pool.values():
            row.set_active(row.key == self.active)
        self._update_crumb()

    def _on_nav_clicked(self, key: tuple) -> None:
        self.active = key
        for row in self._nav_rows:
            row.set_active(row.key == key)
        self._update_crumb()
        self._rebuild_content()

    def _toggle_folder(self, prefix: str) -> None:
        if prefix in self.expanded:
            self.expanded.discard(prefix)
            if self.active[0] == "group" and self.active[1].startswith(prefix):
                self.active = ("group", prefix)
        else:
            self.expanded.add(prefix)
        self._rebuild_nav()
        self._rebuild_content()

    def _update_crumb(self) -> None:
        name = "全部程序" if self.active == ALL_KEY else self.active[1].replace("/", "  /  ")
        self.crumb.setText(f"{self.tab.title}   /   {name}")

    def _programs(self) -> List[Program]:
        if self.active == ALL_KEY:
            return list(self.tab.programs)
        group = self.active[1]
        return [p for p in self.tab.programs if p.group == group or p.group.startswith(group + "/")]

    def _rebuild_content(self) -> None:
        programs = self._programs()
        self.count_label.setText(f"{len(programs)} 个程序")
        favorites = {program.path for program in programs if self.store.is_favorite(program.path)}
        while len(self._rows) < len(programs):
            row = ProgramRow(programs[len(self._rows)])
            row.launch_requested.connect(self.launch_requested)
            row.favorite_toggled.connect(self.favorite_toggled)
            row.context_requested.connect(self.context_requested)
            self.content_layout.insertWidget(self.content_layout.count() - 1, row)
            self._rows.append(row)
        for index, program in enumerate(programs):
            row = self._rows[index]
            row.update_program(program, program.path in favorites)
            row.show()
        for row in self._rows[len(programs):]:
            row.hide()

    def _refresh_list(self) -> None:
        self._rebuild_content()

    def refresh_favorites(self) -> None:
        for row in self._rows:
            row.update_favorite(self.store.is_favorite(row.program.path))

    def select_group(self, group: str) -> None:
        if group in ("__all__", "all", ""):
            key = ALL_KEY
        else:
            key = ("group", group)
        if key != self.active:
            self._on_nav_clicked(key)

    # ------------------------------------------------------------------ 目录
    @property
    def selected_directory(self) -> str:
        programs = self._programs()
        if programs:
            directories = {os.path.dirname(program.path) for program in programs}
            if len(directories) == 1:
                return os.path.normpath(next(iter(directories)))
            try:
                return os.path.normpath(os.path.commonpath(list(directories)))
            except ValueError:
                return os.path.normpath(os.path.dirname(programs[0].path))
        return os.path.normpath(os.path.join(self.store.base_path, self.tab.rel_path))

    def _selected_directory(self) -> str:
        return self.selected_directory

    def open_current_directory(self) -> None:
        target = self.selected_directory
        try:
            open_folder(target)
        except Exception as error:  # noqa: BLE001
            QMessageBox.warning(self, "打开目录失败", f"{target}\n\n{error}")
