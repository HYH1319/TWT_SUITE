"""收藏/最近/搜索结果页：ProgramRow 列表。"""
from __future__ import annotations

from typing import List

from PyQt5.QtCore import QPoint, Qt, pyqtSignal
from PyQt5.QtWidgets import QHBoxLayout, QScrollArea, QVBoxLayout, QWidget

from ..models import Program
from ..widgets.cards import ProgramRow
from ..widgets.common import make_label

SEARCH_PAGE = "search"


class CollectionPage(QWidget):
    launch_requested = pyqtSignal(object)
    favorite_toggled = pyqtSignal(object, bool)
    context_requested = pyqtSignal(object, QPoint)

    def __init__(self, title: str, subtitle: str, icon: str, store, display: str = "rows", parent=None) -> None:
        super().__init__(parent)
        self.store = store
        self.title = title
        self.subtitle = subtitle
        self.icon = icon
        self._programs: List[Program] = []
        self._meta: dict = {}
        self._rows: List[ProgramRow] = []

        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 18, 24, 14)
        layout.setSpacing(12)

        header = QHBoxLayout()
        text = QVBoxLayout()
        text.setSpacing(4)
        text.addWidget(make_label(title, "pageTitle"))
        self.subtitle_label = make_label(subtitle, "pageSub")
        text.addWidget(self.subtitle_label)
        header.addLayout(text, 1)
        self.count_label = make_label("0 个程序", "pageSub")
        header.addWidget(self.count_label, 0, Qt.AlignBottom)
        layout.addLayout(header)

        self.empty = make_label("", "pageSub", align=Qt.AlignCenter)
        self.empty.hide()
        layout.addWidget(self.empty, 1)

        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setFrameShape(QScrollArea.NoFrame)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.content = QWidget()
        self.content_layout = QVBoxLayout(self.content)
        self.content_layout.setContentsMargins(0, 0, 8, 16)
        self.content_layout.setSpacing(8)
        self.content_layout.addStretch(1)
        self.scroll.setWidget(self.content)
        layout.addWidget(self.scroll, 1)

    def _ensure_rows(self, programs: List[Program], favorites: set) -> None:
        while len(self._rows) < len(programs):
            row = ProgramRow(programs[len(self._rows)], compact=False)
            row.launch_requested.connect(self.launch_requested)
            row.favorite_toggled.connect(self.favorite_toggled)
            row.context_requested.connect(self.context_requested)
            self.content_layout.insertWidget(self.content_layout.count() - 1, row)
            self._rows.append(row)
        for index, program in enumerate(programs):
            row = self._rows[index]
            row.update_program(program, program.path in favorites, self._meta.get(program.path, ""))
            row.show()
        for row in self._rows[len(programs):]:
            row.hide()

    def set_programs(
        self,
        programs: List[Program],
        favorites=None,
        meta=None,
        empty_title: str = "",
        empty_detail: str = "",
        subtitle: str = "",
    ) -> None:
        self._programs = list(programs)
        self._meta = meta or {}
        if subtitle:
            self.subtitle_label.setText(subtitle)
        self.count_label.setText(f"{len(self._programs)} 个程序")
        favorite_set = {
            program.path for program in self._programs if self.store.is_favorite(program.path)
        }
        self._ensure_rows(self._programs, favorite_set)
        if not self._programs:
            self.scroll.hide()
            self.empty.setText(f"{empty_title or '暂无内容'}\n{empty_detail or self.subtitle}")
            self.empty.show()
        else:
            self.empty.hide()
            self.scroll.show()

    def refresh_favorites(self) -> None:
        for row in self._rows:
            row.update_favorite(self.store.is_favorite(row.program.path))
