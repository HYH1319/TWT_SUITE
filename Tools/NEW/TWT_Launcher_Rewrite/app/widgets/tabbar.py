"""大标签页栏：按目录顺序排列的功能阶段标签。"""
from __future__ import annotations

from typing import Iterable, Optional, Tuple

from PyQt5.QtCore import Qt, pyqtSignal
from PyQt5.QtWidgets import QFrame, QHBoxLayout, QScrollArea, QWidget

from .. import theme
from .common import make_button


class BigTabBar(QWidget):
    tab_selected = pyqtSignal(str)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setObjectName("TabBar")
        self.setAttribute(Qt.WA_StyledBackground, True)
        self.setFixedHeight(theme.scale(54))

        outer = QHBoxLayout(self)
        outer.setContentsMargins(16, 7, 16, 7)
        outer.setSpacing(0)

        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setFrameShape(QFrame.NoFrame)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.scroll.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.scroll.setFixedHeight(theme.scale(40))

        self.container = QWidget()
        self.container.setFixedHeight(theme.scale(38))
        self.row = QHBoxLayout(self.container)
        self.row.setContentsMargins(0, 0, 0, 0)
        self.row.setSpacing(4)
        self.row.addStretch(1)
        self.scroll.setWidget(self.container)
        outer.addWidget(self.scroll)

        self.buttons = {}
        self._tabs: list[Tuple[str, str, str, int]] = []
        self._active = ""
        self._signature: list = []

    # ------------------------------------------------------------------ 构建
    def set_tabs(self, tabs: Iterable[Tuple[str, str, str, int]]) -> None:
        """tabs: (key, icon, title, count)

        结构不变时只更新文字/计数，绝不销毁按钮；只有目录增删时才重建。
        """
        new_tabs = list(tabs)
        signature = [(key, key == "___sep___") for key, _i, _t, _c in new_tabs]
        if signature != self._signature:
            self._rebuild(new_tabs)
            return

        self._tabs = new_tabs
        for key, icon, title, count in new_tabs:
            if key == "___sep___":
                continue
            button = self.buttons.get(key)
            if button is None:
                continue
            button.setText(f"{icon}  {title}")
            button.setToolTip(f"{title} · {count} 个程序")
        if self._active:
            self.set_active(self._active)

    def _rebuild(self, tabs: list[Tuple[str, str, str, int]]) -> None:
        self._tabs = tabs
        self._signature = [(key, key == "___sep___") for key, _i, _t, _c in tabs]
        while self.row.count():
            item = self.row.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.hide()
                widget.deleteLater()
        self.buttons = {}
        for key, icon, title, count in self._tabs:
            if key == "___sep___":
                self._add_separator()
                continue
            button = make_button(f"{icon}  {title}", "tab", height=34)
            button.setProperty("active", "false")
            button.setCursor(Qt.PointingHandCursor)
            button.setToolTip(f"{title} · {count} 个程序")
            button.clicked.connect(lambda _=False, k=key: self._select(k))
            self.buttons[key] = button
            self.row.addWidget(button)
        self.row.addStretch(1)
        if self._active:
            self.set_active(self._active)

    def _add_separator(self) -> None:
        sep = QFrame()
        sep.setObjectName("TabSep")
        sep.setFixedSize(1, theme.scale(20))
        holder = QWidget()
        holder.setFixedWidth(theme.scale(17))
        layout = QHBoxLayout(holder)
        layout.setContentsMargins(8, 0, 8, 0)
        layout.addWidget(sep)
        self.row.addWidget(holder)

    # ------------------------------------------------------------------ 状态
    def _select(self, key: str) -> None:
        if key == self._active:
            return
        self.set_active(key)
        self.tab_selected.emit(key)

    def set_active(self, key: str) -> None:
        self._active = key
        for btn_key, button in self.buttons.items():
            active = "true" if btn_key == key else "false"
            if button.property("active") != active:
                button.setProperty("active", active)
                from .. import theme

                theme.restyle(button)
        button: Optional[QWidget] = self.buttons.get(key)
        if button is not None:
            self.scroll.ensureWidgetVisible(button, 24, 0)

    def apply_scale(self) -> None:
        self.setFixedHeight(theme.scale(54))
        self.scroll.setFixedHeight(theme.scale(40))
        self.container.setFixedHeight(theme.scale(38))
        for button in self.buttons.values():
            button.setFixedHeight(theme.scale(34))

    @property
    def active(self) -> str:
        return self._active

    def wheelEvent(self, event) -> None:
        bar = self.scroll.horizontalScrollBar()
        bar.setValue(bar.value() - event.angleDelta().y())
        event.accept()
