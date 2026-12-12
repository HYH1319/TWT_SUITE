"""程序列表行（一行一个，尺寸接近原启动器的程序条目）。"""
from __future__ import annotations

from PyQt5.QtCore import QPoint, Qt, pyqtSignal
from PyQt5.QtWidgets import QHBoxLayout, QPushButton, QVBoxLayout, QWidget

from .. import theme
from ..models import Program
from ..utils import display_group
from .common import ElidedLabel, IconBadge, make_button, make_label

ROW_HEIGHT = 128
ROW_HEIGHT_COMPACT = 46


class ProgramRow(QWidget):
    """程序列表条目：名称、功能、目录、启动与收藏。"""

    launch_requested = pyqtSignal(object)
    favorite_toggled = pyqtSignal(object, bool)
    context_requested = pyqtSignal(object, QPoint)

    def __init__(
        self,
        program: Program,
        favorited: bool = False,
        compact: bool = False,
        trailing_text: str = "",
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.program = program
        self.favorited = favorited
        self.compact = compact
        self.setObjectName("Row" if compact else "ProgramRow")
        self.setAttribute(Qt.WA_StyledBackground, True)
        self.setAttribute(Qt.WA_Hover, True)
        self.setCursor(Qt.PointingHandCursor)
        self.setFixedHeight(theme.scale(ROW_HEIGHT_COMPACT if compact else ROW_HEIGHT))

        if compact:
            self._build_compact(trailing_text)
        else:
            self._build_full()

    # ------------------------------------------------------------------ 完整行
    def _build_full(self) -> None:
        program = self.program
        layout = QHBoxLayout(self)
        layout.setContentsMargins(theme.scale(18), theme.scale(14), theme.scale(16), theme.scale(14))
        layout.setSpacing(14)

        self.badge = IconBadge(program.icon, 42, 10)
        layout.addWidget(self.badge, 0, Qt.AlignVCenter)

        text = QVBoxLayout()
        text.setSpacing(theme.scale(3))
        text.addStretch(1)
        self.title_label = ElidedLabel(program.display_name, "rowTitleLarge")
        self.title_label.setFixedHeight(theme.scale(22))
        text.addWidget(self.title_label)

        self.desc_label = ElidedLabel(program.description, "rowDesc")
        self.desc_label.setFixedHeight(theme.scale(18))
        text.addWidget(self.desc_label)

        self.path_label = ElidedLabel(program.category, "rowMeta")
        self.path_label.setFixedHeight(theme.scale(16))
        text.addWidget(self.path_label)
        text.addStretch(1)
        layout.addLayout(text, 1)

        self.star_button = QPushButton("★" if self.favorited else "☆")
        self.star_button.setProperty("role", "star")
        self.star_button.setProperty("favorited", "true" if self.favorited else "false")
        self.star_button.setFixedSize(theme.scale(28), theme.scale(28))
        self.star_button.setCursor(Qt.PointingHandCursor)
        self.star_button.clicked.connect(self._toggle_favorite)
        layout.addWidget(self.star_button, 0, Qt.AlignVCenter)

        self.launch_button = make_button("▶  启动", "soft", height=36, width=88)
        self.launch_button.clicked.connect(lambda: self.launch_requested.emit(self.program))
        layout.addWidget(self.launch_button, 0, Qt.AlignVCenter)

    # ------------------------------------------------------------------ 紧凑行
    def _build_compact(self, trailing_text: str) -> None:
        program = self.program
        layout = QHBoxLayout(self)
        layout.setContentsMargins(theme.scale(8), theme.scale(3), theme.scale(6), theme.scale(3))
        layout.setSpacing(10)

        self.badge = IconBadge(program.icon, 26, 8)
        layout.addWidget(self.badge)

        text = QVBoxLayout()
        text.setSpacing(1)
        self.title_label = ElidedLabel(program.display_name, "rowTitle")
        text.addWidget(self.title_label)
        meta_text = " · ".join(
            part for part in (display_group(program, 3), program.description) if part
        )
        self.meta_label = ElidedLabel(meta_text, "rowMeta")
        text.addWidget(self.meta_label)
        layout.addLayout(text, 1)

        self.trailing_label = make_label(trailing_text, "cardMeta")
        self.trailing_label.setVisible(bool(trailing_text))
        layout.addWidget(self.trailing_label)

        self.play_button = QPushButton("▶")
        self.play_button.setProperty("role", "icon")
        self.play_button.setFixedSize(theme.scale(26), theme.scale(26))
        self.play_button.setCursor(Qt.PointingHandCursor)
        self.play_button.clicked.connect(lambda: self.launch_requested.emit(self.program))
        layout.addWidget(self.play_button)

    def apply_scale(self) -> None:
        self.setFixedHeight(theme.scale(ROW_HEIGHT_COMPACT if self.compact else ROW_HEIGHT))
        if hasattr(self, "badge"):
            self.badge.apply_scale()
        if self.compact:
            self.play_button.setFixedSize(theme.scale(26), theme.scale(26))
        else:
            self.star_button.setFixedSize(theme.scale(28), theme.scale(28))
            self.launch_button.setFixedHeight(theme.scale(36))
            self.launch_button.setFixedWidth(theme.scale(88))
            self.title_label.setFixedHeight(theme.scale(22))
            self.desc_label.setFixedHeight(theme.scale(18))
            self.path_label.setFixedHeight(theme.scale(16))

    def update_program(self, program: Program, favorited: bool = False, trailing_text: str = "") -> None:
        """复用行控件：只更新内容，不销毁重建。"""
        self.program = program
        self.badge.setText(program.icon or "🎛")
        self.update_favorite(favorited)
        if self.compact:
            self.title_label.setText(program.display_name)
            meta_text = " · ".join(
                part for part in (display_group(program, 3), program.description) if part
            )
            self.meta_label.setText(meta_text)
            self.trailing_label.setText(trailing_text)
            self.trailing_label.setVisible(bool(trailing_text))
        else:
            self.title_label.setText(program.display_name)
            self.desc_label.setText(program.description)
            self.path_label.setText(program.category)

    # ------------------------------------------------------------------ 行为
    def _toggle_favorite(self) -> None:
        self.favorited = not self.favorited
        self.update_favorite(self.favorited)
        self.favorite_toggled.emit(self.program, self.favorited)

    def update_favorite(self, favorited: bool) -> None:
        if not hasattr(self, "star_button"):
            return
        self.favorited = favorited
        self.star_button.setText("★" if favorited else "☆")
        self.star_button.setProperty("favorited", "true" if favorited else "false")
        theme.restyle(self.star_button)

    def mouseDoubleClickEvent(self, event) -> None:
        if event.button() == Qt.LeftButton:
            self.launch_requested.emit(self.program)
        super().mouseDoubleClickEvent(event)

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.RightButton:
            self.context_requested.emit(self.program, event.globalPos())
            return
        super().mousePressEvent(event)
