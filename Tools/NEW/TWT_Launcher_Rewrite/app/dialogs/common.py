"""对话框基础样式与通用组件。"""
from __future__ import annotations

from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import QDialog, QHBoxLayout, QVBoxLayout, QWidget

from .. import theme
from ..widgets.common import Panel, make_button, make_label


class BaseDialog(QDialog):
    """带标题、内容面板与底部按钮的现代对话框。"""

    def __init__(
        self,
        title: str,
        subtitle: str = "",
        width: int = 560,
        height: int = 520,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle(title)
        self.setModal(True)
        self.resize(theme.scale(width), theme.scale(height))
        self.setMinimumSize(theme.scale(min(width, 420)), theme.scale(min(height, 320)))

        root = QVBoxLayout(self)
        root.setContentsMargins(22, 20, 22, 18)
        root.setSpacing(14)

        title_layout = QVBoxLayout()
        title_layout.setSpacing(4)
        title_layout.addWidget(make_label(title, "pageTitle"))
        if subtitle:
            title_layout.addWidget(make_label(subtitle, "pageSub", wrap=True))
        root.addLayout(title_layout)

        self.content = QVBoxLayout()
        self.content.setSpacing(12)
        root.addLayout(self.content, 1)

        footer = QHBoxLayout()
        footer.setSpacing(8)
        footer.addStretch(1)
        self.cancel_button = make_button("取消", "ghost", height=34, width=84)
        self.cancel_button.clicked.connect(self.reject)
        self.primary_button = make_button("保存", "primary", height=34, width=104)
        self.primary_button.clicked.connect(self._on_primary)
        footer.addWidget(self.cancel_button)
        footer.addWidget(self.primary_button)
        root.addLayout(footer)
        self.primary_button.setFocus()

    def add_panel(self, margins=(18, 16, 18, 16), spacing: int = 12) -> Panel:
        panel = Panel(margins=margins, spacing=spacing)
        self.content.addWidget(panel, 1)
        return panel

    def set_primary_text(self, text: str) -> None:
        self.primary_button.setText(text)

    def hide_cancel(self) -> None:
        self.cancel_button.hide()

    def _on_primary(self) -> None:
        self.accept()


def field_row(label_text: str, field: QWidget, label_width: int = 96) -> QWidget:
    """表单行：左标签 + 右控件。"""
    row = QWidget()
    layout = QHBoxLayout(row)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.setSpacing(10)
    label = make_label(label_text, "muted")
    label.setFixedWidth(theme.scale(label_width))
    label.setAlignment(Qt.AlignLeft | Qt.AlignVCenter)
    layout.addWidget(label)
    layout.addWidget(field, 1)
    return row
