"""通用界面组件：图标徽标、统计卡、分组标题、响应式网格与轻提示。"""
from __future__ import annotations

from PyQt5.QtCore import Qt, QTimer
from typing import Optional

from .. import theme
from PyQt5.QtGui import QColor, QFont, QPainter
from PyQt5.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)



# --------------------------------------------------------------------- 基础件
def make_button(
    text: str,
    role: str = "ghost",
    height: int = 32,
    width: Optional[int] = None,
    tooltip: str = "",
) -> QPushButton:
    button = QPushButton(text)
    button.setProperty("role", role)
    button.setCursor(Qt.PointingHandCursor)
    button.setFixedHeight(theme.scale(height))
    if width is not None:
        button.setFixedWidth(theme.scale(width))
    if tooltip:
        button.setToolTip(tooltip)
    return button


def make_label(
    text: str,
    role: str = "",
    wrap: bool = False,
    align: Qt.Alignment = Qt.AlignLeft | Qt.AlignVCenter,
) -> QLabel:
    label = QLabel(text)
    if role:
        label.setProperty("role", role)
    label.setWordWrap(wrap)
    label.setAlignment(align)
    return label


class IconBadge(QLabel):
    """圆角方形图标徽标，用于程序卡片与大标签页。"""

    def __init__(self, icon: str, size: int = 40, radius: int = 10, parent=None) -> None:
        super().__init__(icon, parent)
        self._base_size = size
        self.setObjectName("IconBadge")
        self.setAttribute(Qt.WA_StyledBackground, True)
        self.setAlignment(Qt.AlignCenter)
        self.apply_scale()

    def apply_scale(self) -> None:
        size = theme.scale(self._base_size)
        self._size = size
        self.setFixedSize(size, size)
        self.setFont(QFont("Segoe UI Emoji", max(10, int(size * 0.44))))


class ElidedLabel(QLabel):
    """单行文本，按实际宽度自动右侧省略，避免长文案被硬裁剪。"""

    def __init__(self, text: str = "", role: str = "", parent=None) -> None:
        super().__init__(parent)
        self._full_text = text or ""
        if role:
            self.setProperty("role", role)
        self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.setMinimumWidth(24)
        super().setText("")

    def setText(self, text: str) -> None:  # noqa: N802 - 与 Qt 接口保持一致
        self._full_text = text or ""
        self.update()

    def text(self) -> str:
        return self._full_text

    def full_text(self) -> str:
        return self._full_text

    def paintEvent(self, event) -> None:
        super().paintEvent(event)
        if not self._full_text:
            return
        painter = QPainter(self)
        metrics = self.fontMetrics()
        rect = self.contentsRect()
        elided = metrics.elidedText(self._full_text, Qt.ElideRight, max(0, rect.width()))
        painter.setPen(self.palette().color(self.foregroundRole()))
        painter.drawText(rect, int(self.alignment()), elided)


class Divider(QFrame):
    def __init__(self, vertical: bool = False, parent=None) -> None:
        super().__init__(parent)
        self.setProperty("role", "vdivider" if vertical else "divider")
        if vertical:
            self.setFixedWidth(1)
        else:
            self.setFixedHeight(1)


class Panel(QWidget):
    """标准白色圆角面板。"""

    def __init__(self, parent=None, margins=(18, 16, 18, 16), spacing: int = 10) -> None:
        super().__init__(parent)
        self.setObjectName("Panel")
        self.setAttribute(Qt.WA_StyledBackground, True)
        self.body = QVBoxLayout(self)
        self.body.setContentsMargins(*margins)
        self.body.setSpacing(spacing)


class SectionHeader(QWidget):
    """分组标题：图标 + 名称 + 数量。"""

    def __init__(self, title: str, count: int = 0, icon: str = "", parent=None) -> None:
        super().__init__(parent)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)
        if icon:
            mark = QLabel(icon)
            mark.setStyleSheet(f"font-size: {theme.scale(13)}px;")
            layout.addWidget(mark)
        layout.addWidget(make_label(title, "sectionTitle"))
        self.count_label = make_label(f"{count} 个程序", "sectionCount")
        layout.addWidget(self.count_label)
        layout.addStretch()


class StatCard(QWidget):
    """顶部统计卡。"""

    def __init__(self, value: str, label: str, icon: str = "", hint: str = "", parent=None) -> None:
        super().__init__(parent)
        self.setObjectName("StatCard")
        self.setAttribute(Qt.WA_StyledBackground, True)
        self.setMinimumHeight(theme.scale(84))
        layout = QHBoxLayout(self)
        layout.setContentsMargins(18, 14, 18, 14)
        layout.setSpacing(12)
        if icon:
            badge = IconBadge(icon, 38, 10)
            layout.addWidget(badge, 0, Qt.AlignVCenter)
        text_layout = QVBoxLayout()
        text_layout.setSpacing(2)
        self.value_label = make_label(value, "statValue")
        text_layout.addWidget(self.value_label)
        text_layout.addWidget(make_label(label, "statLabel"))
        layout.addLayout(text_layout, 1)
        if hint:
            self.setToolTip(hint)


class EmptyState(QWidget):
    def __init__(self, icon: str, title: str, detail: str = "", parent=None) -> None:
        super().__init__(parent)
        self.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Fixed)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 22, 0, 22)
        layout.setSpacing(8)
        icon_label = QLabel(icon)
        icon_label.setAlignment(Qt.AlignCenter)
        icon_label.setStyleSheet(f"font-size: {theme.scale(34)}px;")
        layout.addWidget(icon_label)
        title_label = make_label(title, "sectionTitle", align=Qt.AlignCenter)
        layout.addWidget(title_label)
        if detail:
            detail_label = make_label(detail, "pageSub", wrap=True, align=Qt.AlignCenter)
            layout.addWidget(detail_label)


def create_scroll_page(spacing: int = 8, margins=(0, 0, 8, 16)):
    """统一各页面的滚动列表：相同边距、相同滚动条策略。"""
    scroll = QScrollArea()
    scroll.setWidgetResizable(True)
    scroll.setFrameShape(QFrame.NoFrame)
    scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
    scroll.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
    content = QWidget()
    layout = QVBoxLayout(content)
    layout.setContentsMargins(*margins)
    layout.setSpacing(spacing)
    layout.addStretch(1)
    scroll.setWidget(content)
    return scroll, content, layout


class HScrollRow(QScrollArea):
    """横向滚动的控件行（用于分类筛选片）。"""

    def __init__(self, height: int = 44, spacing: int = 8, margins=(0, 0, 0, 0), parent=None) -> None:
        super().__init__(parent)
        self.setFixedHeight(height)
        self.setFrameShape(QFrame.NoFrame)
        self.setWidgetResizable(False)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setStyleSheet("background: transparent;")

        self.container = QWidget()
        self.container.setStyleSheet("background: transparent;")
        self.row = QHBoxLayout(self.container)
        self.row.setContentsMargins(*margins)
        self.row.setSpacing(spacing)
        self.row.addStretch(1)
        self.setWidget(self.container)

    def add_widget(self, widget: QWidget) -> None:
        self.row.insertWidget(self.row.count() - 1, widget)
        self._sync_geometry()

    def clear(self) -> None:
        while self.row.count() > 1:
            item = self.row.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()
        self._sync_geometry()

    def _sync_geometry(self) -> None:
        self.container.adjustSize()
        self.container.setFixedHeight(max(self.viewport().height(), 30))
        self.container.setMinimumWidth(self.viewport().width())
        self.container.resize(self.container.sizeHint())

    def showEvent(self, event) -> None:
        super().showEvent(event)
        self._sync_geometry()

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._sync_geometry()

    def wheelEvent(self, event) -> None:
        bar = self.horizontalScrollBar()
        bar.setValue(bar.value() - event.angleDelta().y())
        event.accept()


class Toast(QLabel):
    """窗口内轻提示（右上右下角浮层）。"""

    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent)
        self.setObjectName("Toast")
        self.setAttribute(Qt.WA_StyledBackground, True)
        self.setAttribute(Qt.WA_TransparentForMouseEvents, True)
        self.setAlignment(Qt.AlignCenter)
        self.hide()
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.timeout.connect(self.hide)

    def show_message(self, text: str, duration: int = 2800) -> None:
        self.setText(text)
        self.adjustSize()
        parent = self.parentWidget()
        if parent is None:
            return
        margin = 22
        self.move(
            max(margin, parent.width() - self.width() - margin),
            max(margin, parent.height() - self.height() - 46),
        )
        self.raise_()
        self.show()
        self._timer.start(duration)

    def reposition(self) -> None:
        if self.isVisible():
            self.show_message(self.text(), 100)


def paint_text_elide(painter: QPainter, rect, text: str, metrics, color: QColor) -> None:
    painter.setPen(color)
    elided = metrics.elidedText(text, Qt.ElideMiddle, rect.width())
    painter.drawText(rect, Qt.AlignLeft | Qt.AlignVCenter, elided)


def install_hover(widget: QWidget) -> None:
    widget.setAttribute(Qt.WA_Hover, True)


def prepare_program_list(widget) -> None:
    """统一列表外观：关闭横向滚动，超长文本右侧省略。"""
    widget.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
    widget.setTextElideMode(Qt.ElideRight)
    widget.setSpacing(2)
