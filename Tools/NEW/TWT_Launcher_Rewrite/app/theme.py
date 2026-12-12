"""视觉主题：设计令牌与全局 QSS。"""
from __future__ import annotations

from pathlib import Path
import re
from string import Template

from PyQt5.QtWidgets import QWidget

ASSET_DIR = Path(__file__).resolve().parent / "assets"


def asset_url(name: str) -> str:
    path = ASSET_DIR / name
    return path.as_posix() if path.exists() else ""

DEFAULT_THEME = "light"
FONT_SCALE = 1.0


def set_font_scale(scale) -> float:
    """设置界面字号缩放（0.9 / 1.0 / 1.1 / 1.25）。"""
    global FONT_SCALE
    try:
        value = float(scale)
    except (TypeError, ValueError):
        value = 1.0
    FONT_SCALE = min(1.3, max(0.85, value))
    return FONT_SCALE


def scale(value: float) -> int:
    """按当前字号缩放像素尺寸，保证图标、行高与文字同步。"""
    return max(1, int(round(float(value) * FONT_SCALE)))

# 主题预设：参考主流编辑器/产品的配色体系（VS Code / One Dark / Dracula / Nord / Solarized）
PRESETS = {
    "light": {
        "name": "亮色 · Modern",
        "kind": "light",
        "description": "浅灰画布 + 白色卡片，适合明亮环境",
        "tokens": {
            "bg": "#F3F5F9",
            "surface": "#FFFFFF",
            "surface_soft": "#F7F9FC",
            "surface_hover": "#F6F9FF",
            "border": "#E4E9F2",
            "border_strong": "#CDD6E4",
            "track": "#E9EDF4",
            "text": "#101828",
            "text_soft": "#475467",
            "text_faint": "#8A94A6",
            "primary": "#2563EB",
            "primary_hover": "#1D4ED8",
            "primary_soft": "#EBF1FF",
            "primary_border": "#BFD3FF",
            "accent": "#7C3AED",
            "on_primary": "#FFFFFF",
            "on_success": "#FFFFFF",
            "success": "#12805C",
            "success_soft": "#E6F6EF",
            "warning": "#B54708",
            "warning_soft": "#FEF3E2",
            "danger": "#B42318",
            "danger_soft": "#FEECEA",
            "tooltip_bg": "#FFFFFF",
            "tooltip_text": "#101828",
            "tooltip_border": "#D5DCE8",
            "toast_bg": "#101828",
            "toast_text": "#FFFFFF",
        },
    },
    "dark": {
        "name": "深色 · Modern",
        "kind": "dark",
        "description": "VS Code Dark Modern 风格的深色工作台",
        "tokens": {
            "bg": "#1E1E1E",
            "surface": "#252526",
            "surface_soft": "#2D2D30",
            "surface_hover": "#2A2D2E",
            "border": "#3C3C3C",
            "border_strong": "#4F4F4F",
            "track": "#3A3D41",
            "text": "#E7E7E7",
            "text_soft": "#CCCCCC",
            "text_faint": "#969696",
            "primary": "#3794FF",
            "primary_hover": "#4CA5FF",
            "primary_soft": "#10334F",
            "primary_border": "#23557F",
            "accent": "#B180D7",
            "on_primary": "#FFFFFF",
            "on_success": "#0E1F1A",
            "success": "#4EC9B0",
            "success_soft": "#122E28",
            "warning": "#E2C08D",
            "warning_soft": "#33280F",
            "danger": "#F48771",
            "danger_soft": "#381E1A",
            "tooltip_bg": "#2B2B2B",
            "tooltip_text": "#E7E7E7",
            "tooltip_border": "#4F4F4F",
            "toast_bg": "#F3F3F3",
            "toast_text": "#1E1E1E",
        },
    },
    "contrast": {
        "name": "高对比 · Dark",
        "kind": "dark",
        "description": "纯黑背景与高亮前景，强可读性",
        "check": "check-dark.png",
        "tokens": {
            "bg": "#000000",
            "surface": "#0C0C0C",
            "surface_soft": "#141414",
            "surface_hover": "#1A1A1A",
            "border": "#3A3A3A",
            "border_strong": "#7A7A7A",
            "track": "#2A2A2A",
            "text": "#FFFFFF",
            "text_soft": "#E8E8E8",
            "text_faint": "#B4B4B4",
            "primary": "#FFCC00",
            "primary_hover": "#FFD633",
            "primary_soft": "#2E2600",
            "primary_border": "#8A7300",
            "accent": "#FF8C00",
            "on_primary": "#101010",
            "on_success": "#08140B",
            "success": "#43D17A",
            "success_soft": "#0B2617",
            "warning": "#FFD166",
            "warning_soft": "#2E2600",
            "danger": "#FF6B6B",
            "danger_soft": "#2E1111",
            "tooltip_bg": "#0C0C0C",
            "tooltip_text": "#FFFFFF",
            "tooltip_border": "#7A7A7A",
            "toast_bg": "#FFFFFF",
            "toast_text": "#000000",
        },
    },
    "onedark": {
        "name": "One Dark Pro",
        "kind": "dark",
        "description": "Atom One Dark 经典配色，蓝紫点缀",
        "check": "check-dark.png",
        "tokens": {
            "bg": "#21252B",
            "surface": "#282C34",
            "surface_soft": "#2C313A",
            "surface_hover": "#313641",
            "border": "#3B4048",
            "border_strong": "#4B5263",
            "track": "#3B4048",
            "text": "#ABB2BF",
            "text_soft": "#C8CDD8",
            "text_faint": "#7F848E",
            "primary": "#61AFEF",
            "primary_hover": "#7CBBF2",
            "primary_soft": "#1E3448",
            "primary_border": "#2F5A7E",
            "accent": "#C678DD",
            "on_primary": "#101820",
            "on_success": "#0E1F1A",
            "success": "#98C379",
            "success_soft": "#23301F",
            "warning": "#E5C07B",
            "warning_soft": "#332B1A",
            "danger": "#E06C75",
            "danger_soft": "#382124",
            "tooltip_bg": "#2C313A",
            "tooltip_text": "#ABB2BF",
            "tooltip_border": "#4B5263",
            "toast_bg": "#F3F5F9",
            "toast_text": "#21252B",
        },
    },
    "dracula": {
        "name": "Dracula",
        "kind": "dark",
        "description": "高饱和紫粉暗色，灵感来自 Dracula 主题",
        "check": "check-dark.png",
        "tokens": {
            "bg": "#21222C",
            "surface": "#282A36",
            "surface_soft": "#343746",
            "surface_hover": "#30323F",
            "border": "#44475A",
            "border_strong": "#6272A4",
            "track": "#44475A",
            "text": "#F8F8F2",
            "text_soft": "#D7DAE6",
            "text_faint": "#9EA3B8",
            "primary": "#BD93F9",
            "primary_hover": "#CBB0FF",
            "primary_soft": "#3A3050",
            "primary_border": "#5B4B7D",
            "accent": "#FF79C6",
            "on_primary": "#1E1F29",
            "on_success": "#0E1F14",
            "success": "#50FA7B",
            "success_soft": "#1E3A2A",
            "warning": "#F1C777",
            "warning_soft": "#3A3320",
            "danger": "#FF5555",
            "danger_soft": "#3D2028",
            "tooltip_bg": "#343746",
            "tooltip_text": "#F8F8F2",
            "tooltip_border": "#6272A4",
            "toast_bg": "#F8F8F2",
            "toast_text": "#282A36",
        },
    },
    "nord": {
        "name": "Nord",
        "kind": "dark",
        "description": "北欧蓝灰，冷静克制的暗色方案",
        "check": "check-dark.png",
        "tokens": {
            "bg": "#2E3440",
            "surface": "#3B4252",
            "surface_soft": "#434C5E",
            "surface_hover": "#404A5C",
            "border": "#4C566A",
            "border_strong": "#616E88",
            "track": "#434C5E",
            "text": "#ECEFF4",
            "text_soft": "#D8DEE9",
            "text_faint": "#98A1B3",
            "primary": "#88C0D0",
            "primary_hover": "#9CD2E0",
            "primary_soft": "#334A57",
            "primary_border": "#4E7183",
            "accent": "#B48EAD",
            "on_primary": "#22303A",
            "on_success": "#0E1F1A",
            "success": "#A3BE8C",
            "success_soft": "#2C3A2C",
            "warning": "#EBCB8B",
            "warning_soft": "#3A3323",
            "danger": "#BF616A",
            "danger_soft": "#3B262C",
            "tooltip_bg": "#3B4252",
            "tooltip_text": "#ECEFF4",
            "tooltip_border": "#616E88",
            "toast_bg": "#ECEFF4",
            "toast_text": "#2E3440",
        },
    },
    "solarized": {
        "name": "Solarized Light",
        "kind": "light",
        "description": "低对比暖色，适合长时间阅读",
        "tokens": {
            "bg": "#EEE8D5",
            "surface": "#FDF6E3",
            "surface_soft": "#F5EFDC",
            "surface_hover": "#FAF4E2",
            "border": "#DED7C3",
            "border_strong": "#C9C0A8",
            "track": "#E7DFC9",
            "text": "#586E75",
            "text_soft": "#657B83",
            "text_faint": "#93A1A1",
            "primary": "#268BD2",
            "primary_hover": "#1F79B7",
            "primary_soft": "#DEEBF4",
            "primary_border": "#A9C8DE",
            "accent": "#6C71C4",
            "on_primary": "#FFFFFF",
            "on_success": "#FFFFFF",
            "success": "#859900",
            "success_soft": "#E9EED8",
            "warning": "#B58900",
            "warning_soft": "#F6EDD7",
            "danger": "#DC322F",
            "danger_soft": "#F7E1DC",
            "tooltip_bg": "#FDF6E3",
            "tooltip_text": "#586E75",
            "tooltip_border": "#C9C0A8",
            "toast_bg": "#073642",
            "toast_text": "#FDF6E3",
        },
    },
}

TOKENS: dict = {}
CURRENT_THEME = DEFAULT_THEME


def preset_keys() -> list:
    return list(PRESETS.keys())


def preset(key: str | None = None) -> dict:
    return PRESETS.get(key or CURRENT_THEME, PRESETS[DEFAULT_THEME])


def apply_theme(key: str) -> str:
    """切换全局设计令牌（就地更新，绘制代码无需重新绑定）。"""
    global CURRENT_THEME
    if key not in PRESETS:
        key = DEFAULT_THEME
    CURRENT_THEME = key
    TOKENS.clear()
    TOKENS.update(PRESETS[key]["tokens"])
    return key


apply_theme(DEFAULT_THEME)

_QSS = Template(
    """
* {
    font-family: "Segoe UI", "Microsoft YaHei UI", "Microsoft YaHei", sans-serif;
    outline: none;
}
QWidget {
    color: $text;
    font-size: 13px;
}
QMainWindow, QDialog {
    background: $bg;
}
QLabel {
    background: transparent;
}

/* ---------------------------------------------------------------- 顶栏 */
#WindowRoot {
    background: $bg;
}
#AppBar {
    background: $surface;
    border-bottom: 1px solid $border;
}
#BrandMark {
    background: qlineargradient(x1:0, y1:0, x2:1, y2:1, stop:0 $primary, stop:1 $accent);
    color: $on_primary;
    border-radius: 7px;
    font-size: 10.5px;
    font-weight: 700;
}
#BrandName {
    font-size: 13px;
    font-weight: 700;
    color: $text;
}

/* ---------------------------------------------------------------- 标签栏 */
#TabBar {
    background: $surface;
    border-bottom: 1px solid $border;
}
#TabSep {
    background: $border;
}

/* ---------------------------------------------------------------- 通用按钮 */
QPushButton {
    border: none;
    border-radius: 8px;
    padding: 0 14px;
    font-size: 12.5px;
    font-weight: 600;
}
QPushButton[role="primary"] {
    background: $primary;
    color: $on_primary;
}
QPushButton[role="primary"]:hover {
    background: $primary_hover;
}
QPushButton[role="primary"]:pressed {
    background: $primary_hover;
}
QPushButton[role="primary"]:disabled {
    background: $border_strong;
    color: $surface;
}
QPushButton[role="soft"] {
    background: $primary_soft;
    color: $primary;
}
QPushButton[role="soft"]:hover {
    background: $primary_border;
}
QPushButton[role="ghost"] {
    background: $surface;
    color: $text_soft;
    border: 1px solid $border;
}
QPushButton[role="ghost"]:hover {
    background: $surface_soft;
    border-color: $border_strong;
    color: $text;
}
QPushButton[role="ghost"]:disabled {
    color: $text_faint;
    background: $surface_soft;
}
QPushButton[role="danger"] {
    background: transparent;
    color: $danger;
    border: 1px solid $danger_soft;
}
QPushButton[role="danger"]:hover {
    background: $danger_soft;
}
QPushButton[role="danger"]:disabled {
    color: $border_strong;
    border-color: $border;
    background: transparent;
}
QPushButton[role="icon"] {
    background: transparent;
    color: $text_soft;
    border-radius: 8px;
    padding: 0;
    font-size: 15px;
}
QPushButton[role="icon"]:hover {
    background: $surface_soft;
    color: $text;
}
QPushButton[role="treeArrow"] {
    background: transparent;
    color: $text_soft;
    border: none;
    border-radius: 4px;
    padding: 0;
    font-size: 10.5px;
}
QPushButton[role="treeArrow"]:hover {
    background: $surface_soft;
    color: $text;
}
QPushButton[role="link"] {
    background: transparent;
    color: $primary;
    border: none;
    border-radius: 6px;
    padding: 0;
    font-size: 11.5px;
    font-weight: 600;
}
QPushButton[role="link"]:hover {
    color: $primary_hover;
    text-decoration: underline;
}
QPushButton[role="star"] {
    background: transparent;
    color: $border_strong;
    border: none;
    padding: 0;
    font-size: 15px;
}
QPushButton[role="star"]:hover {
    color: #F5A623;
}
QPushButton[role="star"][favorited="true"] {
    color: #F5A623;
}
QPushButton[role="tab"] {
    background: transparent;
    color: $text_soft;
    border: 1px solid transparent;
    border-radius: 9px;
    padding: 0 13px;
    font-size: 12.5px;
    font-weight: 600;
}
QPushButton[role="tab"]:hover {
    background: $surface_soft;
    color: $text;
}
QPushButton[role="tab"][active="true"] {
    background: $primary_soft;
    color: $primary;
    border-color: $primary_border;
}
/* ---------------------------------------------------------------- 文本角色 */
QLabel[role="pageTitle"] {
    font-size: 21px;
    font-weight: 700;
    color: $text;
}
QLabel[role="pageSub"] {
    font-size: 12px;
    color: $text_faint;
}
QLabel[role="sectionTitle"] {
    font-size: 13.5px;
    font-weight: 700;
    color: $text;
}
QLabel[role="sectionCount"] {
    font-size: 11.5px;
    color: $text_faint;
}
QLabel[role="rowTitleLarge"] {
    font-size: 14px;
    font-weight: 600;
    color: $text;
}
QLabel[role="rowTitle"] {
    font-size: 13px;
    font-weight: 600;
    color: $text;
}
QLabel[role="rowDesc"] {
    font-size: 12px;
    color: $text_soft;
}
QLabel[role="rowMeta"] {
    font-size: 11px;
    color: $text_faint;
}
QLabel[role="cardTitle"] {
    font-size: 13px;
    font-weight: 700;
    color: $text;
}
QLabel[role="cardDesc"] {
    font-size: 11.5px;
    color: $text_faint;
}
QLabel[role="cardMeta"] {
    font-size: 10.5px;
    color: $text_faint;
}
QLabel[role="sideCaption"] {
    font-size: 10.5px;
    font-weight: 700;
    color: $text_faint;
    letter-spacing: 1px;
}
QLabel[role="sidebarCount"] {
    font-size: 10.5px;
    color: $text_faint;
    background: $surface_soft;
    border-radius: 6px;
    padding: 0 6px;
}
QLabel[role="sidebarItem"] {
    font-size: 12.5px;
    color: $text_soft;
}
QLabel[role="tag"] {
    background: $surface_soft;
    color: $text_soft;
    border: 1px solid $border;
    border-radius: 6px;
    padding: 2px 7px;
    font-size: 10.5px;
}
QLabel[role="muted"] {
    color: $text_faint;
    font-size: 12px;
}
QLabel[role="crumb"] {
    color: $text_faint;
    font-size: 11.5px;
}
QLabel[role="statValue"] {
    font-size: 24px;
    font-weight: 700;
    color: $text;
}
QLabel[role="statLabel"] {
    font-size: 11.5px;
    color: $text_faint;
}
QLabel[role="stepTitle"] {
    font-size: 13.5px;
    font-weight: 700;
    color: $text;
}
QLabel[role="hint"] {
    font-size: 12px;
    color: $text_soft;
}
QLabel[role="path"] {
    font-size: 10.5px;
    color: $text_faint;
    font-family: Consolas, "Courier New", monospace;
}
QLabel[role="flowName"] {
    font-size: 13px;
    font-weight: 700;
    color: $text;
}
QLabel[role="PillPending"] {
    background: $surface_soft;
    color: $text_faint;
    border: 1px solid $border;
    border-radius: 6px;
    padding: 1px 8px;
    font-size: 10.5px;
    font-weight: 600;
}
QLabel[role="PillRunning"] {
    background: $primary_soft;
    color: $primary;
    border-radius: 6px;
    padding: 1px 8px;
    font-size: 10.5px;
    font-weight: 600;
}
QLabel[role="PillSuccess"] {
    background: $success_soft;
    color: $success;
    border-radius: 6px;
    padding: 1px 8px;
    font-size: 10.5px;
    font-weight: 600;
}
QLabel[role="PillSkipped"] {
    background: $warning_soft;
    color: $warning;
    border-radius: 6px;
    padding: 1px 8px;
    font-size: 10.5px;
    font-weight: 600;
}

/* ---------------------------------------------------------------- 卡片与面板 */
QWidget#Panel, QWidget#StatCard, QWidget#StepCard {
    background: $surface;
    border: 1px solid $border;
    border-radius: 12px;
}
QWidget#StatCard {
    background: $surface;
}
QLabel#IconBadge {
    background: $primary_soft;
    border: 1px solid $primary_border;
    border-radius: 8px;
}
QLabel#Toast {
    background: $toast_bg;
    color: $toast_text;
    border-radius: 8px;
    padding: 10px 14px;
    font-size: 12px;
}
QWidget#StepCard[state="running"] {
    border-color: $primary_border;
    background: $surface_hover;
}
QWidget#StepCard[state="done"] {
    border-color: $border;
    background: $surface;
}
QWidget#StepCard[state="skipped"] {
    background: $surface_soft;
}
QWidget#WorkflowRow {
    background: transparent;
    border: 1px solid transparent;
    border-radius: 10px;
}
QWidget#WorkflowRow:hover {
    background: $surface_soft;
}
QWidget#WorkflowRow[active="true"] {
    background: $primary_soft;
    border-color: $primary_border;
}
QWidget#CategoryRow {
    background: transparent;
    border: 1px solid transparent;
    border-radius: 6px;
}
QWidget#CategoryRow:hover {
    background: $surface_soft;
}
QWidget#CategoryRow[active="true"] {
    background: $primary_soft;
    border-color: $primary_border;
}
QWidget#CategoryRow[active="true"] QLabel {
    color: $primary;
}
QWidget#ProgramRow {
    background: $surface;
    border: 1px solid $border;
    border-radius: 8px;
}
QWidget#ProgramRow:hover {
    background: $surface_hover;
    border-color: $primary_border;
}
QWidget#Row {
    background: transparent;
    border: 1px solid transparent;
    border-radius: 9px;
}
QWidget#Row:hover {
    background: $surface_soft;
    border-color: $border;
}
QSplitter::handle:horizontal {
    background: transparent;
    width: 12px;
}
QSplitter::handle:horizontal:hover {
    background: $border;
    border-radius: 3px;
}
QFrame[role="divider"] {
    background: $border;
    border: none;
    max-height: 1px;
    min-height: 1px;
}
QFrame[role="vdivider"] {
    background: $border;
    border: none;
    max-width: 1px;
    min-width: 1px;
}

/* ---------------------------------------------------------------- 输入控件 */
QLineEdit, QSpinBox, QComboBox {
    background: $surface;
    color: $text;
    border: 1px solid $border;
    border-radius: 8px;
    padding: 0 10px;
    font-size: 12.5px;
    min-height: 32px;
    selection-background-color: $primary;
    selection-color: $on_primary;
}
QTextEdit, QPlainTextEdit {
    background: $surface;
    color: $text;
    border: 1px solid $border;
    border-radius: 8px;
    padding: 7px 10px;
    font-size: 12.5px;
    selection-background-color: $primary;
    selection-color: $on_primary;
}
QLineEdit:focus, QSpinBox:focus, QComboBox:focus, QTextEdit:focus, QPlainTextEdit:focus {
    border: 1px solid $primary;
}
QLineEdit:disabled, QTextEdit:disabled {
    background: $surface_soft;
    color: $text_faint;
}
#SearchWrap {
    background: $surface_soft;
    border: 1px solid $border;
    border-radius: 8px;
}
#SearchWrap[active="true"] {
    border: 1px solid $primary;
    background: $surface;
}
QLineEdit#SearchInput {
    background: transparent;
    border: none;
    padding: 0 4px;
    font-size: 12.5px;
    color: $text;
}
QLineEdit#SearchInput:focus {
    border: none;
}
QLineEdit#SearchInput::placeholder {
    color: $text_faint;
}
QComboBox::drop-down {
    border: none;
    width: 24px;
}
QComboBox::down-arrow {
    image: url($chevron_image);
    width: 10px;
    height: 10px;
}
QComboBox QAbstractItemView {
    background: $surface;
    border: 1px solid $border;
    border-radius: 8px;
    selection-background-color: $primary_soft;
    selection-color: $primary;
    padding: 4px;
}
QCheckBox {
    spacing: 8px;
    font-size: 12.5px;
    color: $text_soft;
}
QCheckBox::indicator {
    width: 16px;
    height: 16px;
    border: 1px solid $border_strong;
    border-radius: 4px;
    background: $surface;
}
QCheckBox::indicator:checked {
    background: $primary;
    border-color: $primary;
    image: url($check_image);
}
QRadioButton {
    spacing: 8px;
    font-size: 12.5px;
    color: $text_soft;
}

/* ---------------------------------------------------------------- 滚动区域 */
QScrollArea {
    background: transparent;
    border: none;
}
QScrollArea > QWidget > QWidget {
    background: transparent;
}
QScrollBar:vertical {
    background: transparent;
    width: 10px;
    margin: 2px;
}
QScrollBar::handle:vertical {
    background: $border_strong;
    border-radius: 4px;
    min-height: 32px;
}
QScrollBar::handle:vertical:hover {
    background: $text_faint;
}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical,
QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {
    background: transparent;
    height: 0;
}
QScrollBar:horizontal {
    background: transparent;
    height: 10px;
    margin: 2px;
}
QScrollBar::handle:horizontal {
    background: $border_strong;
    border-radius: 4px;
    min-width: 32px;
}
QScrollBar::handle:horizontal:hover {
    background: $text_faint;
}
QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal,
QScrollBar::add-page:horizontal, QScrollBar::sub-page:horizontal {
    background: transparent;
    width: 0;
}

/* ---------------------------------------------------------------- 菜单 */
QMenu {
    background: $surface;
    border: 1px solid $border;
    border-radius: 8px;
    padding: 6px;
}
QMenu::item {
    padding: 7px 26px 7px 12px;
    border-radius: 6px;
    color: $text;
    font-size: 12.5px;
}
QMenu::item:selected {
    background: $primary_soft;
    color: $primary;
}
QMenu::item:disabled {
    color: $text_faint;
}
QMenu::separator {
    height: 1px;
    background: $border;
    margin: 5px 8px;
}
QMenu::icon {
    padding-left: 8px;
}

/* ---------------------------------------------------------------- 进度条 */
QProgressBar {
    background: $track;
    border: none;
    border-radius: 4px;
    max-height: 8px;
    min-height: 8px;
}
QProgressBar::chunk {
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 $primary, stop:1 $accent);
    border-radius: 4px;
}

/* ---------------------------------------------------------------- 列表 */
QListWidget {
    background: $surface;
    border: 1px solid $border;
    border-radius: 8px;
    padding: 4px;
    font-size: 12.5px;
}
QListWidget::item {
    padding: 8px;
    border-radius: 7px;
    color: $text_soft;
}
QListWidget::item:selected {
    background: $primary_soft;
    color: $primary;
}
QListWidget::item:hover {
    background: $surface_soft;
}
QListWidget::indicator {
    width: 14px;
    height: 14px;
    border: 1px solid $border_strong;
    border-radius: 3px;
    background: $surface;
}
QListWidget::indicator:checked {
    background: $primary;
    border-color: $primary;
    image: url($check_image);
}
QTableWidget {
    background: $surface;
    border: 1px solid $border;
    border-radius: 10px;
    gridline-color: $border;
    font-size: 12px;
}
QTableWidget::item {
    padding: 6px;
    border: none;
    color: $text_soft;
}
QTableWidget::item:selected {
    background: $primary_soft;
    color: $primary;
}
QHeaderView::section {
    background: $surface_soft;
    border: none;
    border-bottom: 1px solid $border;
    padding: 8px;
    font-weight: 600;
    color: $text_soft;
    font-size: 11.5px;
}

/* ---------------------------------------------------------------- 状态栏 */
#StatusBar {
    background: $surface;
    border-top: 1px solid $border;
}
QLabel[role="status"] {
    color: $text_faint;
    font-size: 11px;
}

/* ---------------------------------------------------------------- 提示 */
QToolTip {
    background: $tooltip_bg;
    color: $tooltip_text;
    border: 1px solid $tooltip_border;
    padding: 6px 9px;
    border-radius: 6px;
    font-size: 11px;
}

QMessageBox {
    background: $surface;
}
QMessageBox QLabel {
    color: $text;
    font-size: 12.5px;
}
QMessageBox QPushButton {
    background: $surface;
    color: $text_soft;
    border: 1px solid $border;
    border-radius: 8px;
    padding: 0 16px;
    min-width: 72px;
    min-height: 30px;
    font-size: 12.5px;
    font-weight: 600;
}
QMessageBox QPushButton:hover {
    background: $surface_soft;
    border-color: $border_strong;
    color: $text;
}
"""
)


def tokens() -> dict:
    return dict(TOKENS)


def build_stylesheet(theme: dict | None = None) -> str:
    data = dict(theme or TOKENS)
    data["check_image"] = asset_url(preset().get("check", "check.png"))
    data["chevron_image"] = asset_url("chevron.png")
    css = _QSS.substitute(data)
    if abs(FONT_SCALE - 1.0) > 0.001:
        css = re.sub(
            r"font-size:\s*([0-9.]+)px",
            lambda match: f"font-size: {max(8, int(round(float(match.group(1)) * FONT_SCALE)))}px",
            css,
        )
    return css


def restyle(widget: QWidget) -> None:
    """动态属性变化后重新应用样式。"""
    style = widget.style()
    if style is not None:
        style.unpolish(widget)
        style.polish(widget)
    widget.update()


def set_role(widget: QWidget, role: str) -> None:
    widget.setProperty("role", role)
    restyle(widget)
