"""设置对话框。"""
from __future__ import annotations

import os

from PyQt5.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QHBoxLayout,
    QLineEdit,
    QMessageBox,
)

from .. import theme
from ..constants import APP_NAME, APP_VERSION, DEFAULT_BASE_PATH
from ..utils import open_folder
from ..widgets.common import Divider, make_button, make_label
from .common import BaseDialog


class SettingsDialog(BaseDialog):
    def __init__(self, store, parent=None) -> None:
        super().__init__("设置", "配置程序目录、颜色主题、界面字号与启动行为", 620, 800, parent)
        self.store = store
        self.set_primary_text("保存设置")

        panel = self.add_panel()

        panel.body.addWidget(make_label("程序目录", "sectionTitle"))
        path_edit_row = QHBoxLayout()
        path_edit_row.setSpacing(8)
        self.path_edit = QLineEdit(store.base_path)
        self.path_edit.setCursorPosition(0)
        self.path_edit.setPlaceholderText(DEFAULT_BASE_PATH)
        path_edit_row.addWidget(self.path_edit, 1)
        browse = make_button("浏览…", "ghost", height=34, width=84)
        browse.clicked.connect(self._browse)
        path_edit_row.addWidget(browse)
        panel.body.addLayout(path_edit_row)
        panel.body.addWidget(
            make_label("程序库按该目录下的文件夹层级自动生成大标签页与分类。", "pageSub", wrap=True)
        )

        panel.body.addWidget(Divider())
        panel.body.addWidget(make_label("外观", "sectionTitle"))
        theme_row = QHBoxLayout()
        theme_row.setSpacing(10)
        theme_label = make_label("颜色主题", "muted")
        theme_label.setFixedWidth(96)
        theme_row.addWidget(theme_label)
        self.theme_combo = QComboBox()
        for key in theme.preset_keys():
            self.theme_combo.addItem(theme.preset(key)["name"], key)
        current_theme = store.get_setting("theme", theme.DEFAULT_THEME)
        index = self.theme_combo.findData(current_theme)
        if index >= 0:
            self.theme_combo.setCurrentIndex(index)
        theme_row.addWidget(self.theme_combo, 1)
        panel.body.addLayout(theme_row)
        self.theme_desc = make_label("", "pageSub", wrap=True)
        panel.body.addWidget(self.theme_desc)
        self.theme_combo.currentIndexChanged.connect(self._update_theme_desc)
        self._update_theme_desc()

        font_row = QHBoxLayout()
        font_row.setSpacing(10)
        font_label = make_label("界面字号", "muted")
        font_label.setFixedWidth(theme.scale(96))
        font_row.addWidget(font_label)
        self.font_combo = QComboBox()
        for label, value in (("小（90%）", 0.9), ("标准（100%）", 1.0), ("大（110%）", 1.1), ("特大（125%）", 1.25)):
            self.font_combo.addItem(label, value)
        current_scale = float(store.get_setting("font_scale", 1.0))
        font_index = min(range(self.font_combo.count()), key=lambda i: abs(self.font_combo.itemData(i) - current_scale))
        self.font_combo.setCurrentIndex(font_index)
        font_row.addWidget(self.font_combo, 1)
        panel.body.addLayout(font_row)
        panel.body.addWidget(make_label("字号调整后立即重建界面，图标与行高会同步缩放。", "pageSub"))

        panel.body.addWidget(Divider())
        panel.body.addWidget(make_label("启动行为", "sectionTitle"))

        self.minimize_check = QCheckBox("启动程序后最小化启动器")
        self.minimize_check.setChecked(bool(store.get_setting("minimize_on_launch", True)))
        panel.body.addWidget(self.minimize_check)

        self.notify_check = QCheckBox("在状态栏显示启动提示（不弹出气泡）")
        self.notify_check.setChecked(bool(store.get_setting("show_notifications", True)))
        panel.body.addWidget(self.notify_check)

        self.auto_scan_check = QCheckBox("启动时自动扫描程序目录")
        self.auto_scan_check.setChecked(bool(store.get_setting("auto_scan", True)))
        panel.body.addWidget(self.auto_scan_check)

        self.hint_expanded_check = QCheckBox("工作流步骤提示默认展开（可随时收起）")
        self.hint_expanded_check.setChecked(bool(store.get_setting("workflow_hint_expanded", True)))
        panel.body.addWidget(self.hint_expanded_check)

        self.tooltip_check = QCheckBox("显示悬浮提示气泡（默认关闭，避免弹层干扰）")
        self.tooltip_check.setChecked(bool(store.get_setting("show_tooltips", False)))
        panel.body.addWidget(self.tooltip_check)

        self.log_check = QCheckBox("记录启动历史")
        self.log_check.setChecked(bool(store.get_setting("log_launch", True)))
        panel.body.addWidget(self.log_check)

        panel.body.addWidget(Divider())
        panel.body.addWidget(make_label("数据", "sectionTitle"))
        panel.body.addWidget(
            make_label(f"配置文件：{store.file_path}", "path", wrap=True)
        )
        data_row = QHBoxLayout()
        open_button = make_button("打开数据目录", "ghost", height=32)
        open_button.clicked.connect(self._open_data_dir)
        data_row.addWidget(open_button)
        data_row.addStretch(1)
        panel.body.addLayout(data_row)

        panel.body.addStretch(1)
        panel.body.addWidget(
            make_label(f"{APP_NAME} v{APP_VERSION} · 总分结构工作台", "pageSub")
        )

    def _update_theme_desc(self) -> None:
        key = self.theme_combo.currentData()
        self.theme_desc.setText(theme.preset(key).get("description", "") + " · 保存设置后立即生效")

    def _browse(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "选择程序目录", self.path_edit.text())
        if folder:
            self.path_edit.setText(folder)
            self.path_edit.setCursorPosition(0)

    def _open_data_dir(self) -> None:
        try:
            open_folder(str(self.store.data_dir))
        except Exception as error:  # pragma: no cover - 仅提示
            QMessageBox.warning(self, "打开失败", str(error))

    def _on_primary(self) -> None:
        path = (self.path_edit.text() or "").strip()
        if path and not os.path.isdir(path):
            answer = QMessageBox.question(
                self,
                "目录不存在",
                f"目录不存在：\n{path}\n\n仍要保存吗？",
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.No,
            )
            if answer != QMessageBox.Yes:
                return
        self.accept()

    def result_settings(self) -> dict:
        return {
            "base_path": (self.path_edit.text() or "").strip() or self.store.base_path,
            "theme": self.theme_combo.currentData() or theme.DEFAULT_THEME,
            "font_scale": float(self.font_combo.currentData() or 1.0),
            "show_tooltips": self.tooltip_check.isChecked(),
            "minimize_on_launch": self.minimize_check.isChecked(),
            "show_notifications": self.notify_check.isChecked(),
            "auto_scan": self.auto_scan_check.isChecked(),
            "workflow_hint_expanded": self.hint_expanded_check.isChecked(),
            "log_launch": self.log_check.isChecked(),
        }
