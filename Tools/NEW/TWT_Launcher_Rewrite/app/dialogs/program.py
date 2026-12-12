"""程序参数、属性与启动历史对话框。"""
from __future__ import annotations

import datetime
import os

from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import (
    QCheckBox,
    QFileDialog,
    QHBoxLayout,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QTableWidget,
    QTableWidgetItem,
)

from .. import theme
from ..models import Program
from ..widgets.common import make_label
from ..utils import elide, human_size, open_folder, short_group
from .common import BaseDialog


class ProgramParamsDialog(BaseDialog):
    """单个程序的启动目录、参数与环境变量。"""

    def __init__(self, store, program: Program, parent=None) -> None:
        super().__init__(
            "程序参数",
            f"{program.display_name}",
            600,
            660,
            parent,
        )
        self.program = program
        self.set_primary_text("保存参数")
        existing = store.params_for(program.path)

        panel = self.add_panel()
        panel.body.addWidget(make_field_label("工作目录"))
        work_row = QHBoxLayout()
        work_row.setSpacing(8)
        self.work_dir_edit = QLineEdit(existing.get("work_dir") or os.path.dirname(program.path))
        self.work_dir_edit.setCursorPosition(0)
        work_row.addWidget(self.work_dir_edit, 1)
        browse = make_browse_button()
        browse.clicked.connect(self._browse_work_dir)
        work_row.addWidget(browse)
        panel.body.addLayout(work_row)

        panel.body.addWidget(make_field_label("启动参数（每行一个）"))
        self.params_edit = QPlainTextEdit("\n".join(existing.get("params", [])))
        self.params_edit.setPlaceholderText("例如：\n--config\nconfig\\default.json")
        self.params_edit.setFixedHeight(theme.scale(90))
        panel.body.addWidget(self.params_edit)

        panel.body.addWidget(make_field_label("环境变量（KEY=VALUE，每行一个）"))
        self.env_edit = QPlainTextEdit(
            "\n".join(f"{key}={value}" for key, value in existing.get("env_vars", {}).items())
        )
        self.env_edit.setPlaceholderText("例如：\nOMP_NUM_THREADS=8")
        self.env_edit.setFixedHeight(theme.scale(74))
        panel.body.addWidget(self.env_edit)

        self.admin_check = QCheckBox("以管理员身份运行")
        self.admin_check.setChecked(bool(existing.get("run_as_admin", False)))
        panel.body.addWidget(self.admin_check)

        self.minimized_check = QCheckBox("启动后最小化窗口")
        self.minimized_check.setChecked(bool(existing.get("start_minimized", False)))
        panel.body.addWidget(self.minimized_check)
        panel.body.addStretch(1)

        panel.body.addWidget(
            make_label(elide(program.path, 92), "path", wrap=True)
        )

    def _browse_work_dir(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "选择工作目录", self.work_dir_edit.text())
        if folder:
            self.work_dir_edit.setText(folder)
            self.work_dir_edit.setCursorPosition(0)

    def result_params(self) -> dict:
        env_vars = {}
        invalid = []
        for line in self.env_edit.toPlainText().splitlines():
            if not line.strip():
                continue
            if "=" not in line:
                invalid.append(line.strip())
                continue
            key, value = line.split("=", 1)
            if key.strip():
                env_vars[key.strip()] = value.strip()
        if invalid:
            QMessageBox.warning(
                self,
                "环境变量格式",
                "以下行缺少“=”号，已忽略：\n" + "\n".join(invalid[:8]),
            )
        return {
            "work_dir": self.work_dir_edit.text().strip(),
            "params": [item.strip() for item in self.params_edit.toPlainText().splitlines() if item.strip()],
            "env_vars": env_vars,
            "run_as_admin": self.admin_check.isChecked(),
            "start_minimized": self.minimized_check.isChecked(),
        }


class ProgramPropertiesDialog(BaseDialog):
    def __init__(self, store, program: Program, parent=None) -> None:
        super().__init__("程序属性", program.display_name, 620, 560, parent)
        self.program = program
        self.set_primary_text("打开程序目录")
        self.cancel_button.setText("关闭")

        history = store.history_for(program.path)
        file_size, modified = "未知", "未知"
        try:
            stat = os.stat(program.path)
            file_size = human_size(stat.st_size)
            modified = datetime.datetime.fromtimestamp(stat.st_mtime).strftime("%Y-%m-%d %H:%M:%S")
        except OSError:
            pass
        last_launch = history[-1]["time"][:19].replace("T", " ") if history else "从未启动"

        panel = self.add_panel()
        rows = [
            ("程序名称", program.display_name),
            ("所属标签页", program.tab_title),
            ("分组", short_group(program.group, 2)),
            ("相对目录", program.category),
            ("文件名称", program.name),
            ("文件大小", file_size),
            ("修改时间", modified),
            ("功能描述", program.description),
            ("启动次数", f"{len(history)} 次"),
            ("最后启动", last_launch),
            ("是否收藏", "是" if store.is_favorite(program.path) else "否"),
            ("文件路径", program.path),
        ]
        for index, (label, value) in enumerate(rows):
            row = QHBoxLayout()
            row.setSpacing(10)
            name_label = make_label(label, "muted")
            name_label.setFixedWidth(theme.scale(84))
            name_label.setAlignment(Qt.AlignLeft | Qt.AlignTop)
            row.addWidget(name_label)
            value_label = make_label(str(value), "hint" if label != "文件路径" else "path", wrap=True)
            value_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
            row.addWidget(value_label, 1)
            panel.body.addLayout(row)
        panel.body.addStretch(1)

    def _on_primary(self) -> None:
        try:
            open_folder(self.program.path)
        except Exception as error:
            QMessageBox.warning(self, "打开失败", str(error))
        self.accept()


class LaunchHistoryDialog(BaseDialog):
    def __init__(self, store, program: Program | None = None, parent=None) -> None:
        title = "启动历史"
        subtitle = f"{program.display_name} 的启动记录" if program else "全部程序的启动记录"
        super().__init__(title, subtitle, 700, 560, parent)
        self.store = store
        self.program = program
        self.set_primary_text("导出 CSV")
        self.cancel_button.setText("关闭")

        panel = self.add_panel(margins=(14, 14, 14, 14), spacing=8)
        self.table = QTableWidget()
        self.table.setColumnCount(3)
        self.table.setHorizontalHeaderLabels(["时间", "程序", "状态"])
        self.table.verticalHeader().setVisible(False)
        self.table.setSelectionBehavior(QTableWidget.SelectRows)
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.setShowGrid(False)
        self.table.setColumnWidth(0, 150)
        self.table.setColumnWidth(1, 380)
        panel.body.addWidget(self.table, 1)
        self._fill()

    def _entries(self):
        if self.program:
            return self.store.history_for(self.program.path)
        return list(self.store.history)

    def _fill(self) -> None:
        entries = self._entries()
        self.table.setRowCount(len(entries))
        for row, entry in enumerate(reversed(entries)):
            self.table.setItem(row, 0, QTableWidgetItem(str(entry.get("time", ""))[:19].replace("T", " ")))
            self.table.setItem(row, 1, QTableWidgetItem(str(entry.get("name", ""))))
            self.table.setItem(row, 2, QTableWidgetItem("成功" if entry.get("success") else "失败"))
        if not entries:
            self.table.setRowCount(1)
            self.table.setSpan(0, 0, 1, 3)
            self.table.setItem(0, 0, QTableWidgetItem("暂无启动记录"))

    def _on_primary(self) -> None:
        default_name = "启动历史.csv"
        if self.program:
            default_name = f"{self.program.display_name}_启动历史.csv"
        file_path, _ = QFileDialog.getSaveFileName(self, "导出启动历史", default_name, "CSV 文件 (*.csv)")
        if not file_path:
            return
        try:
            with open(file_path, "w", encoding="utf-8-sig") as handle:
                handle.write("时间,程序,状态\n")
                for entry in self._entries():
                    time_text = str(entry.get("time", ""))[:19].replace("T", " ")
                    status = "成功" if entry.get("success") else "失败"
                    handle.write(f'{time_text},{entry.get("name", "")},{status}\n')
            QMessageBox.information(self, "导出成功", f"已导出到：\n{file_path}")
        except OSError as error:
            QMessageBox.critical(self, "导出失败", str(error))


# ---------------------------------------------------------------- 小工具函数
def make_field_label(text: str):
    return make_label(text, "hint")


def make_browse_button():
    from ..widgets.common import make_button

    return make_button("浏览…", "ghost", height=32, width=78)
