"""TWT Launcher Studio 入口。

用法：
    python run.py
"""
from __future__ import annotations

import sys
from pathlib import Path

# 允许直接以脚本方式运行
sys.path.insert(0, str(Path(__file__).resolve().parent))

from PyQt5.QtCore import Qt  # noqa: E402
from PyQt5.QtGui import QFont  # noqa: E402
from PyQt5.QtWidgets import QApplication  # noqa: E402

from app import theme  # noqa: E402
from app.constants import APP_NAME  # noqa: E402
from app.main_window import MainWindow  # noqa: E402
from app.store import Store  # noqa: E402


def main() -> int:
    QApplication.setAttribute(Qt.AA_EnableHighDpiScaling, True)
    QApplication.setAttribute(Qt.AA_UseHighDpiPixmaps, True)

    application = QApplication(sys.argv)
    application.setStyle("Fusion")
    application.setApplicationName(APP_NAME)
    application.setOrganizationName("TWT")
    application.setFont(QFont("Microsoft YaHei UI", 9))

    store = Store()
    theme.apply_theme(store.get_setting("theme", theme.DEFAULT_THEME))
    application.setStyleSheet(theme.build_stylesheet())

    window = MainWindow(store)
    window.show()
    return application.exec_()


if __name__ == "__main__":
    sys.exit(main())
