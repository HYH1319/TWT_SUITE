"""开发预览：离屏渲染各页面截图，便于检查视觉与布局。

用法：
    python tools/preview.py
"""
from __future__ import annotations

import datetime
import os
import sys
import tempfile
from pathlib import Path

os.environ.pop("QT_QPA_PLATFORM", None)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from PyQt5.QtCore import Qt  # noqa: E402
from PyQt5.QtGui import QFont  # noqa: E402
from PyQt5.QtWidgets import QApplication  # noqa: E402

from app import theme  # noqa: E402
from app.main_window import MainWindow  # noqa: E402
from app.models import STATUS_DONE, STATUS_PENDING, STATUS_RUNNING  # noqa: E402
from app.scanner import scan_library  # noqa: E402
from app.store import Store  # noqa: E402

OUTPUT = ROOT / "tools" / "preview"


def seed(store: Store) -> None:
    library = scan_library(store.base_path)
    favorites = ["HFSS数据后处理_Simple.exe", "多腔行波管全频域分析器"]
    store.favorites = [
        program.path
        for program in library.programs
        if any(key in program.display_name for key in favorites)
    ]
    recent = [
        program.path
        for program in library.programs
        if "单端行波管线性理论频域优化器" in program.display_name
        or "单频点线性理论计算器" in program.display_name
        or "多腔行波管全频域分析器" in program.display_name
    ]
    store.recent = recent
    now = datetime.datetime.now()
    store.history = [
        {
            "name": os.path.splitext(os.path.basename(path))[0],
            "path": path,
            "time": (now - datetime.timedelta(minutes=index * 11)).isoformat(timespec="seconds"),
            "success": True,
        }
        for index, path in enumerate(recent)
    ]
    workflow = store.workflows[0]
    workflow.statuses = [STATUS_DONE, STATUS_DONE, STATUS_RUNNING, STATUS_PENDING, STATUS_PENDING]
    store.save()


def main() -> None:
    QApplication.setAttribute(Qt.AA_EnableHighDpiScaling, True)
    application = QApplication(sys.argv)
    application.setStyle("Fusion")
    application.setFont(QFont("Microsoft YaHei UI", 9))
    application.setStyleSheet(theme.build_stylesheet())

    store = Store(Path(tempfile.mkdtemp()) / "launcher.json")
    seed(store)

    window = MainWindow(store)
    window.setAttribute(Qt.WA_DontShowOnScreen, True)
    window.resize(1440, 900)
    window.show()
    application.processEvents()
    application.processEvents()

    OUTPUT.mkdir(parents=True, exist_ok=True)

    def shot(name: str) -> None:
        application.processEvents()
        application.processEvents()
        window.grab().save(str(OUTPUT / f"{name}.png"))
        print("saved", name)

    shot("01-home")

    window.apply_theme("dark")
    shot("01-home-dark")
    window.apply_theme("dracula")
    shot("01-home-dracula")
    window.apply_theme("light")

    window.switch_page("workflows")
    shot("02-workflows")

    cards = window.workflow_page._step_cards
    if cards:
        cards[0].hint_button.click()
        application.processEvents()
        shot("02-workflows-collapsed")
        cards[0].hint_button.click()
        application.processEvents()

    window.apply_theme("dark")
    shot("02-workflows-dark")
    window.apply_theme("light")

    if window.library.tabs:
        first_tab = window.library.tabs[0]
        window.switch_page(first_tab.key)
        shot("03-tab-eos")

        for tab in window.library.tabs:
            if "圆形束" in tab.key:
                window.switch_page(tab.key)
                shot("04-tab-circular")
                page = window.library_pages[tab.key]
                groups = list(page.tab.groups.keys())
                if groups:
                    page.select_group(groups[-1])
                    application.processEvents()
                    shot("04-tab-circular-group")
                    page.select_group("__all__")
                    window.apply_theme("dark")
                    application.processEvents()
                    shot("04-tab-circular-dark")
                    window.apply_theme("light")
                break

    window.switch_page("fav")
    shot("05-favorites")

    window.search_edit.setText("优化")
    shot("06-search")

    window.search_edit.clear()
    window.switch_page("home")
    window.notify("已启动 单端行波管线性理论频域优化器")
    shot("07-toast")

    window.resize(1120, 760)
    if window.library.tabs:
        window.switch_page(window.library.tabs[-2].key if len(window.library.tabs) > 1 else window.library.tabs[0].key)
    shot("08-narrow")
    window.resize(1440, 900)

    from app.dialogs.batch import BatchLaunchDialog, QuickLaunchDialog
    from app.dialogs.program import (
        LaunchHistoryDialog,
        ProgramParamsDialog,
        ProgramPropertiesDialog,
    )
    from app.dialogs.settings import SettingsDialog
    from app.dialogs.workflow_editor import WorkflowEditorDialog

    dialogs = [
        ("09-settings", SettingsDialog(store, window)),
        (
            "10-workflow-editor",
            WorkflowEditorDialog(
                window,
                workflow=store.workflows[0],
                programs=window.library.programs,
                base_path=store.base_path,
            ),
        ),
        ("11-quicklaunch", QuickLaunchDialog(window.library, window)),
        ("12-batch", BatchLaunchDialog(window.library.programs, window)),
        (
            "13-params",
            ProgramParamsDialog(store, window.library.programs[0], window),
        ),
        (
            "14-properties",
            ProgramPropertiesDialog(store, window.library.programs[0], window),
        ),
        ("15-history", LaunchHistoryDialog(store, window.library.programs[0], window)),
    ]
    for name, dialog in dialogs:
        dialog.setAttribute(Qt.WA_DontShowOnScreen, True)
        dialog.show()
        application.processEvents()
        dialog.grab().save(str(OUTPUT / f"{name}.png"))
        print("saved", name)
        dialog.close()

    window.close()


if __name__ == "__main__":
    main()
