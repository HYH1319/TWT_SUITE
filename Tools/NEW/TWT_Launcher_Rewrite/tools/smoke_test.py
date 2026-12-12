"""v3.0.0 自检：自定义分组行 + ProgramRow 列表 + 原地刷新。"""
from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from PyQt5.QtCore import QEvent, Qt  # noqa: E402
from PyQt5.QtGui import QFont  # noqa: E402
from PyQt5.QtTest import QTest  # noqa: E402
from PyQt5.QtWidgets import QApplication, QDialog, QWidget  # noqa: E402

from app import theme  # noqa: E402
from app.dialogs.batch import BatchLaunchDialog, QuickLaunchDialog  # noqa: E402
from app.dialogs.settings import SettingsDialog  # noqa: E402
from app.dialogs.workflow_editor import WorkflowEditorDialog  # noqa: E402
from app.main_window import MainWindow  # noqa: E402
from app.models import STATUS_DONE  # noqa: E402
from app.pages.library import CategoryRow  # noqa: E402
from app.store import Store  # noqa: E402
from app.widgets.cards import ProgramRow  # noqa: E402

PASSED = []


def check(condition: bool, label: str) -> None:
    if not condition:
        raise AssertionError(f"FAILED: {label}")
    PASSED.append(label)


def main() -> None:
    application = QApplication(sys.argv)
    application.setStyle("Fusion")
    application.setFont(QFont("Microsoft YaHei UI", 9))
    application.setStyleSheet(theme.build_stylesheet())

    store = Store(Path(tempfile.mkdtemp()) / "launcher.json")
    window = MainWindow(store)
    window.setAttribute(Qt.WA_DontShowOnScreen, True)
    window.resize(1440, 900)
    window.show()
    application.processEvents()

    check(window.library.total == 44, "扫描到 44 个程序")
    check(len(window.library.tabs) == 5, "生成 5 个大标签页")
    check(list(window.library_pages) == [tab.key for tab in window.library.tabs], "每个大标签页都有页面")
    check(window.pages["home"] is window.dashboard, "首页指向总览")
    check(not (window.windowFlags() & Qt.FramelessWindowHint), "保留原生 Windows 窗口框架")
    check(store.get_setting("minimize_on_launch") is True, "默认配置存在")
    check(store.get_setting("show_tooltips") is False, "默认关闭悬浮提示")
    sample_program = window.library.programs[0]
    check(os.path.normpath(sample_program.path) == sample_program.path, "扫描路径已规范化")
    check(window.library.lookup(sample_program.path.replace("\\", "/")) is sample_program, "混合分隔符路径可回查")
    check(hasattr(window.dashboard, "recent_panel"), "工作台保留最近使用面板")
    check(not hasattr(window.dashboard, "stats"), "工作台不再显示顶部统计卡")
    check(window.eventFilter(window, QEvent(QEvent.ToolTip)) is True, "Tooltip 事件被全局拦截")
    check(not window._is_allowed_top_level(QWidget()), "普通顶层控件不被放行")
    check(window._is_allowed_top_level(QDialog()), "对话框顶层窗口被放行")

    first_tab = window.library.tabs[0]
    window.switch_page(first_tab.key)
    application.processEvents()
    page = window.library_pages[first_tab.key]
    check(all(isinstance(row, CategoryRow) for row in page._nav_rows), "分组导航使用 CategoryRow")
    check(len(page._rows) == first_tab.count, "列表显示全部程序")
    check(all(isinstance(row, ProgramRow) for row in page._rows), "程序行使用 ProgramRow")
    check(all(row.height() == theme.scale(128) for row in page._rows), "程序行高度统一")
    check(all(row.star_button.toolTip() == "" for row in page._rows), "程序行不创建 Tooltip")

    tree_tab = next(tab for tab in window.library.tabs if "2-" in tab.key)
    window.switch_page(tree_tab.key)
    application.processEvents()
    tree_page = window.library_pages[tree_tab.key]
    group_rows = [row for row in tree_page._nav_rows if row.key[0] == "group"]
    check(len(group_rows) >= 1, "目录分组行已生成")
    target = next(row for row in group_rows if "单频点分析" in row.key[1])
    nav_row_before = target
    QTest.mouseClick(target, Qt.LeftButton)
    application.processEvents()
    check(tree_page.active[1] == target.key[1], "点击分组后选中")
    check(len([r for r in tree_page._rows if not r.isHidden()]) == len(tree_page._programs()), "分组列表为过滤结果")
    check("单频点分析" in tree_page.selected_directory, "打开当前目录指向所选分组")
    check(os.path.isdir(tree_page.selected_directory), "打开目录是真实存在的文件夹")
    check(tree_page._nav_pool[target.key] is nav_row_before, "分组行控件被复用")
    parent_key = target.key[1].rsplit("/", 1)[0] if "/" in target.key[1] else target.key[1]
    parent_row = tree_page._nav_pool.get(("group", parent_key))
    if parent_row is not None:
        tree_page._toggle_folder(parent_key)
        application.processEvents()
        hidden_children = [
            row for key, row in tree_page._nav_pool.items()
            if key[0] == "group" and key[1].startswith(parent_key + "/") and row.isHidden()
        ]
        check(hidden_children, "折叠后子分组行被隐藏，不会文字重叠")
        tree_page._toggle_folder(parent_key)
        application.processEvents()

    # 原地刷新：中央控件、页面、总览、标签按钮不重建
    refresh_key = window._current_key()
    central_before = window.centralWidget()
    dashboard_before = window.dashboard
    page_before = window.library_pages.get(refresh_key)
    tab_before = window.tabbar.buttons.get("home")
    row_before = page_before._rows[0] if page_before._rows else None
    workflow_row_before = window.dashboard._workflow_widgets[0] if window.dashboard._workflow_widgets else None
    window.scan()
    application.processEvents()
    application.processEvents()
    check(window.centralWidget() is central_before, "刷新不替换中央控件")
    check(window.dashboard is dashboard_before, "刷新不重建总览页")
    check(window.library_pages.get(refresh_key) is page_before, "刷新不重建标签页")
    check(window.tabbar.buttons.get("home") is tab_before, "刷新不重建标签按钮")
    if row_before is not None:
        check(window.library_pages.get(refresh_key)._rows[0] is row_before, "刷新复用程序行控件")
    if workflow_row_before is not None and window.dashboard._workflow_widgets:
        check(window.dashboard._workflow_widgets[0] is workflow_row_before, "刷新复用工作流行")
    check(window._current_key() == refresh_key, "刷新保持当前页")
    strays = [
        w for w in application.topLevelWidgets()
        if w is not window and w.isVisible() and not window._is_allowed_top_level(w)
    ]
    check(not strays, "刷新后无残留顶层窗口")

    # 工作台
    window.switch_page("home")
    application.processEvents()
    check(all(isinstance(row, ProgramRow) for row in window.dashboard.favorite_rows.findChildren(ProgramRow)), "收藏程序使用 ProgramRow")
    check(all(isinstance(row, ProgramRow) for row in window.dashboard.recent_rows.findChildren(ProgramRow)), "最近使用使用 ProgramRow")

    # 工作台列表与对应标签页数量一致（不截断）
    many = [p.path for p in window.library.programs[:12]]
    store.favorites = list(many)
    store.recent = list(many[:9])
    window.scan()
    application.processEvents()
    application.processEvents()
    dash_fav = len([r for r in window.dashboard._favorite_widgets if not r.isHidden()])
    tab_fav = len([r for r in window.favorites_page._rows if not r.isHidden()])
    dash_recent = len([r for r in window.dashboard._recent_widgets if not r.isHidden()])
    tab_recent = len([r for r in window.recent_page._rows if not r.isHidden()])
    check(dash_fav == tab_fav == 12, "工作台收藏与收藏页数量一致")
    check(dash_recent == tab_recent == 9, "工作台最近使用与最近页数量一致")
    store.favorites = []
    store.recent = []
    window.scan()
    application.processEvents()

    # 收藏（点击行内星标）
    window.switch_page(first_tab.key)
    application.processEvents()
    page = window.library_pages[first_tab.key]
    program = page._programs()[0]
    page._rows[0].star_button.click()
    application.processEvents()
    check(store.is_favorite(program.path), "点击星标可收藏")
    check(window.favorites_page.count_label.text().startswith("1"), "收藏页计数更新")
    check(len([r for r in window.favorites_page._rows if not r.isHidden()]) == 1, "收藏页列表更新")
    check(len([r for r in window.dashboard._favorite_widgets if not r.isHidden()]) == 1, "工作台收藏列表更新")
    window.switch_page("fav")
    application.processEvents()
    favorite_page = window.favorites_page
    favorite_page._rows[0].star_button.click()
    application.processEvents()
    check(not store.is_favorite(program.path), "收藏页取消收藏生效")
    check(
        len([r for r in favorite_page._rows if not r.isHidden()]) == 0,
        "收藏页取消后条目消失",
    )
    check(
        len([r for r in window.dashboard._favorite_widgets if not r.isHidden()]) == 0,
        "工作台收藏取消后消失",
    )

    # 搜索
    window.search_edit.setText("优化")
    application.processEvents()
    check(window.stack.currentWidget() is window.search_page, "搜索切换到结果页")
    check(len(window.search_page._rows) > 0, "搜索结果使用 ProgramRow")
    window.search_edit.clear()
    application.processEvents()

    # 工作流
    workflow = store.workflows[0]
    page = window.workflow_page
    page.select_workflow(workflow.id)
    application.processEvents()
    page.mark_step_done(0)
    check(workflow.statuses[0] == STATUS_DONE, "步骤标记完成")
    page.mark_step_reset(0)

    # 字号原地缩放：不重建页面、不丢展开状态
    window.switch_page(tree_tab.key)
    application.processEvents()
    scale_page_before = window.library_pages[tree_tab.key]
    scale_central_before = window.centralWidget()
    expanded_before = set(scale_page_before.expanded)
    tree_page._rows[0].setFocus()
    window.apply_font_scale(1.25, persist=False)
    application.processEvents()
    check(window.centralWidget() is scale_central_before, "字号缩放不替换中央控件")
    check(window.library_pages[tree_tab.key] is scale_page_before, "字号缩放不重建标签页")
    check(scale_page_before.expanded == expanded_before, "字号缩放保留目录展开状态")
    check(scale_page_before._rows[0].height() == theme.scale(128), "字号缩放更新行高")
    window.apply_font_scale(1.0, persist=False)

    # 主题与字号
    window.apply_theme("dark", persist=True)
    check(theme.CURRENT_THEME == "dark", "主题切换生效")
    window.apply_font_scale(1.1, persist=True)
    application.processEvents()
    check(abs(theme.FONT_SCALE - 1.1) < 1e-6, "字号缩放生效")
    window.apply_theme("light", persist=True)
    window.apply_font_scale(1.0, persist=False)

    # 历史/参数路径归一化
    mixed_path = program.path.replace("\\", "/")
    store.add_history("test", mixed_path, success=True)
    check(bool(store.history_for(program.path)), "历史记录路径归一化")
    store.set_params(mixed_path, {"params": ["-x"]})
    check(store.params_for(program.path).get("params") == ["-x"], "程序参数路径归一化")

    # 对话框
    settings = SettingsDialog(store, window)
    check(settings.result_settings()["base_path"] == store.base_path, "设置对话框读取根目录")
    settings.path_edit.setText("")
    check(settings.result_settings()["base_path"] == store.base_path, "清空目录不会重置默认路径")
    settings.close()
    editor = WorkflowEditorDialog(window, workflow=store.workflows[0], programs=window.library.programs, base_path=store.base_path)
    check(editor.result_workflow() is not None, "工作流编辑器可返回结果")
    editor.close()
    quick = QuickLaunchDialog(window.library, window)
    check(quick.list_widget.count() <= 300, "快速启动保留 v3.0.0 截断")
    quick.close()
    batch = BatchLaunchDialog(window.library.programs, window)
    check(len(batch.selected_paths()) == 0, "批量启动默认为空")
    batch.close()

    window.close()
    print(f"\nSMOKE TEST PASSED - {len(PASSED)} checks")
    for label in PASSED:
        print(f"  - {label}")


if __name__ == "__main__":
    main()
