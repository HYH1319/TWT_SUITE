"""主窗口：顶栏 + 大标签页 + 页面栈 + 状态栏。"""
from __future__ import annotations

import os
import time
from typing import Dict, List, Optional

from PyQt5.QtCore import QEvent, QPoint, Qt, QTimer
from PyQt5.QtGui import (
    QColor,
    QFont,
    QIcon,
    QKeySequence,
    QLinearGradient,
    QPainter,
    QPixmap,
)
from PyQt5.QtWidgets import (
    QActionGroup,
    QApplication,
    QDialog,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMenu,
    QMessageBox,
    QToolTip,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
    QShortcut,
)

from . import theme
from .constants import APP_NAME, APP_SUBTITLE, APP_TITLE
from .dialogs.batch import BatchLaunchDialog, QuickLaunchDialog
from .dialogs.program import (
    LaunchHistoryDialog,
    ProgramParamsDialog,
    ProgramPropertiesDialog,
)
from .dialogs.settings import SettingsDialog
from .models import Program
from .pages.collection import CollectionPage
from .pages.dashboard import DashboardPage
from .pages.library import LibraryPage
from .pages.workflow import WorkflowPage
from .scanner import Library, scan_library
from .store import Store
from .utils import elide, launch_executable, open_folder, relative_time, resolve_program_path
from .widgets.chrome import apply_dwm_theme
from .widgets.common import Toast, make_button, make_label
from .widgets.tabbar import BigTabBar

SEARCH_PAGE = "search"


class MainWindow(QMainWindow):
    def __init__(self, store: Store) -> None:
        super().__init__()
        self.store = store
        self.library = Library()
        self.library_pages: Dict[str, LibraryPage] = {}
        self._batch_queue: List[str] = []
        self._batch_delay = 2
        self._search_text = ""
        self._page_before_search = "home"
        self._status_tone = "success"
        self._tooltip_guard_until = time.monotonic() + 2.0

        theme.set_font_scale(store.get_setting("font_scale", 1.0))
        self.theme_key = theme.apply_theme(store.get_setting("theme", theme.DEFAULT_THEME))
        QApplication.instance().setStyleSheet(theme.build_stylesheet())

        self.setWindowTitle(f"{APP_NAME} · {APP_TITLE}")
        self.setWindowIcon(build_app_icon())
        self.resize(1440, 900)
        self.setMinimumSize(1120, 720)

        self._build_ui()
        QApplication.instance().installEventFilter(self)
        self._install_shortcuts()
        self.scan(initial=True)
        self._center_on_screen()

    # ================================================================== 界面
    def _build_ui(self, library: Optional[Library] = None) -> None:
        central = QWidget()
        central.setObjectName("WindowRoot")
        central.setAttribute(Qt.WA_StyledBackground, True)
        central.hide()
        root = QVBoxLayout(central)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        root.addWidget(self._build_appbar())

        self.tabbar = BigTabBar()
        self.tabbar.tab_selected.connect(self.switch_page)
        root.addWidget(self.tabbar)

        self.stack = QStackedWidget()
        self.stack.setFocusPolicy(Qt.StrongFocus)
        root.addWidget(self.stack, 1)

        self.dashboard = DashboardPage(self.store)
        self.dashboard.launch_requested.connect(self.launch_program)
        self.dashboard.context_requested.connect(self.show_program_menu)
        self.dashboard.open_workflow.connect(self.open_workflow_page)
        self.dashboard.open_tab.connect(self.switch_page)

        self.workflow_page = WorkflowPage(
            self.store,
            launch_callback=self.launch_path,
            program_provider=lambda: self.library.programs,
        )
        self.workflow_page.notify.connect(self.notify)
        self.workflow_page.run_step.connect(lambda *_: None)

        self.favorites_page = CollectionPage(
            "收藏", "标记为常用的程序会集中在这里", "⭐", self.store, display="rows"
        )
        self.favorites_page.launch_requested.connect(self.launch_program)
        self.favorites_page.favorite_toggled.connect(self.on_favorite_toggled)
        self.favorites_page.context_requested.connect(self.show_program_menu)

        self.recent_page = CollectionPage(
            "最近使用", "按启动时间倒序排列", "🕘", self.store, display="rows"
        )
        self.recent_page.launch_requested.connect(self.launch_program)
        self.recent_page.favorite_toggled.connect(self.on_favorite_toggled)
        self.recent_page.context_requested.connect(self.show_program_menu)

        self.search_page = CollectionPage(
            "搜索结果", "输入关键词搜索全部程序", "🔍", self.store
        )
        self.search_page.launch_requested.connect(self.launch_program)
        self.search_page.favorite_toggled.connect(self.on_favorite_toggled)
        self.search_page.context_requested.connect(self.show_program_menu)

        self.pages: Dict[str, QWidget] = {
            "home": self.dashboard,
            "workflows": self.workflow_page,
            "fav": self.favorites_page,
            "recent": self.recent_page,
            SEARCH_PAGE: self.search_page,
        }
        for page in self.pages.values():
            self.stack.addWidget(page)

        if library is not None:
            self.library = library
            self.library_pages = {}
            for tab in library.tabs:
                page = LibraryPage(tab, self.store)
                page.launch_requested.connect(self.launch_program)
                page.favorite_toggled.connect(self.on_favorite_toggled)
                page.context_requested.connect(self.show_program_menu)
                self.library_pages[tab.key] = page
                self.pages[tab.key] = page
                self.stack.addWidget(page)

        root.addWidget(self._build_statusbar())

        self.toast = Toast(self)

        if library is not None:
            self.dashboard.refresh(library)
            self._rebuild_tabbar()
            self._refresh_collections()
            self.count_label.setText(f"{library.total} 个程序 · {len(library.tabs)} 个大标签页")
            self.path_label.setText(self.store.base_path)
            self.path_label.setToolTip(self.store.base_path)

        self.setCentralWidget(central)
        central.show()

    def _build_appbar(self) -> QWidget:
        bar = QWidget()
        bar.setObjectName("AppBar")
        bar.setAttribute(Qt.WA_StyledBackground, True)
        bar.setFixedHeight(theme.scale(52))

        layout = QHBoxLayout(bar)
        layout.setContentsMargins(16, 0, 16, 0)
        layout.setSpacing(10)

        brand_mark = QLabel("TWT")
        brand_mark.setObjectName("BrandMark")
        brand_mark.setFixedSize(theme.scale(32), theme.scale(32))
        brand_mark.setAlignment(Qt.AlignCenter)
        layout.addWidget(brand_mark, 0, Qt.AlignVCenter)

        name_label = make_label(APP_NAME)
        name_label.setObjectName("BrandName")
        name_label.setToolTip(f"{APP_TITLE} · {APP_SUBTITLE}")
        layout.addWidget(name_label, 0, Qt.AlignVCenter)
        layout.addStretch(1)

        # 命令中心式搜索框
        self.search_wrap = QWidget()
        self.search_wrap.setObjectName("SearchWrap")
        self.search_wrap.setAttribute(Qt.WA_StyledBackground, True)
        self.search_wrap.setFixedSize(theme.scale(380), theme.scale(32))
        search_layout = QHBoxLayout(self.search_wrap)
        search_layout.setContentsMargins(10, 0, 6, 0)
        search_layout.setSpacing(6)

        search_icon = QLabel("🔍")
        search_icon.setStyleSheet(f"font-size: {theme.scale(11)}px;")
        search_layout.addWidget(search_icon)

        self.search_edit = QLineEdit()
        self.search_edit.setObjectName("SearchInput")
        self.search_edit.setFocusPolicy(Qt.ClickFocus)
        self.search_edit.setPlaceholderText("搜索程序、分类或功能…   Ctrl+K")
        self.search_edit.textChanged.connect(self.on_search_changed)
        self.search_edit.installEventFilter(self)
        search_layout.addWidget(self.search_edit, 1)

        self.clear_search_button = make_button("✕", "icon", height=22, width=22, tooltip="清空搜索")
        self.clear_search_button.clicked.connect(lambda: self.search_edit.clear())
        self.clear_search_button.setVisible(False)
        search_layout.addWidget(self.clear_search_button)
        layout.addWidget(self.search_wrap, 0, Qt.AlignVCenter)
        layout.addStretch(1)

        batch_button = make_button("批量启动", "ghost", height=30)
        batch_button.clicked.connect(self.start_batch)
        layout.addWidget(batch_button, 0, Qt.AlignVCenter)

        refresh_button = make_button("刷新", "ghost", height=30)
        refresh_button.setToolTip("重新扫描程序目录 (F5)")
        refresh_button.clicked.connect(lambda: self.scan())
        layout.addWidget(refresh_button, 0, Qt.AlignVCenter)

        theme_button = make_button("主题", "ghost", height=30, width=56, tooltip="切换颜色主题")
        theme_button.clicked.connect(lambda: self._open_theme_menu(theme_button))
        layout.addWidget(theme_button, 0, Qt.AlignVCenter)

        settings_button = make_button("设置", "ghost", height=30, width=56, tooltip="打开设置")
        settings_button.clicked.connect(self.open_settings)
        layout.addWidget(settings_button, 0, Qt.AlignVCenter)
        return bar

    # ================================================================== 窗口
    def _center_on_screen(self) -> None:
        screen = QApplication.primaryScreen()
        if screen is None:
            return
        available = screen.availableGeometry()
        self.move(
            available.center().x() - self.width() // 2,
            available.center().y() - self.height() // 2,
        )

    def _apply_dwm_frame(self) -> None:
        apply_dwm_theme(self)

    def showEvent(self, event) -> None:
        super().showEvent(event)
        self._apply_dwm_frame()
        self.stack.setFocus()
        QTimer.singleShot(0, self.stack.setFocus)

    def _build_statusbar(self) -> QWidget:
        bar = QWidget()
        bar.setObjectName("StatusBar")
        bar.setAttribute(Qt.WA_StyledBackground, True)
        bar.setFixedHeight(theme.scale(30))
        layout = QHBoxLayout(bar)
        layout.setContentsMargins(18, 0, 18, 0)
        layout.setSpacing(10)

        self.status_dot = make_label("●", "status")
        layout.addWidget(self.status_dot)
        self._apply_status_tone()
        self.status_label = make_label("就绪", "status")
        layout.addWidget(self.status_label)
        layout.addStretch(1)
        self.path_label = make_label("", "status")
        layout.addWidget(self.path_label)
        self.count_label = make_label("", "status")
        layout.addWidget(self.count_label)
        return bar

    # ================================================================== 快捷键
    def _install_shortcuts(self) -> None:
        QShortcut(QKeySequence("Ctrl+K"), self, activated=self.open_quick_launch)
        QShortcut(QKeySequence("Ctrl+F"), self, activated=self.focus_search)
        QShortcut(QKeySequence("F5"), self, activated=lambda: self.scan())
        QShortcut(QKeySequence("Ctrl+,"), self, activated=self.open_settings)
        QShortcut(QKeySequence("Escape"), self, activated=self._on_escape)

    def _on_escape(self) -> None:
        if self.search_edit.text():
            self.search_edit.clear()
        else:
            self.search_edit.clearFocus()

    def focus_search(self) -> None:
        self.search_edit.setFocus()
        self.search_edit.selectAll()

    # ================================================================== 扫描
    def guard_tooltips(self, seconds: float = 1.0) -> None:
        """在界面重建/切换期间屏蔽 Tooltip，避免留下残缺小气泡。"""
        self._tooltip_guard_until = max(
            self._tooltip_guard_until, time.monotonic() + max(0.0, seconds)
        )
        QToolTip.hideText()

    def scan(self, initial: bool = False) -> None:
        self.setUpdatesEnabled(False)
        try:
            self._scan_inplace(initial)
        finally:
            self.setUpdatesEnabled(True)
            self.update()
            self._schedule_purge()

    def _scan_inplace(self, initial: bool = False) -> None:
        """原地刷新：只更新数据与现有页面内容，不重建中央控件。"""
        self.guard_tooltips(1.2)
        base_path = self.store.base_path
        self.status_label.setText(f"正在扫描 {base_path} …")
        library = scan_library(base_path)
        previous_key = self._current_key()

        self.library = library
        new_keys = {tab.key for tab in library.tabs}

        for key in list(self.library_pages):
            if key in new_keys:
                continue
            page = self.library_pages.pop(key)
            self.pages.pop(key, None)
            self.stack.removeWidget(page)
            page.hide()
            page.deleteLater()

        for tab in library.tabs:
            page = self.library_pages.get(tab.key)
            if page is not None:
                page.update_tab(tab)
            else:
                page = LibraryPage(tab, self.store)
                page.launch_requested.connect(self.launch_program)
                page.favorite_toggled.connect(self.on_favorite_toggled)
                page.context_requested.connect(self.show_program_menu)
                self.library_pages[tab.key] = page
                self.pages[tab.key] = page
                self.stack.addWidget(page)

        self.dashboard.refresh(library)
        self._rebuild_tabbar()
        self._refresh_collections()

        self.count_label.setText(f"{library.total} 个程序 · {len(library.tabs)} 个大标签页")
        self.path_label.setText(base_path)
        self.path_label.setToolTip(base_path)

        if library.total == 0:
            self._set_status_tone("warning")
            self.status_label.setText("未发现程序，请检查程序目录")
            if initial:
                QTimer.singleShot(
                    300,
                    lambda: QMessageBox.warning(
                        self,
                        "未发现程序",
                        f"在以下目录中没有找到可执行程序：\n{base_path}\n\n请在“设置”中修改程序目录。",
                    ),
                )
        else:
            self._set_status_tone("success")
            self.status_label.setText("就绪")

        if initial:
            target = self.store.get_setting("last_page", "home")
            if target not in self.pages or target == SEARCH_PAGE:
                target = "home"
        else:
            target = previous_key if previous_key in self.pages else "home"
        self.switch_page(target)

    def _rebuild_tabbar(self) -> None:
        self.guard_tooltips(0.8)
        tabs = [
            ("home", "🏠", "工作台", 0),
            ("workflows", "🧭", "工作流", len(self.store.workflows)),
            ("___sep___", "", "", 0),
        ]
        for tab in self.library.tabs:
            tabs.append((tab.key, tab.icon, tab.title, tab.count))
        tabs.append(("___sep___", "", "", 0))
        tabs.append(("fav", "⭐", "收藏", len(self.store.favorites)))
        tabs.append(("recent", "🕘", "最近", 0))
        active = self._current_key()
        self.tabbar.set_tabs(tabs)
        self.tabbar.set_active(active if active in self.pages else "")

    def _refresh_collections(self) -> None:
        self.guard_tooltips(0.8)
        favorites = [
            program
            for path in self.store.favorites
            if (program := self.library.lookup(path)) is not None
        ]
        self.favorites_page.set_programs(
            favorites,
            favorites=set(self.store.favorites),
            empty_title="还没有收藏",
            empty_detail="在程序卡片上点击 ☆，即可把常用程序固定在这里。",
        )

        recent_programs = [
            program
            for path in self.store.recent
            if (program := self.library.lookup(path)) is not None
        ]
        meta = {}
        for entry in reversed(self.store.history):
            meta.setdefault(entry.get("path", ""), relative_time(entry.get("time", "")))
        self.recent_page.set_programs(
            recent_programs,
            favorites=set(self.store.favorites),
            meta=meta,
            empty_title="还没有启动记录",
            empty_detail="启动过的程序会按时间倒序出现在这里。",
        )

    # ================================================================== 页面切换
    def _current_key(self) -> str:
        current = self.stack.currentWidget()
        for key, page in self.pages.items():
            if page is current:
                return key
        return ""

    def switch_page(self, key: str) -> None:
        self.guard_tooltips(0.8)
        page = self.pages.get(key)
        if page is None:
            return
        if key == SEARCH_PAGE:
            return
        if self.search_edit.text():
            self.search_edit.blockSignals(True)
            self.search_edit.clear()
            self.search_edit.blockSignals(False)
            self._search_text = ""
            self.clear_search_button.setVisible(False)
        self.stack.setCurrentWidget(page)
        self.stack.setFocus()
        self.tabbar.set_active(key)
        self.store.set_setting("last_page", key)

        if key == "fav":
            self._refresh_collections()
        elif key == "recent":
            self._refresh_collections()
        elif key == "home":
            self.dashboard.refresh(self.library)
        self.status_label.setText(f"就绪 · {self._page_title(key)}")

    def _page_title(self, key: str) -> str:
        if key == "home":
            return "总览"
        if key == "workflows":
            return "工作流"
        if key == "fav":
            return "收藏"
        if key == "recent":
            return "最近使用"
        if key == SEARCH_PAGE:
            return "搜索结果"
        tab = self.library.tab_by_key(key)
        return tab.title if tab else key

    def open_workflow_page(self, workflow_id: str = "") -> None:
        self.switch_page("workflows")
        if workflow_id:
            self.workflow_page.select_workflow(workflow_id)

    # ================================================================== 搜索
    def on_search_changed(self, text: str) -> None:
        self.guard_tooltips(0.9)
        text = text.strip()
        self._search_text = text
        self.clear_search_button.setVisible(bool(text))
        if not text:
            if self._current_key() == SEARCH_PAGE:
                self.switch_page(self._page_before_search or "home")
            return
        if self._current_key() != SEARCH_PAGE:
            self._page_before_search = self._current_key() or "home"
            self.stack.setCurrentWidget(self.search_page)
            self.tabbar.set_active("")

        words = text.lower().split()
        matches = [
            program
            for program in self.library.programs
            if all(
                word in f"{program.display_name} {program.category} {program.description}".lower()
                for word in words
            )
        ]
        self.search_page.set_programs(
            matches,
            favorites=set(self.store.favorites),
            empty_title="没有匹配的程序",
            empty_detail=f"关键词「{text}」没有命中任何程序，试试更短的关键词。",
            subtitle=f"关键词「{text}」 · 匹配 {len(matches)} 个程序",
        )
        self.status_label.setText(f"搜索：{text}")

    def open_quick_launch(self) -> None:
        dialog = QuickLaunchDialog(self.library, self)
        if dialog.exec_() == QDialog.Accepted and dialog.chosen is not None:
            self.launch_program(dialog.chosen)

    # ================================================================== 启动
    def notify(self, message: str) -> None:
        if self.store.get_setting("show_notifications", True):
            self.status_label.setText(message)

    def launch_path(
        self,
        path: str,
        title: str = "",
        hint: str = "",
        allow_minimize: bool = True,
        quiet: bool = False,
    ) -> bool:
        resolved = resolve_program_path(path, self.store.base_path)
        if not os.path.exists(resolved):
            if quiet:
                self._set_status_tone("warning")
                self.status_label.setText(f"已跳过：{os.path.basename(resolved)} 不存在")
                return False
            QMessageBox.critical(
                self,
                "程序不存在",
                f"找不到程序文件：\n{resolved}\n\n请在“设置”中检查程序目录，或编辑该工作流步骤。",
            )
            return False
        params = self.store.params_for(resolved)
        display = os.path.splitext(os.path.basename(resolved))[0]
        try:
            launch_executable(
                resolved,
                work_dir=params.get("work_dir") or None,
                args=params.get("params") or None,
                env_vars=params.get("env_vars") or None,
                as_admin=bool(params.get("run_as_admin", False)),
            )
        except Exception as error:  # noqa: BLE001 - 展示给用户
            self.store.add_history(display, resolved, success=False)
            if not quiet:
                QMessageBox.critical(self, "启动失败", f"无法启动程序：\n{error}")
            self._set_status_tone("danger")
            self.status_label.setText("启动失败")
            return False

        self.store.add_recent(resolved)
        if self.store.get_setting("log_launch", True):
            self.store.add_history(display, resolved, success=True)
        self._refresh_collections()
        self._set_status_tone("success")
        self.notify(f"已启动 {elide(display, 44)}")
        if allow_minimize and self.store.get_setting("minimize_on_launch", True):
            self.showMinimized()
        return True

    def launch_program(self, program: Program) -> None:
        self.launch_path(program.path, program.display_name)

    # ================================================================== 批量
    def start_batch(self) -> None:
        if not self.library.programs:
            QMessageBox.information(self, "提示", "当前没有可启动的程序，请先刷新程序库。")
            return
        dialog = BatchLaunchDialog(self.library.programs, self)
        if dialog.exec_() != QDialog.Accepted:
            return
        self._batch_queue = dialog.selected_paths()
        self._batch_delay = dialog.delay_seconds()
        if self._batch_queue:
            self.notify(f"批量启动 {len(self._batch_queue)} 个程序")
            self._run_next_batch()

    def _run_next_batch(self) -> None:
        if not self._batch_queue:
            return
        path = self._batch_queue.pop(0)
        self.launch_path(path, quiet=True)
        if self._batch_queue:
            QTimer.singleShot(max(0, self._batch_delay) * 1000, self._run_next_batch)

    # ================================================================== 菜单
    def show_program_menu(self, program: Program, position: QPoint) -> None:
        menu = QMenu(self)
        launch_action = menu.addAction("▶  启动程序")
        params_action = menu.addAction("⚙  程序参数")
        menu.addSeparator()
        if self.store.is_favorite(program.path):
            favorite_action = menu.addAction("★  取消收藏")
        else:
            favorite_action = menu.addAction("☆  加入收藏")
        menu.addSeparator()
        folder_action = menu.addAction("📁  打开程序目录")
        copy_path_action = menu.addAction("📋  复制程序路径")
        copy_name_action = menu.addAction("📝  复制程序名称")
        menu.addSeparator()
        properties_action = menu.addAction("ℹ  程序属性")
        history_action = menu.addAction("🕘  启动历史")

        chosen = menu.exec_(position)
        if chosen is None:
            return
        if chosen == launch_action:
            self.launch_program(program)
        elif chosen == params_action:
            self.configure_params(program)
        elif chosen == favorite_action:
            state = self.store.toggle_favorite(program.path)
            self.on_favorite_changed(program, state)
        elif chosen == folder_action:
            try:
                open_folder(program.path)
            except Exception as error:  # noqa: BLE001
                QMessageBox.warning(self, "打开失败", str(error))
        elif chosen == copy_path_action:
            QApplication.clipboard().setText(program.path)
            self.notify("已复制程序路径")
        elif chosen == copy_name_action:
            QApplication.clipboard().setText(program.display_name)
            self.notify("已复制程序名称")
        elif chosen == properties_action:
            ProgramPropertiesDialog(self.store, program, self).exec_()
        elif chosen == history_action:
            LaunchHistoryDialog(self.store, program, self).exec_()

    def configure_params(self, program: Program) -> None:
        dialog = ProgramParamsDialog(self.store, program, self)
        if dialog.exec_() == QDialog.Accepted:
            self.store.set_params(program.path, dialog.result_params())
            self.notify("程序参数已保存")

    # ================================================================== 收藏
    def on_favorite_toggled(self, program: Program, favorited: bool) -> None:
        state = self.store.toggle_favorite(program.path)
        self.on_favorite_changed(program, state)

    def on_favorite_changed(self, program: Program, favorited: bool) -> None:
        self.guard_tooltips(0.9)
        for page in self.library_pages.values():
            page.refresh_favorites()
        self.favorites_page.refresh_favorites()
        self.search_page.refresh_favorites()
        self._refresh_collections()
        self.dashboard.refresh(self.library)
        self._rebuild_tabbar()
        self.tabbar.set_active(self._current_key())
        self.notify("已加入收藏" if favorited else "已取消收藏")

    # ================================================================== 设置
    def open_settings(self) -> None:
        dialog = SettingsDialog(self.store, self)
        if dialog.exec_() != QDialog.Accepted:
            return
        new_settings = dialog.result_settings()
        old_base = self.store.base_path
        old_theme = self.theme_key
        old_scale = theme.FONT_SCALE
        self.store.settings.update(new_settings)
        self.store.save()

        new_theme = new_settings.get("theme", old_theme)
        new_scale = float(new_settings.get("font_scale", old_scale))
        theme_changed = new_theme != old_theme
        scale_changed = abs(new_scale - old_scale) > 1e-6

        if theme_changed:
            self.apply_theme(new_theme)
        if scale_changed:
            self.apply_font_scale(new_scale)
        if new_settings["base_path"] != old_base:
            self.scan()
        elif not scale_changed:
            self.guard_tooltips(0.8)
            self.dashboard.refresh(self.library)
        self.notify("设置已保存")

    # ================================================================== 主题 / 字号
    def apply_font_scale(self, scale_value, persist: bool = False) -> None:
        """只更新字体与尺寸，不销毁页面/控件，保留滚动位置与展开状态。"""
        self.guard_tooltips(1.2)
        value = theme.set_font_scale(scale_value)
        self.setUpdatesEnabled(False)
        try:
            QApplication.instance().setStyleSheet(theme.build_stylesheet())
            self._apply_font_geometry()
        finally:
            self.setUpdatesEnabled(True)
            self.update()
            self._schedule_purge()
        if persist:
            self.store.set_setting("font_scale", value)
            self.notify("界面字号已调整")

    def _apply_font_geometry(self) -> None:
        from .pages.library import CategoryRow
        from .widgets.cards import ProgramRow
        from .widgets.common import IconBadge

        for bar in self.findChildren(QWidget):
            if bar.objectName() == "AppBar":
                bar.setFixedHeight(theme.scale(52))
        if hasattr(self, "search_wrap"):
            self.search_wrap.setFixedSize(theme.scale(380), theme.scale(32))
        if hasattr(self, "tabbar"):
            self.tabbar.apply_scale()
        if hasattr(self, "dashboard"):
            self.dashboard.apply_scale()
        for row in self.findChildren(CategoryRow):
            row.apply_scale()
        for row in self.findChildren(ProgramRow):
            row.apply_scale()
        for badge in self.findChildren(IconBadge):
            badge.apply_scale()

    def _open_theme_menu(self, anchor) -> None:
        menu = QMenu(self)
        menu.setToolTipsVisible(True)
        action_group = QActionGroup(menu)
        action_group.setExclusive(True)
        last_kind = None
        for key in theme.preset_keys():
            info = theme.preset(key)
            if last_kind is not None and info["kind"] != last_kind:
                menu.addSeparator()
            last_kind = info["kind"]
            action = menu.addAction(info["name"])
            action.setCheckable(True)
            action.setChecked(key == self.theme_key)
            action.setToolTip(info.get("description", ""))
            action_group.addAction(action)
            action.triggered.connect(lambda _=False, k=key: self.apply_theme(k, persist=True))
        menu.exec_(anchor.mapToGlobal(anchor.rect().bottomLeft()))

    def apply_theme(self, key: str, persist: bool = False) -> None:
        self.guard_tooltips(0.9)
        self.setUpdatesEnabled(False)
        try:
            self.theme_key = theme.apply_theme(key)
            QApplication.instance().setStyleSheet(theme.build_stylesheet())
            self.setWindowIcon(build_app_icon())
            self._apply_status_tone()
            self._apply_dwm_frame()
        finally:
            self.setUpdatesEnabled(True)
            self.update()
            self._schedule_purge()
        if persist:
            self.store.set_setting("theme", self.theme_key)
            self.notify(f"已切换主题：{theme.preset(self.theme_key)['name']}")

    @staticmethod
    def _is_allowed_top_level(widget: QWidget) -> bool:
        return widget.windowType() in (
            Qt.Dialog,
            Qt.Popup,
            Qt.ToolTip,
            Qt.Tool,
            Qt.SplashScreen,
        )

    def _schedule_purge(self) -> None:
        QTimer.singleShot(0, self._purge_stray_windows)

    def _purge_stray_windows(self) -> None:
        """清理刷新/切换后仍残留的普通顶层控件与 tooltip。"""
        QToolTip.hideText()
        for widget in QApplication.topLevelWidgets():
            if widget is self or not widget.isVisible():
                continue
            if self._is_allowed_top_level(widget):
                continue
            widget.hide()

    def _set_status_tone(self, tone: str) -> None:
        self._status_tone = tone if tone in theme.TOKENS else "success"
        self._apply_status_tone()

    def _apply_status_tone(self) -> None:
        color = theme.TOKENS.get(self._status_tone, theme.TOKENS["success"])
        self.status_dot.setStyleSheet(f"color: {color}; font-size: {theme.scale(10)}px;")

    # ================================================================== 窗口事件
    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        if hasattr(self, "toast"):
            self.toast.reposition()

    def eventFilter(self, obj, event) -> bool:
        if event.type() == QEvent.ToolTip:
            # v3.0.1 仅修复弹窗：彻底禁用 QToolTip 独立顶层窗口
            QToolTip.hideText()
            return True
        if event.type() == QEvent.Show and isinstance(obj, QWidget) and obj is not self and obj.isWindow():
            # 防御：任何被误置为顶层窗口的普通控件（例如重建时 setParent(None) 的残留）
            # 立即隐藏，避免出现瞬间的“残缺小弹窗”；对话框/菜单/提示等正常窗口放行。
            if not self._is_allowed_top_level(obj):
                obj.hide()
                obj.deleteLater()
                return True
        if event.type() == QEvent.Show and isinstance(obj, QDialog) and obj is not self:
            QTimer.singleShot(0, lambda dialog=obj: apply_dwm_theme(dialog))
        if obj is getattr(self, "search_edit", None) and hasattr(self, "search_wrap"):
            if event.type() == QEvent.FocusIn:
                self.search_wrap.setProperty("active", "true")
                theme.restyle(self.search_wrap)
            elif event.type() == QEvent.FocusOut:
                self.search_wrap.setProperty("active", "false")
                theme.restyle(self.search_wrap)
        return super().eventFilter(obj, event)


def build_app_icon() -> QIcon:
    icon_file = theme.ASSET_DIR / "app.ico"
    if icon_file.exists():
        return QIcon(str(icon_file))
    pixmap = QPixmap(128, 128)
    pixmap.fill(Qt.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.Antialiasing, True)
    gradient = QLinearGradient(0, 0, 128, 128)
    gradient.setColorAt(0, QColor(theme.TOKENS["primary"]))
    gradient.setColorAt(1, QColor(theme.TOKENS["accent"]))
    painter.setBrush(gradient)
    painter.setPen(Qt.NoPen)
    painter.drawRoundedRect(4, 4, 120, 120, 28, 28)
    font = QFont("Segoe UI", 34, QFont.Bold)
    painter.setFont(font)
    painter.setPen(QColor("#FFFFFF"))
    painter.drawText(pixmap.rect(), Qt.AlignCenter, "TWT")
    painter.end()
    return QIcon(pixmap)
