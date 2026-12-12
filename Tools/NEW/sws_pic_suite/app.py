# -*- coding: utf-8 -*-
"""总体框架：主窗口只负责 Notebook、状态栏和按注册表装载功能模块。"""

from __future__ import annotations

import tkinter as tk
from tkinter import ttk

from .ui.framework import TabSpec
from .ui.registry import TAB_SPECS
from .ui.theme import apply_fonts, apply_theme, enable_dpi_awareness

APP_TITLE = "SWS 色散表 + PIC 电子能量分布 统一工具"


class App:
    """主窗口壳。功能内容全部来自 ``TabSpec`` 注册的模块。"""

    def __init__(self, root: tk.Tk, tab_specs: tuple[TabSpec, ...] | None = None):
        self.root = root
        root.title(APP_TITLE)
        root.geometry("1320x960")
        root.minsize(1120, 720)
        apply_theme(root)

        root.columnconfigure(0, weight=1)
        root.rowconfigure(0, weight=1)

        self.var_status = tk.StringVar(value="就绪。")
        self.notebook = ttk.Notebook(root)
        self.notebook.grid(row=0, column=0, sticky="nsew")

        status_bar = ttk.Frame(root, padding=(8, 3))
        status_bar.grid(row=1, column=0, sticky="ew")
        ttk.Separator(status_bar, orient="horizontal").pack(fill="x")
        ttk.Label(status_bar, textvariable=self.var_status, anchor="w").pack(
            fill="x", pady=(2, 0))

        self.tabs: dict[str, object] = {}
        specs = tab_specs if tab_specs is not None else TAB_SPECS
        for spec in sorted(specs, key=lambda item: item.order):
            tab = spec.factory(self.notebook, self)
            self.notebook.add(tab, text=spec.title)
            self.tabs[spec.key] = tab

        self.notebook.bind("<<NotebookTabChanged>>", self._on_tab_changed)
        self._on_tab_changed()

    def set_status(self, text: str) -> None:
        """供功能模块更新底部状态栏。"""
        self.var_status.set(text)

    def _on_tab_changed(self, _event=None) -> None:
        selection = self.notebook.select()
        if not selection:
            return
        try:
            current = self.notebook.nametowidget(selection)
        except tk.TclError:
            return
        for key, tab in self.tabs.items():
            if tab is current:
                tab.on_activate()
                self.set_status(f"模块：{tab.tab_title or key}")
                break


def launch(tab_specs: tuple[TabSpec, ...] | None = None) -> int:
    """打开统一 GUI。"""
    enable_dpi_awareness()
    root = tk.Tk()
    apply_fonts(root)
    App(root, tab_specs)
    root.mainloop()
    return 0


def run_smoke(tab_specs: tuple[TabSpec, ...] | None = None) -> None:
    """不进入事件循环，只构造并销毁一次主窗口（用于自检）。"""
    enable_dpi_awareness()
    root = tk.Tk()
    root.withdraw()
    apply_fonts(root)
    App(root, tab_specs)
    root.update_idletasks()
    root.update()
    root.destroy()
