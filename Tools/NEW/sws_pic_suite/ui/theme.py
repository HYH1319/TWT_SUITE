# -*- coding: utf-8 -*-
"""窗口主题、DPI 与字体。"""

from __future__ import annotations

import sys
import tkinter as tk
from tkinter import ttk


def enable_dpi_awareness() -> None:
    """Windows 高分屏下让窗口清晰（其它平台直接跳过）。"""
    if sys.platform != "win32":
        return
    try:
        import ctypes
        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except Exception:
            ctypes.windll.user32.SetProcessDPIAware()
    except Exception:
        pass


def apply_theme(root: tk.Tk) -> None:
    style = ttk.Style(root)
    try:
        style.configure("Treeview", rowheight=22)
    except tk.TclError:
        pass


def apply_fonts(root: tk.Tk) -> None:
    try:
        from tkinter import font as tkfont
        for name in ("TkDefaultFont", "TkTextFont", "TkMenuFont", "TkHeadingFont"):
            try:
                tkfont.nametofont(name).configure(family="Microsoft YaHei UI", size=9)
            except tk.TclError:
                pass
    except Exception:
        pass
