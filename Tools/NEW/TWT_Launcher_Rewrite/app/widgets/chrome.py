"""Windows 原生窗口框架的主题化支持（保留系统标题栏与窗口按钮）。"""
from __future__ import annotations

import ctypes
import sys

from .. import theme


def _set_attribute(dwmapi, hwnd, attribute: int, value: int) -> None:
    try:
        data = ctypes.c_int(value)
        dwmapi.DwmSetWindowAttribute(hwnd, attribute, ctypes.byref(data), ctypes.sizeof(data))
    except Exception:
        pass


def apply_dwm_theme(widget) -> None:
    """让原生标题栏 / 边框颜色跟随当前主题。

    - Windows 11：标题栏底色、文字色、边框色直接取主题 Token
    - Windows 10：退化为深色 / 浅色沉浸式标题栏
    """
    if sys.platform != "win32":
        return
    try:
        from ctypes import wintypes

        hwnd = wintypes.HWND(int(widget.winId()))
        dwmapi = ctypes.windll.dwmapi
        tokens = theme.TOKENS
        is_dark = theme.preset()["kind"] == "dark"

        # 深色标题栏（Win10 2004+ 使用 20，旧版本使用 19）
        dark_value = 1 if is_dark else 0
        _set_attribute(dwmapi, hwnd, 20, dark_value)
        _set_attribute(dwmapi, hwnd, 19, dark_value)

        def colorref(color_hex: str) -> int:
            raw = color_hex.lstrip("#")
            red, green, blue = (int(raw[index : index + 2], 16) for index in (0, 2, 4))
            return red | (green << 8) | (blue << 16)

        # Win11：标题栏与边框取主题面板色，文字取主题文字色
        _set_attribute(dwmapi, hwnd, 35, colorref(tokens["surface"]))
        _set_attribute(dwmapi, hwnd, 36, colorref(tokens["text"]))
        _set_attribute(dwmapi, hwnd, 34, colorref(tokens["border"]))
    except Exception:
        pass
