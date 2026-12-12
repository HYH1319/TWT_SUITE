# -*- coding: utf-8 -*-
"""总体框架：功能模块（Tab）的基类和注册描述。

新增一个功能模块只需要：
1. 写一个 ``WorkbenchTab`` 子类，实现 ``tab_key`` / ``tab_title`` / ``_build_ui``；
2. 在 :mod:`sws_pic_suite.ui.registry` 里追加一条 :class:`TabSpec`。
主窗口 ``app.py`` 不需要任何修改。
"""

from __future__ import annotations

import tkinter as tk
from dataclasses import dataclass
from tkinter import ttk
from typing import TYPE_CHECKING, Callable, Protocol

if TYPE_CHECKING:  # pragma: no cover - 仅用于类型检查，避免循环导入
    from ..app import App


class AppShell(Protocol):
    """主窗口给功能模块暴露的最小接口。"""

    root: tk.Tk

    def set_status(self, text: str) -> None:
        ...


class WorkbenchTab(ttk.Frame):
    """所有功能模块的基类。

    子类在 ``__init__`` 里调用 ``super().__init__(master, shell)``，
    然后建立自己的控件。需要随标签页切换做刷新时重写 ``on_activate``。
    """

    tab_key = ""
    tab_title = ""

    def __init__(self, master: tk.Misc, shell: "AppShell"):
        super().__init__(master, padding=8)
        self.shell = shell

    def on_activate(self) -> None:
        """标签页被切换到前台时调用（默认什么也不做）。"""


@dataclass(frozen=True)
class TabSpec:
    """一条模块注册信息。"""

    key: str
    title: str
    factory: Callable[[tk.Misc, AppShell], WorkbenchTab]
    order: int = 100
