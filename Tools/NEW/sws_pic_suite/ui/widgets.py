# -*- coding: utf-8 -*-
"""功能模块共用的控件与后台任务工具。"""

from __future__ import annotations

import queue
import threading
import tkinter as tk
import traceback
from tkinter import ttk
from typing import Callable, Optional


def set_readonly_text(widget: tk.Text, content: str) -> None:
    widget.configure(state="normal")
    widget.delete("1.0", "end")
    widget.insert("end", content)
    widget.configure(state="disabled")


def setup_tree_columns(tv: ttk.Treeview, headers: list[str],
                       stretch: bool = False,
                       widths: Optional[dict[str, int]] = None) -> None:
    """按表头重建 Treeview 的列。"""
    ids = [f"c{i}" for i in range(len(headers))]
    tv.delete(*tv.get_children())
    tv["columns"] = ids
    widths = widths or {}
    for i, header in enumerate(headers):
        tv.heading(ids[i], text=header)
        width = widths.get(header)
        if width is None:
            width = max(68, min(118, 9 * len(header) + 26))
        tv.column(ids[i], width=width, minwidth=50, anchor="w", stretch=stretch)


def fill_tree(tv: ttk.Treeview, headers: list[str], rows: list,
              stretch: bool = False,
              widths: Optional[dict[str, int]] = None) -> None:
    """重建列并填充数据；rows 的元素可以是 dict 或 list/tuple。"""
    setup_tree_columns(tv, headers, stretch=stretch, widths=widths)
    for row in rows:
        if isinstance(row, dict):
            values = [row.get(header, "") for header in headers]
        else:
            values = list(row) + [""] * (len(headers) - len(row))
            values = values[:len(headers)]
        tv.insert("", "end", values=values)


def run_in_background(widget: tk.Misc,
                      work: Callable[[Callable[[str, object], None]], object],
                      *,
                      on_done: Callable[[object], None],
                      on_error: Callable[[str], None],
                      on_message: Optional[Callable[[str, object], None]] = None,
                      interval_ms: int = 90) -> None:
    """
    在后台线程执行 ``work(emit)``，通过队列把结果送回 Tk 主线程。

    ``work`` 里可以调用 ``emit("progress", (done, total))`` 等消息。
    返回值和异常分别交给 ``on_done`` / ``on_error``。
    """
    messages: queue.Queue = queue.Queue()

    def emit(kind: str, payload: object) -> None:
        messages.put((kind, payload))

    def target() -> None:
        try:
            messages.put(("done", work(emit)))
        except Exception:
            messages.put(("error", traceback.format_exc()))

    threading.Thread(target=target, daemon=True).start()

    def poll() -> None:
        try:
            if not widget.winfo_exists():
                return
        except tk.TclError:
            return

        finished = False
        try:
            while True:
                kind, payload = messages.get_nowait()
                if kind == "done":
                    finished = True
                    on_done(payload)
                    break
                if kind == "error":
                    finished = True
                    on_error(str(payload))
                    break
                if on_message is not None:
                    on_message(kind, payload)
        except queue.Empty:
            pass

        if not finished:
            widget.after(interval_ms, poll)

    widget.after(interval_ms, poll)
