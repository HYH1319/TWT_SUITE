# -*- coding: utf-8 -*-
"""PIC 能量分布模块：区间筛选、直方图、统计与导出。"""

from __future__ import annotations

import os
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

try:
    import matplotlib
    matplotlib.use("TkAgg")
    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
    from matplotlib.figure import Figure
    HAS_MPL = True
except Exception:  # pragma: no cover - 取决于运行环境
    HAS_MPL = False

from ..core.pic import (
    build_histogram,
    export_energy_csv,
    export_histogram_csv,
    load_energies,
    make_summary,
)
from .framework import WorkbenchTab
from .widgets import run_in_background, set_readonly_text


def _draw_histogram_canvas(canvas: tk.Canvas, edges: list[float],
                           counts: list[int], title: str) -> None:
    """没有 matplotlib 时的 Canvas 自绘直方图。"""
    canvas.delete("all")
    width = canvas.winfo_width()
    height = canvas.winfo_height()
    if width < 80 or height < 80 or not counts:
        return
    left, right = 70, width - 25
    top, bottom = 42, height - 48
    peak = max(counts) or 1

    canvas.create_line(left, bottom, right, bottom, width=2)
    canvas.create_line(left, top, left, bottom, width=2)
    canvas.create_text(right + 4, bottom + 8, text="Energy (keV)",
                       anchor="w", font=("Arial", 9))
    canvas.create_text(left - 8, top, text="Count", anchor="e", font=("Arial", 9))
    canvas.create_text((left + right) / 2, 16, text=title,
                       anchor="center", font=("Arial", 10, "bold"))

    nbins = len(counts)
    bar_width = (right - left) / nbins
    for b in range(nbins):
        x0 = left + b * bar_width
        x1 = left + (b + 1) * bar_width
        bar_height = (counts[b] / peak) * (bottom - top)
        canvas.create_rectangle(x0, bottom - bar_height, x1, bottom,
                                fill="#4c72b0", outline="")
    canvas.create_text(left, bottom + 6, text=f"{edges[0]:.2f}",
                       anchor="n", font=("Arial", 8))
    canvas.create_text((left + right) / 2, bottom + 6, text=f"{edges[nbins // 2]:.2f}",
                       anchor="n", font=("Arial", 8))
    canvas.create_text(right, bottom + 6, text=f"{edges[-1]:.2f}",
                       anchor="n", font=("Arial", 8))
    canvas.create_text(left - 6, bottom, text="0", anchor="e", font=("Arial", 8))
    canvas.create_text(left - 6, top, text=f"{peak}", anchor="e", font=("Arial", 8))


class PicTab(WorkbenchTab):
    """PIC Frame 能量分布（含原 GUI 与命令行脚本的统计/导出能力）。"""

    tab_key = "pic"
    tab_title = "PIC 能量分布"

    def __init__(self, master, shell):
        super().__init__(master, shell)
        self.energies: list[float] | None = None
        self.edges: list[float] | None = None
        self.counts: list[int] | None = None
        self.last_lo: float | None = None
        self.last_hi: float | None = None
        self._pending_draw = None
        self._busy = False

        self.var_file = tk.StringVar()
        self.var_lo = tk.StringVar(value="92.2")
        self.var_hi = tk.StringVar(value="94.0")
        self.var_nbins = tk.StringVar(value="30")
        self.var_skip = tk.StringVar(value="3")
        self.var_status = tk.StringVar(value="就绪。")

        self._build_ui()

    def _build_ui(self) -> None:
        self.columnconfigure(0, weight=1)
        self.rowconfigure(2, weight=1)

        files = ttk.LabelFrame(self, text="PIC Frame 数据文件", padding=8)
        files.grid(row=0, column=0, sticky="ew", pady=(0, 6))
        files.columnconfigure(1, weight=1)
        ttk.Label(files, text="数据文件:").grid(row=0, column=0, sticky="w")
        ttk.Entry(files, textvariable=self.var_file).grid(row=0, column=1, sticky="ew", padx=6)
        ttk.Button(files, text="浏览...", width=8, command=self._browse).grid(row=0, column=2)

        params = ttk.Frame(self)
        params.grid(row=1, column=0, sticky="ew", pady=(0, 6))
        ttk.Label(params, text="位置区间 (mm):").pack(side="left")
        ttk.Entry(params, textvariable=self.var_lo, width=10).pack(side="left", padx=(4, 2))
        ttk.Label(params, text="~").pack(side="left")
        ttk.Entry(params, textvariable=self.var_hi, width=10).pack(side="left", padx=(2, 14))
        ttk.Label(params, text="直方图区间数:").pack(side="left")
        ttk.Spinbox(params, from_=5, to=500, textvariable=self.var_nbins,
                    width=6).pack(side="left", padx=(4, 14))
        ttk.Label(params, text="跳过头部行数:").pack(side="left")
        ttk.Spinbox(params, from_=0, to=1000, textvariable=self.var_skip,
                    width=6).pack(side="left", padx=(4, 14))
        self.btn_run = ttk.Button(params, text="开始计算", command=self._start)
        self.btn_run.pack(side="left")

        paned = ttk.PanedWindow(self, orient="horizontal")
        paned.grid(row=2, column=0, sticky="nsew")

        plot_frame = ttk.LabelFrame(paned, text="能量分布直方图", padding=4)
        paned.add(plot_frame, weight=3)

        if HAS_MPL:
            self.fig = Figure(figsize=(6.2, 4.6), dpi=100)
            self.ax = self.fig.add_subplot(111)
            self.ax.text(0.5, 0.5, "Select a file and click Start",
                         ha="center", va="center", transform=self.ax.transAxes,
                         fontsize=11, color="#666")
            self.ax.set_xticks([])
            self.ax.set_yticks([])
            self.canvas = FigureCanvasTkAgg(self.fig, master=plot_frame)
            self.canvas.get_tk_widget().pack(fill="both", expand=True)
            self.canvas.draw()
        else:
            self.canvas = tk.Canvas(plot_frame, bg="white", width=580, height=420)
            self.canvas.pack(fill="both", expand=True)
            self.canvas.bind("<Configure>", self._on_canvas_resize)

        stats_frame = ttk.LabelFrame(paned, text="统计结果", padding=4)
        paned.add(stats_frame, weight=2)
        self.txt = tk.Text(stats_frame, width=44, font=("Consolas", 9), wrap="none")
        stats_sb = ttk.Scrollbar(stats_frame, command=self.txt.yview)
        self.txt.configure(yscrollcommand=stats_sb.set)
        self.txt.pack(side="left", fill="both", expand=True)
        stats_sb.pack(side="right", fill="y")
        set_readonly_text(self.txt, "运行后在此显示统计结果。")

        bottom = ttk.Frame(self)
        bottom.grid(row=3, column=0, sticky="ew", pady=(6, 0))
        ttk.Button(bottom, text="导出粒子能量 CSV",
                   command=self._export_csv).pack(side="left")
        ttk.Button(bottom, text="导出直方图 CSV",
                   command=self._export_hist_csv).pack(side="left", padx=8)
        if HAS_MPL:
            ttk.Button(bottom, text="保存图像 PNG",
                       command=self._save_png).pack(side="left")
        ttk.Label(bottom, textvariable=self.var_status).pack(side="right")

    def _browse(self) -> None:
        current = self.var_file.get().strip()
        initial = (os.path.dirname(current)
                   if current and os.path.isdir(os.path.dirname(current)) else os.getcwd())
        path = filedialog.askopenfilename(
            title="选择 PIC Frame 数据文件", initialdir=initial,
            filetypes=[("文本文件", "*.txt"), ("CSV 文件", "*.csv"), ("所有文件", "*.*")])
        if path:
            self.var_file.set(path)

    def _start(self) -> None:
        if self._busy:
            return
        path = self.var_file.get().strip()
        if not path:
            messagebox.showwarning("提示", "请先选择数据文件。")
            return
        if not os.path.isfile(path):
            messagebox.showerror("错误", f"文件不存在：\n{path}")
            return
        try:
            lo = float(self.var_lo.get())
            hi = float(self.var_hi.get())
            nbins = int(self.var_nbins.get())
            skip = int(self.var_skip.get())
        except ValueError:
            messagebox.showerror("错误", "区间、直方图区间数、跳过行数必须为数字。")
            return
        if lo > hi:
            lo, hi = hi, lo
        if nbins < 1:
            messagebox.showerror("错误", "直方图区间数必须大于 0。")
            return

        self._busy = True
        self.btn_run.configure(state="disabled")
        self.var_status.set("正在读取并统计...")
        self.shell.set_status("PIC：正在读取并统计...")

        def work(_emit):
            return (load_energies(path, lo, hi, skip), lo, hi, nbins)

        run_in_background(
            self, work,
            on_done=lambda payload: self._apply(*payload),
            on_error=self._on_pic_error,
            interval_ms=80,
        )

    def _on_pic_error(self, text: str) -> None:
        self._busy = False
        self.btn_run.configure(state="normal")
        self.var_status.set("读取失败。")
        self.shell.set_status("PIC：读取失败")
        messagebox.showerror("读取失败", text.strip().splitlines()[-1])

    def _apply(self, energies: list[float], lo: float, hi: float, nbins: int) -> None:
        self._busy = False
        self.btn_run.configure(state="normal")
        self.energies = energies
        self.last_lo, self.last_hi = lo, hi
        set_readonly_text(self.txt, make_summary(energies, lo, hi))

        if not energies:
            self.edges, self.counts = None, None
            self._pending_draw = None
            if HAS_MPL:
                self.ax.clear()
                self.ax.set_title("无粒子")
                self.ax.set_xticks([])
                self.ax.set_yticks([])
                self.canvas.draw()
            else:
                self.canvas.delete("all")
            self.var_status.set("区间内无粒子。")
            self.shell.set_status("PIC：区间内无粒子")
            return

        edges, counts = build_histogram(energies, nbins)
        self.edges, self.counts = edges, counts
        title = f"Electron energy distribution  ({lo:g}–{hi:g} mm,  N={len(energies)})"
        if HAS_MPL:
            self.ax.clear()
            centers = [(edges[i] + edges[i + 1]) / 2 for i in range(len(counts))]
            widths = [edges[i + 1] - edges[i] for i in range(len(counts))]
            self.ax.bar(centers, counts, width=widths, align="center",
                        color="#4c72b0", edgecolor="white")
            self.ax.set_xlabel("Energy (keV)")
            self.ax.set_ylabel("Count")
            self.ax.set_title(title)
            self.ax.grid(axis="y", alpha=0.25)
            self.fig.tight_layout()
            self.canvas.draw()
        else:
            self._pending_draw = (edges, counts, title)
            self._draw_canvas()

        summary = (f"完成：{len(energies)} 个粒子，能量 "
                   f"{min(energies) / 1000:.3f} ~ {max(energies) / 1000:.3f} keV。")
        self.var_status.set(summary)
        self.shell.set_status("PIC：" + summary)

    def _on_canvas_resize(self, _event=None) -> None:
        if self._pending_draw is not None:
            self._draw_canvas()

    def _draw_canvas(self) -> None:
        if self._pending_draw is None:
            return
        edges, counts, title = self._pending_draw
        _draw_histogram_canvas(self.canvas, edges, counts, title)

    def _export_csv(self) -> None:
        if not self.energies:
            messagebox.showwarning("提示", "请先运行计算。")
            return
        default = filedialog.asksaveasfilename(
            title="导出能量分布数据", defaultextension=".csv",
            initialfile=f"energy_distribution_{self.last_lo}_{self.last_hi}mm.csv",
            filetypes=[("CSV 文件", "*.csv")])
        if not default:
            return
        try:
            export_energy_csv(self.energies, default)
            self.var_status.set(f"已导出 {len(self.energies)} 个粒子 -> {default}")
            messagebox.showinfo("完成", f"已导出：\n{default}")
        except Exception as exc:
            messagebox.showerror("导出失败", str(exc))

    def _export_hist_csv(self) -> None:
        if not self.counts or not self.edges:
            messagebox.showwarning("提示", "请先运行计算。")
            return
        default = filedialog.asksaveasfilename(
            title="导出直方图数据", defaultextension=".csv",
            initialfile=f"energy_histogram_{self.last_lo}_{self.last_hi}mm.csv",
            filetypes=[("CSV 文件", "*.csv")])
        if not default:
            return
        try:
            export_histogram_csv(self.edges, self.counts, default)
            self.var_status.set(f"直方图数据已导出 -> {default}")
        except Exception as exc:
            messagebox.showerror("导出失败", str(exc))

    def _save_png(self) -> None:
        if not HAS_MPL or not self.energies:
            messagebox.showwarning("提示", "请先运行计算。")
            return
        default = filedialog.asksaveasfilename(
            title="保存图像", defaultextension=".png",
            initialfile=f"energy_hist_{self.last_lo}_{self.last_hi}mm.png",
            filetypes=[("PNG 图像", "*.png")])
        if not default:
            return
        try:
            self.fig.savefig(default, dpi=150)
            self.var_status.set(f"图像已保存 -> {default}")
        except Exception as exc:
            messagebox.showerror("保存失败", str(exc))
