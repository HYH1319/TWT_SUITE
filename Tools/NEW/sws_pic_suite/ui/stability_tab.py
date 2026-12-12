# -*- coding: utf-8 -*-
"""快速稳定性分析模块：反复输入新的 S 参数 / TWT 结果，依次记为参数组合1、2、3…

界面要点：

- 一组输入：S11、S22、TWT 结果 CSV、Pin（W）、恒定损耗 Loss（dB）；
- 点一次“计算并添加”，结果记为下一个参数组合（1、2、3…），颜色依次区分；
- 两条曲线同时画在一张图上：Gain 实线、Gain_Capacity 虚线，容量含恒定损耗；
- Gain 超过 Gain_Capacity 的相交区域用浅色阴影标出，并统计交点数量与面积；
- 已计算的组合列成表格，可选中删除或全部清除；支持导出对比 CSV / PNG。
"""

from __future__ import annotations

import math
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

from ..core.stability import (
    COMBO_COLORS,
    StabilityResult,
    analyze_combo,
    export_analysis_csv,
    format_comparison,
    format_stability_summary,
)
from ..core.stability_plot import draw_stability_axes
from .framework import WorkbenchTab
from .widgets import run_in_background, set_readonly_text, setup_tree_columns

_DEFAULT_DIR = (
    r"G:\Simulation-Modeling\Optimized_Result\Optimzied_Result_of_TWT"
    r"\太赫兹行波管高频系统\慢波系统\CicularTWT_HF\FWWG"
    r"\FWWG_for_WBAND_CicularTWT\NEWSSESAN-CUT-3850WC10G-35dB"
    r"\Cold-Result-TRY"
)
_DEFAULT_S11 = os.path.join(_DEFAULT_DIR, "Trans-S11.txt")
_DEFAULT_S22 = os.path.join(_DEFAULT_DIR, "Trans-S22.txt")
_DEFAULT_TWT = r"E:\Documents\Coding\Python_WORK_UDF\TWT_Results_PIN=1e-4.csv"

_FILE_TYPES = [
    ("S 参数 / 文本", "*.txt *.csv *.s2p *.s1p"),
    ("CSV 文件", "*.csv"),
    ("所有文件", "*.*"),
]

TABLE_HEADERS = ["组合", "Pin(W)", "Loss(dB)", "平滑(GHz)", "风险", "交点",
                 "相交区域", "面积(dB·GHz)", "曲线"]
TABLE_WIDTHS = {
    "组合": 52, "Pin(W)": 74, "Loss(dB)": 72, "平滑(GHz)": 86, "风险": 60,
    "交点": 54, "相交区域": 84, "面积(dB·GHz)": 112, "曲线": 150,
}


def _draw_stability_canvas(canvas: tk.Canvas,
                           results: list[StabilityResult],
                           show_risk: bool = True,
                           show_smooth: bool = True) -> None:
    """没有 matplotlib 时的 Canvas 自绘曲线（最低可用版本）。"""
    canvas.delete("all")
    width = canvas.winfo_width()
    height = canvas.winfo_height()
    if width < 100 or height < 100:
        return
    if not results:
        canvas.create_text(
            width / 2, height / 2,
            text="点击“计算并添加”后在此显示 Gain / Gain_Capacity 曲线",
            fill="#666", font=("Microsoft YaHei UI", 10))
        return

    left, right, top, bottom = 64, width - 22, 30, height - 46
    x_values = [f for result in results for f in result.freqs_ghz]
    y_values = [v for result in results for analysis in result.series
                for v in (analysis.gain_db
                          + (analysis.capacity_db if show_smooth
                             else analysis.capacity_raw_db)
                          + analysis.capacity_raw_db)]
    if not x_values or not y_values:
        return
    x_min, x_max = min(x_values), max(x_values)
    y_min, y_max = min(y_values), max(y_values)
    if x_max - x_min <= 0:
        x_max = x_min + 1.0
    if y_max - y_min <= 0:
        y_max = y_min + 1.0

    def px(freq: float) -> float:
        return left + (freq - x_min) / (x_max - x_min) * (right - left)

    def py(value: float) -> float:
        return bottom - (value - y_min) / (y_max - y_min) * (bottom - top)

    canvas.create_line(left, top, left, bottom, width=1)
    canvas.create_line(left, bottom, right, bottom, width=1)
    for value, anchor in ((y_min, "e"), (y_max, "e")):
        canvas.create_text(left - 6, py(value), text=f"{value:.1f}",
                           anchor=anchor, font=("Arial", 8))
    for value, anchor in ((x_min, "n"), (x_max, "n")):
        canvas.create_text(px(value), bottom + 6, text=f"{value:.1f} GHz",
                           anchor=anchor, font=("Arial", 8))
    canvas.create_text((left + right) / 2, bottom + 26,
                       text="Frequency (GHz)", font=("Arial", 8))
    canvas.create_text(left - 46, top, text="dB", anchor="nw",
                       font=("Arial", 8))

    legend_y = top + 4
    for result in results:
        color = result.color or COMBO_COLORS[
            result.combo_index % len(COMBO_COLORS)]
        if show_risk:
            for analysis in result.series:
                for start, end in analysis.risk_bands:
                    canvas.create_rectangle(
                        px(start), top, px(end), bottom,
                        fill=color, outline="", stipple="gray12")
        for analysis in result.series:
            gain_points = []
            smooth_points = []
            raw_points = []
            for i, freq in enumerate(analysis.freqs_ghz):
                gain_points.extend((px(freq), py(analysis.gain_db[i])))
                smooth_points.extend((px(freq), py(analysis.capacity_db[i])))
                if i < len(analysis.capacity_raw_db):
                    raw_points.extend(
                        (px(freq), py(analysis.capacity_raw_db[i])))
            if len(raw_points) >= 4:
                canvas.create_line(*raw_points, fill=color, dash=(2, 3),
                                   width=1)
            if show_smooth and len(smooth_points) >= 4:
                canvas.create_line(*smooth_points, fill=color,
                                   dash=(6, 2, 2, 2), width=2)
            canvas.create_line(*gain_points, fill=color, width=2)
            for crossing in analysis.crossings:
                canvas.create_line(
                    px(crossing.freq_ghz) - 3, py(crossing.gain_db) - 3,
                    px(crossing.freq_ghz) + 3, py(crossing.gain_db) + 3,
                    fill=color)
                canvas.create_line(
                    px(crossing.freq_ghz) - 3, py(crossing.gain_db) + 3,
                    px(crossing.freq_ghz) + 3, py(crossing.gain_db) - 3,
                    fill=color)
        legend = f"组合{result.combo_index}: Gain(实线) / 平滑容量(点划线)"
        if result.loss_db:
            legend += f", Loss {result.loss_db:g} dB"
        canvas.create_line(left + 6, legend_y + 4, left + 34, legend_y + 4,
                           fill=color, width=2)
        canvas.create_text(left + 40, legend_y + 4, text=legend,
                           anchor="w", font=("Microsoft YaHei UI", 8))
        legend_y += 16
    canvas.create_text(left + 6, legend_y + 2,
                       text="细虚线 = 原始 Gain_Capacity（S 参数抖动）",
                       anchor="w", font=("Microsoft YaHei UI", 8), fill="#666")


class StabilityTab(WorkbenchTab):
    """快速稳定性分析（Gain vs Gain_Capacity，多组数据依次叠加）。"""

    tab_key = "stability"
    tab_title = "快速稳定性分析"

    def __init__(self, master, shell):
        super().__init__(master, shell)
        self.results: dict[int, StabilityResult] = {}
        self._next_index = 1
        self._busy = False
        self._entries: list[ttk.Entry] = []

        self.var_s11 = tk.StringVar()
        self.var_s22 = tk.StringVar()
        self.var_twt = tk.StringVar()
        self.var_pin = tk.StringVar(value="1e-4")
        self.var_loss = tk.StringVar(value="0")
        self.var_smooth = tk.StringVar(value="1.0")
        self.var_add_title = tk.StringVar()
        self.var_status = tk.StringVar(
            value="选好三份文件、填 Pin / Loss / 平滑窗口，点“计算并添加”。")
        self.var_show_risk = tk.BooleanVar(value=True)
        self.var_show_smooth = tk.BooleanVar(value=True)
        self.var_formula = tk.StringVar(
            value="Gain_Capacity = |S11| + |S22| + |Loss|（原始，虚线）→ "
                  "平滑后得到虚 Gain_Capacity（点划线，风险判定依据）    "
                  "Gain = 10·log10(Pout / Pin)（实线）")

        self._build_ui()
        self._prefill_defaults()
        self._update_add_title()

    # ---------------- 界面 ----------------
    def _build_ui(self) -> None:
        self.columnconfigure(0, weight=1)
        self.rowconfigure(4, weight=1)

        inputs = ttk.LabelFrame(
            self, text="输入一组新数据（计算后自动记为下一个参数组合）",
            padding=8)
        inputs.grid(row=0, column=0, sticky="ew")
        inputs.columnconfigure(1, weight=1, uniform="in")
        inputs.columnconfigure(4, weight=1, uniform="in")

        self.lbl_add = ttk.Label(
            inputs, textvariable=self.var_add_title,
            font=("Microsoft YaHei UI", 9, "bold"))
        self.lbl_add.grid(row=0, column=0, columnspan=6, sticky="w",
                          pady=(0, 4))

        self._add_file_row(inputs, row=1, label="S11 文件:", var=self.var_s11,
                           col=0)
        self._add_file_row(inputs, row=1, label="S22 文件:", var=self.var_s22,
                           col=3)
        ttk.Label(inputs, text="TWT 结果 CSV:").grid(
            row=2, column=0, sticky="w", pady=1)
        entry = ttk.Entry(inputs, textvariable=self.var_twt)
        entry.grid(row=2, column=1, columnspan=4, sticky="ew", padx=5, pady=1)
        self._entries.append(entry)
        ttk.Button(inputs, text="浏览...", width=7,
                   command=lambda: self._browse_file(self.var_twt)).grid(
            row=2, column=5, pady=1)

        ttk.Label(inputs, text="Pin (W):").grid(
            row=3, column=0, sticky="w", pady=(4, 1))
        ttk.Entry(inputs, textvariable=self.var_pin, width=10).grid(
            row=3, column=1, sticky="w", padx=5, pady=(4, 1))
        ttk.Label(inputs, text="W", foreground="#777").grid(
            row=3, column=2, sticky="w")

        ttk.Label(inputs, text="Loss (dB):").grid(
            row=3, column=3, sticky="w", pady=(4, 1))
        ttk.Entry(inputs, textvariable=self.var_loss, width=10).grid(
            row=3, column=4, sticky="w", padx=5, pady=(4, 1))
        ttk.Label(inputs, text="dB（计入容量）",
                  foreground="#777").grid(row=3, column=5, sticky="w")

        ttk.Label(inputs, text="平滑窗口 (GHz):").grid(
            row=4, column=0, sticky="w", pady=(2, 1))
        ttk.Entry(inputs, textvariable=self.var_smooth, width=10).grid(
            row=4, column=1, sticky="w", padx=5, pady=(2, 1))
        ttk.Label(inputs, text="GHz（0 = 不光滑；默认 1 GHz）",
                  foreground="#777").grid(
            row=4, column=2, columnspan=4, sticky="w")

        self.btn_add = ttk.Button(inputs, text="计算并添加",
                                  command=self._run)
        self.btn_add.grid(row=5, column=0, columnspan=2, sticky="w",
                          pady=(6, 0))
        ttk.Label(inputs, textvariable=self.var_status,
                  foreground="#333").grid(
            row=5, column=2, columnspan=4, sticky="w", padx=6, pady=(6, 0))

        list_frame = ttk.LabelFrame(
            self, text="已计算的参数组合（颜色与图中曲线一致；选中可删除）",
            padding=4)
        list_frame.grid(row=1, column=0, sticky="ew", pady=(6, 0))
        list_frame.columnconfigure(0, weight=1)
        self.tree = ttk.Treeview(list_frame, show="headings", height=4,
                                 selectmode="browse")
        setup_tree_columns(self.tree, TABLE_HEADERS, stretch=True,
                           widths=TABLE_WIDTHS)
        tree_sb = ttk.Scrollbar(list_frame, orient="vertical",
                                command=self.tree.yview)
        self.tree.configure(yscrollcommand=tree_sb.set)
        self.tree.grid(row=0, column=0, sticky="nsew")
        tree_sb.grid(row=0, column=1, sticky="ns")

        ttk.Label(self, textvariable=self.var_formula, foreground="#555").grid(
            row=2, column=0, sticky="w", padx=2, pady=(4, 2))

        bar = ttk.Frame(self)
        bar.grid(row=3, column=0, sticky="ew", pady=(2, 0))
        self.btn_delete = ttk.Button(bar, text="删除选中组合",
                                     command=self._delete_selected)
        self.btn_delete.pack(side="left")
        self.btn_clear = ttk.Button(bar, text="清除全部",
                                    command=self._clear_all)
        self.btn_clear.pack(side="left", padx=6)
        ttk.Checkbutton(bar, text="显示风险区间",
                        variable=self.var_show_risk,
                        command=self._refresh_view).pack(side="left", padx=6)
        ttk.Checkbutton(bar, text="显示平滑容量",
                        variable=self.var_show_smooth,
                        command=self._refresh_view).pack(side="left", padx=(0, 6))
        ttk.Button(bar, text="导出对比 CSV",
                   command=self._export_csv).pack(side="left", padx=6)
        if HAS_MPL:
            ttk.Button(bar, text="保存图像 PNG",
                       command=self._save_png).pack(side="left")

        paned = ttk.PanedWindow(self, orient="horizontal")
        paned.grid(row=4, column=0, sticky="nsew", pady=(6, 0))

        plot_frame = ttk.LabelFrame(paned, text="Gain 与 Gain_Capacity",
                                    padding=4)
        paned.add(plot_frame, weight=4)

        if HAS_MPL:
            self.fig = Figure(figsize=(7.2, 4.4), dpi=100)
            self.ax = self.fig.add_subplot(111)
            self.canvas = FigureCanvasTkAgg(self.fig, master=plot_frame)
            self.canvas.get_tk_widget().pack(fill="both", expand=True)
        else:
            self.fig = None
            self.ax = None
            self.canvas = tk.Canvas(plot_frame, bg="white", width=640,
                                    height=420)
            self.canvas.pack(fill="both", expand=True)
            self.canvas.bind("<Configure>", self._on_canvas_resize)

        summary_frame = ttk.LabelFrame(paned, text="分析结果", padding=4)
        paned.add(summary_frame, weight=2)
        self.txt = tk.Text(summary_frame, width=52, wrap="word",
                           font=("Consolas", 9))
        scroll = ttk.Scrollbar(summary_frame, command=self.txt.yview)
        self.txt.configure(yscrollcommand=scroll.set)
        self.txt.pack(side="left", fill="both", expand=True)
        scroll.pack(side="right", fill="y")

        self._refresh_view()

    def _add_file_row(self, parent: ttk.Frame, row: int, label: str,
                      var: tk.StringVar, col: int) -> None:
        ttk.Label(parent, text=label).grid(row=row, column=col, sticky="w",
                                           pady=1)
        entry = ttk.Entry(parent, textvariable=var)
        entry.grid(row=row, column=col + 1, sticky="ew", padx=5, pady=1)
        self._entries.append(entry)
        ttk.Button(parent, text="浏览...", width=7,
                   command=lambda: self._browse_file(var)).grid(
            row=row, column=col + 2, pady=1)

    # ---------------- 文件 / 默认值 ----------------
    def _prefill_defaults(self) -> None:
        if os.path.isfile(_DEFAULT_S11):
            self.var_s11.set(_DEFAULT_S11)
        if os.path.isfile(_DEFAULT_S22):
            self.var_s22.set(_DEFAULT_S22)
        if os.path.isfile(_DEFAULT_TWT):
            self.var_twt.set(_DEFAULT_TWT)
        self._scroll_entries()

    def _scroll_entries(self) -> None:
        """长路径时把输入框滚到右边，先看到文件名。"""
        def scroll() -> None:
            for entry in self._entries:
                entry.xview_moveto(1.0)
        self.after_idle(scroll)
        self.after(80, scroll)

    def _browse_file(self, var: tk.StringVar) -> None:
        current = var.get().strip()
        initial = os.getcwd()
        if current:
            candidate = os.path.dirname(current)
            if os.path.isdir(candidate):
                initial = candidate
        path = filedialog.askopenfilename(
            title="选择数据文件", initialdir=initial, filetypes=_FILE_TYPES)
        if path:
            var.set(path)
            self._scroll_entries()

    # ---------------- 计算 ----------------
    def _update_add_title(self) -> None:
        index = self._next_index
        color = COMBO_COLORS[(index - 1) % len(COMBO_COLORS)]
        self.var_add_title.set(f"●  本次计算将记为：参数组合 {index}")
        self.lbl_add.configure(foreground=color)
        self.btn_add.configure(text=f"计算并添加为参数组合 {index}")

    def _collect(self) -> tuple[str, str, str, float, float, float]:
        s11 = self.var_s11.get().strip()
        s22 = self.var_s22.get().strip()
        twt = self.var_twt.get().strip()
        if not (s11 and s22 and twt):
            raise ValueError("请选择 S11、S22、TWT 结果三个文件。")
        for label, path in (("S11", s11), ("S22", s22), ("TWT 结果", twt)):
            if not os.path.isfile(path):
                raise ValueError(f"{label} 文件不存在：\n{path}")
        try:
            pin = float(self.var_pin.get().strip())
        except ValueError:
            raise ValueError("Pin 必须是数字（单位 W，例如 1e-4）。")
        if pin <= 0:
            raise ValueError("Pin 必须大于 0。")
        try:
            loss = float(self.var_loss.get().strip())
        except ValueError:
            raise ValueError("Loss 必须是数字（单位 dB，例如 0 或 0.5）。")
        if not math.isfinite(loss):
            raise ValueError("Loss 必须是有限数字。")
        if loss < 0:
            raise ValueError("Loss 不能为负数（恒定损耗按正值计入容量）。")
        try:
            smooth = float(self.var_smooth.get().strip())
        except ValueError:
            raise ValueError("平滑窗口必须是数字（单位 GHz，例如 1，0 = 不光滑）。")
        if not math.isfinite(smooth) or smooth < 0:
            raise ValueError("平滑窗口必须是大于等于 0 的有限数字（GHz）。")
        return s11, s22, twt, pin, loss, smooth

    def _set_busy(self, busy: bool) -> None:
        self._busy = busy
        state = "disabled" if busy else "normal"
        self.btn_add.configure(state=state)
        self.btn_delete.configure(state=state)
        self.btn_clear.configure(state=state)

    def _run(self) -> None:
        if self._busy:
            return
        try:
            s11, s22, twt, pin, loss, smooth = self._collect()
        except ValueError as exc:
            messagebox.showwarning("参数不完整", str(exc))
            return

        index = self._next_index
        color = COMBO_COLORS[(index - 1) % len(COMBO_COLORS)]
        self._set_busy(True)
        self.var_status.set(f"参数组合{index}：正在读取并计算...")
        self.shell.set_status(f"稳定性：参数组合{index} 计算中...")

        def work(_emit):
            return analyze_combo(
                label=os.path.basename(twt),
                s11_path=s11, s22_path=s22, twt_path=twt,
                pin_w=pin, loss_db=loss,
                combo_index=index, color=color,
                smooth_window_ghz=smooth,
            )

        run_in_background(
            self, work,
            on_done=lambda result: self._on_done(index, result),
            on_error=self._on_error,
            interval_ms=80,
        )

    def _on_done(self, index: int, result: StabilityResult) -> None:
        self._set_busy(False)
        self.results[index] = result
        color = result.color or COMBO_COLORS[
            (index - 1) % len(COMBO_COLORS)]
        tag = f"combo{index}"
        self.tree.tag_configure(tag, foreground=color)
        self.tree.insert(
            "", "end", iid=str(index), tags=(tag,),
            values=(
                index,
                f"{result.pin_w:g}",
                f"{result.loss_db:g}",
                f"{result.smooth_window_ghz:g}",
                result.risk_level,
                result.n_crossings,
                result.n_risk_bands,
                f"{result.risk_area:.3f}",
                "; ".join(analysis.name for analysis in result.series),
            ))
        self.tree.selection_set(str(index))
        self.tree.see(str(index))

        self._next_index = max(self.results) + 1
        self._update_add_title()
        self._refresh_view()

        summary = (f"参数组合{index} 已添加：{result.risk_level}风险，"
                   f"相交 {result.n_crossings} 处，"
                   f"面积 {result.risk_area:.3f} dB·GHz")
        self.var_status.set(summary)
        self.shell.set_status("稳定性：" + summary)

    def _on_error(self, text: str) -> None:
        self._set_busy(False)
        self.var_status.set("计算失败。")
        self.shell.set_status("稳定性：计算失败")
        messagebox.showerror("计算失败", text.strip().splitlines()[-1])

    def _delete_selected(self) -> None:
        if self._busy:
            return
        selection = self.tree.selection()
        if not selection:
            messagebox.showwarning("提示", "请先在列表中选择一个参数组合。")
            return
        for iid in selection:
            try:
                index = int(iid)
            except ValueError:
                continue
            self.results.pop(index, None)
            self.tree.delete(iid)
        self._next_index = (max(self.results) + 1) if self.results else 1
        self._update_add_title()
        self._refresh_view()

    def _clear_all(self) -> None:
        if self._busy:
            return
        self.results.clear()
        self.tree.delete(*self.tree.get_children())
        self._next_index = 1
        self._update_add_title()
        self._refresh_view()

    # ---------------- 刷新显示 ----------------
    def _ordered_results(self) -> list[StabilityResult]:
        return [self.results[i] for i in sorted(self.results)]

    def _refresh_view(self) -> None:
        results = self._ordered_results()
        if HAS_MPL and self.fig is not None:
            draw_stability_axes(
                self.ax, results,
                show_risk=bool(self.var_show_risk.get()),
                show_smooth=bool(self.var_show_smooth.get()))
            self.canvas.draw_idle()
        else:
            self._draw_fallback()

        if not results:
            text = ("尚未计算。\n\n使用步骤：\n"
                    "1. 选择 S11 / S22 两个 S 参数文件；\n"
                    "2. 选择 TWT 结果 CSV（频率 + 输出功率）；\n"
                    "3. 填写 Pin（默认 1e-4 W）、恒定损耗 Loss（默认 0 dB）\n"
                    "   和平滑窗口（默认 1 GHz，0 = 不光滑）；\n"
                    "4. 点“计算并添加”，结果记为参数组合1；\n"
                    "5. 换一组文件再点一次，记为参数组合2、3…，"
                    "不同组合用不同颜色画在同一张图上。\n\n"
                    "风险按平滑后的虚 Gain_Capacity 判定：\n"
                    "只有与 Gain 有较大面积 / 较宽频段重叠时才算高风险。")
        else:
            text = "\n\n".join(format_stability_summary(r) for r in results)
            text += format_comparison(results)
        set_readonly_text(self.txt, text)

        if results:
            worst = max(results, key=lambda r: (r.risk_area, r.n_risk_bands))
            self.var_status.set(
                f"已计算 {len(results)} 组；参数组合{worst.combo_index} "
                f"风险最高（{worst.risk_level}，{worst.risk_area:.2f} dB·GHz）。")
        else:
            self.var_status.set("尚未计算。")

    def _on_canvas_resize(self, _event=None) -> None:
        self._draw_fallback()

    def _draw_fallback(self) -> None:
        if HAS_MPL:
            return
        _draw_stability_canvas(self.canvas, self._ordered_results(),
                               bool(self.var_show_risk.get()),
                               bool(self.var_show_smooth.get()))

    # ---------------- 导出 ----------------
    def _export_csv(self) -> None:
        results = self._ordered_results()
        if not results:
            messagebox.showwarning("提示", "请先计算至少一个参数组合。")
            return
        default = filedialog.asksaveasfilename(
            title="导出稳定性对比数据", defaultextension=".csv",
            initialfile="stability_gain_vs_capacity.csv",
            filetypes=[("CSV 文件", "*.csv")])
        if not default:
            return
        try:
            rows = export_analysis_csv(results, default)
            messagebox.showinfo("完成", f"已导出 {rows} 行数据：\n{default}")
            self.var_status.set(f"已导出 {rows} 行 -> {default}")
        except Exception as exc:
            messagebox.showerror("导出失败", str(exc))

    def _save_png(self) -> None:
        if not HAS_MPL or self.fig is None:
            messagebox.showwarning("提示", "当前环境没有 matplotlib，无法保存图像。")
            return
        if not self.results:
            messagebox.showwarning("提示", "请先计算至少一个参数组合。")
            return
        default = filedialog.asksaveasfilename(
            title="保存图像", defaultextension=".png",
            initialfile="stability_gain_vs_capacity.png",
            filetypes=[("PNG 图像", "*.png")])
        if not default:
            return
        try:
            self.fig.savefig(default, dpi=160)
            messagebox.showinfo("完成", f"图像已保存：\n{default}")
            self.var_status.set(f"图像已保存 -> {default}")
        except Exception as exc:
            messagebox.showerror("保存失败", str(exc))

    def on_activate(self) -> None:
        self.shell.set_status(
            "快速稳定性分析：Gain = 10log10(Pout/Pin)，"
            "Gain_Capacity 平滑后（虚容量）用于风险判定")
