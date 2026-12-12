# -*- coding: utf-8 -*-
"""SWS 色散表模块：三张 HFSS 导出表 → 每个参数组一张色散耦合表。

界面只保留必要交互：选三个文件、看自动识别的参数组、设频率间隔/输出目录/
文件名前缀，然后生成。列映射、参数组、缩放、表头全部自动处理。
"""

from __future__ import annotations

import os
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from ..core.columns import (
    analyze_freq_header,
    detect_by_keyword,
    detect_freq_column,
    detect_phi_column,
    parameter_columns,
)
from ..core.csv_table import read_headers, read_table
from ..core.sws import SwsConfig, SwsResult, build_sws
from .framework import WorkbenchTab
from .widgets import fill_tree, run_in_background


class SwsTab(WorkbenchTab):
    """三张 HFSS 导出表 → 每个参数组一张色散耦合表。"""

    tab_key = "sws"
    tab_title = "SWS 色散表 (MER)"

    INDEX_WIDTHS = {
        "编号": 46,
        "数据状态": 150,
        "文件": 460,
        "点数": 54,
        "频率范围(GHz)": 170,
    }

    def __init__(self, master, shell):
        super().__init__(master, shell)
        self._headers: dict[str, list[str]] = {}
        self._phi: dict[str, str] = {}
        self._zk_column = ""
        self._vpc_column = ""
        self._key_columns: list[tuple[str, bool]] = []
        self._file_entries: list[ttk.Entry] = []
        self._loaded_paths: tuple[str, ...] | None = None
        self._last_result: SwsResult | None = None
        self._busy = False

        self.var_freq_file = tk.StringVar()
        self.var_zk_file = tk.StringVar()
        self.var_vpc_file = tk.StringVar()
        self.var_freq_column = tk.StringVar()
        self.var_step = tk.StringVar(value="1.0")
        self.var_align_grid = tk.BooleanVar(value=True)
        self.var_out_dir = tk.StringVar(value=os.path.join(os.getcwd(), "unit_tables"))
        self.var_prefix = tk.StringVar(value="MER_with_interpolation_SESAN")
        self.var_status = tk.StringVar(value="选择三个 HFSS 导出文件后自动识别参数组。")
        self.var_param_summary = tk.StringVar(
            value="选择三个文件后自动识别")
        self.var_preview = tk.StringVar(value="预览：（尚未生成）")

        self._build_ui()

    # ---------------- 界面 ----------------
    def _build_ui(self) -> None:
        self.columnconfigure(0, weight=1)
        self.rowconfigure(3, weight=1)

        # ---- 输入文件 ----
        files = ttk.LabelFrame(self, text="输入三个 HFSS 导出 CSV", padding=8)
        files.grid(row=0, column=0, sticky="ew", pady=(0, 6))
        files.columnconfigure(1, weight=1)

        file_specs = [
            ("频率表:", self.var_freq_file),
            ("Zk 表:", self.var_zk_file),
            ("Vpc 表:", self.var_vpc_file),
        ]
        for row, (label, var) in enumerate(file_specs):
            ttk.Label(files, text=label).grid(row=row, column=0, sticky="w", pady=2)
            entry = ttk.Entry(files, textvariable=var)
            entry.grid(row=row, column=1, sticky="ew", padx=6, pady=2)
            entry.bind("<Return>", lambda _e: self._reload_headers())
            entry.bind("<FocusOut>", lambda _e: self._reload_headers())
            self._file_entries.append(entry)
            ttk.Button(files, text="浏览...", width=8,
                       command=lambda v=var: self._browse_file(v)).grid(
                row=row, column=2, pady=2)

        # ---- 参数组（只读摘要） ----
        group_frame = ttk.LabelFrame(
            self, text="参数组（$phi 之前的列，自动识别）", padding=(8, 4))
        group_frame.grid(row=1, column=0, sticky="ew", pady=(0, 6))
        ttk.Label(group_frame, textvariable=self.var_param_summary,
                  foreground="#444", justify="left", wraplength=1240).pack(
            anchor="w")

        # ---- 必要设置 ----
        settings = ttk.LabelFrame(self, text="设置", padding=8)
        settings.grid(row=2, column=0, sticky="ew")
        settings.columnconfigure(1, weight=1)
        settings.columnconfigure(4, weight=1)

        ttk.Label(settings, text="频率列:").grid(row=0, column=0, sticky="w")
        self.cb_freq = ttk.Combobox(settings, textvariable=self.var_freq_column,
                                    state="readonly", width=30)
        self.cb_freq.grid(row=0, column=1, sticky="ew", padx=6, pady=2)
        self.cb_freq.bind("<<ComboboxSelected>>", self._on_freq_column_changed)

        ttk.Label(settings, text="频率间隔:").grid(row=0, column=2, sticky="e")
        self.entry_step = ttk.Entry(settings, textvariable=self.var_step, width=8)
        self.entry_step.grid(row=0, column=3, padx=4)
        ttk.Label(settings, text="GHz（0 = 不插值）",
                  foreground="#666").grid(row=0, column=4, sticky="w")
        ttk.Checkbutton(settings, text="输出网格对齐到步长",
                        variable=self.var_align_grid).grid(
            row=0, column=5, columnspan=2, sticky="w", padx=4)

        ttk.Label(settings, text="输出目录:").grid(row=1, column=0, sticky="w")
        ttk.Entry(settings, textvariable=self.var_out_dir).grid(
            row=1, column=1, columnspan=3, sticky="ew", padx=6, pady=2)
        ttk.Button(settings, text="浏览...", width=8,
                   command=self._browse_out_dir).grid(row=1, column=4, sticky="w", padx=4)

        ttk.Label(settings, text="文件名前缀:").grid(row=2, column=0, sticky="w")
        ttk.Entry(settings, textvariable=self.var_prefix).grid(
            row=2, column=1, columnspan=3, sticky="ew", padx=6, pady=2)
        ttk.Label(settings, text="示例：<前缀><编号>_参数a,参数b_参数c.csv",
                  foreground="#666").grid(row=2, column=4, columnspan=3,
                                          sticky="w", padx=4)

        bar = ttk.Frame(settings)
        bar.grid(row=3, column=0, columnspan=7, sticky="ew", pady=(8, 0))
        self.btn_run = ttk.Button(bar, text="开始生成", command=self._start_run)
        self.btn_run.pack(side="left")
        ttk.Button(bar, text="打开输出目录",
                   command=self._open_out_dir).pack(side="left", padx=8)
        self.pb = ttk.Progressbar(bar, mode="determinate", length=220)
        self.pb.pack(side="left", padx=12)
        ttk.Label(bar, textvariable=self.var_status).pack(side="left", padx=6)

        # ---- 结果：索引 + 预览 ----
        results = ttk.Frame(self)
        results.grid(row=3, column=0, sticky="nsew", pady=(6, 0))
        results.columnconfigure(0, weight=1)
        results.rowconfigure(1, weight=3)
        results.rowconfigure(3, weight=2)

        ttk.Label(results, text="单元索引（点击一行预览）").grid(
            row=0, column=0, sticky="w")
        idx_frame = ttk.Frame(results)
        idx_frame.grid(row=1, column=0, sticky="nsew")
        self.tv_index = ttk.Treeview(idx_frame, show="headings", height=8,
                                     selectmode="browse")
        idx_sb = ttk.Scrollbar(idx_frame, orient="vertical", command=self.tv_index.yview)
        idx_hsb = ttk.Scrollbar(idx_frame, orient="horizontal", command=self.tv_index.xview)
        self.tv_index.configure(yscrollcommand=idx_sb.set, xscrollcommand=idx_hsb.set)
        self.tv_index.grid(row=0, column=0, sticky="nsew")
        idx_sb.grid(row=0, column=1, sticky="ns")
        idx_hsb.grid(row=1, column=0, sticky="ew")
        idx_frame.rowconfigure(0, weight=1)
        idx_frame.columnconfigure(0, weight=1)
        self.tv_index.bind("<<TreeviewSelect>>", self._on_index_select)
        self.tv_index.bind("<Double-1>", self._on_index_double)

        ttk.Label(results, textvariable=self.var_preview).grid(
            row=2, column=0, sticky="w", pady=(6, 0))
        prev_frame = ttk.Frame(results)
        prev_frame.grid(row=3, column=0, sticky="nsew")
        self.tv_preview = ttk.Treeview(prev_frame, show="headings", height=6)
        prev_sb = ttk.Scrollbar(prev_frame, orient="vertical",
                                command=self.tv_preview.yview)
        self.tv_preview.configure(yscrollcommand=prev_sb.set)
        self.tv_preview.pack(side="left", fill="both", expand=True)
        prev_sb.pack(side="right", fill="y")

    # ---------------- 文件 / 表头 ----------------
    def _scroll_file_entries(self) -> None:
        def scroll():
            for entry in self._file_entries:
                entry.xview_moveto(1.0)
        self.after_idle(scroll)

    def _browse_file(self, var: tk.StringVar) -> None:
        current = var.get().strip()
        initial = (os.path.dirname(current)
                   if current and os.path.isdir(os.path.dirname(current)) else os.getcwd())
        path = filedialog.askopenfilename(
            title="选择 CSV 文件", initialdir=initial,
            filetypes=[("CSV 文件", "*.csv"), ("所有文件", "*.*")])
        if path:
            var.set(path)
            self._scroll_file_entries()
            self._reload_headers()

    def _browse_out_dir(self) -> None:
        current = self.var_out_dir.get().strip() or os.getcwd()
        path = filedialog.askdirectory(title="选择输出目录", initialdir=current)
        if path:
            self.var_out_dir.set(path)

    @staticmethod
    def _pick_value_column(headers: list[str], phi_column: str, keyword: str) -> str:
        if not phi_column or phi_column not in headers:
            after = headers
        else:
            after = headers[headers.index(phi_column) + 1:]
        if not after:
            return ""
        guess = detect_by_keyword(after, keyword)
        return guess or after[-1]

    def _reload_headers(self, announce: bool = False) -> bool:
        paths = (self.var_freq_file.get().strip(),
                 self.var_zk_file.get().strip(),
                 self.var_vpc_file.get().strip())
        if not all(paths) or not all(os.path.isfile(path) for path in paths):
            self._loaded_paths = None
            self.var_param_summary.set("选择三个文件后自动识别")
            return False
        try:
            freq_headers, zk_headers, vpc_headers = (read_headers(path) for path in paths)
        except Exception as exc:
            if announce:
                messagebox.showerror("读取表头失败", str(exc))
            return False

        self._headers = {"freq": freq_headers, "zk": zk_headers, "vpc": vpc_headers}
        self._loaded_paths = paths

        phi_freq = detect_phi_column(freq_headers)
        phi_zk = detect_phi_column(zk_headers)
        phi_vpc = detect_phi_column(vpc_headers)
        self._phi = {"freq": phi_freq, "zk": phi_zk, "vpc": phi_vpc}

        # 频率列：$phi 之后的数据列，优先 re(Mode(n))
        if phi_freq and phi_freq in freq_headers:
            freq_values = freq_headers[freq_headers.index(phi_freq) + 1:]
        else:
            freq_values = list(freq_headers)
        self.cb_freq["values"] = freq_values
        if self.var_freq_column.get() not in freq_values:
            guess = detect_freq_column(freq_values) or (freq_values[0] if freq_values else "")
            self.var_freq_column.set(guess)

        self._zk_column = self._pick_value_column(zk_headers, phi_zk, "zk")
        self._vpc_column = self._pick_value_column(vpc_headers, phi_vpc, "vpc")

        params_freq = parameter_columns(freq_headers, phi_freq)
        params_zk = parameter_columns(zk_headers, phi_zk)
        params_vpc = parameter_columns(vpc_headers, phi_vpc)
        shared = [name for name in params_freq
                  if name in params_zk and name in params_vpc]
        self._key_columns = [(name, True) for name in shared]

        def short(name: str) -> str:
            return name.split(" [")[0]

        parts = [
            f"频率[{', '.join(short(n) for n in params_freq) or '无'}]",
            f"Zk[{', '.join(short(n) for n in params_zk) or '无'}]",
            f"Vpc[{', '.join(short(n) for n in params_vpc) or '无'}]",
        ]
        text = " | ".join(parts)
        text += "    共享键：" + (", ".join(short(n) for n in shared)
                                 if shared else "无 → 按单个单元处理")
        extras = []
        for label, params in (("频率", params_freq), ("Zk", params_zk),
                              ("Vpc", params_vpc)):
            extras.extend(f"{label}:{short(n)}" for n in params if n not in shared)
        if extras:
            text += "    未共享：" + ", ".join(extras)
        self.var_param_summary.set(text)

        self._scroll_file_entries()
        self.var_status.set(
            f"已识别：{len(shared)} 个共享参数列；"
            f"频率列 {self.var_freq_column.get()}")
        if announce:
            self.shell.set_status("SWS：" + self.var_status.get())
        return True

    def _on_freq_column_changed(self, _event=None) -> None:
        name = self.var_freq_column.get()
        if not name:
            return
        _base, factor, unit = analyze_freq_header(name)
        self.var_status.set(f"频率列：{name}（换算 ×{factor:g}，{unit} → GHz）")

    # ---------------- 运行 ----------------
    def _collect_config(self) -> SwsConfig:
        freq = self.var_freq_file.get().strip()
        zk = self.var_zk_file.get().strip()
        vpc = self.var_vpc_file.get().strip()
        paths = (freq, zk, vpc)
        if not all(paths):
            raise ValueError("请选择频率表、Zk 表、Vpc 表三个 CSV 文件。")
        for label, path in zip(("频率", "Zk", "Vpc"), paths):
            if not os.path.isfile(path):
                raise ValueError(f"{label} 文件不存在：\n{path}")

        if self._loaded_paths != paths:
            if not self._reload_headers():
                raise ValueError("读取文件表头失败，请检查文件。")

        freq_column = self.var_freq_column.get().strip()
        if not freq_column:
            raise ValueError("没有识别到频率列，请检查文件表头。")
        if not self._zk_column:
            raise ValueError("没有识别到 Zk 数据列，请检查 Zk 文件。")
        if not self._vpc_column:
            raise ValueError("没有识别到 Vpc 数据列，请检查 Vpc 文件。")

        try:
            step = float(self.var_step.get().strip() or "0")
        except ValueError:
            raise ValueError("频率间隔必须是数字（单位 GHz，0 表示不插值）。")
        if step < 0:
            raise ValueError("频率间隔不能为负数。")

        out_dir = self.var_out_dir.get().strip()
        if not out_dir:
            raise ValueError("请填写输出目录。")
        prefix = self.var_prefix.get().strip()
        if not prefix:
            raise ValueError("文件名前缀不能为空。")

        base, factor, unit = analyze_freq_header(freq_column)
        return SwsConfig(
            freq_file=freq, zk_file=zk, vpc_file=vpc,
            freq_column=freq_column,
            freq_factor=factor,
            freq_unit=unit,
            phi_column=self._phi.get("freq", ""),
            zk_column=self._zk_column,
            vpc_column=self._vpc_column,
            loss_file="", loss_column="", loss_constant=0.0,
            key_columns=list(self._key_columns),
            step_ghz=step,
            align_output_grid=bool(self.var_align_grid.get()),
            align_start=False, align_end=False, include_end=True,
            out_dir=out_dir,
            prefix=prefix,
            filename_template="{prefix}{index}_{a},{b}_{c}",
            start_index=0,
            index_letters=False,
            overwrite=True,
            out_freq_header=base,
            out_zk_header="#Zk_Abs",
            out_loss_header="0",
            out_vpc_header="vpc",
            out_freq_unit="GHz",
        )

    def _start_run(self) -> None:
        if self._busy:
            return
        try:
            cfg = self._collect_config()
        except ValueError as exc:
            messagebox.showwarning("参数不完整", str(exc))
            return

        self._busy = True
        self.btn_run.configure(state="disabled")
        self.pb.configure(value=0, maximum=100)
        self.var_status.set("正在生成...")
        self.shell.set_status("SWS：正在生成...")

        def work(emit):
            return build_sws(cfg, progress=lambda done, total: emit("progress",
                                                                   (done, total)))

        run_in_background(
            self, work,
            on_done=self._on_done,
            on_error=self._on_error,
            on_message=self._on_message,
            interval_ms=90,
        )

    def _on_message(self, kind: str, payload) -> None:
        if kind == "progress":
            done, total = payload
            self.pb.configure(maximum=max(total, 1), value=done)

    def _on_done(self, result: SwsResult) -> None:
        self._busy = False
        self.btn_run.configure(state="normal")
        self._last_result = result
        index_headers = [h for h in result.index_headers if h != "表名"]
        widths = dict(self.INDEX_WIDTHS)
        for header in index_headers:
            widths.setdefault(header, 140)
        fill_tree(self.tv_index, index_headers, result.index_rows,
                  widths=widths)
        self._clear_preview("预览：（点击上方索引行）")
        summary = f"完成：生成 {result.written} 个表，跳过 {result.skipped} 个"
        if result.warnings:
            summary += f"，警告 {len(result.warnings)} 条"
        self.var_status.set(summary)
        self.shell.set_status("SWS：" + summary)
        self.pb.configure(value=self.pb["maximum"])
        children = self.tv_index.get_children()
        if children:
            self.tv_index.selection_set(children[0])
            self.tv_index.focus(children[0])
            self._show_preview_for(children[0])

    def _on_error(self, text: str) -> None:
        self._busy = False
        self.btn_run.configure(state="normal")
        self.var_status.set("生成失败。")
        self.shell.set_status("SWS：生成失败")
        messagebox.showerror("生成失败", text.strip().splitlines()[-1])

    # ---------------- 结果展示 ----------------
    def _clear_preview(self, text: str = "预览：（尚未生成）") -> None:
        self.var_preview.set(text)
        self.tv_preview.delete(*self.tv_preview.get_children())
        self.tv_preview["columns"] = ()

    def _show_preview_for(self, item: str) -> None:
        if self._last_result is None:
            return
        try:
            index = self.tv_index.index(item)
        except tk.TclError:
            return
        if index < 0 or index >= len(self._last_result.index_rows):
            return
        row = self._last_result.index_rows[index]
        filename = str(row.get("文件", "") or "")
        if not filename:
            self._clear_preview("预览：（该参数组没有生成文件）")
            return
        self._preview_file(os.path.join(self._last_result.out_dir, filename))

    def _preview_file(self, path: str) -> None:
        try:
            table = read_table(path)
        except Exception as exc:
            self._clear_preview(f"预览失败：{exc}")
            return
        fill_tree(self.tv_preview, table.headers, table.rows[:300], stretch=True)
        more = "（仅显示前 300 行）" if len(table.rows) > 300 else ""
        self.var_preview.set(
            f"预览：{os.path.basename(path)}   共 {len(table.rows)} 行 {more}")

    def _on_index_select(self, _event=None) -> None:
        selection = self.tv_index.selection()
        if selection:
            self._show_preview_for(selection[0])

    def _on_index_double(self, _event=None) -> None:
        if self._last_result is None:
            return
        selection = self.tv_index.selection()
        if not selection:
            return
        index = self.tv_index.index(selection[0])
        row = self._last_result.index_rows[index]
        filename = str(row.get("文件", "") or "")
        if not filename:
            return
        path = os.path.join(self._last_result.out_dir, filename)
        try:
            os.startfile(path)  # type: ignore[attr-defined]
        except Exception as exc:
            messagebox.showinfo("打开文件", f"{path}\n\n{exc}")

    def _open_out_dir(self) -> None:
        path = self.var_out_dir.get().strip()
        if not path:
            messagebox.showwarning("提示", "请先填写输出目录。")
            return
        path = os.path.abspath(os.path.expanduser(path))
        try:
            os.makedirs(path, exist_ok=True)
            os.startfile(path)  # type: ignore[attr-defined]
        except Exception as exc:
            messagebox.showerror("无法打开目录", f"{path}\n\n{exc}")
