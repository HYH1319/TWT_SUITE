#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
PIC Frame 电子能量分布统计 —— 图形界面 (GUI)
============================================
功能：
  1. 选择 PIC Frame 数据文件（两列：轴向位置 / mm、能量 / eV）
  2. 输入轴向位置区间，一键统计该区间内的电子能量分布
  3. 自动绘制能量分布直方图
  4. 导出完整能量分布数据（第一列粒子编号，第二列能量 eV）

依赖：
  - tkinter（Python 标准库，自带）
  - matplotlib（可选；未安装时用 tkinter Canvas 自绘直方图）

运行：
  python pic_energy_gui.py
"""

import csv
import math
import os
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

# ---------- matplotlib 可选 ----------
try:
    import matplotlib
    matplotlib.use("TkAgg")
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
    HAS_MPL = True
except Exception:
    HAS_MPL = False


# ============================ 核心计算 ============================

def load_energies(file_path, lo, hi, skip=3):
    """读取文件，返回 [lo, hi] 区间内各粒子的能量列表（eV）。"""
    energies = []
    with open(file_path, "r", encoding="utf-8", errors="replace") as f:
        for i, line in enumerate(f):
            if i < skip:
                continue
            parts = line.split()
            if len(parts) < 2:
                continue
            try:
                pos = float(parts[0])
                en = float(parts[1])
            except ValueError:
                continue
            if lo <= pos <= hi:
                energies.append(en)
    return energies


def percentile(sorted_data, p):
    """线性插值百分位数，p 为 0~100。"""
    n = len(sorted_data)
    if n == 0:
        return float("nan")
    k = (n - 1) * p / 100.0
    lo_i = int(k)
    hi_i = lo_i + 1
    frac = k - lo_i
    if hi_i >= n:
        return sorted_data[-1]
    return sorted_data[lo_i] * (1.0 - frac) + sorted_data[hi_i] * frac


def build_histogram(energies, nbins=30):
    """返回 (edges_keV, counts)。edges_keV 长度 = nbins+1。"""
    n = len(energies)
    mn, mx = min(energies), max(energies)
    if mx == mn:
        mx = mn + 1e-6
    width = (mx - mn) / nbins
    counts = [0] * nbins
    for e in energies:
        idx = int((e - mn) / width)
        if idx >= nbins:
            idx = nbins - 1
        counts[idx] += 1
    edges = [mn + b * width for b in range(nbins + 1)]
    return [e / 1000.0 for e in edges], counts


def make_summary(energies, lo, hi):
    """生成统计结果文本。"""
    n = len(energies)
    if n == 0:
        return "区间内没有找到粒子。"
    data = sorted(energies)
    mn, mx = data[0], data[-1]
    mean = sum(data) / n
    var = sum((e - mean) ** 2 for e in data) / n
    std = math.sqrt(var)
    median = (data[n // 2] + data[(n - 1) // 2]) / 2.0

    lines = [
        f"位置区间 : {lo} ~ {hi} mm",
        f"粒子总数 : {n}",
        "",
        f"能量 (eV)  :",
        f"  最小值 = {mn:.3f}",
        f"  最大值 = {mx:.3f}",
        f"  平均值 = {mean:.3f}",
        f"  中位数 = {median:.3f}",
        f"  标准差 = {std:.3f}",
        "",
        f"能量 (keV) :",
        f"  最小值 = {mn/1000:.4f}",
        f"  最大值 = {mx/1000:.4f}",
        f"  平均值 = {mean/1000:.4f}",
        f"  标准差 = {std/1000:.4f}",
        "",
        "百分位数 (keV) :",
    ]
    for p in [1, 5, 10, 25, 50, 75, 90, 95, 99]:
        lines.append(f"  P{p:2d} = {percentile(data, p)/1000.0:.4f}")
    return "\n".join(lines)


# ============================ 绘图 ============================

def draw_on_canvas(canvas, edges, counts, title):
    """无 matplotlib 时的 Canvas 自绘直方图。"""
    canvas.delete("all")
    w = canvas.winfo_width()
    h = canvas.winfo_height()
    if w < 50 or h < 50:
        return
    left, right = 70, w - 25
    top, bottom = 40, h - 45
    peak = max(counts) or 1

    # 坐标轴
    canvas.create_line(left, bottom, right, bottom, width=2)          # x 轴
    canvas.create_line(left, top, left, bottom, width=2)              # y 轴
    canvas.create_text(right + 5, bottom + 8, text="Energy (keV)",
                       anchor="w", font=("Arial", 10))
    canvas.create_text(left - 8, top, text="Count", anchor="e", font=("Arial", 10))
    canvas.create_text((left + right) / 2, 16, text=title,
                       anchor="center", font=("Arial", 11, "bold"))

    nbins = len(counts)
    bw = (right - left) / nbins
    for b in range(nbins):
        x0 = left + b * bw
        x1 = left + (b + 1) * bw
        bar_h = (counts[b] / peak) * (bottom - top)
        y0 = bottom - bar_h
        canvas.create_rectangle(x0, y0, x1, bottom, fill="#4c72b0", outline="")

    # x 轴刻度（首/中/尾）
    canvas.create_text(left, bottom + 6, text=f"{edges[0]:.1f}",
                       anchor="n", font=("Arial", 9))
    canvas.create_text((left + right) / 2, bottom + 6, text=f"{edges[nbins//2]:.1f}",
                       anchor="n", font=("Arial", 9))
    canvas.create_text(right, bottom + 6, text=f"{edges[-1]:.1f}",
                       anchor="n", font=("Arial", 9))
    canvas.create_text(left - 6, bottom, text="0", anchor="e", font=("Arial", 9))
    canvas.create_text(left - 6, top, text=f"{peak}", anchor="e", font=("Arial", 9))


# ============================ 主窗口 ============================

class App:
    def __init__(self, root):
        self.root = root
        root.title("PIC 电子能量分布统计")
        root.geometry("1000x680")
        self.energies = None
        self.last_lo = None
        self.last_hi = None

        # ---- 第一行：文件选择 ----
        frm_file = ttk.Frame(root, padding=(10, 10, 10, 4))
        frm_file.pack(fill="x")
        ttk.Label(frm_file, text="数据文件:").pack(side="left")
        self.var_file = tk.StringVar()
        ent_file = ttk.Entry(frm_file, textvariable=self.var_file, width=70)
        ent_file.pack(side="left", padx=6)
        ttk.Button(frm_file, text="浏览...", command=self.browse).pack(side="left")

        # ---- 第二行：区间 + 参数 + 运行 ----
        frm_param = ttk.Frame(root, padding=(10, 4, 10, 4))
        frm_param.pack(fill="x")
        ttk.Label(frm_param, text="位置区间 (mm):").pack(side="left")
        self.var_lo = tk.StringVar(value="92.2")
        self.var_hi = tk.StringVar(value="94.0")
        ttk.Entry(frm_param, textvariable=self.var_lo, width=10).pack(side="left", padx=(4, 2))
        ttk.Label(frm_param, text="~").pack(side="left")
        ttk.Entry(frm_param, textvariable=self.var_hi, width=10).pack(side="left", padx=(2, 12))
        ttk.Label(frm_param, text="直方图区间数:").pack(side="left")
        self.var_nbins = tk.StringVar(value="30")
        ttk.Spinbox(frm_param, from_=5, to=200, textvariable=self.var_nbins,
                    width=5).pack(side="left", padx=(4, 12))
        ttk.Label(frm_param, text="跳过头部行数:").pack(side="left")
        self.var_skip = tk.StringVar(value="3")
        ttk.Spinbox(frm_param, from_=0, to=100, textvariable=self.var_skip,
                    width=5).pack(side="left", padx=(4, 12))
        ttk.Button(frm_param, text="开始计算", command=self.run).pack(side="left")

        # ---- 中间：绘图区 + 结果区 ----
        frm_mid = ttk.Frame(root, padding=(10, 4, 10, 4))
        frm_mid.pack(fill="both", expand=True)

        if HAS_MPL:
            self.fig = Figure(figsize=(5.5, 4.5), dpi=100)
            self.ax = self.fig.add_subplot(111)
            self.canvas = FigureCanvasTkAgg(self.fig, master=frm_mid)
            self.canvas.get_tk_widget().pack(side="left", fill="both", expand=True)
        else:
            self.canvas = tk.Canvas(frm_mid, bg="white", width=560, height=420)
            self.canvas.pack(side="left", fill="both", expand=True)
            self.canvas.bind("<Configure>", self.on_canvas_resize)
            self._pending_draw = None

        txt_frame = ttk.Frame(frm_mid)
        txt_frame.pack(side="right", fill="y", padx=(8, 0))
        self.txt = tk.Text(txt_frame, width=42, font=("Consolas", 9), wrap="none")
        sb = ttk.Scrollbar(txt_frame, command=self.txt.yview)
        self.txt.configure(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y")
        self.txt.pack(side="left", fill="both", expand=True)

        # ---- 底部：导出 ----
        frm_bottom = ttk.Frame(root, padding=(10, 4, 10, 10))
        frm_bottom.pack(fill="x")
        ttk.Button(frm_bottom, text="导出 CSV (粒子编号, 能量eV)",
                   command=self.export_csv).pack(side="left")
        if HAS_MPL:
            ttk.Button(frm_bottom, text="保存图像 PNG",
                       command=self.save_png).pack(side="left", padx=8)
        self.var_status = tk.StringVar(value="就绪。")
        ttk.Label(frm_bottom, textvariable=self.var_status).pack(side="right")

    # ---- 交互 ----
    def browse(self):
        initial = self.var_file.get().strip()
        if not initial:
            initial = os.path.expanduser("~")
        path = filedialog.askopenfilename(
            title="选择 PIC Frame 数据文件",
            filetypes=[("文本文件", "*.txt"), ("所有文件", "*.*")])
        if path:
            self.var_file.set(path)

    def run(self):
        file_path = self.var_file.get().strip()
        if not file_path:
            messagebox.showwarning("提示", "请先选择数据文件。")
            return
        if not os.path.isfile(file_path):
            messagebox.showerror("错误", f"文件不存在：\n{file_path}")
            return
        try:
            lo = float(self.var_lo.get())
            hi = float(self.var_hi.get())
            nbins = int(self.var_nbins.get())
            skip = int(self.var_skip.get())
        except ValueError:
            messagebox.showerror("错误", "区间、区间数、跳过行数必须为数字。")
            return
        if lo > hi:
            lo, hi = hi, lo

        self.var_status.set("正在读取并统计...")
        self.root.update_idletasks()
        try:
            energies = load_energies(file_path, lo, hi, skip)
        except Exception as e:
            messagebox.showerror("读取失败", str(e))
            self.var_status.set("读取失败。")
            return

        self.energies = energies
        self.last_lo, self.last_hi = lo, hi

        # 结果文本
        self.txt.delete("1.0", "end")
        self.txt.insert("end", make_summary(energies, lo, hi))

        # 绘图
        if not energies:
            if HAS_MPL:
                self.ax.clear()
                self.ax.set_title("无粒子")
                self.canvas.draw()
            else:
                self.canvas.delete("all")
            self.var_status.set("区间内无粒子。")
            return

        edges, counts = build_histogram(energies, nbins)
        title = f"Electron energy distribution  ({lo}–{hi} mm,  N={len(energies)})"
        if HAS_MPL:
            self.ax.clear()
            centers = [(edges[i] + edges[i + 1]) / 2 for i in range(len(counts))]
            widths = [edges[i + 1] - edges[i] for i in range(len(counts))]
            self.ax.bar(centers, counts, width=widths, align="center",
                        color="#4c72b0", edgecolor="white")
            self.ax.set_xlabel("Energy (keV)")
            self.ax.set_ylabel("Count")
            self.ax.set_title(title)
            self.fig.tight_layout()
            self.canvas.draw()
        else:
            self._pending_draw = (edges, counts, title)
            self.draw_canvas_now()

        self.var_status.set(
            f"完成：{len(energies)} 个粒子，能量 {min(energies)/1000:.3f} ~ {max(energies)/1000:.3f} keV。")

    def on_canvas_resize(self, event):
        if self._pending_draw is not None:
            self.draw_canvas_now()

    def draw_canvas_now(self):
        if self._pending_draw is None:
            return
        edges, counts, title = self._pending_draw
        draw_on_canvas(self.canvas, edges, counts, title)

    def export_csv(self):
        if not self.energies:
            messagebox.showwarning("提示", "请先运行计算。")
            return
        default = filedialog.asksaveasfilename(
            title="导出能量分布数据",
            defaultextension=".csv",
            initialfile=f"energy_distribution_{self.last_lo}_{self.last_hi}mm.csv",
            filetypes=[("CSV 文件", "*.csv")])
        if not default:
            return
        try:
            with open(default, "w", encoding="utf-8", newline="") as f:
                w = csv.writer(f)
                w.writerow(["Particle_Index", "Energy_eV"])
                for idx, en in enumerate(self.energies, start=1):
                    w.writerow([idx, f"{en:.6f}"])
            self.var_status.set(f"已导出 {len(self.energies)} 个粒子 -> {default}")
            messagebox.showinfo("完成", f"已导出：\n{default}")
        except Exception as e:
            messagebox.showerror("导出失败", str(e))

    def save_png(self):
        if not HAS_MPL or not self.energies:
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
        except Exception as e:
            messagebox.showerror("保存失败", str(e))


def main():
    root = tk.Tk()
    App(root)
    root.mainloop()


if __name__ == "__main__":
    main()
