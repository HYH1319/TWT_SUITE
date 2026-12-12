# -*- coding: utf-8 -*-
"""PIC Frame 电子能量分布统计（纯计算/导出，不依赖 tkinter）。"""

from __future__ import annotations

import csv
import math


def load_energies(file_path: str, lo: float, hi: float, skip: int = 3) -> list[float]:
    """读取 PIC Frame 文本，返回 [lo, hi] 内各粒子的能量（eV）。"""
    energies: list[float] = []
    with open(file_path, "r", encoding="utf-8", errors="replace") as fh:
        for i, line in enumerate(fh):
            if i < skip:
                continue
            parts = line.split()
            if len(parts) < 2:
                continue
            try:
                position = float(parts[0])
                energy = float(parts[1])
            except ValueError:
                continue
            if lo <= position <= hi:
                energies.append(energy)
    return energies


def percentile(sorted_data: list[float], p: float) -> float:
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


def build_histogram(energies: list[float], nbins: int = 30) -> tuple[list[float], list[int]]:
    """返回 (edges_keV, counts)，edges 长度为 nbins+1。"""
    if not energies:
        return [], []
    nbins = max(1, int(nbins))
    mn, mx = min(energies), max(energies)
    if mx == mn:
        mx = mn + 1e-6
    width = (mx - mn) / nbins
    counts = [0] * nbins
    for energy in energies:
        idx = int((energy - mn) / width)
        if idx >= nbins:
            idx = nbins - 1
        if idx < 0:
            idx = 0
        counts[idx] += 1
    edges = [mn + b * width for b in range(nbins + 1)]
    return [edge / 1000.0 for edge in edges], counts


def make_summary(energies: list[float], lo: float, hi: float) -> str:
    n = len(energies)
    if n == 0:
        return "区间内没有找到粒子。"
    data = sorted(energies)
    mn, mx = data[0], data[-1]
    mean = sum(data) / n
    variance = sum((energy - mean) ** 2 for energy in data) / n
    std = math.sqrt(variance)
    median = (data[n // 2] + data[(n - 1) // 2]) / 2.0

    lines = [
        f"位置区间 : {lo} ~ {hi} mm",
        f"粒子总数 : {n}",
        "",
        "能量 (eV) :",
        f"  最小值 = {mn:.3f}",
        f"  最大值 = {mx:.3f}",
        f"  平均值 = {mean:.3f}",
        f"  中位数 = {median:.3f}",
        f"  标准差 = {std:.3f}",
        "",
        "能量 (keV) :",
        f"  最小值 = {mn / 1000:.4f}",
        f"  最大值 = {mx / 1000:.4f}",
        f"  平均值 = {mean / 1000:.4f}",
        f"  标准差 = {std / 1000:.4f}",
        "",
        "百分位数 (keV) :",
    ]
    for p in (1, 5, 10, 25, 50, 75, 90, 95, 99):
        lines.append(f"  P{p:2d} = {percentile(data, p) / 1000.0:.4f}")
    return "\n".join(lines)


def export_energy_csv(energies: list[float], path: str) -> None:
    with open(path, "w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["Particle_Index", "Energy_eV"])
        for index, energy in enumerate(energies, start=1):
            writer.writerow([index, f"{energy:.6f}"])


def export_histogram_csv(edges_keV: list[float], counts: list[int], path: str) -> None:
    with open(path, "w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["Bin_Low_keV", "Bin_High_keV", "Count"])
        for i, count in enumerate(counts):
            writer.writerow([f"{edges_keV[i]:.8g}", f"{edges_keV[i + 1]:.8g}", count])
