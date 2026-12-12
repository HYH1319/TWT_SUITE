#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
PIC Frame 电子能量分布统计脚本
================================
读取 CST/MAGIC 等 PIC 仿真导出的 "Frame" 数据文件（两列：轴向位置 / mm、能量 / eV），
按指定的轴向位置区间筛选电子，统计能量分布，并可导出 CSV。

用法示例：
    python analyze_pic_frame.py --file "PIC Frame.txt" --lo 92.2 --hi 94.0
    python analyze_pic_frame.py --file "PIC Frame.txt" --lo 92.2 --hi 94.0 --out energy.csv

输出内容：
    - 粒子数、能量 min/max/mean/median/std（eV 与 keV）
    - 20 区间直方图（keV）
    - 百分位数 P1/P5/P10/P25/P50/P75/P90/P95/P99（keV）
    - 可选：导出 CSV（第一列粒子编号，第二列能量 eV）
"""

import argparse
import csv
import math
import sys


def load_energies(file_path, lo, hi):
    """读取文件，返回 [lo, hi] 区间内各粒子的能量列表（eV）。"""
    energies = []
    with open(file_path, "r", encoding="utf-8", errors="replace") as f:
        for i, line in enumerate(f):
            # 跳过头部（前 3 行：参数行 / 列名行 / 分隔行）
            if i < 3:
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


def summarize(energies, lo, hi):
    """打印统计结果。"""
    n = len(energies)
    if n == 0:
        print("区间内没有找到粒子。")
        return

    data = sorted(energies)
    mn, mx = data[0], data[-1]
    mean = sum(data) / n
    var = sum((e - mean) ** 2 for e in data) / n
    std = math.sqrt(var)
    median = (data[n // 2] + data[(n - 1) // 2]) / 2.0

    print(f"Position range : {lo} ~ {hi} mm")
    print(f"Particles      : {n}")
    print(f"Energy (eV)    : min={mn:.3f}  max={mx:.3f}")
    print(f"Energy (eV)    : mean={mean:.3f}  median={median:.3f}  std={std:.3f}")
    print(f"Energy (keV)   : min={mn/1000:.4f}  max={mx/1000:.4f}  "
          f"mean={mean/1000:.4f}  std={std/1000:.4f}")

    # 直方图：20 个区间
    nbins = 20
    width = (mx - mn) / nbins
    counts = [0] * nbins
    for e in data:
        idx = int((e - mn) / width)
        if idx >= nbins:
            idx = nbins - 1
        counts[idx] += 1

    print("\nHistogram (keV):")
    peak = max(counts) or 1
    for b in range(nbins):
        low = (mn + b * width) / 1000.0
        high = (mn + (b + 1) * width) / 1000.0
        bar = "#" * int(counts[b] * 60 / peak)
        print(f"  {low:8.4f} ~ {high:8.4f} keV : {counts[b]:7d}  {bar}")

    print("\nPercentiles (keV):")
    for p in [1, 5, 10, 25, 50, 75, 90, 95, 99]:
        print(f"  P{p:2d} = {percentile(data, p)/1000.0:.4f}")


def export_csv(energies, out_path):
    """导出 CSV：第一列粒子编号，第二列能量（eV）。"""
    with open(out_path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Particle_Index", "Energy_eV"])
        for idx, en in enumerate(energies, start=1):
            w.writerow([idx, f"{en:.6f}"])
    print(f"\nExported {len(energies)} particles -> {out_path}")


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="PIC Frame 电子能量分布统计（按轴向位置区间筛选）")
    parser.add_argument("--file", required=True, help="PIC Frame 数据文件路径")
    parser.add_argument("--lo", type=float, required=True, help="轴向位置下界 (mm)")
    parser.add_argument("--hi", type=float, required=True, help="轴向位置上界 (mm)")
    parser.add_argument("--out", default=None, help="可选：导出 CSV 文件路径")
    args = parser.parse_args(argv)

    energies = load_energies(args.file, args.lo, args.hi)
    summarize(energies, args.lo, args.hi)
    if args.out:
        export_csv(energies, args.out)


if __name__ == "__main__":
    main()
