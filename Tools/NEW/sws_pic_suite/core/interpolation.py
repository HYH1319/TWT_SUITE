# -*- coding: utf-8 -*-
"""频率网格、线性插值、单元键排序。"""

from __future__ import annotations

import bisect
import math
from functools import cmp_to_key
from typing import Optional

# 两个频率差小于该值视为同一个频点（仅用于插值去重，单位 Hz）
DUP_TOL_HZ = 1e-3


def _compare_scalar(a, b) -> int:
    if a is None and b is None:
        return 0
    if a is None:
        return 1
    if b is None:
        return -1
    try:
        if a < b:
            return -1
        if a > b:
            return 1
        return 0
    except TypeError:
        sa, sb = str(a), str(b)
        return (sa > sb) - (sa < sb)


def sort_unit_keys(keys: list[tuple], directions: list[bool]) -> list[tuple]:
    """按任意长度的键元组排序；None 永远排在最后。"""
    def compare(a, b):
        for i, asc in enumerate(directions):
            va = a[i] if i < len(a) else None
            vb = b[i] if i < len(b) else None
            if va is None or vb is None:
                result = _compare_scalar(va, vb)
                if result:
                    return result
                continue
            result = _compare_scalar(va, vb)
            if result:
                return result if asc else -result
        return 0

    return sorted(keys, key=cmp_to_key(compare))


def make_grid(fmin: float, fmax: float, step: float,
              align_start: bool = False, align_end: bool = False,
              include_end: bool = True) -> list[float]:
    """生成等间隔频率网格（Hz）。step <= 0 时返回 [fmin]。"""
    if step <= 0:
        return [fmin]
    if fmax < fmin:
        fmin, fmax = fmax, fmin
    eps = step * 1e-9

    start = math.ceil((fmin - eps) / step) * step if align_start else fmin
    end = math.floor((fmax + eps) / step) * step if align_end else fmax
    if start > end + eps:               # 区间比一个步长还短
        start, end = fmin, fmax

    n = int(math.floor((end - start) / step + 1e-9))
    grid = [start + k * step for k in range(max(n, 0) + 1)]
    if not grid:
        grid = [fmin]
    if include_end and fmax > grid[-1] + eps:
        grid.append(fmax)
    return grid


def dedup_points(points: list[tuple[float, Optional[float]]]) -> list[tuple[float, float]]:
    """按频率排序并合并完全重合的频点（回折处会出现）。"""
    prepared = [(float(x), float(y)) for x, y in points if x is not None and y is not None]
    prepared.sort(key=lambda p: p[0])
    merged: list[list[float]] = []
    for x, y in prepared:
        if merged and abs(x - merged[-1][0]) <= DUP_TOL_HZ:
            merged[-1][0] = (merged[-1][0] + x) / 2.0
            merged[-1][1] = (merged[-1][1] + y) / 2.0
        else:
            merged.append([x, y])
    return [(x, y) for x, y in merged]


def interp_at(points: list[tuple[float, float]], x: float) -> Optional[float]:
    """线性插值；超出数据范围返回 None。"""
    if not points:
        return None
    xs = [p[0] for p in points]
    if x < xs[0] - DUP_TOL_HZ or x > xs[-1] + DUP_TOL_HZ:
        return None
    i = bisect.bisect_left(xs, x)
    if i <= 0:
        return points[0][1]
    if i >= len(points):
        return points[-1][1]
    x0, y0 = points[i - 1]
    x1, y1 = points[i]
    if abs(x1 - x0) <= 1e-15:
        return y0
    t = (x - x0) / (x1 - x0)
    return y0 + t * (y1 - y0)
