# -*- coding: utf-8 -*-
"""快速稳定性分析：增益容量（|S11| + |S22| + Loss）与实际增益的风险对比。

数据来源（全部是用户给的文件）：

- 两个 S 参数文件：HFSS 导出的“频率 + 幅度 dB”两列文本，
  也兼容标准 Touchstone ``.s1p/.s2p``（``# GHz S MA R 50`` 之类）；
- 一份 TWT 结果 CSV：至少包含“频率”和“输出功率”两列，
  可以带“曲线名称”列（同一文件里多条曲线）；
- 输入功率 Pin（默认 1e-4 W）与恒定损耗 Loss（默认 0 dB，用户可改）。

算法：

    Gain_Capacity(f) = |S11(f)| + |S22(f)| + |Loss|   （dB，绝对值相加）
    Gain(f)          = 10 * log10(Pout(f) / Pin)      （dB）

S 参数导出的容量曲线会随频率快速抖动，直接用原始曲线判风险会产生大量
“假相交”。因此再按 ``smooth_window_ghz``（默认 1 GHz）做中心滑动平均：

    Gain_Capacity_smooth(f) = moving_average(Gain_Capacity, window)   （虚容量）

两条曲线先插值到同一个频率网格（S11 / S22 / TWT 数据的公共区间），再比较：

    diff(f) = Gain(f) - Gain_Capacity_smooth(f)

``diff > 0`` 的连续频段就是“重叠（风险）区域”。只有当重叠面积（dB·GHz）
和重叠带宽占比同时达到阈值时，才判为高风险（见 :func:`classify_risk`）。

本模块是纯计算，不依赖 tkinter / matplotlib。
"""

from __future__ import annotations

import bisect
import math
import os
import re
from dataclasses import dataclass, field
from typing import Optional, Sequence

from .csv_table import read_table
from .errors import SwsError
from .interpolation import dedup_points

#: 默认输入功率（W）
DEFAULT_PIN_W = 1e-4

#: 默认平滑窗口（GHz）：对 Gain_Capacity 做滑动平均，滤掉 S 参数抖动
DEFAULT_SMOOTH_GHZ = 1.0

#: 参数组合的默认颜色（参数组合1 蓝、参数组合2 红……）
COMBO_COLORS = ("#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e", "#8c564b")

#: 风险等级（由低到高）
RISK_LEVELS = ("无", "低", "中", "高")

#: 重叠面积阈值（dB·GHz）：≥1 且带宽占比≥5% 为中，≥5 且占比≥20% 为高
RISK_AREA_THRESHOLDS = (1.0, 5.0)

#: 重叠带宽占公共带宽的比例阈值：≥5% 中，≥20% 高（需与面积同时满足）
RISK_RATIO_THRESHOLDS = (0.05, 0.20)

_FREQ_UNIT_FACTOR = {"hz": 1e-9, "khz": 1e-6, "mhz": 1e-3, "ghz": 1.0, "thz": 1e3}
_FREQ_UNIT_CANONICAL = {"HZ": "Hz", "KHZ": "kHz", "MHZ": "MHz",
                        "GHZ": "GHz", "THZ": "THz"}
_FREQ_UNIT_RE = re.compile(r"(?<![a-z])(thz|ghz|mhz|khz|hz)(?![a-z])", re.IGNORECASE)
_SPLIT_RE = re.compile(r"[\s,;]+")

_EPS = 1e-9


# --------------------------------------------------------------------------
# 数据结构
# --------------------------------------------------------------------------
@dataclass
class SParamCurve:
    """一条 S 参数曲线（幅度，dB，频率 GHz）。"""

    label: str
    path: str
    freqs_ghz: list[float]
    mags_db: list[float]
    unit: str = "GHz"
    data_format: str = "dB"


@dataclass
class GainSeries:
    """TWT 结果里的一条输出功率曲线。"""

    name: str
    freqs_ghz: list[float]
    powers_w: list[float]
    unit: str = "GHz"


@dataclass
class Crossing:
    """一条 Gain 与 Gain_Capacity 的交点。"""

    freq_ghz: float
    gain_db: float
    capacity_db: float


@dataclass
class GainAnalysis:
    """单条 Gain 曲线与容量曲线的完整对比结果。"""

    name: str
    freqs_ghz: list[float]
    gain_db: list[float]
    capacity_db: list[float]          # 平滑后的虚 Gain_Capacity（风险判定依据）
    diff_db: list[float]
    capacity_raw_db: list[float] = field(default_factory=list)  # 原始容量（抖动）
    crossings: list[Crossing] = field(default_factory=list)
    risk_bands: list[tuple[float, float]] = field(default_factory=list)
    risk_area: float = 0.0
    risk_ratio: float = 0.0           # 相交总宽度 / 公共带宽
    max_excess_db: float = float("-inf")
    max_excess_freq: float = float("nan")
    min_margin_db: float = float("inf")
    min_margin_freq: float = float("nan")
    peak_gain_db: float = float("-inf")
    peak_gain_freq: float = float("nan")
    risk_level: str = "无"

    @property
    def n_crossings(self) -> int:
        return len(self.crossings)

    @property
    def n_risk_bands(self) -> int:
        return len(self.risk_bands)

    @property
    def risk_bandwidth(self) -> float:
        return sum(end - start for start, end in self.risk_bands)


@dataclass
class StabilityResult:
    """一个参数组合的完整分析结果。"""

    label: str
    pin_w: float
    freqs_ghz: list[float]
    capacity_db: list[float]
    series: list[GainAnalysis]
    loss_db: float = 0.0
    smooth_window_ghz: float = 0.0
    s11_path: str = ""
    s22_path: str = ""
    twt_path: str = ""
    combo_index: int = 0
    color: str = ""
    warnings: list[str] = field(default_factory=list)

    @property
    def worst(self) -> GainAnalysis:
        return max(self.series, key=lambda item: (item.risk_area, item.n_risk_bands))

    @property
    def risk_level(self) -> str:
        return self.worst.risk_level if self.series else "无"

    @property
    def risk_area(self) -> float:
        return self.worst.risk_area if self.series else 0.0

    @property
    def n_crossings(self) -> int:
        return sum(item.n_crossings for item in self.series)

    @property
    def n_risk_bands(self) -> int:
        return sum(item.n_risk_bands for item in self.series)


# --------------------------------------------------------------------------
# 通用小工具
# --------------------------------------------------------------------------
def _read_lines(path: str) -> list[str]:
    """按 UTF-8-BOM / GBK / Latin-1 依次尝试读取文本行。"""
    for encoding in ("utf-8-sig", "gbk", "latin-1"):
        try:
            with open(path, "r", encoding=encoding) as fh:
                return fh.read().splitlines()
        except (UnicodeDecodeError, UnicodeError):
            continue
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        return fh.read().splitlines()


def _detect_freq_unit(text: str) -> Optional[str]:
    """从表头文本里识别频率单位（GHz/MHz/Hz…），识别不到返回 None。"""
    match = _FREQ_UNIT_RE.search(text or "")
    if not match:
        return None
    return _FREQ_UNIT_CANONICAL.get(match.group(1).upper())


def _unit_factor(unit: Optional[str]) -> float:
    if not unit:
        return 1.0
    return _FREQ_UNIT_FACTOR.get(unit.lower(), 1.0)


def _interp(xs: Sequence[float], ys: Sequence[float], x: float) -> float:
    """线性插值；超出端点时取端点值（数据已限制在公共区间内）。"""
    if x <= xs[0]:
        return ys[0]
    if x >= xs[-1]:
        return ys[-1]
    i = bisect.bisect_left(xs, x)
    if i <= 0:
        return ys[0]
    if i >= len(xs):
        return ys[-1]
    x0, x1 = xs[i - 1], xs[i]
    y0, y1 = ys[i - 1], ys[i]
    if abs(x1 - x0) <= 1e-15:
        return y0
    t = (x - x0) / (x1 - x0)
    return y0 + t * (y1 - y0)


def smooth_curve(freqs: Sequence[float], values: Sequence[float],
                 window_ghz: float) -> list[float]:
    """按频率窗口做中心滑动平均（窗口边缘按可用点数截断）。

    S 参数导出的 |S11| + |S22| 会随频率快速抖动，直接用原始曲线判风险会
    产生大量“假相交”。这里用 ``window_ghz`` 宽的滑动平均得到平滑的
    “虚 Gain_Capacity”，作为风险判定的辅助曲线。
    ``window_ghz <= 0`` 时原样返回。
    """
    n = len(values)
    if n == 0 or window_ghz <= 0:
        return list(values)
    half = float(window_ghz) / 2.0
    prefix = [0.0] * (n + 1)
    for i, value in enumerate(values):
        prefix[i + 1] = prefix[i] + value
    smoothed: list[float] = []
    for i, freq in enumerate(freqs):
        lo = bisect.bisect_left(freqs, freq - half - 1e-9)
        hi = bisect.bisect_right(freqs, freq + half + 1e-9)
        count = hi - lo
        if count <= 0:
            smoothed.append(values[i])
        else:
            smoothed.append((prefix[hi] - prefix[lo]) / count)
    return smoothed


def classify_risk(area_db_ghz: float, width_ratio: float) -> str:
    """按“重叠面积 + 重叠带宽占比”给出风险等级。

    判定针对**平滑后的虚 Gain_Capacity**：只有平滑容量与 Gain 有较大面积、
    且较宽频段重叠时才算高风险（避免 S 参数抖动造成大量假相交）。

    - 没有重叠：无；
    - 面积 ≥1 dB·GHz 且带宽占比 ≥5%：中；
    - 面积 ≥5 dB·GHz 且带宽占比 ≥20%：高；
    - 其余有重叠的情况：低。
    """
    if area_db_ghz <= 0.0 and width_ratio <= 0.0:
        return "无"
    if (area_db_ghz >= RISK_AREA_THRESHOLDS[1]
            and width_ratio >= RISK_RATIO_THRESHOLDS[1]):
        return "高"
    if (area_db_ghz >= RISK_AREA_THRESHOLDS[0]
            and width_ratio >= RISK_RATIO_THRESHOLDS[0]):
        return "中"
    return "低"


def risk_advice(level: str) -> str:
    return {
        "无": "平滑后的 Gain_Capacity 始终高于 Gain，未出现明显重叠。",
        "低": "平滑容量与 Gain 只有少量重叠（面积或带宽不足），"
              "建议关注该频段的增益余量。",
        "中": "平滑容量与 Gain 有一定面积和带宽的重叠，存在自激/振荡风险，"
              "建议降低该频段增益或改善端口匹配。",
        "高": "平滑容量与 Gain 有较大面积、较宽频段的重叠，自激/振荡风险高，"
              "建议优先优化该频段（降增益 / 改善匹配 / 增加损耗）。",
    }.get(level, "")


# --------------------------------------------------------------------------
# S 参数文件
# --------------------------------------------------------------------------
def _detect_sparam_format(header_text: str) -> str:
    text = (header_text or "").lower()
    if "db" in text:
        return "dB"
    if re.search(r"(?<![a-z])ma(?![a-z])", text):
        return "MA"
    if re.search(r"(?<![a-z])ri(?![a-z])", text):
        return "RI"
    return "dB"


def read_sparam(path: str, label: str = "S") -> SParamCurve:
    """读取两列/三列 S 参数文本，返回频率(GHz) + 幅度(dB)。"""
    if not os.path.isfile(path):
        raise SwsError(f"{label} 文件不存在：{path}")
    lines = _read_lines(path)
    if not lines:
        raise SwsError(f"{label} 文件为空：{path}")

    header_lines = [ln for ln in lines if ln.lstrip().startswith(("#", "!"))]
    header_text = "\n".join(header_lines) if header_lines else "\n".join(lines[:3])
    unit = _detect_freq_unit(header_text)
    factor = _unit_factor(unit)
    data_format = _detect_sparam_format(header_text)

    points: list[tuple[float, float]] = []
    for line in lines:
        stripped = line.strip()
        if not stripped or stripped[0] in "#!":
            continue
        numbers: list[float] = []
        for token in _SPLIT_RE.split(stripped):
            if not token:
                continue
            try:
                numbers.append(float(token))
            except ValueError:
                numbers = []
                break
        if len(numbers) < 2:
            continue
        freq = numbers[0] * factor
        if len(numbers) >= 3 and data_format in ("MA", "RI"):
            if data_format == "MA":
                magnitude = numbers[1]
                if magnitude <= 0:
                    continue
                mag_db = 20.0 * math.log10(magnitude)
            else:
                magnitude = math.hypot(numbers[1], numbers[2])
                if magnitude <= 0:
                    continue
                mag_db = 20.0 * math.log10(magnitude)
        else:
            mag_db = numbers[1]
        if not (math.isfinite(freq) and math.isfinite(mag_db)):
            continue
        points.append((freq, mag_db))

    cleaned = dedup_points(points)
    if len(cleaned) < 2:
        raise SwsError(
            f"{label} 文件里没有足够的“频率 + 幅度”数据（至少 2 行）：{path}")

    return SParamCurve(
        label=label,
        path=path,
        freqs_ghz=[p[0] for p in cleaned],
        mags_db=[p[1] for p in cleaned],
        unit=unit or "GHz",
        data_format=data_format,
    )


# --------------------------------------------------------------------------
# TWT 结果 CSV
# --------------------------------------------------------------------------
def _find_column(headers: Sequence[str], words: Sequence[str],
                 exclude: Sequence[str] = ()) -> str:
    for word in words:
        for header in headers:
            low = header.lower()
            if word in low and not any(item in low for item in exclude):
                return header
    return ""


def read_twt_results(path: str) -> list[GainSeries]:
    """读取 TWT 结果 CSV，返回按曲线名称分组的输出功率曲线（频率 GHz）。"""
    if not os.path.isfile(path):
        raise SwsError(f"TWT 结果文件不存在：{path}")
    table = read_table(path)
    headers = table.headers
    if not headers:
        raise SwsError(f"TWT 结果文件没有表头：{path}")

    curve_col = _find_column(
        headers, ("曲线", "名称", "curve", "name", "case", "组合", "参数组"))
    freq_col = _find_column(headers, ("频率", "freq", "ghz", "hz"))
    power_col = _find_column(
        headers, ("输出功率", "功率", "power", "pout", "output"))

    remaining = [h for h in headers if h != curve_col]
    if not remaining:
        raise SwsError(f"TWT 结果文件列不足：{path}")
    if not freq_col:
        freq_col = remaining[0]
    if not power_col or power_col == freq_col:
        power_col = remaining[-1]
    if freq_col == power_col:
        raise SwsError(
            f"无法识别 TWT 结果里的“频率”和“输出功率”列（表头：{', '.join(headers)}）")

    unit = _detect_freq_unit(freq_col) or "GHz"
    factor = _unit_factor(unit)

    index = table.index_map()
    i_curve = index.get(curve_col, -1)
    i_freq = index[freq_col]
    i_power = index[power_col]

    stem = os.path.splitext(os.path.basename(path))[0]
    grouped: dict[str, list[tuple[float, float]]] = {}
    order: list[str] = []
    for row in table.rows:
        if len(row) <= max(i_freq, i_power):
            continue
        try:
            freq = float(row[i_freq]) * factor
            power = float(row[i_power])
        except ValueError:
            continue
        if not (math.isfinite(freq) and math.isfinite(power)) or power <= 0:
            continue
        name = row[i_curve].strip() if i_curve >= 0 and i_curve < len(row) else ""
        name = name or stem
        if name not in grouped:
            grouped[name] = []
            order.append(name)
        grouped[name].append((freq, power))

    series: list[GainSeries] = []
    for name in order:
        cleaned = dedup_points(grouped[name])
        if len(cleaned) < 2:
            continue
        series.append(GainSeries(
            name=name,
            freqs_ghz=[p[0] for p in cleaned],
            powers_w=[p[1] for p in cleaned],
            unit=unit,
        ))
    if not series:
        raise SwsError(
            f"TWT 结果文件里没有可用的“频率 + 输出功率”数据"
            f"（输出功率需大于 0）：{path}")
    return series


# --------------------------------------------------------------------------
# 风险分析
# --------------------------------------------------------------------------
def _find_crossings(freqs: Sequence[float], diff: Sequence[float]) -> list[Crossing]:
    """线性插值求出 diff 的零点（Gain 与 Gain_Capacity 的相交位置）。"""
    positions: list[float] = []
    for i in range(len(freqs) - 1):
        d0, d1 = diff[i], diff[i + 1]
        f0, f1 = freqs[i], freqs[i + 1]
        if d0 == 0.0:
            positions.append(f0)
        elif d1 == 0.0:
            positions.append(f1)
        elif d0 * d1 < 0:
            t = d0 / (d0 - d1)
            positions.append(f0 + t * (f1 - f0))
    crossings: list[Crossing] = []
    for freq in positions:
        if crossings and abs(freq - crossings[-1].freq_ghz) <= 1e-9:
            continue
        crossings.append(Crossing(freq_ghz=freq, gain_db=float("nan"),
                                  capacity_db=float("nan")))
    return crossings


def _risk_bands(freqs: Sequence[float], diff: Sequence[float],
                crossings: Sequence[Crossing]) -> list[tuple[float, float]]:
    edges = [freqs[0]]
    for crossing in crossings:
        if freqs[0] < crossing.freq_ghz < freqs[-1]:
            if crossing.freq_ghz - edges[-1] > 1e-9:
                edges.append(crossing.freq_ghz)
    if freqs[-1] - edges[-1] > 1e-9:
        edges.append(freqs[-1])
    if len(edges) < 2:
        return []

    bands: list[tuple[float, float]] = []
    for start, end in zip(edges, edges[1:]):
        if end - start <= 1e-12:
            continue
        mid = 0.5 * (start + end)
        if _interp(freqs, diff, mid) > 0:
            bands.append((start, end))
    return bands


def _positive_area(freqs: Sequence[float], diff: Sequence[float]) -> float:
    """diff 正部分的定积分（梯形法 + 三角形修正）。"""
    area = 0.0
    for i in range(len(freqs) - 1):
        d0, d1 = diff[i], diff[i + 1]
        width = freqs[i + 1] - freqs[i]
        if width <= 0:
            continue
        if d0 >= 0 and d1 >= 0:
            area += 0.5 * (d0 + d1) * width
        elif d0 > 0 > d1:
            area += 0.5 * d0 * width * d0 / (d0 - d1)
        elif d0 < 0 < d1:
            area += 0.5 * d1 * width * d1 / (d1 - d0)
    return area


def analyze_gain_series(name: str, freqs: Sequence[float], gain: Sequence[float],
                        capacity: Sequence[float],
                        capacity_raw: Sequence[float]) -> GainAnalysis:
    """对比一条 Gain 曲线与平滑容量曲线（原始容量只做展示/参考）。"""
    diff = [g - c for g, c in zip(gain, capacity)]
    crossings = _find_crossings(freqs, diff)
    for crossing in crossings:
        crossing.gain_db = float(_interp(freqs, gain, crossing.freq_ghz))
        crossing.capacity_db = float(_interp(freqs, capacity, crossing.freq_ghz))

    bands = _risk_bands(freqs, diff, crossings)
    area = _positive_area(freqs, diff)
    bandwidth = sum(end - start for start, end in bands)
    span = freqs[-1] - freqs[0]
    ratio = (bandwidth / span) if span > 0 else 0.0

    max_excess = max(diff)
    max_excess_freq = freqs[diff.index(max_excess)]
    min_margin = min(diff)
    min_margin_freq = freqs[diff.index(min_margin)]
    peak_gain = max(gain)
    peak_gain_freq = freqs[gain.index(peak_gain)]

    return GainAnalysis(
        name=name,
        freqs_ghz=list(freqs),
        gain_db=list(gain),
        capacity_db=list(capacity),
        diff_db=diff,
        capacity_raw_db=list(capacity_raw),
        crossings=crossings,
        risk_bands=bands,
        risk_area=area,
        risk_ratio=ratio,
        max_excess_db=max_excess,
        max_excess_freq=max_excess_freq,
        min_margin_db=min_margin,
        min_margin_freq=min_margin_freq,
        peak_gain_db=peak_gain,
        peak_gain_freq=peak_gain_freq,
        risk_level=classify_risk(area, ratio),
    )


def build_stability(label: str, pin_w: float, s11: SParamCurve, s22: SParamCurve,
                    gain_series: Sequence[GainSeries], *,
                    combo_index: int = 0, color: str = "",
                    loss_db: float = 0.0,
                    smooth_window_ghz: float = DEFAULT_SMOOTH_GHZ) -> StabilityResult:
    """在公共频率区间内计算 Gain_Capacity 与各条 Gain，并给出风险统计。

    ``Gain_Capacity = |S11| + |S22| + |Loss|``；Loss 是用户设定的恒定损耗（dB）。
    原始容量会随 S 参数抖动，因此再按 ``smooth_window_ghz`` 做滑动平均，
    得到用于风险判定的“虚 Gain_Capacity”（平滑容量）。
    """
    if pin_w <= 0:
        raise SwsError("输入功率 Pin 必须大于 0。")
    if not math.isfinite(loss_db):
        raise SwsError("恒定损耗 Loss 必须是有限数字（单位 dB）。")
    if not math.isfinite(smooth_window_ghz) or smooth_window_ghz < 0:
        raise SwsError("平滑窗口必须是大于等于 0 的有限数字（单位 GHz）。")
    if not gain_series:
        raise SwsError("没有可用的 TWT 增益数据。")

    loss = abs(float(loss_db))

    lo = max(s11.freqs_ghz[0], s22.freqs_ghz[0],
             min(item.freqs_ghz[0] for item in gain_series))
    hi = min(s11.freqs_ghz[-1], s22.freqs_ghz[-1],
             max(item.freqs_ghz[-1] for item in gain_series))
    if hi <= lo + _EPS:
        raise SwsError(
            "S11 / S22 / TWT 结果的频率范围没有重叠，无法比较增益容量。")

    grid = [lo]
    grid.extend(f for f in s11.freqs_ghz if lo + _EPS < f < hi - _EPS)
    grid.append(hi)

    capacity_raw = [
        abs(_interp(s11.freqs_ghz, s11.mags_db, f))
        + abs(_interp(s22.freqs_ghz, s22.mags_db, f))
        + loss
        for f in grid
    ]
    capacity_smooth = smooth_curve(grid, capacity_raw, smooth_window_ghz)

    warnings: list[str] = []
    for curve in (s11, s22):
        if curve.unit != "GHz":
            warnings.append(
                f"{curve.label} 频率单位 {curve.unit}，已换算为 GHz。")
    trimmed = (
        lo > s11.freqs_ghz[0] + _EPS or lo > s22.freqs_ghz[0] + _EPS
        or hi < s11.freqs_ghz[-1] - _EPS or hi < s22.freqs_ghz[-1] - _EPS
        or any(lo > item.freqs_ghz[0] + _EPS or hi < item.freqs_ghz[-1] - _EPS
               for item in gain_series)
    )
    if trimmed:
        warnings.append(
            f"三份数据频率范围不同，已取公共区间 {lo:.3f} ~ {hi:.3f} GHz。")

    analyses: list[GainAnalysis] = []
    for item in gain_series:
        if item.unit != "GHz":
            warnings.append(
                f"TWT 曲线「{item.name}」频率单位 {item.unit}，已换算为 GHz。")
        gain = [
            10.0 * math.log10(
                max(_interp(item.freqs_ghz, item.powers_w, f), 1e-30) / pin_w)
            for f in grid
        ]
        analyses.append(analyze_gain_series(item.name, grid, gain,
                                            capacity_smooth, capacity_raw))

    return StabilityResult(
        label=label,
        pin_w=pin_w,
        freqs_ghz=grid,
        capacity_db=capacity_smooth,
        series=analyses,
        loss_db=loss,
        smooth_window_ghz=float(smooth_window_ghz),
        s11_path=s11.path,
        s22_path=s22.path,
        twt_path="",
        combo_index=combo_index,
        color=color,
        warnings=warnings,
    )


def analyze_combo(label: str, s11_path: str, s22_path: str, twt_path: str,
                  pin_w: float = DEFAULT_PIN_W, loss_db: float = 0.0, *,
                  combo_index: int = 0, color: str = "",
                  smooth_window_ghz: float = DEFAULT_SMOOTH_GHZ) -> StabilityResult:
    """读取三份文件并完成一个参数组合的稳定性分析。"""
    s11 = read_sparam(s11_path, "S11")
    s22 = read_sparam(s22_path, "S22")
    gain_series = read_twt_results(twt_path)
    result = build_stability(label, pin_w, s11, s22, gain_series,
                             combo_index=combo_index, color=color,
                             loss_db=loss_db,
                             smooth_window_ghz=smooth_window_ghz)
    result.twt_path = twt_path
    return result


# --------------------------------------------------------------------------
# 文本摘要 / 导出
# --------------------------------------------------------------------------
def _fmt_freq_list(values: Sequence[float], limit: int = 10) -> str:
    if not values:
        return "无"
    shown = [f"{v:.3f}" for v in values[:limit]]
    text = ", ".join(shown)
    if len(values) > limit:
        text += f" …（仅列前 {limit} 处）"
    return text


def format_stability_summary(result: StabilityResult) -> str:
    """一个参数组合的完整文字报告。"""
    lines = [
        f"参数组合{result.combo_index}（{result.label}）",
        f"  S11      : {os.path.basename(result.s11_path)}",
        f"  S22      : {os.path.basename(result.s22_path)}",
        f"  TWT 结果 : {os.path.basename(result.twt_path)}",
        f"  Pin      : {result.pin_w:g} W",
        f"  Loss     : {result.loss_db:g} dB（恒定损耗，计入容量）",
        "  平滑窗口 : " + (f"{result.smooth_window_ghz:g} GHz"
                          "（虚 Gain_Capacity，用于风险判定）"
                          if result.smooth_window_ghz > 0
                          else "0（不光滑，直接用原始容量）"),
        f"  公共频率 : {result.freqs_ghz[0]:.3f} ~ {result.freqs_ghz[-1]:.3f} GHz"
        f"（{len(result.freqs_ghz)} 点）",
        f"  风险等级 : {result.risk_level}",
    ]

    for analysis in result.series:
        raw_range = ("无" if not analysis.capacity_raw_db else
                     f"{min(analysis.capacity_raw_db):.3f} ~ "
                     f"{max(analysis.capacity_raw_db):.3f} dB")
        lines.extend([
            "",
            f"  — 曲线「{analysis.name}」—",
            f"    Gain 范围         : {min(analysis.gain_db):.3f} ~ "
            f"{analysis.peak_gain_db:.3f} dB（峰值 @ {analysis.peak_gain_freq:.3f} GHz）",
            f"    平滑容量范围      : {min(analysis.capacity_db):.3f} ~ "
            f"{max(analysis.capacity_db):.3f} dB",
            f"    原始容量范围      : {raw_range}",
            f"    相交点            : {analysis.n_crossings} 处",
        ])
        if analysis.crossings:
            lines.append(
                f"    相交位置          : "
                f"{_fmt_freq_list([c.freq_ghz for c in analysis.crossings], 8)} GHz")
        lines.extend([
            f"    相交区域          : {analysis.n_risk_bands} 段"
            + (f"，总宽 {analysis.risk_bandwidth:.3f} GHz" if analysis.risk_bands else ""),
            f"    相交带宽占比      : {analysis.risk_ratio * 100:.1f} %",
            f"    相交面积          : {analysis.risk_area:.4f} dB·GHz",
            f"    最大超出          : {analysis.max_excess_db:+.3f} dB "
            f"@ {analysis.max_excess_freq:.3f} GHz",
            f"    最小裕量          : {analysis.min_margin_db:+.3f} dB "
            f"@ {analysis.min_margin_freq:.3f} GHz",
            f"    曲线风险等级      : {analysis.risk_level}",
        ])
        if analysis.risk_bands:
            bands = ", ".join(f"{a:.3f}~{b:.3f}" for a, b in analysis.risk_bands[:5])
            if len(analysis.risk_bands) > 5:
                bands += " …"
            lines.append(f"    相交频段          : {bands} GHz")

    lines.append("")
    lines.append(f"  提示: {risk_advice(result.risk_level)}")
    for warning in result.warnings:
        lines.append(f"  注意: {warning}")
    return "\n".join(lines)


def format_comparison(results: Sequence[StabilityResult]) -> str:
    """多个参数组合的横向对比（结果按传入顺序）。"""
    if len(results) < 2:
        return ""
    lines = ["", "=" * 46, "参数组合对比", "=" * 46]
    for result in results:
        lines.append(
            f"  组合{result.combo_index}: Pin {result.pin_w:g} W / "
            f"Loss {result.loss_db:g} dB / "
            f"平滑 {result.smooth_window_ghz:g} GHz | 风险 {result.risk_level} | "
            f"相交 {result.n_crossings} 处 / {result.n_risk_bands} 段 | "
            f"面积 {result.risk_area:.4f} dB·GHz")
    worst = max(results,
                key=lambda item: (item.risk_area, item.n_risk_bands,
                                  item.n_crossings))
    lines.append(
        f"  结论：参数组合{worst.combo_index} 的相交面积最大"
        f"（{worst.risk_area:.4f} dB·GHz，{worst.n_risk_bands} 段 / "
        f"{worst.n_crossings} 处），风险最高。")
    return "\n".join(lines)


def export_analysis_csv(results: Sequence[StabilityResult], path: str) -> int:
    """把各组合、各曲线的逐点对比导出为 CSV，返回写出的数据行数。"""
    import csv

    rows_written = 0
    with open(path, "w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow([
            "参数组合", "Loss (dB)", "平滑窗口 (GHz)", "曲线名称", "频率 (GHz)",
            "Gain (dB)", "Gain_Capacity 平滑 (dB)", "Gain_Capacity 原始 (dB)",
            "增益裕量 (dB)", "风险 (1=Gain>平滑容量)",
        ])
        for result in results:
            for analysis in result.series:
                for i, freq in enumerate(analysis.freqs_ghz):
                    diff = analysis.diff_db[i]
                    raw = (analysis.capacity_raw_db[i]
                           if i < len(analysis.capacity_raw_db)
                           else analysis.capacity_db[i])
                    writer.writerow([
                        result.combo_index,
                        f"{result.loss_db:.10g}",
                        f"{result.smooth_window_ghz:.10g}",
                        analysis.name,
                        f"{freq:.10g}",
                        f"{analysis.gain_db[i]:.10g}",
                        f"{analysis.capacity_db[i]:.10g}",
                        f"{raw:.10g}",
                        f"{diff:.10g}",
                        1 if diff > 0 else 0,
                    ])
                    rows_written += 1
    return rows_written
