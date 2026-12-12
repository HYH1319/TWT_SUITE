# -*- coding: utf-8 -*-
"""列名识别、频率列换算、数值格式化。"""

from __future__ import annotations

import math
import re
from typing import Optional

from .csv_table import Table
from .errors import SwsError

UNIT_TO_HZ = {"Hz": 1.0, "kHz": 1e3, "MHz": 1e6, "GHz": 1e9, "THz": 1e12}

# re(Mode(1)) / re(mode(2)) / re(Mode2) / re(Mode(2))/5 ……
FREQ_RE = re.compile(r"re\s*\(\s*mode\s*\(?\s*(\d+)\s*\)?\s*\)", re.IGNORECASE)


def detect_freq_column(headers: list[str]) -> str:
    """找到 re(Mode(n)) 形式的频率列；有多个时优先阶数小的。"""
    found: list[tuple[int, str]] = []
    for header in headers:
        match = FREQ_RE.search(header)
        if match:
            found.append((int(match.group(1)), header))
    if not found:
        return ""
    found.sort()
    return found[0][1]


def analyze_freq_header(name: str) -> tuple[str, float, str]:
    """
    解析频率列名里的“基准名 / 比例因子 / 单位”。

    re(Mode(2))/5 []   -> ("re(Mode(2))", 5.0, "Hz")
    re(mode(1))*10 []  -> ("re(mode(1))", 0.1, "Hz")
    re(Mode(1)) [GHz]  -> ("re(Mode(1))", 1.0, "GHz")
    """
    match = FREQ_RE.search(name)
    if not match:
        return name, 1.0, _detect_unit(name)
    base = name[: match.end()].strip()
    rest = name[match.end():]
    factor = 1.0
    scale = re.match(r"\s*([*/])\s*([0-9]*\.?[0-9]+(?:[eE][+-]?\d+)?)", rest)
    if scale:
        value = float(scale.group(2))
        if value != 0:
            factor = value if scale.group(1) == "/" else 1.0 / value
    return base, factor, _detect_unit(name)


def _detect_unit(name: str) -> str:
    match = re.search(r"\[\s*(Hz|kHz|MHz|GHz|THz)\s*\]", name, re.IGNORECASE)
    if not match:
        match = re.search(r"(?<![A-Za-z])(THz|GHz|MHz|kHz|Hz)(?![A-Za-z])", name)
    if match:
        for unit in UNIT_TO_HZ:
            if unit.lower() == match.group(1).lower():
                return unit
    return "Hz"


def detect_phi_column(headers: list[str]) -> str:
    for header in headers:
        if header.strip().lower() == "$phi [rad]":
            return header
    for header in headers:
        if "phi" in header.lower():
            return header
    return ""


def parameter_columns(headers: list[str], phi_column: str = "") -> list[str]:
    """
    返回 ``$phi`` 之前的列，也就是“参数组”。

    - ``phi_column`` 为空或不在表头中时自动识别 phi 列；
    - phi 不存在或就在第一列时返回空列表（表示没有参数列，只有一个单元）。
    """
    phi = phi_column if phi_column in headers else detect_phi_column(headers)
    if not phi:
        return []
    index = headers.index(phi)
    return headers[:index]


def detect_by_keyword(headers: list[str], *words: str, exclude: tuple[str, ...] = ()) -> str:
    lowered = [header.lower() for header in headers]
    for word in words:
        for header, low in zip(headers, lowered):
            if word in low and not any(x in low for x in exclude):
                return header
    return ""


def resolve_column(table: Table, preferred: str, keyword: str, label: str) -> str:
    if preferred and preferred in table.headers:
        return preferred
    guess = (detect_phi_column(table.headers) if keyword == "phi"
             else detect_by_keyword(table.headers, keyword))
    if guess:
        return guess
    raise SwsError(f"{label} 中找不到包含 “{keyword}” 的列。可用列：{', '.join(table.headers)}")


def fmt_num(value: Optional[float], digits: int = 12) -> str:
    if value is None:
        return ""
    try:
        if math.isnan(value) or math.isinf(value):
            return ""
    except TypeError:
        return str(value)
    return f"{value:.{digits}g}"


def fmt_key_value(value) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        if value.is_integer():
            return str(int(value))
        return f"{value:.10g}"
    return str(value)
