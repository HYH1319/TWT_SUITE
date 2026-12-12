# -*- coding: utf-8 -*-
"""CSV 读取：自动处理 BOM、分隔符、引号、UTF-8 / GBK。"""

from __future__ import annotations

import csv
from dataclasses import dataclass

from .errors import SwsError


@dataclass
class Table:
    headers: list[str]
    rows: list[list[str]]
    path: str = ""

    def index_map(self) -> dict[str, int]:
        return {h: i for i, h in enumerate(self.headers)}


def _detect_encoding(path: str) -> str:
    for enc in ("utf-8-sig", "gbk"):
        try:
            with open(path, "r", encoding=enc) as fh:
                fh.read(65536)
            return enc
        except (UnicodeDecodeError, UnicodeError):
            continue
    return "utf-8-sig"


def _sniff_delimiter(sample: str) -> str:
    line = ""
    for candidate in sample.splitlines():
        if candidate.strip():
            line = candidate
            break
    counts = {d: line.count(d) for d in (",", ";", "\t")}
    best = max(counts, key=counts.get)
    return best if counts[best] > 0 else ","


def _normalize_headers(raw_headers: list[str]) -> list[str]:
    headers: list[str] = []
    seen: dict[str, int] = {}
    for i, cell in enumerate(raw_headers):
        name = str(cell).strip().strip('"').strip()
        if not name:
            name = f"col{i + 1}"
        if name in seen:
            seen[name] += 1
            name = f"{name}#{seen[name]}"
        else:
            seen[name] = 1
        headers.append(name)
    return headers


def read_table(path: str) -> Table:
    """读取整张 CSV（含表头与数据行）。"""
    enc = _detect_encoding(path)
    with open(path, "r", encoding=enc, errors="replace", newline="") as fh:
        sample = fh.read(16384)
        fh.seek(0)
        reader = csv.reader(fh, delimiter=_sniff_delimiter(sample))
        raw = [row for row in reader if row and any(str(c).strip() for c in row)]
    if not raw:
        raise SwsError(f"文件为空：{path}")
    headers = _normalize_headers(raw[0])
    rows = [[str(c).strip() for c in row] for row in raw[1:]]
    return Table(headers, rows, path)


def read_headers(path: str) -> list[str]:
    """只读表头，避免为了刷新下拉框而解析整个大文件。"""
    enc = _detect_encoding(path)
    with open(path, "r", encoding=enc, errors="replace", newline="") as fh:
        sample = fh.read(16384)
        fh.seek(0)
        reader = csv.reader(fh, delimiter=_sniff_delimiter(sample))
        for row in reader:
            if row and any(str(c).strip() for c in row):
                return _normalize_headers(row)
    raise SwsError(f"文件为空：{path}")
