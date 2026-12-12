#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
SWS 色散表 + PIC 电子能量分布 —— 统一工具（兼容入口）
======================================================

实际代码已拆分为 ``sws_pic_suite`` 包：

    sws_pic_suite/
      core/     数据与算法（CSV、列识别、插值、SWS、PIC、稳定性分析），不依赖 tkinter
      ui/       公共控件 + 各功能模块（sws_tab.py / pic_tab.py / stability_tab.py）+ 注册表
      app.py    总体框架：Notebook、状态栏、按注册表装载模块
      cli.py    命令行入口

本文件保留原来的命令：

    python sws_pic_studio.py
    python sws_pic_studio.py --pic --file "PIC Frame.txt" --lo 92.2 --hi 94.0 --out e.csv

也可以直接用包入口：

    python -m sws_pic_suite

依赖：Python 3.8+、tkinter；matplotlib 可选；不需要 pandas。
"""

from __future__ import annotations

import sys

from sws_pic_suite.cli import main
from sws_pic_suite.core import (
    COMBO_COLORS,
    DEFAULT_PIN_W,
    DUP_TOL_HZ,
    FREQ_RE,
    UNIT_TO_HZ,
    StabilityResult,
    SwsConfig,
    SwsError,
    SwsResult,
    Table,
    analyze_combo,
    analyze_freq_header,
    build_histogram,
    build_stability,
    build_sws,
    classify_risk,
    dedup_points,
    detect_by_keyword,
    detect_freq_column,
    detect_phi_column,
    draw_stability_axes,
    export_analysis_csv,
    export_energy_csv,
    export_histogram_csv,
    fmt_key_value,
    fmt_num,
    format_comparison,
    format_stability_summary,
    interp_at,
    load_energies,
    make_grid,
    make_summary,
    percentile,
    read_headers,
    read_sparam,
    read_table,
    read_twt_results,
    resolve_column,
    risk_advice,
    sort_unit_keys,
)

__all__ = [
    "COMBO_COLORS",
    "DEFAULT_PIN_W",
    "DUP_TOL_HZ",
    "FREQ_RE",
    "UNIT_TO_HZ",
    "Table",
    "SwsError",
    "SwsConfig",
    "SwsResult",
    "StabilityResult",
    "analyze_combo",
    "analyze_freq_header",
    "build_histogram",
    "build_stability",
    "build_sws",
    "classify_risk",
    "dedup_points",
    "detect_by_keyword",
    "detect_freq_column",
    "detect_phi_column",
    "draw_stability_axes",
    "export_analysis_csv",
    "export_energy_csv",
    "export_histogram_csv",
    "fmt_key_value",
    "fmt_num",
    "format_comparison",
    "format_stability_summary",
    "interp_at",
    "load_energies",
    "make_grid",
    "make_summary",
    "main",
    "percentile",
    "read_headers",
    "read_sparam",
    "read_table",
    "read_twt_results",
    "resolve_column",
    "risk_advice",
    "sort_unit_keys",
]


if __name__ == "__main__":
    sys.exit(main())
