# -*- coding: utf-8 -*-
"""SWS：三张 CSV → 每单元 MER 表 + 单元索引（含频率插值）。

本模块只做数据计算和文件输出，不依赖 tkinter。
"""

from __future__ import annotations

import csv
import math
import os
import re
from dataclasses import dataclass, field
from typing import Callable, Optional

from .columns import (
    UNIT_TO_HZ,
    detect_by_keyword,
    fmt_key_value,
    parameter_columns,
    resolve_column,
)
from .csv_table import Table, read_table
from .errors import SwsError
from .interpolation import (
    DUP_TOL_HZ,
    dedup_points,
    interp_at,
    make_grid,
    sort_unit_keys,
)

ROUND_DIGITS = 6


@dataclass
class SwsConfig:
    freq_file: str = ""
    zk_file: str = ""
    vpc_file: str = ""

    freq_column: str = "re(Mode(1)) []"
    freq_factor: float = 1.0          # 原始值 × factor × 单位系数 = Hz
    freq_unit: str = "Hz"

    phi_column: str = "$phi [rad]"
    zk_column: str = "zk_AVEG []"
    vpc_column: str = "vpc_mode2 []"

    loss_file: str = ""
    loss_column: str = ""
    loss_constant: float = 0.0

    # [(列名, 是否升序), ...]，顺序即排序优先级；长度可以是 1、2、3 …
    key_columns: list = field(default_factory=list)

    step_ghz: float = 1.0             # 0 表示不插值
    align_output_grid: bool = False   # 先把输出网格对齐到步长，再在该网格上插值
    align_start: bool = False         # 浮点模式下起点向上对齐到步长整数倍
    align_end: bool = False           # 浮点模式下终点向下对齐到步长整数倍
    include_end: bool = True          # 浮点模式下额外保留原始末端频点

    out_dir: str = "unit_tables"
    prefix: str = "MER_with_interpolation_SESAN"
    filename_template: str = "{prefix}{index}_{a},{b}_{c}"
    start_index: int = 0
    index_letters: bool = False       # True: 文件编号用 A/B/C… 而不是 0/1/2…
    overwrite: bool = True

    out_freq_header: str = "re(Mode(1))"
    out_zk_header: str = "#Zk_Abs"
    out_loss_header: str = "0"
    out_vpc_header: str = "vpc"
    out_freq_unit: str = "GHz"


@dataclass
class SwsResult:
    out_dir: str
    index_headers: list
    index_rows: list
    written: int
    skipped: int
    warnings: list


def _collect_series(table: Table, key_cols: list[str], phi_col: str, value_col: str,
                    label: str, log: Callable[[str], None],
                    transform: Optional[Callable[[float], float]] = None) -> dict:
    """{键元组: {phi: 值}}，键和 phi 都四舍五入到 6 位。"""
    idx = table.index_map()
    try:
        key_indexes = [idx[c] for c in key_cols]
        phi_index = idx[phi_col]
        value_index = idx[value_col]
    except KeyError as exc:
        raise SwsError(f"{label} 缺少列：{exc}") from exc

    data: dict[tuple, dict[float, float]] = {}
    skipped = 0
    duplicates = 0
    need = max(key_indexes + [phi_index, value_index])
    for row in table.rows:
        if len(row) <= need:
            skipped += 1
            continue
        try:
            key_values = []
            for i in key_indexes:
                key_value = float(row[i])
                if not math.isfinite(key_value):
                    raise ValueError
                key_values.append(round(key_value, ROUND_DIGITS))
            phi = float(row[phi_index])
            value = float(row[value_index])
            if not math.isfinite(phi) or not math.isfinite(value):
                raise ValueError
            phi = round(phi, ROUND_DIGITS)
        except (TypeError, ValueError):
            skipped += 1
            continue
        if transform is not None:
            value = transform(value)
            if not math.isfinite(value):
                skipped += 1
                continue
        bucket = data.setdefault(tuple(key_values), {})
        if phi in bucket:
            duplicates += 1
        bucket[phi] = value

    if skipped:
        log(f"[{label}] 跳过 {skipped} 行（无法解析键值 / phi / 数值）")
    if duplicates:
        log(f"[{label}] 提示：{duplicates} 行 (键, phi) 重复，已保留最后一条")
    return data


def _distinct_values(table: Table, column: str) -> set[str]:
    index = table.index_map().get(column)
    if index is None:
        return set()
    values: set[str] = set()
    for row in table.rows:
        if index < len(row):
            value = row[index].strip()
            if value:
                values.add(value)
    return values


def _report_extra_parameters(log: Callable[[str], None], label: str, table: Table,
                             phi_column: str, key_names: list[str]) -> list[str]:
    """
    检查某个文件 $phi 之前、但没有被选为共享键的列。

    - 常量列（如 Zk 表里恒为 0 的 Phase [deg]）：没有分组意义，直接忽略；
    - 非常量列：无法跨文件对齐，给出警告（同一 (键, phi) 会保留最后一条）。
    """
    warnings: list[str] = []
    extras = [name for name in parameter_columns(table.headers, phi_column)
              if name not in key_names]
    for column in extras:
        values = _distinct_values(table, column)
        if len(values) <= 1:
            shown = next(iter(values)) if values else "(空)"
            log(f"[忽略] {label} 额外列 {column}={shown}（常量，无分组意义）")
        else:
            message = (f"{label} 额外列 {column} 有 {len(values)} 个取值，"
                       f"但未出现在所有文件中；仅按共享键合并，可能丢失该维度")
            warnings.append(message)
            log(f"[警告] {message}")
    return warnings


def _unit_rows(freq_map: dict, zk_map: dict, vpc_map: dict, loss_map: Optional[dict],
               cfg: SwsConfig) -> tuple[list[tuple], list[str]]:
    """
    返回 [(f_hz, zk, vpc, loss), ...] 和警告列表。

    step > 0：在频率轴上等间隔插值；
    step = 0：保持原始 phi 顺序，不做插值（兼容旧脚本）。
    """
    warnings: list[str] = []
    step_hz = float(cfg.step_ghz) * 1e9
    phis = sorted(freq_map)
    freqs = [freq_map[p] for p in phis]
    fmin, fmax = min(freqs), max(freqs)

    non_monotonic = any(
        freqs[i + 1] < freqs[i] - DUP_TOL_HZ for i in range(len(freqs) - 1)
    )
    if non_monotonic:
        warnings.append("频率随 phi 非单调（存在回折），插值按频率排序处理")

    loss_const = float(cfg.loss_constant)
    # 在与输出列相同的单位下做插值（默认 GHz），与人工参考表 MERS.csv 的计算方式一致，
    # 避免 Hz 大数带来的最后几位浮点差异。
    unit = UNIT_TO_HZ.get(cfg.out_freq_unit, 1e9)

    if step_hz > 0:
        if cfg.align_output_grid:
            # 与 MERS.csv 一致：先得到整数/步长网格，
            # 再在这些输出频率上直接插值 Zk/Vpc。
            grid = make_grid(fmin, fmax, step_hz, align_start=True,
                             align_end=True, include_end=False)
        else:
            grid = make_grid(fmin, fmax, step_hz, cfg.align_start,
                             cfg.align_end, cfg.include_end)

        def build_points(source: Optional[dict]) -> list[tuple[float, float]]:
            if source is None:
                return []
            return dedup_points([
                (freq_map[p] / unit, source.get(p))
                for p in phis
                if source.get(p) is not None
            ])

        zk_points = build_points(zk_map)
        vpc_points = build_points(vpc_map)
        loss_points = build_points(loss_map)

        rows = []
        for freq in grid:
            x = freq / unit
            rows.append((
                freq,
                interp_at(zk_points, x),
                interp_at(vpc_points, x),
                interp_at(loss_points, x) if loss_map is not None else loss_const,
            ))
        return rows, warnings

    rows = []
    for phi in phis:
        rows.append((
            freq_map[phi],
            zk_map.get(phi),
            vpc_map.get(phi),
            loss_map.get(phi) if loss_map is not None else loss_const,
        ))
    return rows, warnings


def _index_label(number: int) -> str:
    """0 -> A, 1 -> B, …, 25 -> Z, 26 -> AA。"""
    label = ""
    value = int(number) + 1
    while value > 0:
        value, remainder = divmod(value - 1, 26)
        label = chr(ord("A") + remainder) + label
    return label


_TEMPLATE_TOKEN_RE = re.compile(r"\{([a-zA-Z_]+)\}")


def _render_filename(cfg: SwsConfig, index_text: str, key_values: tuple) -> str:
    """
    按文件名模板生成文件名主体（不含 .csv）。

    可用变量：
      {prefix}   文件名前缀
      {index}    编号（0/1/2… 或 A/B/C…）
      {params}   全部参数值，逗号分隔：1.0,0.2,0.1
      {params_}  全部参数值，下划线分隔：1.0_0.2_0.1
      {a}{b}{c}… 第 1/2/3… 个参数值
    """
    params = [fmt_key_value(value) for value in key_values]
    mapping = {
        "prefix": cfg.prefix,
        "index": index_text,
        "params": ",".join(params),
        "params_": "_".join(params),
    }
    for i in range(26):
        mapping[chr(ord("a") + i)] = params[i] if i < len(params) else ""

    template = (cfg.filename_template or "{prefix}{index}").strip()

    def replace(match):
        token = match.group(1)
        if token not in mapping:
            raise SwsError(f"文件名模板中有未知变量：{{{token}}}")
        return mapping[token]

    stem = _TEMPLATE_TOKEN_RE.sub(replace, template)

    # 如果模板只引用了 a/b/c… 中的前几个，把剩余参数自动补在后面，避免同名覆盖
    positional = [token for token in _TEMPLATE_TOKEN_RE.findall(template)
                  if len(token) == 1 and "a" <= token <= "z"]
    if (positional and "{params}" not in template and "{params_}" not in template):
        highest = max(ord(token) - ord("a") for token in positional)
        if highest + 1 < len(params):
            remainder = "_".join(params[highest + 1:])
            stem += "_" + remainder

    # 模板里某些参数不存在时，清掉残留的连续分隔符
    stem = re.sub(r"[,_]{2,}", lambda m: "_" if "_" in m.group(0) else ",", stem)
    stem = stem.strip(",_ ")
    if stem.lower().endswith(".csv"):
        stem = stem[:-4]
    stem = re.sub(r'[<>:"/\\|?*]', "_", stem)
    if not stem:
        stem = f"{cfg.prefix}{index_text}"
    return stem


def _fmt_precise(value: Optional[float]) -> str:
    """用 repr 输出 double 的最短往返表示，保证读回来后是同一个浮点数。"""
    if value is None:
        return ""
    text = repr(float(value))
    if text.endswith(".0"):
        text = text[:-2]
    return text


def _write_unit_csv(path: str, cfg: SwsConfig, rows: list[tuple]) -> None:
    divisor = UNIT_TO_HZ.get(cfg.out_freq_unit, 1e9)
    with open(path, "w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow([cfg.out_freq_header, cfg.out_zk_header,
                         cfg.out_loss_header, cfg.out_vpc_header])
        for freq_hz, zk, vpc, loss in rows:
            writer.writerow([
                _fmt_precise(freq_hz / divisor),
                _fmt_precise(zk),
                _fmt_precise(loss),
                _fmt_precise(vpc),
            ])


def build_sws(cfg: SwsConfig,
              log: Optional[Callable[[str], None]] = None,
              progress: Optional[Callable[[int, int], None]] = None) -> SwsResult:
    """按配置处理三张 CSV，写出每个单元的 MER 表和单元索引。"""
    log = log or (lambda _msg: None)
    progress = progress or (lambda _done, _total: None)

    for label, path in (("频率", cfg.freq_file), ("Zk", cfg.zk_file), ("Vpc", cfg.vpc_file)):
        if not path or not os.path.isfile(path):
            raise SwsError(f"{label} 文件不存在：{path}")

    key_names = [name for name, _asc in cfg.key_columns]
    if len(set(key_names)) != len(key_names):
        raise SwsError("单元键值列中存在重复项。")
    if not key_names:
        log("未选择键值列：$phi 之前没有公共参数列，按单个单元处理")

    if cfg.freq_unit not in UNIT_TO_HZ:
        raise SwsError(f"未知的频率单位：{cfg.freq_unit}")
    if cfg.out_freq_unit not in UNIT_TO_HZ:
        raise SwsError(f"未知的输出频率单位：{cfg.out_freq_unit}")
    if not math.isfinite(float(cfg.freq_factor)) or float(cfg.freq_factor) <= 0:
        raise SwsError("频率换算系数必须是大于 0 的有限数字。")
    if not math.isfinite(float(cfg.step_ghz)) or float(cfg.step_ghz) < 0:
        raise SwsError("频率间隔必须是大于等于 0 的有限数字。")

    freq_table = read_table(cfg.freq_file)
    zk_table = read_table(cfg.zk_file)
    vpc_table = read_table(cfg.vpc_file)
    log(f"读取完成：频率 {len(freq_table.rows)} 行 / "
        f"Zk {len(zk_table.rows)} 行 / Vpc {len(vpc_table.rows)} 行")

    # ---- 列解析与校验 ----
    if cfg.freq_column not in freq_table.headers:
        raise SwsError(f"频率文件中没有列「{cfg.freq_column}」。")
    if cfg.zk_column not in zk_table.headers:
        raise SwsError(f"Zk 文件中没有列「{cfg.zk_column}」。")
    if cfg.vpc_column not in vpc_table.headers:
        raise SwsError(f"Vpc 文件中没有列「{cfg.vpc_column}」。")

    for label, table in (("频率文件", freq_table), ("Zk 文件", zk_table), ("Vpc 文件", vpc_table)):
        missing = [name for name in key_names if name not in table.headers]
        if missing:
            raise SwsError(f"{label} 缺少键值列：{', '.join(missing)}")

    phi_freq = resolve_column(freq_table, cfg.phi_column, "phi", "频率文件")
    phi_zk = resolve_column(zk_table, cfg.phi_column, "phi", "Zk 文件")
    phi_vpc = resolve_column(vpc_table, cfg.phi_column, "phi", "Vpc 文件")

    loss_table: Optional[Table] = None
    phi_loss = ""
    loss_col = ""
    if cfg.loss_file:
        if not os.path.isfile(cfg.loss_file):
            raise SwsError(f"损耗文件不存在：{cfg.loss_file}")
        loss_table = read_table(cfg.loss_file)
        missing = [name for name in key_names if name not in loss_table.headers]
        if missing:
            raise SwsError(f"损耗文件缺少键值列：{', '.join(missing)}")
        phi_loss = resolve_column(loss_table, cfg.phi_column, "phi", "损耗文件")
        if cfg.loss_column and cfg.loss_column in loss_table.headers:
            loss_col = cfg.loss_column
        else:
            loss_col = detect_by_keyword(loss_table.headers, "loss", "atten", "db")
            if not loss_col:
                raise SwsError(
                    f"损耗文件中找不到损耗列。可用列：{', '.join(loss_table.headers)}")

    # ---- 参数组（$phi 之前的列）与额外列检查 ----
    warnings: list[str] = []
    group_parts = []
    for label, table, phi_column in (
        ("频率", freq_table, phi_freq),
        ("Zk", zk_table, phi_zk),
        ("Vpc", vpc_table, phi_vpc),
    ):
        params = parameter_columns(table.headers, phi_column)
        group_parts.append(f"{label}: {', '.join(params) if params else '无'}")
        warnings.extend(_report_extra_parameters(log, label, table, phi_column, key_names))
    if loss_table is not None:
        params = parameter_columns(loss_table.headers, phi_loss)
        group_parts.append(f"损耗: {', '.join(params) if params else '无'}")
        warnings.extend(_report_extra_parameters(log, "损耗", loss_table, phi_loss, key_names))
    log("[参数组（phi 之前）] " + " | ".join(group_parts))
    if key_names:
        log(f"[共享键值列] {', '.join(key_names)}")
    else:
        log("[共享键值列] 无（单个单元）")

    # ---- 读数据 ----
    hz_factor = float(cfg.freq_factor) * UNIT_TO_HZ[cfg.freq_unit]
    freq_data = _collect_series(freq_table, key_names, phi_freq, cfg.freq_column, "频率", log,
                                transform=lambda v: v * hz_factor)
    zk_data = _collect_series(zk_table, key_names, phi_zk, cfg.zk_column, "Zk", log)
    vpc_data = _collect_series(vpc_table, key_names, phi_vpc, cfg.vpc_column, "Vpc", log)
    loss_data = (_collect_series(loss_table, key_names, phi_loss, loss_col, "损耗", log)
                 if loss_table is not None else None)

    all_keys = set(freq_data) | set(zk_data) | set(vpc_data)
    if loss_data:
        all_keys |= set(loss_data)
    if not all_keys:
        raise SwsError("三张表中没有读到任何有效的单元键值，请检查列选择。")

    directions = [asc for _name, asc in cfg.key_columns]
    sorted_keys = sort_unit_keys(list(all_keys), directions)

    order_text = " > ".join(
        f"{name}{'↑' if asc else '↓'}" for name, asc in cfg.key_columns
    )
    if key_names:
        log(f"共 {len(sorted_keys)} 个单元；键序列：{order_text}")
    else:
        log(f"共 {len(sorted_keys)} 个单元；未选择键值列")
    if float(cfg.step_ghz) > 0:
        if cfg.align_output_grid:
            log(f"频率网格：从 ceil(fmin) 到 floor(fmax)，步长 "
                f"{float(cfg.step_ghz):g} GHz；Zk/Vpc 直接在该网格上插值")
        else:
            log(f"插值间隔：{float(cfg.step_ghz):g} GHz（从浮点 fmin 起步）")
    else:
        log("插值间隔为 0：保持原始 phi 采样，不做插值")

    out_dir = os.path.abspath(os.path.expanduser(cfg.out_dir or "unit_tables"))
    try:
        os.makedirs(out_dir, exist_ok=True)
    except OSError as exc:
        raise SwsError(f"无法创建输出目录：{out_dir}\n{exc}") from exc

    index_headers = ["编号"] + key_names + ["数据状态", "点数", "频率范围(GHz)", "表名", "文件"]
    index_rows: list[dict] = []
    written = 0
    skipped = 0
    total = len(sorted_keys)
    used_filenames: set[str] = set()

    for position, key in enumerate(sorted_keys):
        unit_id = int(cfg.start_index) + position
        suffix = _index_label(unit_id) if cfg.index_letters else str(unit_id)
        stem = _render_filename(cfg, suffix, key)
        filename = f"{stem}.csv"
        if filename in used_filenames:
            raise SwsError(
                f"文件名模板产生了重复文件名：{filename}；"
                f"请加入 {{index}} 或 {{params}} 以保证每个参数组唯一。")
        used_filenames.add(filename)
        path = os.path.join(out_dir, filename)

        key_fields = {name: fmt_key_value(value) for name, value in zip(key_names, key)}
        key_text = ", ".join(f"{name}={value}" for name, value in key_fields.items())

        freq_map = freq_data.get(key, {})
        zk_map = zk_data.get(key, {})
        vpc_map = vpc_data.get(key, {})
        loss_map = loss_data.get(key) if loss_data is not None else None

        status = [
            "频率✓" if freq_map else "频率✗",
            "Zk✓" if zk_map else "Zk✗",
            "vpc✓" if vpc_map else "vpc✗",
        ]

        if not freq_map:
            status.append("无频率数据，未生成")
            index_rows.append({
                "编号": unit_id,
                **key_fields,
                "数据状态": " | ".join(status),
                "点数": 0,
                "频率范围(GHz)": "",
                "表名": stem,
                "文件": "",
            })
            skipped += 1
            warnings.append(f"{stem}: {key_text} 缺少频率数据，未生成")
            log(f"[跳过] {stem}  {key_text}  无频率数据")
            progress(position + 1, total)
            continue

        rows, unit_warnings = _unit_rows(freq_map, zk_map, vpc_map, loss_map, cfg)
        for message in unit_warnings:
            warnings.append(f"{stem}: {message}")
            log(f"[警告] {stem}: {message}")

        freq_ghz = [row[0] / 1e9 for row in rows]
        freq_range = f"{min(freq_ghz):.9g} ~ {max(freq_ghz):.9g}" if freq_ghz else ""

        if os.path.exists(path) and not cfg.overwrite:
            status.append("已存在，跳过")
            log(f"[跳过] {path} 已存在（未勾选覆盖）")
            skipped += 1
            index_rows.append({
                "编号": unit_id,
                **key_fields,
                "数据状态": " | ".join(status),
                "点数": len(rows),
                "频率范围(GHz)": freq_range,
                "表名": stem,
                "文件": filename,
            })
            progress(position + 1, total)
            continue

        _write_unit_csv(path, cfg, rows)
        written += 1

        index_rows.append({
            "编号": unit_id,
            **key_fields,
            "数据状态": " | ".join(status),
            "点数": len(rows),
            "频率范围(GHz)": freq_range,
            "表名": stem,
            "文件": filename,
        })
        log(f"[生成] {stem}  {key_text}  {len(rows)} 行  {freq_range} GHz  "
            f"({' | '.join(status)})")
        progress(position + 1, total)

    index_path = os.path.join(out_dir, "单元索引.csv")
    with open(index_path, "w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=index_headers, lineterminator="\n")
        writer.writeheader()
        for row in index_rows:
            writer.writerow(row)

    log(f"单元索引：{index_path}")
    log(f"完成：生成 {written} 个表，跳过 {skipped} 个，警告 {len(warnings)} 条。")
    return SwsResult(out_dir, index_headers, index_rows, written, skipped, warnings)
