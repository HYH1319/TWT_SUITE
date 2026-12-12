#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""sws_pic_studio.py 核心逻辑的单元测试（不打开窗口）。"""

import csv
import math
import os
import shutil
import tempfile
import unittest

from sws_pic_suite.core import (
    SwsConfig,
    SwsError,
    analyze_combo,
    analyze_freq_header,
    build_histogram,
    build_sws,
    classify_risk,
    detect_freq_column,
    export_analysis_csv,
    export_energy_csv,
    format_comparison,
    format_stability_summary,
    load_energies,
    make_grid,
    make_summary,
    parameter_columns,
    percentile,
    read_sparam,
    read_table,
    read_twt_results,
)

KEY_COLS = ["$p_WHOLEFW [mm]", "CONST_W [mm]", "H_FW [mm]"]
UNITS = [
    (1.0, 0.2, 0.1),
    (1.0, 0.2, 0.2),
    (2.0, 0.2, 0.1),
    (2.0, 0.2, 0.2),
]


def _write_csv(path, headers, rows):
    with open(path, "w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(headers)
        writer.writerows(rows)


class BaseData(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix="sws_pic_test_")
        cls.freq_file = os.path.join(cls.tmp, "freq.csv")
        cls.zk_file = os.path.join(cls.tmp, "zk.csv")
        cls.vpc_file = os.path.join(cls.tmp, "vpc.csv")
        cls._make_tables()

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    @classmethod
    def _make_tables(cls):
        # 21 个 phi 点，频率 100 ~ 110 GHz，每点 0.5 GHz；列值被缩小 5 倍
        freq_rows = []
        zk_rows = []
        vpc_rows = []
        for p, w, h in UNITS:
            for k in range(21):
                phi = round(3.0 + 0.05 * k, 6)
                f_hz = 100e9 + 0.5e9 * k
                zk = 50.0 - 10.0 * p - 0.5 * (f_hz / 1e9 - 100.0)
                vpc = 0.3 - 0.001 * (f_hz / 1e9 - 100.0)
                freq_rows.append([p, w, h, phi, f_hz / 5.0])
                zk_rows.append([p, w, h, 0, phi, zk])
                vpc_rows.append([p, w, h, phi, vpc])
        _write_csv(cls.freq_file,
                   KEY_COLS + ["$phi [rad]", "re(Mode(2))/5 []"], freq_rows)
        _write_csv(cls.zk_file,
                   KEY_COLS + ["Phase [deg]", "$phi [rad]", "zk_AVEG []"], zk_rows)
        _write_csv(cls.vpc_file,
                   KEY_COLS + ["$phi [rad]", "vpc_mode2 []"], vpc_rows)

    def config(self, **overrides):
        cfg = SwsConfig(
            freq_file=self.freq_file,
            zk_file=self.zk_file,
            vpc_file=self.vpc_file,
            freq_column="re(Mode(2))/5 []",
            freq_factor=5.0,
            freq_unit="Hz",
            phi_column="$phi [rad]",
            zk_column="zk_AVEG []",
            vpc_column="vpc_mode2 []",
            key_columns=[("H_FW [mm]", True),
                         ("$p_WHOLEFW [mm]", True),
                         ("CONST_W [mm]", True)],
            step_ghz=0.5,
            out_dir=os.path.join(self.tmp, "out"),
            prefix="T",
            filename_template="{prefix}{index}",
            start_index=0,
            out_freq_header="re(Mode(1))",
            out_zk_header="#Zk_Abs",
            out_loss_header="0",
            out_vpc_header="vpc",
            out_freq_unit="GHz",
        )
        for name, value in overrides.items():
            setattr(cfg, name, value)
        return cfg


class TestColumnDetection(unittest.TestCase):
    def test_freq_header_variants(self):
        self.assertEqual(analyze_freq_header("re(Mode(2))/5 []"),
                         ("re(Mode(2))", 5.0, "Hz"))
        self.assertEqual(analyze_freq_header("re(mode(1)) []"),
                         ("re(mode(1))", 1.0, "Hz"))
        self.assertEqual(analyze_freq_header("re(Mode(1)) [GHz]"),
                         ("re(Mode(1))", 1.0, "GHz"))
        base, factor, unit = analyze_freq_header("re(Mode(2))*10 []")
        self.assertEqual(base, "re(Mode(2))")
        self.assertAlmostEqual(factor, 0.1)
        self.assertEqual(unit, "Hz")
        self.assertEqual(analyze_freq_header("re(Mode2) []"),
                         ("re(Mode2)", 1.0, "Hz"))

    def test_detect_prefers_low_mode(self):
        headers = ["p", "re(Mode(2)) []", "re(mode(1)) []"]
        self.assertEqual(detect_freq_column(headers), "re(mode(1)) []")

    def test_no_freq_column(self):
        self.assertEqual(detect_freq_column(["a", "b"]), "")


class TestParameterColumns(unittest.TestCase):
    def test_no_parameter_group(self):
        self.assertEqual(parameter_columns(["$phi [rad]", "re(Mode(1)) []"]), [])

    def test_parameter_group_before_phi(self):
        headers = ["$p_WHOLEFW [mm]", "CONST_W [mm]", "H_FW [mm]",
                   "$phi [rad]", "re(Mode(1)) []"]
        self.assertEqual(parameter_columns(headers),
                         ["$p_WHOLEFW [mm]", "CONST_W [mm]", "H_FW [mm]"])

    def test_phase_is_also_before_phi(self):
        headers = ["$p_WHOLEFW [mm]", "Phase [deg]", "$phi [rad]", "zk_AVEG []"]
        self.assertEqual(parameter_columns(headers),
                         ["$p_WHOLEFW [mm]", "Phase [deg]"])


class TestGrid(unittest.TestCase):
    def test_basic_include_end(self):
        grid = make_grid(100e9, 110e9, 3e9)
        ghz = [round(x / 1e9, 6) for x in grid]
        self.assertEqual(ghz, [100.0, 103.0, 106.0, 109.0, 110.0])

    def test_align_both(self):
        grid = make_grid(100e9, 110e9, 3e9, align_start=True, align_end=True)
        ghz = [round(x / 1e9, 6) for x in grid]
        # ceil(100/3)=102, floor(110/3)=108，末点 110 仍保留
        self.assertEqual(ghz, [102.0, 105.0, 108.0, 110.0])

    def test_no_end_point(self):
        grid = make_grid(100e9, 110e9, 3e9, include_end=False)
        ghz = [round(x / 1e9, 6) for x in grid]
        self.assertEqual(ghz, [100.0, 103.0, 106.0, 109.0])

    def test_step_zero(self):
        self.assertEqual(make_grid(100e9, 110e9, 0), [100e9])


class TestSwsBuild(BaseData):
    def test_three_key_order_and_interpolation(self):
        cfg = self.config()
        result = build_sws(cfg)
        self.assertEqual(result.written, 4)
        self.assertEqual(result.skipped, 0)
        self.assertEqual(len(result.index_rows), 4)

        # 按 H → p → W 排序
        first = result.index_rows[0]
        self.assertEqual(first["H_FW [mm]"], "0.1")
        self.assertEqual(first["$p_WHOLEFW [mm]"], "1")
        self.assertEqual(first["CONST_W [mm]"], "0.2")
        self.assertEqual(first["点数"], 21)

        table = read_table(os.path.join(result.out_dir, "T0.csv"))
        self.assertEqual(table.headers, ["re(Mode(1))", "#Zk_Abs", "0", "vpc"])
        self.assertEqual(len(table.rows), 21)
        self.assertEqual(table.rows[0][0], "100")
        self.assertAlmostEqual(float(table.rows[0][1]), 40.0)
        self.assertAlmostEqual(float(table.rows[0][3]), 0.3)

        # 100.5 GHz 处：Zk = 50 - 10 - 0.25 = 39.75；vpc = 0.2995
        row = next(r for r in table.rows if abs(float(r[0]) - 100.5) < 1e-9)
        self.assertAlmostEqual(float(row[1]), 39.75, places=9)
        self.assertAlmostEqual(float(row[3]), 0.2995, places=9)

    def test_single_key(self):
        cfg = self.config(key_columns=[("$p_WHOLEFW [mm]", True)])
        result = build_sws(cfg)
        # 只按 p 分组：p=1 / p=2 两个单元（同一 p 下不同 H/W 会在同一 (p, phi) 处合并，
        # 重复项保留最后一条，这是“键只选一个参数”的预期语义）
        self.assertEqual(len(result.index_rows), 2)
        self.assertEqual([r["$p_WHOLEFW [mm]"] for r in result.index_rows],
                         ["1", "2"])

    def test_two_keys_and_descending(self):
        cfg = self.config(key_columns=[("H_FW [mm]", False),
                                       ("$p_WHOLEFW [mm]", True)])
        result = build_sws(cfg)
        self.assertEqual([r["H_FW [mm]"] for r in result.index_rows],
                         ["0.2", "0.2", "0.1", "0.1"])
        self.assertEqual([r["$p_WHOLEFW [mm]"] for r in result.index_rows],
                         ["1", "2", "1", "2"])

    def test_interpolation_01(self):
        cfg = self.config(step_ghz=0.1)
        result = build_sws(cfg)
        table = read_table(os.path.join(result.out_dir, "T0.csv"))
        self.assertEqual(len(table.rows), 101)  # 100 ~ 110 GHz，间隔 0.1
        row = next(r for r in table.rows if abs(float(r[0]) - 100.1) < 1e-9)
        self.assertAlmostEqual(float(row[1]), 39.95, places=9)

    def test_no_interpolation_keeps_rows(self):
        cfg = self.config(step_ghz=0)
        result = build_sws(cfg)
        table = read_table(os.path.join(result.out_dir, "T0.csv"))
        self.assertEqual(len(table.rows), 21)
        self.assertEqual(table.rows[0][0], "100")
        self.assertEqual(table.rows[-1][0], "110")

    def test_output_unit_hz(self):
        cfg = self.config(step_ghz=1.0, out_freq_unit="Hz")
        result = build_sws(cfg)
        table = read_table(os.path.join(result.out_dir, "T0.csv"))
        self.assertAlmostEqual(float(table.rows[0][0]), 1e11, delta=1.0)

    def test_index_csv_written(self):
        cfg = self.config(step_ghz=1.0)
        result = build_sws(cfg)
        index_path = os.path.join(result.out_dir, "单元索引.csv")
        self.assertTrue(os.path.isfile(index_path))
        index = read_table(index_path)
        self.assertEqual(index.headers[0], "编号")
        self.assertEqual(len(index.rows), 4)
        self.assertIn("H_FW [mm]", index.headers)

    def test_start_index(self):
        cfg = self.config(step_ghz=1.0, start_index=10, prefix="X")
        result = build_sws(cfg)
        self.assertEqual([r["编号"] for r in result.index_rows], [10, 11, 12, 13])
        self.assertTrue(os.path.isfile(os.path.join(result.out_dir, "X10.csv")))

    def test_single_group_with_full_parameter_tuple(self):
        """参数组有三列但只有一种取值：仍是一张表，索引保留完整三元组。"""
        freq = os.path.join(self.tmp, "const_freq.csv")
        zk = os.path.join(self.tmp, "const_zk.csv")
        vpc = os.path.join(self.tmp, "const_vpc.csv")
        freq_rows, zk_rows, vpc_rows = [], [], []
        for k in range(7):
            phi = round(3.0 + 0.05 * k, 6)
            freq_hz = 100e9 + 1e9 * k
            base = [1.0, 0.2, 0.1]
            freq_rows.append(base + [phi, freq_hz])
            zk_rows.append(base + [0, phi, 40.0 - k])
            vpc_rows.append(base + [phi, 0.3 - 0.001 * k])
        _write_csv(freq, KEY_COLS + ["$phi [rad]", "re(Mode(1)) []"], freq_rows)
        _write_csv(zk, KEY_COLS + ["Phase [deg]", "$phi [rad]", "zk_AVEG []"], zk_rows)
        _write_csv(vpc, KEY_COLS + ["$phi [rad]", "vpc_mode2 []"], vpc_rows)

        cfg = self.config(
            freq_file=freq, zk_file=zk, vpc_file=vpc,
            freq_column="re(Mode(1)) []", freq_factor=1.0,
            key_columns=[("H_FW [mm]", True),
                         ("$p_WHOLEFW [mm]", True),
                         ("CONST_W [mm]", True)],
            step_ghz=1.0, out_dir=os.path.join(self.tmp, "const_out"))
        result = build_sws(cfg)
        self.assertEqual(result.written, 1)
        self.assertEqual(len(result.index_rows), 1)
        row = result.index_rows[0]
        self.assertEqual(row["H_FW [mm]"], "0.1")
        self.assertEqual(row["$p_WHOLEFW [mm]"], "1")
        self.assertEqual(row["CONST_W [mm]"], "0.2")
        table = read_table(os.path.join(result.out_dir, "T0.csv"))
        self.assertEqual(len(table.rows), 7)

    def test_multiple_parameter_groups_like_hfss_exports(self):
        """
        参照那三个 HFSS 导出文件的表头，但把 p 变成 3 个参数组。

        频率表: $p_WHOLEFW | $phi | re(Mode(1))
        Zk 表:  $p_WHOLEFW | Phase | $phi | zk_AVEG
        Vpc 表: $p_WHOLEFW | $phi | vpc

        期望：每个 p 单独一张表（A/B/C），而不是合并成一张。
        """
        freq = os.path.join(self.tmp, "hfss_freq.csv")
        zk = os.path.join(self.tmp, "hfss_zk.csv")
        vpc = os.path.join(self.tmp, "hfss_vpc.csv")

        freq_rows, zk_rows, vpc_rows = [], [], []
        for p in (0.6, 0.8, 1.0):
            f0 = 190e9 + ((p - 0.6) / 0.2) * 25e9
            for k in range(61):
                phi = round(3.4 + 0.05 * k, 6)
                freq_hz = f0 + (phi - 3.4) * 20e9
                freq_rows.append([p, phi, freq_hz])
                zk_rows.append([p, 0, phi,
                                60.0 - 20.0 * (p - 0.6) - 6.0 * (phi - 3.4)])
                vpc_rows.append([p, phi,
                                 0.35 - 0.02 * (p - 0.6) - 0.01 * (phi - 3.4)])

        _write_csv(freq, ["$p_WHOLEFW [mm]", "$phi [rad]", "re(Mode(1)) []"],
                   freq_rows)
        _write_csv(zk, ["$p_WHOLEFW [mm]", "Phase [deg]", "$phi [rad]",
                        "zk_AVEG []"], zk_rows)
        _write_csv(vpc, ["$p_WHOLEFW [mm]", "$phi [rad]", "vpc []"], vpc_rows)

        logs = []
        cfg = self.config(
            freq_file=freq, zk_file=zk, vpc_file=vpc,
            freq_column="re(Mode(1)) []", freq_factor=1.0,
            zk_column="zk_AVEG []", vpc_column="vpc []",
            key_columns=[("$p_WHOLEFW [mm]", True)],
            step_ghz=1.0,
            out_dir=os.path.join(self.tmp, "hfss_out"),
            prefix="HFSS_", index_letters=True)
        result = build_sws(cfg, log=logs.append)

        self.assertEqual(result.written, 3)
        self.assertEqual([row["表名"] for row in result.index_rows],
                         ["HFSS_A", "HFSS_B", "HFSS_C"])
        self.assertEqual([row["$p_WHOLEFW [mm]"] for row in result.index_rows],
                         ["0.6", "0.8", "1"])
        for row in result.index_rows:
            self.assertIn("频率✓", row["数据状态"])
            self.assertIn("Zk✓", row["数据状态"])
            self.assertIn("vpc✓", row["数据状态"])
            self.assertEqual(row["点数"], 61)

        # phi = 3.4 时，三个参数组的起始频率分别是 190 / 215 / 240 GHz
        for i, expected_first in enumerate(("190", "215", "240")):
            table = read_table(os.path.join(
                result.out_dir, f"HFSS_{'ABC'[i]}.csv"))
            self.assertEqual(table.headers,
                             ["re(Mode(1))", "#Zk_Abs", "0", "vpc"])
            self.assertEqual(len(table.rows), 61)
            self.assertEqual(table.rows[0][0], expected_first)
            self.assertEqual(table.rows[-1][0],
                             str(int(float(expected_first) + 60)))

        # Phase 是 Zk 表的常量辅助列，只忽略，不构成第三个参数组
        self.assertTrue(
            any("Phase [deg]" in line and "常量" in line for line in logs), logs)
        self.assertFalse(any("Phase [deg]" in warning for warning in result.warnings))

    def test_multi_parameter_group_like_hfss_exports(self):
        """
        参照三个 HFSS 文件的表头，参数组为 3 列（p, CONST_W, H_FW），四组数据：

          A: p=0.6, W=0.2, H=0.1
          B: p=0.6, W=0.3, H=0.1   —— 只有 W 不同
          C: p=0.8, W=0.2, H=0.1   —— 只有 p 不同
          D: p=0.6, W=0.2, H=0.12  —— 只有 H 不同

        必须生成 A/B/C/D 四张表；只要漏掉 p/W/H 中任何一列，就会有两组被合并。
        """
        freq = os.path.join(self.tmp, "multi_freq.csv")
        zk = os.path.join(self.tmp, "multi_zk.csv")
        vpc = os.path.join(self.tmp, "multi_vpc.csv")

        groups = [
            (0.6, 0.2, 0.1, 190e9),   # A
            (0.6, 0.3, 0.1, 200e9),   # B
            (0.8, 0.2, 0.1, 210e9),   # C
            (0.6, 0.2, 0.12, 220e9),  # D
        ]
        freq_rows, zk_rows, vpc_rows = [], [], []
        for p, w, h, f0 in groups:
            for k in range(61):
                phi = round(3.4 + 0.05 * k, 6)
                freq_hz = f0 + (phi - 3.4) * 20e9
                freq_rows.append([p, w, h, phi, freq_hz])
                zk_rows.append([
                    p, w, h, 0, phi,
                    100.0 - 20.0 * (p - 0.6) - 15.0 * (w - 0.2)
                    - 50.0 * (h - 0.1) - 5.0 * (phi - 3.4),
                ])
                vpc_rows.append([
                    p, w, h, phi,
                    0.35 - 0.02 * (p - 0.6) - 0.01 * (w - 0.2)
                    - 0.03 * (h - 0.1) - 0.005 * (phi - 3.4),
                ])

        keys = ["$p_WHOLEFW [mm]", "CONST_W [mm]", "H_FW [mm]"]
        _write_csv(freq, keys + ["$phi [rad]", "re(Mode(1)) []"], freq_rows)
        _write_csv(zk, keys + ["Phase [deg]", "$phi [rad]", "zk_AVEG []"], zk_rows)
        _write_csv(vpc, keys + ["$phi [rad]", "vpc []"], vpc_rows)

        logs = []
        cfg = self.config(
            freq_file=freq, zk_file=zk, vpc_file=vpc,
            freq_column="re(Mode(1)) []", freq_factor=1.0,
            zk_column="zk_AVEG []", vpc_column="vpc []",
            key_columns=[("H_FW [mm]", True),
                         ("$p_WHOLEFW [mm]", True),
                         ("CONST_W [mm]", True)],
            step_ghz=1.0,
            out_dir=os.path.join(self.tmp, "multi_out"),
            prefix="HFSSC_", index_letters=True)
        result = build_sws(cfg, log=logs.append)

        self.assertEqual(result.written, 4)
        self.assertEqual([row["表名"] for row in result.index_rows],
                         ["HFSSC_A", "HFSSC_B", "HFSSC_C", "HFSSC_D"])
        actual_groups = [
            (row["H_FW [mm]"], row["$p_WHOLEFW [mm]"], row["CONST_W [mm]"])
            for row in result.index_rows
        ]
        self.assertEqual(actual_groups, [
            ("0.1", "0.6", "0.2"),
            ("0.1", "0.6", "0.3"),
            ("0.1", "0.8", "0.2"),
            ("0.12", "0.6", "0.2"),
        ])
        for row in result.index_rows:
            self.assertEqual(row["点数"], 61)
            self.assertIn("频率✓", row["数据状态"])
            self.assertIn("Zk✓", row["数据状态"])
            self.assertIn("vpc✓", row["数据状态"])

        for i, expected_first in enumerate(("190", "200", "210", "220")):
            table = read_table(os.path.join(
                result.out_dir, f"HFSSC_{'ABCD'[i]}.csv"))
            self.assertEqual(table.headers,
                             ["re(Mode(1))", "#Zk_Abs", "0", "vpc"])
            self.assertEqual(len(table.rows), 61)
            self.assertEqual(table.rows[0][0], expected_first)
            self.assertEqual(table.rows[-1][0],
                             str(int(float(expected_first) + 60)))

        self.assertTrue(
            any("Phase [deg]" in line and "常量" in line for line in logs), logs)
        self.assertEqual(result.warnings, [])

    def test_filename_template_with_params(self):
        cfg = self.config(step_ghz=1.0,
                          filename_template="{prefix}{index}_{params}",
                          prefix="P_")
        result = build_sws(cfg)
        # 排序后第一组：H_FW=0.1, p=1, CONST_W=0.2
        self.assertEqual(result.index_rows[0]["表名"], "P_0_0.1,1,0.2")
        self.assertTrue(os.path.isfile(
            os.path.join(result.out_dir, "P_0_0.1,1,0.2.csv")))

    def test_filename_template_positional(self):
        cfg = self.config(step_ghz=1.0,
                          filename_template="{prefix}{index}_{a},{b}_{c}",
                          prefix="P_")
        result = build_sws(cfg)
        self.assertEqual(result.index_rows[0]["表名"], "P_0_0.1,1_0.2")
        self.assertTrue(os.path.isfile(
            os.path.join(result.out_dir, "P_0_0.1,1_0.2.csv")))

        # 只有 1 个参数时，模板里多余的分隔符会被清掉
        single = self.config(step_ghz=1.0,
                             key_columns=[("$p_WHOLEFW [mm]", True)],
                             filename_template="{prefix}{index}_{a},{b}_{c}",
                             prefix="P_")
        single_result = build_sws(single)
        self.assertEqual(single_result.index_rows[0]["表名"], "P_0_1")

    def test_filename_template_unknown_token(self):
        cfg = self.config(filename_template="{prefix}{oops}")
        with self.assertRaises(SwsError):
            build_sws(cfg)

    def test_interpolation_preserves_float_frequencies(self):
        """源频率是浮点时，插值网格必须从浮点 fmin 起步，不能变成整数。"""
        freq = os.path.join(self.tmp, "float_freq.csv")
        zk = os.path.join(self.tmp, "float_zk.csv")
        vpc = os.path.join(self.tmp, "float_vpc.csv")
        freq_rows, zk_rows, vpc_rows = [], [], []
        for k in range(7):
            phi = round(3.4 + 0.05 * k, 6)
            # 起始频率是真实的浮点值，间隔 0.1 GHz
            freq_hz = 191.686569981605e9 + k * 0.1e9
            freq_rows.append([0.6, phi, repr(freq_hz)])
            zk_rows.append([0.6, 0, phi, repr(60.0 - k * 0.5)])
            vpc_rows.append([0.6, phi, repr(0.35 - k * 0.001)])

        _write_csv(freq, ["$p_WHOLEFW [mm]", "$phi [rad]", "re(Mode(1)) []"],
                   freq_rows)
        _write_csv(zk, ["$p_WHOLEFW [mm]", "Phase [deg]", "$phi [rad]",
                        "zk_AVEG []"], zk_rows)
        _write_csv(vpc, ["$p_WHOLEFW [mm]", "$phi [rad]", "vpc []"], vpc_rows)

        cfg = self.config(
            freq_file=freq, zk_file=zk, vpc_file=vpc,
            freq_column="re(Mode(1)) []", freq_factor=1.0,
            zk_column="zk_AVEG []", vpc_column="vpc []",
            key_columns=[("$p_WHOLEFW [mm]", True)],
            step_ghz=0.1,
            out_dir=os.path.join(self.tmp, "float_out"))
        result = build_sws(cfg)
        table = read_table(os.path.join(result.out_dir, "T0.csv"))

        self.assertEqual(len(table.rows), 7)
        self.assertEqual(table.rows[0][0], "191.686569981605")
        self.assertEqual(table.rows[1][0], "191.786569981605")
        self.assertEqual(table.rows[-1][0], "192.286569981605")
        self.assertFalse(float(table.rows[0][0]).is_integer())

    def test_output_grid_aligned_and_interpolated(self):
        """
        0.5 GHz 对齐网格：先得到 198.0, 198.5, 199.0，
        再在这些输出频率上插值 Zk/Vpc。
        """
        freq = os.path.join(self.tmp, "align_freq.csv")
        zk = os.path.join(self.tmp, "align_zk.csv")
        vpc = os.path.join(self.tmp, "align_vpc.csv")
        freq_rows, zk_rows, vpc_rows = [], [], []
        for k, value in enumerate((197.9e9, 198.1e9, 198.6e9, 199.1e9)):
            phi = round(3.4 + 0.05 * k, 6)
            freq_rows.append([0.6, phi, repr(value)])
            zk_rows.append([0.6, 0, phi, repr(value / 1e9)])   # Zk = 频率(GHz)
            vpc_rows.append([0.6, phi, repr(0.3 - 0.001 * k)])

        _write_csv(freq, ["$p_WHOLEFW [mm]", "$phi [rad]", "re(Mode(1)) []"],
                   freq_rows)
        _write_csv(zk, ["$p_WHOLEFW [mm]", "Phase [deg]", "$phi [rad]",
                        "zk_AVEG []"], zk_rows)
        _write_csv(vpc, ["$p_WHOLEFW [mm]", "$phi [rad]", "vpc []"], vpc_rows)

        cfg = self.config(
            freq_file=freq, zk_file=zk, vpc_file=vpc,
            freq_column="re(Mode(1)) []", freq_factor=1.0,
            zk_column="zk_AVEG []", vpc_column="vpc []",
            key_columns=[("$p_WHOLEFW [mm]", True)],
            step_ghz=0.5, align_output_grid=True,
            out_dir=os.path.join(self.tmp, "align_out"))
        result = build_sws(cfg)
        table = read_table(os.path.join(result.out_dir, "T0.csv"))

        self.assertEqual([row[0] for row in table.rows],
                         ["198", "198.5", "199"])
        # Zk 必须是 198.0/198.5/199.0 处的插值结果（因为 Zk=频率）
        self.assertEqual([row[1] for row in table.rows],
                         ["198", "198.5", "199"])
        self.assertEqual(len(result.index_rows), 1)

    def test_csv_preserves_full_double_precision(self):
        """CSV 用 shortest-round-trip 浮点表示，读回来必须与写入值完全相等。"""
        freq = os.path.join(self.tmp, "prec_freq.csv")
        zk = os.path.join(self.tmp, "prec_zk.csv")
        vpc = os.path.join(self.tmp, "prec_vpc.csv")
        base = 191.68656998160512e9
        zk_value = 0.12345678901234566
        vpc_value = 0.9876543210987654
        freq_rows, zk_rows, vpc_rows = [], [], []
        for k in range(3):
            phi = round(3.4 + 0.05 * k, 6)
            value = base + k * 0.1e9
            freq_rows.append([0.6, phi, repr(value)])
            zk_rows.append([0.6, 0, phi, repr(zk_value)])
            vpc_rows.append([0.6, phi, repr(vpc_value)])

        _write_csv(freq, ["$p_WHOLEFW [mm]", "$phi [rad]", "re(Mode(1)) []"],
                   freq_rows)
        _write_csv(zk, ["$p_WHOLEFW [mm]", "Phase [deg]", "$phi [rad]",
                        "zk_AVEG []"], zk_rows)
        _write_csv(vpc, ["$p_WHOLEFW [mm]", "$phi [rad]", "vpc []"], vpc_rows)

        cfg = self.config(
            freq_file=freq, zk_file=zk, vpc_file=vpc,
            freq_column="re(Mode(1)) []", freq_factor=1.0,
            zk_column="zk_AVEG []", vpc_column="vpc []",
            key_columns=[("$p_WHOLEFW [mm]", True)],
            step_ghz=0, align_output_grid=False,
            out_dir=os.path.join(self.tmp, "prec_out"))
        result = build_sws(cfg)
        table = read_table(os.path.join(result.out_dir, "T0.csv"))

        for k, row in enumerate(table.rows):
            self.assertEqual(float(row[0]), (base + k * 0.1e9) / 1e9)
            self.assertEqual(float(row[1]), zk_value)
            self.assertEqual(float(row[3]), vpc_value)
            self.assertEqual(float(row[2]), 0.0)

    @unittest.skipUnless(
        os.environ.get("SWS_RUN_MERS_REFERENCE") == "1"
        and os.path.isfile(os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "unit_tables", "MERS.csv"))
        and os.path.isdir(r"E:\Documents\Coding\Python_WORK_UDF\CicularBeam\BASE"),
        "set SWS_RUN_MERS_REFERENCE=1 to compare with the local MERS.csv")
    def test_matches_reference_mers(self):
        """与人工确认正确的 MERS.csv 对比：频率/行数/数值一致（可选集成测试）。"""
        base = r"E:\Documents\Coding\Python_WORK_UDF\CicularBeam\BASE"
        reference = os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "unit_tables", "MERS.csv")
        cfg = SwsConfig(
            freq_file=os.path.join(base, "Eigen Modes1_Mode2 Table 2_MUTLI.csv"),
            zk_file=os.path.join(base, "ZkTable_MUTLI.csv"),
            vpc_file=os.path.join(base, "Vpc_Mo1Mo2Mo3_MUTLI.csv"),
            freq_column="re(Mode(1)) []", freq_factor=1.0, freq_unit="Hz",
            phi_column="$phi [rad]", zk_column="zk_AVEG []", vpc_column="vpc []",
            key_columns=[("$p_WHOLEFW [mm]", True)],
            step_ghz=1.0, align_output_grid=True,
            out_dir=os.path.join(self.tmp, "mers_out"), prefix="CMP_")
        result = build_sws(cfg)
        ours = read_table(os.path.join(result.out_dir,
                                       result.index_rows[0]["文件"]))
        ref = read_table(reference)

        self.assertEqual(ours.headers, ref.headers)
        self.assertEqual(len(ours.rows), len(ref.rows))
        max_diff = 0.0
        for row_a, row_b in zip(ours.rows, ref.rows):
            for x, y in zip(row_a, row_b):
                max_diff = max(max_diff, abs(float(x) - float(y)))
        self.assertEqual(max_diff, 0.0)

    def test_letter_index(self):
        cfg = self.config(step_ghz=1.0, index_letters=True, prefix="Dispersion_")
        result = build_sws(cfg)
        self.assertEqual(result.index_rows[0]["表名"], "Dispersion_A")
        self.assertEqual(result.index_rows[2]["表名"], "Dispersion_C")
        self.assertTrue(os.path.isfile(
            os.path.join(result.out_dir, "Dispersion_A.csv")))

    def test_constant_extra_column_is_ignored(self):
        logs = []
        result = build_sws(self.config(step_ghz=1.0), log=logs.append)
        self.assertEqual(result.written, 4)
        self.assertTrue(
            any("Phase [deg]" in line and "常量" in line for line in logs), logs)

    def test_no_key_columns_makes_single_unit(self):
        freq = os.path.join(self.tmp, "nokey_freq.csv")
        zk = os.path.join(self.tmp, "nokey_zk.csv")
        vpc = os.path.join(self.tmp, "nokey_vpc.csv")
        freq_rows, zk_rows, vpc_rows = [], [], []
        for k in range(11):
            phi = round(3.0 + 0.05 * k, 6)
            freq_rows.append([phi, 100e9 + 1e9 * k])
            zk_rows.append([phi, 40.0 - k])
            vpc_rows.append([phi, 0.3 - 0.001 * k])
        _write_csv(freq, ["$phi [rad]", "re(Mode(1)) []"], freq_rows)
        _write_csv(zk, ["$phi [rad]", "zk_AVEG []"], zk_rows)
        _write_csv(vpc, ["$phi [rad]", "vpc_mode2 []"], vpc_rows)

        cfg = self.config(
            freq_file=freq, zk_file=zk, vpc_file=vpc,
            freq_column="re(Mode(1)) []", freq_factor=1.0,
            key_columns=[], step_ghz=1.0,
            out_dir=os.path.join(self.tmp, "nokey_out"))
        result = build_sws(cfg)
        self.assertEqual(result.written, 1)
        self.assertEqual(len(result.index_rows), 1)
        self.assertEqual(result.index_headers[0], "编号")
        self.assertNotIn("$p_WHOLEFW [mm]", result.index_headers)
        table = read_table(os.path.join(result.out_dir, "T0.csv"))
        self.assertEqual(len(table.rows), 11)

    def test_varying_extra_column_warns(self):
        zk_path = os.path.join(self.tmp, "zk_phase_var.csv")
        with open(self.zk_file, "r", encoding="utf-8-sig", newline="") as fh:
            rows = list(csv.reader(fh))
        phase_index = rows[0].index("Phase [deg]")
        for i, row in enumerate(rows[1:]):
            row[phase_index] = str(i % 2)
        _write_csv(zk_path, rows[0], rows[1:])

        result = build_sws(self.config(zk_file=zk_path, step_ghz=1.0))
        self.assertEqual(result.written, 4)
        self.assertTrue(
            any("Phase [deg]" in warning and "2 个取值" in warning
                for warning in result.warnings),
            result.warnings)


class TestStability(unittest.TestCase):
    """快速稳定性分析：S 参数解析、Gain 计算、相交区域与风险等级。"""

    FREQS = (90.0, 95.0, 100.0, 105.0, 110.0)
    GAINS = {90.0: 10.0, 95.0: 35.0, 100.0: 35.0, 105.0: 10.0, 110.0: 10.0}

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix="stability_test_")
        cls.s11 = os.path.join(cls.tmp, "Trans-S11.txt")
        cls.s22 = os.path.join(cls.tmp, "Trans-S22.txt")
        cls.twt = os.path.join(cls.tmp, "TWT_Results.csv")
        cls._write_sparam(cls.s11, "S1,1 [Magnitude / dB]", -10.0)
        cls._write_sparam(cls.s22, "S2,2 [Magnitude / dB]", -20.0)
        cls._write_twt(cls.twt, 0.0)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    @classmethod
    def _write_sparam(cls, path, label, mag_db, unit="GHz", factor=1.0):
        with open(path, "w", encoding="utf-8") as fh:
            fh.write("#Parameters = {A=1.8; Freq=91}\n")
            fh.write(f'#"Frequency / {unit}"\t"{label}"\n')
            fh.write("#-----------------------------------------\n")
            for freq in cls.FREQS:
                fh.write(f"{freq * factor:.6f}\t{mag_db:.6f}\n")

    @classmethod
    def _write_twt(cls, path, shift_db, name="参数组1"):
        rows = []
        for freq in cls.FREQS:
            gain = cls.GAINS[freq] + shift_db
            rows.append([name, f"{freq:g}",
                         repr(1e-4 * 10 ** (gain / 10.0))])
        _write_csv(path, ["曲线名称", "频率 (GHz)", "输出功率 (W)"], rows)

    def test_analysis_core(self):
        result = analyze_combo("demo", self.s11, self.s22, self.twt, 1e-4,
                               combo_index=1)
        self.assertEqual(len(result.freqs_ghz), len(self.FREQS))
        for capacity in result.capacity_db:
            self.assertAlmostEqual(capacity, 30.0)

        analysis = result.series[0]
        self.assertAlmostEqual(analysis.gain_db[0], 10.0)
        self.assertAlmostEqual(analysis.gain_db[1], 35.0)
        self.assertEqual(analysis.n_crossings, 2)
        self.assertAlmostEqual(analysis.crossings[0].freq_ghz, 94.0, places=6)
        self.assertAlmostEqual(analysis.crossings[1].freq_ghz, 101.0, places=6)
        self.assertEqual(len(analysis.risk_bands), 1)
        start, end = analysis.risk_bands[0]
        self.assertAlmostEqual(start, 94.0, places=6)
        self.assertAlmostEqual(end, 101.0, places=6)
        self.assertAlmostEqual(analysis.risk_area, 30.0, places=6)  # 2.5+25+2.5
        self.assertAlmostEqual(analysis.max_excess_db, 5.0)
        self.assertEqual(analysis.max_excess_freq, 95.0)
        self.assertAlmostEqual(analysis.risk_bandwidth, 7.0, places=6)
        self.assertEqual(analysis.risk_level, "高")
        self.assertEqual(result.risk_area, 30.0)

    def test_pin_scales_gain(self):
        base = analyze_combo("demo", self.s11, self.s22, self.twt, 1e-4)
        lower = analyze_combo("demo", self.s11, self.s22, self.twt, 1e-5)
        for x, y in zip(base.series[0].gain_db, lower.series[0].gain_db):
            self.assertAlmostEqual(y - x, 10.0, places=9)
        # 增益整体抬高 10 dB：相交区间变成 92~103 GHz，面积 22.5+75+22.5
        self.assertAlmostEqual(lower.series[0].crossings[0].freq_ghz, 92.0,
                               places=6)
        self.assertAlmostEqual(lower.series[0].risk_area, 120.0, places=6)

    def test_export_and_text(self):
        result = analyze_combo("demo", self.s11, self.s22, self.twt, 1e-4,
                               combo_index=1)
        out = os.path.join(self.tmp, "out.csv")
        rows = export_analysis_csv([result], out)
        self.assertEqual(rows, len(self.FREQS))
        table = read_table(out)
        self.assertEqual(table.headers[0], "参数组合")
        self.assertEqual(table.rows[0][0], "1")
        self.assertEqual(table.rows[0][1], "0")   # Loss = 0
        self.assertEqual(table.rows[0][2], "1")   # 平滑窗口 = 1 GHz
        self.assertEqual(table.rows[0][9], "0")   # 90 GHz：Gain < 容量

        text = format_stability_summary(result)
        self.assertIn("Gain_Capacity", text)
        self.assertIn("Loss", text)
        self.assertIn("平滑窗口", text)
        self.assertIn("94.000", text)
        self.assertIn("高", text)

        second = analyze_combo("demo2", self.s11, self.s22, self.twt, 1e-5,
                               combo_index=2)
        compare = format_comparison([result, second])
        self.assertIn("参数组合2", compare)
        self.assertIn("风险最高", compare)
        self.assertEqual(format_comparison([result]), "")

    def test_constant_loss_raises_capacity(self):
        base = analyze_combo("demo", self.s11, self.s22, self.twt, 1e-4)
        lossy = analyze_combo("demo", self.s11, self.s22, self.twt, 1e-4,
                              loss_db=3.0)
        self.assertEqual(base.loss_db, 0.0)
        self.assertEqual(lossy.loss_db, 3.0)
        for capacity in lossy.capacity_db:
            self.assertAlmostEqual(capacity, 33.0)
        # 容量整体抬高 3 dB：相交区间 94→95（三角形 0.4）、95~100（10）、100~100.4（0.4）
        self.assertAlmostEqual(lossy.series[0].crossings[0].freq_ghz, 94.6,
                               places=6)
        self.assertAlmostEqual(lossy.series[0].crossings[1].freq_ghz, 100.4,
                               places=6)
        self.assertAlmostEqual(lossy.series[0].risk_area, 10.8, places=6)
        self.assertIn("Loss     : 3 dB", format_stability_summary(lossy))

    def test_risk_levels(self):
        self.assertEqual(classify_risk(0.0, 0.0), "无")
        self.assertEqual(classify_risk(0.5, 0.01), "低")
        self.assertEqual(classify_risk(0.5, 0.30), "低")   # 面积太小
        self.assertEqual(classify_risk(2.0, 0.10), "中")
        self.assertEqual(classify_risk(2.0, 0.30), "中")   # 面积不够大
        self.assertEqual(classify_risk(9.0, 0.10), "中")   # 频段不够宽
        self.assertEqual(classify_risk(9.0, 0.30), "高")

    def test_smoothing_suppresses_ripple_risk(self):
        """S 参数纹波造成的大量假相交，平滑后不应再被判为高风险。"""
        freqs = [90.0 + 0.1 * i for i in range(201)]
        s11 = os.path.join(self.tmp, "ripple_s11.txt")
        s22 = os.path.join(self.tmp, "ripple_s22.txt")
        twt = os.path.join(self.tmp, "ripple_twt.csv")
        with open(s11, "w", encoding="utf-8") as fh:
            fh.write('#"Frequency / GHz"\t"S1,1 [Magnitude / dB]"\n')
            for f in freqs:
                fh.write(f"{f:.3f}\t-10\n")
        with open(s22, "w", encoding="utf-8") as fh:
            fh.write('#"Frequency / GHz"\t"S2,2 [Magnitude / dB]"\n')
            for f in freqs:
                fh.write(f"{f:.3f}\t{-20 + 8 * math.sin(2 * math.pi * f):.6f}\n")
        with open(twt, "w", encoding="utf-8-sig", newline="") as fh:
            fh.write("曲线名称,频率 (GHz),输出功率 (W)\n")
            for f in freqs:
                fh.write(f"参数组1,{f:.3f},{1e-4 * 10 ** 3:.10g}\n")

        raw = analyze_combo("ripple", s11, s22, twt, 1e-4,
                            smooth_window_ghz=0.0)
        smoothed = analyze_combo("ripple", s11, s22, twt, 1e-4,
                                 smooth_window_ghz=2.0)
        raw_analysis = raw.series[0]
        smooth_analysis = smoothed.series[0]

        self.assertGreater(raw_analysis.n_risk_bands, 10)
        self.assertEqual(raw_analysis.risk_level, "高")
        self.assertAlmostEqual(raw_analysis.capacity_db[0],
                               raw_analysis.capacity_raw_db[0])

        self.assertLess(smooth_analysis.risk_area, raw_analysis.risk_area * 0.2)
        self.assertNotEqual(smooth_analysis.risk_level, "高")
        self.assertLess(min(smooth_analysis.capacity_db),
                        max(smooth_analysis.capacity_db))
        # 平滑后波动幅度明显变小
        raw_span = max(raw_analysis.capacity_raw_db) - min(raw_analysis.capacity_raw_db)
        smooth_span = (max(smooth_analysis.capacity_db)
                       - min(smooth_analysis.capacity_db))
        self.assertLess(smooth_span, raw_span * 0.3)

    def test_sparam_units_and_comments(self):
        path = os.path.join(self.tmp, "mhz.txt")
        with open(path, "w", encoding="utf-8") as fh:
            fh.write('#"Frequency / MHz"\t"S1,1 [Magnitude / dB]"\n')
            fh.write("! comment line\n")
            fh.write("90000\t-10\n")
            fh.write("91000\t-12\n")
        curve = read_sparam(path, "S11")
        self.assertAlmostEqual(curve.freqs_ghz[0], 90.0)
        self.assertAlmostEqual(curve.freqs_ghz[1], 91.0)
        self.assertEqual(curve.unit, "MHz")

    def test_touchstone_ma(self):
        path = os.path.join(self.tmp, "touch.s2p")
        with open(path, "w", encoding="utf-8") as fh:
            fh.write("# GHz S MA R 50\n")
            fh.write("90 0.1 0\n")
            fh.write("95 0.01 0\n")
        curve = read_sparam(path, "S11")
        self.assertAlmostEqual(curve.mags_db[0], -20.0, places=9)
        self.assertAlmostEqual(curve.mags_db[1], -40.0, places=9)

    def test_twt_multiple_curves(self):
        path = os.path.join(self.tmp, "multi.csv")
        rows = []
        for name, shift in (("A", 0.0), ("B", 3.0)):
            for freq in self.FREQS:
                gain = self.GAINS[freq] + shift
                rows.append([name, f"{freq:g}",
                             repr(1e-4 * 10 ** (gain / 10.0))])
        _write_csv(path, ["曲线名称", "频率 (GHz)", "输出功率 (W)"], rows)
        series = read_twt_results(path)
        self.assertEqual([item.name for item in series], ["A", "B"])
        self.assertEqual(len(series[0].freqs_ghz), len(self.FREQS))

    def test_no_overlap_raises(self):
        twt = os.path.join(self.tmp, "far.csv")
        _write_csv(twt, ["曲线名称", "频率 (GHz)", "输出功率 (W)"],
                   [["参数组1", "200", "0.1"], ["参数组1", "210", "0.1"]])
        with self.assertRaises(SwsError):
            analyze_combo("x", self.s11, self.s22, twt, 1e-4)

    def test_bad_pin_raises(self):
        with self.assertRaises(SwsError):
            analyze_combo("x", self.s11, self.s22, self.twt, 0.0)

    def test_nonpositive_power_skipped(self):
        twt = os.path.join(self.tmp, "zero.csv")
        rows = [["参数组1", "90", "0.0"], ["参数组1", "95", "0.1"],
                ["参数组1", "100", "0.2"]]
        _write_csv(twt, ["曲线名称", "频率 (GHz)", "输出功率 (W)"], rows)
        series = read_twt_results(twt)
        self.assertEqual(len(series[0].freqs_ghz), 2)


class TestFramework(unittest.TestCase):
    def test_registry_specs(self):
        from sws_pic_suite.ui.framework import WorkbenchTab
        from sws_pic_suite.ui.registry import TAB_SPECS

        self.assertEqual([spec.key for spec in TAB_SPECS],
                         ["sws", "pic", "stability"])
        for spec in TAB_SPECS:
            self.assertTrue(issubclass(spec.factory, WorkbenchTab))
            self.assertEqual(spec.factory.tab_key, spec.key)
            self.assertEqual(spec.factory.tab_title, spec.title)

    def test_legacy_facade(self):
        import sws_pic_studio
        from sws_pic_suite.cli import main

        self.assertIs(sws_pic_studio.main, main)
        self.assertTrue(callable(sws_pic_studio.build_sws))


class TestPicFrame(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix="pic_test_")
        cls.file = os.path.join(cls.tmp, "frame.txt")
        with open(cls.file, "w", encoding="utf-8") as fh:
            fh.write("PIC Frame\n")
            fh.write("position energy\n")
            fh.write("mm eV\n")
            fh.write("5.0 100.0\n")
            fh.write("10.0 200.0\n")
            fh.write("15.0 300.0\n")
            fh.write("20.0 400.0\n")

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_load_energies_range(self):
        energies = load_energies(self.file, 8.0, 18.0, skip=3)
        self.assertEqual(energies, [200.0, 300.0])

    def test_histogram(self):
        edges, counts = build_histogram([200.0, 300.0], nbins=2)
        self.assertEqual(counts, [1, 1])
        self.assertAlmostEqual(edges[0], 0.2)
        self.assertAlmostEqual(edges[1], 0.25)
        self.assertAlmostEqual(edges[2], 0.3)

    def test_percentile(self):
        self.assertAlmostEqual(percentile([200.0, 300.0], 50), 250.0)
        self.assertTrue(math.isnan(percentile([], 50)))

    def test_summary_and_export(self):
        text = make_summary([200.0, 300.0], 8.0, 18.0)
        self.assertIn("粒子总数 : 2", text)
        out = os.path.join(self.tmp, "e.csv")
        export_energy_csv([200.0, 300.0], out)
        table = read_table(out)
        self.assertEqual(table.headers, ["Particle_Index", "Energy_eV"])
        self.assertEqual(table.rows[1], ["2", "300.000000"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
