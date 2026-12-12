# -*- coding: utf-8 -*-
"""命令行入口：默认打开 GUI；``--pic`` / ``--stability`` 保留无界面用法。"""

from __future__ import annotations

import argparse
import os
import sys

from .core.pic import build_histogram, export_energy_csv, load_energies, make_summary


def run_pic_cli(args) -> int:
    if not args.file or args.lo is None or args.hi is None:
        print("错误：--pic 模式需要 --file、--lo、--hi。", file=sys.stderr)
        return 2
    if not os.path.isfile(args.file):
        print(f"错误：文件不存在：{args.file}", file=sys.stderr)
        return 2
    energies = load_energies(args.file, args.lo, args.hi, args.skip)
    print(make_summary(energies, args.lo, args.hi))
    if energies:
        edges, counts = build_histogram(energies, args.bins)
        print("\n直方图 (keV)：")
        for i, count in enumerate(counts):
            print(f"  {edges[i]:8.4f} ~ {edges[i + 1]:8.4f} : {count:7d}")
    if args.out:
        export_energy_csv(energies, args.out)
        print(f"\n已导出 {len(energies)} 个粒子 -> {args.out}")
    return 0


def run_stability_cli(args) -> int:
    """无界面运行快速稳定性分析：打印报告，可选导出 CSV / PNG。"""
    from .core.stability import (
        DEFAULT_PIN_W, DEFAULT_SMOOTH_GHZ, analyze_combo,
        export_analysis_csv, format_stability_summary,
    )

    missing = [flag for flag, value in
               (("--s11", args.s11), ("--s22", args.s22), ("--twt", args.twt))
               if not value]
    if missing:
        print("错误：--stability 模式需要 " + "、".join(missing) + "。",
              file=sys.stderr)
        return 2
    for label, path in (("S11", args.s11), ("S22", args.s22),
                        ("TWT 结果", args.twt)):
        if not os.path.isfile(path):
            print(f"错误：{label} 文件不存在：{path}", file=sys.stderr)
            return 2

    pin = DEFAULT_PIN_W if args.pin is None else args.pin
    if pin <= 0:
        print("错误：--pin 必须大于 0。", file=sys.stderr)
        return 2
    loss = 0.0 if args.loss is None else args.loss
    if loss < 0:
        print("错误：--loss 不能为负数（恒定损耗按正值计入容量）。",
              file=sys.stderr)
        return 2
    smooth = DEFAULT_SMOOTH_GHZ if args.smooth is None else args.smooth
    if smooth < 0:
        print("错误：--smooth 必须大于等于 0（0 = 不光滑）。",
              file=sys.stderr)
        return 2

    try:
        result = analyze_combo(
            label=os.path.basename(args.twt),
            s11_path=args.s11, s22_path=args.s22, twt_path=args.twt,
            pin_w=pin, loss_db=loss, combo_index=1,
            smooth_window_ghz=smooth)
    except Exception as exc:
        print(f"错误：{exc}", file=sys.stderr)
        return 2

    print(format_stability_summary(result))

    if args.csv:
        rows = export_analysis_csv([result], args.csv)
        print(f"\n已导出 {rows} 行对比数据 -> {args.csv}")

    if args.out:
        try:
            import matplotlib
            matplotlib.use("Agg")
            from matplotlib.figure import Figure

            from .core.stability_plot import draw_stability_axes
        except Exception as exc:
            print(f"错误：保存图像需要 matplotlib：{exc}", file=sys.stderr)
            return 3
        figure = Figure(figsize=(8.0, 5.6), dpi=140)
        axes = figure.add_subplot(111)
        draw_stability_axes(axes, [result])
        figure.savefig(args.out, dpi=150)
        print(f"图像已保存 -> {args.out}")
    return 0


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="SWS 色散表 + PIC 电子能量分布 + 快速稳定性分析 统一工具")
    parser.add_argument("--pic", action="store_true",
                        help="无界面运行 PIC 能量统计（配合 --file/--lo/--hi）")
    parser.add_argument("--file", help="PIC Frame 数据文件")
    parser.add_argument("--lo", type=float, help="轴向位置下界 (mm)")
    parser.add_argument("--hi", type=float, help="轴向位置上界 (mm)")
    parser.add_argument("--bins", type=int, default=20, help="直方图区间数（默认 20）")
    parser.add_argument("--skip", type=int, default=3, help="跳过头部行数（默认 3）")
    parser.add_argument("--out", help="输出图像路径（PIC 模式下为粒子 CSV）")
    parser.add_argument("--stability", action="store_true",
                        help="无界面运行快速稳定性分析（配合 --s11/--s22/--twt）")
    parser.add_argument("--s11", help="S11 文件（两列：频率 GHz、幅度 dB）")
    parser.add_argument("--s22", help="S22 文件")
    parser.add_argument("--twt", help="TWT 结果 CSV（曲线名称/频率/输出功率）")
    parser.add_argument("--pin", type=float, default=None,
                        help="输入功率 Pin（W，默认 1e-4）")
    parser.add_argument("--loss", type=float, default=None,
                        help="恒定损耗 Loss（dB，默认 0，计入 Gain_Capacity）")
    parser.add_argument("--smooth", type=float, default=None,
                        help="Gain_Capacity 平滑窗口（GHz，默认 1；0 = 不光滑）")
    parser.add_argument("--csv", help="稳定性分析对比数据导出路径")
    parser.add_argument("--smoke", action="store_true", help=argparse.SUPPRESS)
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.smoke:
        from .app import run_smoke
        run_smoke()
        print("GUI smoke test OK")
        return 0
    if args.pic:
        return run_pic_cli(args)
    if args.stability:
        return run_stability_cli(args)
    from .app import launch
    return launch()


if __name__ == "__main__":
    sys.exit(main())
