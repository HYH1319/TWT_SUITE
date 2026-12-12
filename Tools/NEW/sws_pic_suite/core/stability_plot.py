# -*- coding: utf-8 -*-
"""把稳定性分析结果画到 matplotlib 坐标轴上（GUI 与命令行共用）。

图形约定：

- 实线 = Gain（实际增益，10*log10(Pout/Pin)）
- 点划线 = Gain_Capacity 平滑后（虚 Gain_Capacity，风险判定依据）
- 细虚线（半透明）= Gain_Capacity 原始值（S 参数抖动，仅作参考）
- 浅色阴影 = Gain 超过平滑容量的重叠区域（风险区）
- 叉号 = Gain 与平滑容量的交点

同一个参数组合用同一种颜色；不同组合用不同颜色，便于对比。

本模块只在真正绘图时才导入 matplotlib，所以没有 matplotlib 的
“最小体积”打包里，核心计算、文本报告、CSV 导出仍然可用。
"""

from __future__ import annotations

from typing import Sequence

from .stability import COMBO_COLORS, StabilityResult

_RISK_LEVEL_EN = {"无": "none", "低": "low", "中": "medium", "高": "high"}


def combo_color(result: StabilityResult) -> str:
    if result.color:
        return result.color
    return COMBO_COLORS[result.combo_index % len(COMBO_COLORS)]


def draw_stability_axes(ax, results: Sequence[StabilityResult], *,
                        show_risk: bool = True, show_smooth: bool = True,
                        annotate: bool = True) -> None:
    """在 ``ax`` 上画 Gain / 平滑容量 / 原始容量 / 重叠区域；调用前会 clear。"""
    try:
        import matplotlib  # noqa: F401  确认环境里有 matplotlib
    except Exception as exc:  # pragma: no cover - 取决于运行环境
        raise RuntimeError("绘图需要安装 matplotlib。") from exc

    ax.clear()
    figure = ax.figure
    for legend in list(figure.legends):
        legend.remove()
    try:
        figure.subplots_adjust(left=0.10, right=0.985, top=0.90, bottom=0.26)
    except Exception:
        pass
    axis_font = 10
    title_font = 11.5

    if not results:
        ax.text(0.5, 0.5, "Load the S-parameters and TWT results, then click Analyze",
                ha="center", va="center", transform=ax.transAxes,
                fontsize=11, color="#666")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title("Quick Stability Analysis", fontsize=title_font)
        return

    x_min = min(r.freqs_ghz[0] for r in results)
    x_max = max(r.freqs_ghz[-1] for r in results)
    y_values: list[float] = []
    crossings_total = 0
    risk_total = 0
    risk_label_done = False
    raw_label_done = False
    worst_result = max(results, key=lambda item: (item.risk_area,
                                                  item.n_risk_bands))

    for result in results:
        color = combo_color(result)
        index = result.combo_index
        for analysis in result.series:
            parts = []
            if index:
                parts.append(f"combo {index}")
            if analysis.risk_level:
                parts.append(f"risk {_RISK_LEVEL_EN.get(analysis.risk_level, '')}")
            if result.loss_db:
                parts.append(f"loss {result.loss_db:g} dB")
            suffix = f" ({', '.join(parts)})" if parts else ""

            ax.plot(analysis.freqs_ghz, analysis.gain_db, color=color,
                    linewidth=2.0, label=f"Gain{suffix}", zorder=5)

            if show_smooth:
                smoothed_label = (f"Capacity smoothed (combo {index})"
                                  if index else "Capacity smoothed")
                ax.plot(analysis.freqs_ghz, analysis.capacity_db, color=color,
                        linewidth=1.5, linestyle="-.",
                        label=smoothed_label, zorder=4)
            ax.plot(analysis.freqs_ghz, analysis.capacity_raw_db, color=color,
                    linewidth=0.9, linestyle="--", alpha=0.45,
                    label=("Capacity raw (S-params)"
                           if not raw_label_done else None),
                    zorder=3)
            raw_label_done = True

            y_values.extend(analysis.gain_db)
            y_values.extend(analysis.capacity_db if show_smooth
                            else analysis.capacity_raw_db)

            if show_risk:
                for start, end in analysis.risk_bands:
                    ax.axvspan(start, end, color=color, alpha=0.10, linewidth=0,
                               label=("Risk zone" if not risk_label_done
                                      else None),
                               zorder=1)
                    risk_label_done = True
                    risk_total += 1

            if analysis.crossings:
                ax.plot([c.freq_ghz for c in analysis.crossings],
                        [c.gain_db for c in analysis.crossings],
                        linestyle="none", marker="x", markersize=7,
                        markeredgewidth=1.5, color=color,
                        label="Intersection (×)" if crossings_total == 0
                        else None,
                        zorder=6)
                crossings_total += len(analysis.crossings)

            if (annotate and (len(results) == 1 or result is worst_result)
                    and analysis.risk_bands and analysis.max_excess_db > 0):
                ax.annotate(
                    f"max excess {analysis.max_excess_db:+.2f} dB",
                    xy=(analysis.max_excess_freq,
                        analysis.gain_db[analysis.diff_db.index(
                            analysis.max_excess_db)]),
                    xytext=(8, 14), textcoords="offset points",
                    fontsize=8, color=color,
                    arrowprops=dict(arrowstyle="->", color=color, lw=0.8,
                                    shrinkA=2, shrinkB=2),
                    zorder=7)

    # 坐标范围：留 3% 余量，避免曲线贴边
    x_pad = (x_max - x_min) * 0.02 if x_max > x_min else 1.0
    ax.set_xlim(x_min - x_pad, x_max + x_pad)
    if y_values:
        y_lo, y_hi = min(y_values), max(y_values)
        y_pad = max((y_hi - y_lo) * 0.08, 1.0)
        ax.set_ylim(y_lo - y_pad, y_hi + y_pad)

    ax.set_xlabel("Frequency (GHz)", fontsize=axis_font)
    ax.set_ylabel("Gain / Gain_Capacity (dB)", fontsize=axis_font)
    ax.set_title(
        "Quick Stability Analysis — Gain vs smoothed Gain_Capacity "
        "(risk basis)",
        fontsize=title_font)
    ax.grid(True, alpha=0.25, linestyle=":")
    for label in ax.get_xticklabels() + ax.get_yticklabels():
        label.set_fontsize(9)

    handles, labels = ax.get_legend_handles_labels()
    if handles:
        columns = 2 if len(results) == 1 else (3 if len(results) == 2 else 4)
        figure.legend(handles, labels, loc="lower center",
                      bbox_to_anchor=(0.5, 0.015), ncol=columns,
                      fontsize=7.2 if len(results) > 1 else 8.0,
                      frameon=False, handlelength=1.8, columnspacing=1.2)

    windows = sorted({round(result.smooth_window_ghz, 6) for result in results})
    window_text = (f"smooth {windows[0]:g} GHz" if len(windows) == 1
                   else "smooth: " + "/".join(f"{w:g}" for w in windows) + " GHz")
    subtitle = (f"{window_text}   crossings: {crossings_total}   "
                f"risk bands: {risk_total}   × = intersection")
    ax.text(0.01, 0.985, subtitle, transform=ax.transAxes, fontsize=8.4,
            color="#555", va="top", ha="left")
