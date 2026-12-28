# -*- coding: utf-8 -*-
"""
引导优化计算核心 (无 Qt 依赖) —— 行波管色散耦合表 -> 频率增益设计 -> RVEA 周期长度优化
本仓库版本使用 rvea/RVEA_CORE_UNIMODAL.py，单峰约束 (p 先单调增后单调减) 可开关：
GuideParams.unimodal=True(默认) 时启用，False 时按原版 RVEA 搜索。

程序流程 (与 GUI 的 ①~⑤ 对应):
  ① 用色散耦合表扫频, 计算小信号线性增益 G(f); 调整周期总数 N 使带内最大线性增益
     = Gneed + lin_margin (允许 ±0.5 dB 的整数 N 误差)。A 落在最大增益左侧 -3 dB
     (D=G(A)-Gmax+3=0) 是经验推荐、不是硬约束：先求 A≈-3 的参考根，再在 A 更高
     的方向搜索 V，用“全带起伏 + A=-3 软偏好”评分。A 明显低于 -3 dB 会被强罚；权重
     由 GuideParams.step1_edge_weight 控制 (0=只追求全带平坦)。
  ② 校核 A / B / C 三点: 三点增益应都 ≥ 带内最大增益 - flatness_db; 若 C 不满足,
     按 "Kc(C)=Kc(A)/2" 重新推荐 C, 并提示原频带可能无法满足要求。
  ③ 将周期数量 N 离散: 正常段每 6 周期一块, 衰减/漂移段原样保留,
     总段数可变 (例: N=[18,1,36], 衰减[1] -> 10 段, 衰减索引[3]).
     衰减段 N/p 固定: 步骤①不缩放、步骤④不优化、步骤⑥不手动改。
     互作用段锁定 (可选): GuideParams.interaction_lock_idx 填离散后 N9/p9 的 0 起段号;
     这些段从步骤③后固定 N/p (步骤④不优化、步骤⑤/⑥不改)。步骤①仍自动设计 N0。
     周期长度 p 按子段复制。比较"原结构"和"离散结构"的扫频输出, 一致则离散化通过。
  ④ 把 N9 / p9 / V / I / Pin / Fn_K / 调整系数等带入已有的 RVEA 多目标优化器,
     只优化未锁定段的 p (衰减段 + 用户互作用锁定段固定); 先核对优化器在 A/B/C 的
     初始输出功率与扫频器完全一致。优化器按频点使用各自的 Loss_perunit；
     RVEA 空槽补满默认开启，种群保持 n_ref，避免 A/B/C 高度相关时塌缩；
     单峰投影与可调段盒约束兼容(可调段统一倍率边界)。
     注意: 对离散结构的所有扫频都必须使用映射后的 section9, 不能用原始衰减索引。
  ⑤ 用优化器推荐的 p_opted 做全带扫频, 检查 A~C 内起伏 ≤ flatness_db、相邻跳变和
     增益; 若不满足, 先用 RVEA Pareto 备选做全带复核, 再做 p 向初始 p0 阻尼、
     末端可调段 N 微调和 V 微调（N-V 耦合）。若仍不通过，用真实 A~C 带内指标做
     低维局部模式搜索 (p 坐标 + V + 末端 N)，批量使用进程池；这不改变三点 RVEA
     的物理评估次数。最后输出报告与数据。

物理核心一致性:
  本目录采用分类布局：core/ 提供小信号与非线性物理核心，rvea/ 提供 RVEA 实现。
  引导优化器通过 core/Noline_GAIN_MAINCALL_VUCORE_MIXPVT_NUMBA.py 段级入口
  访问物理核心，与主扫频和 RVEA 使用同一套 sheet-beam 求解链。
"""

from __future__ import annotations

import os
import sys
import io
import math
import json
import csv
import time
import glob
import bisect
import contextlib
import traceback
import threading
from dataclasses import dataclass, field, asdict
from typing import List, Optional, Tuple, Dict, Any, Callable

import multiprocessing as mp

# --------------------------------------------------------------------------
# 路径与物理核心
# --------------------------------------------------------------------------
HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = HERE
# SOLVER_DIR is also the default base for locating main-GUI config files.
SOLVER_DIR = HERE
OPTIMIZER_DIR = HERE

if HERE not in sys.path:
    sys.path.insert(0, HERE)

import Noline_GAIN_MAINCALL_VUCORE_MIXPVT_NUMBA as _gain_core

# 静音包装: 物理核心内部有大量 print, 优化时会拖慢并刷屏。
if not getattr(_gain_core, "_guided_quiet_patched", False):
    _ORIG_CALC = _gain_core.calculate_SEGMENT_TWT_NOLINE

    def _quiet_calc(*args, **kwargs):
        with contextlib.redirect_stdout(io.StringIO()):
            return _ORIG_CALC(*args, **kwargs)

    _gain_core.calculate_SEGMENT_TWT_NOLINE = _quiet_calc
    _gain_core._guided_quiet_patched = True

# 本仓库使用单峰约束版 RVEA (与原版同一套接口); 原版 CORE 仍保留在 rvea/ 目录参考。
from RVEA_CORE_UNIMODAL import (
    FreqParam,
    FixedParams,
    Coeffs,
    RVEAConfig,
    RVEAOptimizer,
    evaluate_single_point,
    repair_unimodal,
    is_unimodal,
    unimodality_peak_range,
)
import RVEA_CORE_UNIMODAL as _opt_core

# 若优化器核心在 patch 之前就已经 import, 替换它的全局引用, 保证 worker 也静音。
if hasattr(_opt_core, "calculate_SEGMENT_TWT_NOLINE"):
    _opt_core.calculate_SEGMENT_TWT_NOLINE = _gain_core.calculate_SEGMENT_TWT_NOLINE

import numpy as np

# --------------------------------------------------------------------------
# 常量
# --------------------------------------------------------------------------
PRECISION_LIST = ["标准精度", "高精度", "极高精度"]
DEFAULT_SECTION = [0]
DEFAULT_A = 92.0
DEFAULT_C = 96.0
DEFAULT_GNEED = 30.0
DEFAULT_LIN_MARGIN = 20.0
DEFAULT_PIN_LIN = 1e-4
DEFAULT_PIN_OP = 0.1
TARGET_3DB = 3.0


class GuidedError(Exception):
    """引导流程中的可预期错误。"""


class StopRequested(Exception):
    """用户请求停止。"""


# --------------------------------------------------------------------------
# 数据类 / 参数
# --------------------------------------------------------------------------
@dataclass
class PhysicsSpec:
    """除频率相关参数 (Kc/Vpc/Loss) 外的固定物理参数。"""
    I: float
    w: float
    t: float
    Fn_K: float
    loss_attu: float
    section_seg_idx: List[int]
    vpc_coeff: float
    kc_coeff: float
    precision: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class GuideParams:
    """引导优化的全部设计/算法参数 (GUI 直接填充)。"""
    # 固定物理参数
    I: float = 0.3
    V_init: float = 23000.0
    p_init: List[float] = field(default_factory=lambda: [0.5])
    N_init: List[int] = field(default_factory=lambda: [50])
    w: float = 0.2
    t: float = 0.2
    Fn_K: float = 1.5
    loss_attu: float = 0.0
    section_seg_idx: List[int] = field(default_factory=lambda: [0])
    vpc_coeff: float = 0.8
    kc_coeff: float = 1.0
    precision: str = "标准精度"

    # 设计目标
    A: float = DEFAULT_A
    C: float = DEFAULT_C
    Gneed: float = DEFAULT_GNEED
    lin_margin: float = DEFAULT_LIN_MARGIN
    Pin_lin: float = DEFAULT_PIN_LIN
    Pin_op: float = DEFAULT_PIN_OP

    # 算法
    N_min: int = 2
    N_max: int = 500
    n_partitions: int = 12
    max_iter: int = 50
    workers: int = field(default_factory=lambda: max(1, (os.cpu_count() or 1) - 1))
    bounds_lo: float = 0.7
    bounds_hi: float = 1.15
    seed: int = 2024
    final_step: float = 0.5

    # 校核 / 筛选
    flatness_db: float = 3.0
    smooth_jump_db: float = 2.0
    band_check_pin: str = "lin"      # 'lin' 或 'op'
    opt_pin_mode: str = "op"         # 'lin' 或 'op'
    auto_smooth: bool = True
    unimodal: bool = True            # ★ 可选: 单峰周期约束(先增后减)
    # 加速版按用户要求默认开启：每代补满到参考向量数，保持 Pareto 多样性和并行度。
    fill_population: bool = True
    # ③ 离散化: 正常段每块 normal_chunk_len 周期拆分, 衰减段原样保留 (N/p 均不动)
    normal_chunk_len: float = 6.0
    # ③ 离散后互作用段锁定: 这些索引对应的 N9 段 N/p 固定, 从步骤③之后生效
    # (0 开始, 与 N9/p9 的离散段索引一致; 衰减段本身已固定, 无需重复填写)
    interaction_lock_idx: List[int] = field(default_factory=list)
    opt_loss: Optional[float] = None
    smooth_alpha_step: float = 0.05
    # 步骤① A=-3 dB 是经验推荐而非硬约束：权重越大越贴近 -3 dB；0 表示
    # 只追求带内平坦度（A 只能高于 -3 dB，不允许明显低于 -3 dB）。
    step1_edge_weight: float = 1.0

    # ------------------------------------------------------------------
    def normalize(self) -> "GuideParams":
        self.I = float(self.I)
        self.V_init = float(self.V_init)
        self.w = float(self.w)
        self.t = float(self.t)
        self.Fn_K = float(self.Fn_K)
        self.loss_attu = float(self.loss_attu)
        self.vpc_coeff = float(self.vpc_coeff)
        self.kc_coeff = float(self.kc_coeff)
        self.A = float(self.A)
        self.C = float(self.C)
        self.Gneed = float(self.Gneed)
        self.lin_margin = float(self.lin_margin)
        self.Pin_lin = float(self.Pin_lin)
        self.Pin_op = float(self.Pin_op)
        self.N_min = int(self.N_min)
        self.N_max = int(self.N_max)
        self.n_partitions = int(self.n_partitions)
        self.max_iter = int(self.max_iter)
        self.workers = int(self.workers)
        self.bounds_lo = float(self.bounds_lo)
        self.bounds_hi = float(self.bounds_hi)
        self.seed = int(self.seed)
        self.final_step = float(self.final_step)
        self.flatness_db = float(self.flatness_db)
        self.smooth_jump_db = float(self.smooth_jump_db)
        self.smooth_alpha_step = float(self.smooth_alpha_step)
        self.step1_edge_weight = max(0.0, float(self.step1_edge_weight))

        self.N_init = [int(v) for v in self.N_init]
        self.p_init = [float(v) for v in self.p_init]
        self.section_seg_idx = [int(v) for v in self.section_seg_idx]

        if not self.N_init or any(n <= 0 for n in self.N_init):
            raise GuidedError("N_init 必须为正整数列表")
        if any(p <= 0 for p in self.p_init):
            raise GuidedError("p_init 必须为正数列表")
        if len(self.p_init) == 1 and len(self.N_init) > 1:
            self.p_init = self.p_init * len(self.N_init)
        if len(self.p_init) != len(self.N_init):
            raise GuidedError(
                "p_init 与 N_init 长度不一致: len(p)=%d, len(N)=%d"
                % (len(self.p_init), len(self.N_init)))
        if not self.section_seg_idx:
            self.section_seg_idx = [0]
        if any(i < 0 for i in self.section_seg_idx):
            raise GuidedError("section_seg_idx 不能为负数")
        if self.section_seg_idx and max(self.section_seg_idx) >= len(self.N_init):
            raise GuidedError("section_seg_idx 超出 N_init 段数")
        if self.precision not in PRECISION_LIST:
            raise GuidedError("precision 必须是 %s 之一" % PRECISION_LIST)
        if self.Pin_lin <= 0 or self.Pin_op <= 0:
            raise GuidedError("Pin_lin / Pin_op 必须大于 0")
        if not (self.A < self.C):
            raise GuidedError("必须满足 A < C")
        if self.N_max <= self.N_min:
            raise GuidedError("N_max 必须大于 N_min")
        if self.bounds_lo <= 0 or self.bounds_hi <= self.bounds_lo:
            raise GuidedError("p 边界必须满足 0 < lo < hi")
        if self.workers < 1:
            self.workers = 1
        if self.band_check_pin not in ("lin", "op"):
            self.band_check_pin = "lin"
        if self.opt_pin_mode not in ("lin", "op"):
            self.opt_pin_mode = "op"
        if self.flatness_db <= 0:
            self.flatness_db = 3.0
        if self.smooth_jump_db <= 0:
            self.smooth_jump_db = 2.0
        if self.final_step <= 0:
            self.final_step = 0.5
        if self.smooth_alpha_step <= 0 or self.smooth_alpha_step > 0.5:
            self.smooth_alpha_step = 0.05
        self.unimodal = bool(self.unimodal)
        self.fill_population = bool(self.fill_population)
        self.normal_chunk_len = float(self.normal_chunk_len)
        if self.normal_chunk_len < 1:
            self.normal_chunk_len = 6.0
        self.interaction_lock_idx = sorted({int(v) for v in
                                            (self.interaction_lock_idx or [])})
        if any(v < 0 for v in self.interaction_lock_idx):
            raise GuidedError("interaction_lock_idx 不能为负数")
        if self.opt_loss is not None:
            self.opt_loss = float(self.opt_loss)
        return self

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "GuideParams":
        obj = cls()
        for k, v in (data or {}).items():
            if hasattr(obj, k):
                setattr(obj, k, v)
        return obj.normalize()


# --------------------------------------------------------------------------
# 色散耦合表
# --------------------------------------------------------------------------
def _is_number(s: Any) -> bool:
    try:
        v = float(str(s).strip())
        return math.isfinite(v)
    except Exception:
        return False


def read_text_auto(path: str) -> str:
    """依次尝试常见编码读取文本。"""
    last = None
    for enc in ("utf-8-sig", "utf-8", "gbk", "mbcs", "cp936", "latin-1"):
        try:
            with open(path, "r", encoding=enc) as f:
                return f.read()
        except UnicodeDecodeError as e:
            last = e
            continue
        except Exception as e:
            raise
    raise GuidedError("无法解码文件 %s: %s" % (path, last))


class DispersionTable:
    """频率 -> (Kc, Loss_perunit, Vpc) 的色散耦合表。"""

    def __init__(self, records: List[Tuple[float, float, float, float]]):
        rows = []
        for rec in records:
            if len(rec) < 4:
                continue
            f, kc, loss, vpc = (float(rec[0]), float(rec[1]),
                                float(rec[2]), float(rec[3]))
            if not all(math.isfinite(x) for x in (f, kc, loss, vpc)):
                continue
            rows.append((f, kc, loss, vpc))
        if len(rows) < 2:
            raise GuidedError("色散耦合表至少需要 2 个有效频点")
        rows.sort(key=lambda r: r[0])
        for i in range(1, len(rows)):
            if abs(rows[i][0] - rows[i - 1][0]) < 1e-9:
                raise GuidedError("色散表存在重复频点: %.6g GHz" % rows[i][0])
        for f, kc, loss, vpc in rows:
            if kc <= 0:
                raise GuidedError("频点 %.6g GHz 的 Kc 必须大于 0" % f)
            if not (0.0 < vpc < 1.5):
                raise GuidedError("频点 %.6g GHz 的 Vpc 异常: %.6g" % (f, vpc))
            if loss < 0:
                raise GuidedError("频点 %.6g GHz 的 Loss 不能为负" % f)
        self.rows = rows

    # ---------------- 构造 ----------------
    @classmethod
    def from_records(cls, records) -> "DispersionTable":
        """records 顺序: (Kc, Loss, Freq, Vpc) —— 与主 GUI 的 variable 行一致。"""
        out = []
        for r in records:
            if isinstance(r, dict):
                out.append((float(r.get("Freq", r.get("freq", 0))),
                            float(r.get("Kc", r.get("kc", 0))),
                            float(r.get("Loss_perunit", r.get("loss", 0))),
                            float(r.get("Vpc", r.get("vpc", 0)))))
            else:
                if len(r) < 4:
                    continue
                # 主 GUI 行顺序为 [Kc, Loss, Freq, Vpc]; DispersionTable 内部按
                # (Freq, Kc, Loss, Vpc) 存储。
                out.append((float(r[2]), float(r[0]), float(r[1]), float(r[3])))
        return cls(out)

    @classmethod
    def from_csv(cls, path: str) -> "DispersionTable":
        return cls.from_text(read_text_auto(path))

    @classmethod
    def from_text(cls, text: str) -> "DispersionTable":
        """解析 CSV/剪贴板文本。支持带表头 (自动识别列顺序) 或无表头，
        无表头时列顺序按主 GUI: Kc, Loss, Freq, Vpc。"""
        raw = list(csv.reader(io.StringIO(text)))
        raw = [r for r in raw if any(str(c).strip() for c in r)]
        if not raw:
            raise GuidedError("文本为空")

        header = raw[0]
        has_header = any(not _is_number(c) for c in header)
        idx_freq = idx_kc = idx_vpc = idx_loss = None
        start = 0
        if has_header:
            start = 1
            low = [str(c).strip().lower() for c in header]
            for i, c in enumerate(low):
                if idx_freq is None and ("freq" in c or "频率" in c or "ghz" in c):
                    idx_freq = i
                if idx_kc is None and ("kc" in c or "zk" in c or "阻抗" in c
                                       or "imped" in c):
                    idx_kc = i
                if idx_vpc is None and ("vpc" in c or "相速" in c or "v_p" in c):
                    idx_vpc = i
                if idx_loss is None and ("loss" in c or "损耗" in c):
                    idx_loss = i
            # 若只有部分表头可识别, 仍按主 GUI 的列顺序 Kc, Loss, Freq, Vpc
            if not (idx_freq is not None and idx_kc is not None and idx_vpc is not None):
                idx_kc, idx_loss, idx_freq, idx_vpc = 0, 1, 2, 3
        else:
            idx_kc, idx_loss, idx_freq, idx_vpc = 0, 1, 2, 3

        records = []
        for row in raw[start:]:
            cells = [str(c).strip() for c in row]
            if not cells or all(c == "" for c in cells):
                continue
            try:
                need = [idx_freq, idx_kc, idx_vpc]
                if max(need) >= len(cells):
                    continue
                if not all(_is_number(cells[i]) for i in need):
                    continue
                freq = float(cells[idx_freq])
                kc = float(cells[idx_kc])
                vpc = float(cells[idx_vpc])
                if idx_loss is not None and idx_loss < len(cells) and _is_number(cells[idx_loss]):
                    loss = float(cells[idx_loss])
                else:
                    loss = 0.0
                records.append((freq, kc, loss, vpc))
            except Exception:
                continue
        if not records:
            raise GuidedError("CSV 中没有识别到有效的 [Kc, Loss, Freq, Vpc] 数据行")
        return cls(records)

    @classmethod
    def from_main_config(cls, path: str):
        """读取主 GUI 的 TWT_Config_*.json; 返回 (table, fixed_dict, precision)。"""
        text = read_text_auto(path)
        data = json.loads(text)
        variable = data.get("variable", [])
        records = []
        for row in variable:
            if not isinstance(row, (list, tuple)) or len(row) < 4:
                continue
            if not (_is_number(row[0]) and _is_number(row[2]) and _is_number(row[3])):
                continue
            records.append((float(row[2]), float(row[0]),
                            float(row[1]) if _is_number(row[1]) else 0.0,
                            float(row[3])))
        if len(records) < 2:
            raise GuidedError("主 GUI 配置中没有足够的色散表数据")
        return cls(records), dict(data.get("fixed", {})), data.get("precision", "标准精度")

    @staticmethod
    def find_latest_main_config(base_dir: Optional[str] = None) -> Optional[str]:
        """查找最新的主 GUI 配置。

        base_dir 可以是下面任意一种（方便单文件版用户手动指定）：
          1. 主 GUI 项目根目录（如 SB_VFSOLVER-ACCEL，其下有 config/）；
          2. 直接是 config 目录（其下直接是 TWT_Config_*.json）；
          3. 一个 TWT_Config_*.json 文件本身。
        找不到返回 None。文件名带 YYYYMMDD_HHMMSS；onefile 解包会丢失原始
        mtime，因此文件名优先，mtime 只作同文件名的兜底。
        """
        base = os.path.abspath(base_dir or SOLVER_DIR)
        candidates: List[str] = []
        if os.path.isfile(base):
            if (os.path.basename(base).lower().startswith("twt_config_")
                    and base.lower().endswith(".json")):
                candidates = [base]
        elif os.path.isdir(base):
            patterns = (
                os.path.join(base, "TWT_Config_*.json"),
                os.path.join(base, "config", "TWT_Config_*.json"),
            )
            for pat in patterns:
                candidates.extend(p for p in glob.glob(pat) if os.path.isfile(p))
        else:
            return None
        if not candidates:
            return None
        # 同一目录两种模式可能都命中；去重后按文件名（时间戳）排序。
        candidates = list(dict.fromkeys(candidates))
        candidates.sort(key=lambda p: (os.path.basename(p), os.path.getmtime(p)),
                        reverse=True)
        return candidates[0]

    # ---------------- 查询 ----------------
    @property
    def f_min(self) -> float:
        return self.rows[0][0]

    @property
    def f_max(self) -> float:
        return self.rows[-1][0]

    @property
    def frequencies(self) -> List[float]:
        return [r[0] for r in self.rows]

    def interp(self, freq: float) -> Tuple[float, float, float]:
        """返回 (Kc, Loss_perunit, Vpc); 超出表格范围时钳位到端点。"""
        rows = self.rows
        if freq <= rows[0][0]:
            _, kc, loss, vpc = rows[0]
            return kc, loss, vpc
        if freq >= rows[-1][0]:
            _, kc, loss, vpc = rows[-1]
            return kc, loss, vpc
        fs = self.frequencies
        i = bisect.bisect_right(fs, freq) - 1
        f0, k0, l0, v0 = rows[i]
        f1, k1, l1, v1 = rows[i + 1]
        span = f1 - f0
        if span <= 0:
            return k0, l0, v0
        t = (freq - f0) / span
        return (k0 + t * (k1 - k0),
                l0 + t * (l1 - l0),
                v0 + t * (v1 - v0))

    def record_at(self, freq: float) -> Tuple[float, float, float, float]:
        kc, loss, vpc = self.interp(freq)
        return (freq, kc, loss, vpc)

    def _exact_row(self, freq: float):
        for (f, kc, loss, vpc) in self.rows:
            if abs(f - freq) < 1e-9:
                return (f, kc, loss, vpc)
        return None

    def design_grid(self, a: float, c: float) -> List[Tuple[float, float, float, float]]:
        """设计网格: 表格中 [a,c] 的点 + 端点 a,c; 端点用插值。"""
        freqs = [r[0] for r in self.rows if a - 1e-9 <= r[0] <= c + 1e-9]
        freqs += [a, c]
        freqs = sorted(freqs)
        uniq = []
        for f in freqs:
            if not uniq or abs(f - uniq[-1]) > 1e-9:
                uniq.append(f)
        out = []
        for f in uniq:
            row = self._exact_row(f)
            if row is not None:
                out.append(row)
            else:
                out.append(self.record_at(f))
        return out

    def uniform_grid(self, a: float, b: float, step: float,
                     include_points: Optional[List[float]] = None
                     ) -> List[Tuple[float, float, float, float]]:
        """在 [a,b] 上以 step 均匀取点 (含端点), 再并入 include_points。"""
        if b <= a:
            raise GuidedError("uniform_grid 需要 b > a")
        if step is None or step <= 0:
            return self.design_grid(a, b)
        n = max(1, int(round((b - a) / step)))
        freqs = [a + (b - a) * i / n for i in range(n + 1)]
        for p in (include_points or []):
            if a - 1e-9 <= p <= b + 1e-9:
                freqs.append(float(p))
        freqs.sort()
        uniq = []
        for f in freqs:
            if not uniq or abs(f - uniq[-1]) > 1e-9:
                uniq.append(f)
        return [self.record_at(f) for f in uniq]

    def kc_half_frequency(self, a: float) -> Optional[float]:
        """A 点阻抗减半的频点 (在 A 的右侧查找第一个 Kc=Kc(A)/2 的交点)。

        相邻表格点之间按线性插值；区间被 A 截断时先求 A 处 Kc，避免
        把 A 左侧的等值点误当成 A 右侧的解。
        """
        target = self.interp(a)[0] * 0.5
        rows = self.rows
        eps = 1e-12
        for i in range(len(rows) - 1):
            f0, k0, _, _ = rows[i]
            f1, k1, _, _ = rows[i + 1]
            if f1 <= a + eps:
                continue
            fs = max(f0, a)
            if fs > f1 + eps:
                continue
            # 区间 [fs, f1] 上的 Kc 线性值
            if f1 - f0 <= eps:
                ks = k1
                ke = k1
            else:
                t0 = max(0.0, min(1.0, (fs - f0) / (f1 - f0)))
                ks = k0 + t0 * (k1 - k0)
                ke = k1
            ds, de = ks - target, ke - target
            if abs(ds) <= eps:
                return None if fs <= a + eps else float(fs)
            if abs(de) <= eps:
                return float(f1)
            if ds * de < 0:
                # 在 [fs, f1] 上线性求解
                f = fs + (target - ks) / (ke - ks) * (f1 - fs)
                if f > a + eps:
                    return float(f)
        return None

    def loss_constant(self, a: float, c: float) -> Optional[float]:
        """[a,c] 内若各频点 Loss 相同则返回该值, 否则返回 None。"""
        grid = self.design_grid(a, c)
        vals = [r[2] for r in grid]
        if not vals:
            return None
        if max(vals) - min(vals) < 1e-12:
            return float(vals[0])
        return None

    def to_records(self) -> List[List[float]]:
        return [[r[1], r[2], r[0], r[3]] for r in self.rows]


# --------------------------------------------------------------------------
# 小工具
# --------------------------------------------------------------------------
def vpc_calc(v: float) -> float:
    """相对论归一化电子速度, 与 TWT_CORE_SIMP.Vpc_calc 一致。"""
    gamma = v / 5.11e5
    return math.sqrt(1.0 - 1.0 / (1.0 + gamma) ** 2)


def v_sync(vpc: float) -> float:
    """Vpc_calc(V) 的反函数: 使 Vec==Vpc 的束电压。"""
    if not (0.0 < vpc < 1.0):
        raise GuidedError("Vpc 必须在 (0,1) 内: %r" % vpc)
    gamma = 1.0 / math.sqrt(1.0 - vpc ** 2) - 1.0
    return gamma * 5.11e5


def db_gain(pout: float, pin: float) -> float:
    if pout is None or pin is None or pin <= 0 or pout <= 0 or not math.isfinite(pout):
        return float("-inf")
    return 10.0 * math.log10(pout / pin)


def _safe_float(x, default=0.0):
    try:
        v = float(x)
        return v if math.isfinite(v) else default
    except Exception:
        return default


def _dedupe_sorted(vals: List[float], tol: float = 1e-9) -> List[float]:
    out = []
    for v in sorted(vals):
        if not out or abs(v - out[-1]) > tol:
            out.append(v)
    return out


# --------------------------------------------------------------------------
# 物理评估
# --------------------------------------------------------------------------
def evaluate_point(spec: PhysicsSpec, freq: float, kc: float, vpc: float,
                   loss: float, N_list: List[int], p_list: List[float],
                   V: float, Pin: float) -> float:
    """单频点输出功率。p_list 与 N_list 等长; 调用已静音的物理核心。"""
    if not p_list:
        raise GuidedError("p_list 为空")

    def para_func(p, idx, Vpc, Kc):
        first = p[0]
        delta = (p[idx] - first) / first if first != 0 else 0.0
        return {"Vpc": Vpc + spec.vpc_coeff * delta * Vpc,
                "Kc": Kc + spec.kc_coeff * delta * Kc}

    res = _gain_core.calculate_SEGMENT_TWT_NOLINE(
        I=spec.I,
        V=V,
        Kc=kc,
        Loss_perunit=loss,
        SectionedSEGMENT_IDX=list(spec.section_seg_idx),
        p_SWS=list(p_list),
        N_unit=list(N_list),
        w=spec.w,
        t=spec.t,
        Fn_K=spec.Fn_K,
        f0_GHz=freq,
        Vpc=vpc,
        para_func=para_func,
        P_in=Pin,
        Loss_attu=spec.loss_attu,
        precision=spec.precision,
    )
    return float(res["输出功率P_out"])


def _sweep_worker(task):
    """multiprocessing worker: (spec, freq, kc, vpc, loss, N, p, V, Pin)。"""
    spec, freq, kc, vpc, loss, N_list, p_list, V, Pin = task
    try:
        val = evaluate_point(spec, freq, kc, vpc, loss, N_list, p_list, V, Pin)
        return freq, val, None
    except Exception as e:  # 把错误带回主进程, 而不是让 pool 抛栈
        return freq, float("nan"), "%s: %s" % (type(e).__name__, e)


def _batch_sweep_worker(task):
    """multiprocessing worker: 批量候选中某候选的某频点。"""
    ci, spec, freq, kc, vpc, loss, N_list, p_list, V, Pin = task
    try:
        val = evaluate_point(spec, freq, kc, vpc, loss, N_list, p_list, V, Pin)
        return ci, freq, val, None
    except Exception as e:
        return ci, freq, float("nan"), "%s: %s" % (type(e).__name__, e)


class SweepEngine:
    """可复用的扫频进程池。with SweepEngine(workers) as sw: ..."""

    def __init__(self, workers: int = 1):
        self.workers = max(1, int(workers))
        self.pool = None

    def start(self):
        if self.pool is None:
            self.pool = mp.Pool(processes=self.workers)

    def close(self):
        if self.pool is not None:
            try:
                self.pool.terminate()
                self.pool.join()
            except Exception:
                pass
            self.pool = None

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False

    def sweep(self, spec: PhysicsSpec, grid: List[Tuple[float, float, float, float]],
              N_list: List[int], p_list: List[float], V: float, Pin: float,
              stop_event: Optional[threading.Event] = None
              ) -> Tuple[List[float], List[float], List[str]]:
        """返回 (freqs, pouts, errors)。grid 每项 (freq, kc, loss, vpc)。"""
        if stop_event is not None and stop_event.is_set():
            raise StopRequested()
        tasks = [(spec, f, kc, vpc, loss, list(N_list), list(p_list), float(V), float(Pin))
                 for (f, kc, loss, vpc) in grid]
        if not tasks:
            return [], [], []
        if self.pool is None:
            results = [_sweep_worker(t) for t in tasks]
        else:
            chunksize = max(1, len(tasks) // (4 * self.workers))
            results = self.pool.map(_sweep_worker, tasks, chunksize=chunksize)
        freqs, pouts, errors = [], [], []
        for f, val, err in results:
            freqs.append(f)
            pouts.append(val)
            if err:
                errors.append("f=%.6g: %s" % (f, err))
        return freqs, pouts, errors

    def sweep_batch(self, spec: PhysicsSpec,
                    grid: List[Tuple[float, float, float, float]],
                    cases: List[Tuple[List[int], List[float], float]],
                    Pin: float,
                    stop_event: Optional[threading.Event] = None
                    ) -> List[Tuple[List[float], List[float], List[str]]]:
        """一次提交多个 (N,p,V) 候选，返回每个候选的 (freqs,pouts,errors)。

        与逐个调用 sweep() 相比，多个短候选扫频会一起铺满进程池，而不是每个
        候选只占 9~15 个 worker、其余 CPU 闲置。物理评估次数完全不变。
        """
        if stop_event is not None and stop_event.is_set():
            raise StopRequested()
        if not cases:
            return []
        tasks = []
        for ci, (N_list, p_list, V) in enumerate(cases):
            for (f, kc, loss, vpc) in grid:
                tasks.append((ci, spec, f, kc, vpc, loss,
                              list(N_list), list(p_list), float(V), float(Pin)))
        if self.pool is None:
            raw = [_batch_sweep_worker(t) for t in tasks]
        else:
            chunksize = max(1, len(tasks) // (4 * self.workers))
            raw = self.pool.map(_batch_sweep_worker, tasks, chunksize=chunksize)
        out = [([], [], []) for _ in cases]
        for ci, f, val, err in raw:
            freqs, pouts, errors = out[ci]
            freqs.append(f)
            pouts.append(val)
            if err:
                errors.append("f=%.6g: %s" % (f, err))
        return out

    def sweep_single(self, spec: PhysicsSpec,
                     grid: List[Tuple[float, float, float, float]],
                     N_list: List[int], p_list: List[float], V: float, Pin: float
                     ) -> List[float]:
        freqs, pouts, errors = self.sweep(spec, grid, N_list, p_list, V, Pin)
        if errors:
            raise GuidedError("扫频计算失败: " + "; ".join(errors[:4]))
        return pouts


# --------------------------------------------------------------------------
# 指标 / 离散化工具
# --------------------------------------------------------------------------
def profile_metrics(freqs: List[float], pouts: List[float], pin: float,
                    flatness_db: float, smooth_jump_db: float,
                    gain_target: float) -> Dict[str, Any]:
    """对一条带内功率曲线计算谷/峰、起伏、相邻跳变和是否通过。"""
    pairs = [(float(f), float(p)) for f, p in zip(freqs, pouts)]
    pairs.sort(key=lambda x: x[0])
    valid = [(f, p) for f, p in pairs if p is not None and math.isfinite(p) and p > 0]
    out: Dict[str, Any] = {
        "ok": len(valid) == len(pairs) and len(valid) >= 2,
        "n": len(pairs), "n_valid": len(valid),
        "f_max": None, "p_max": None, "f_min": None, "p_min": None,
        "g_max": None, "g_min": None, "ripple_db": None,
        "max_jump_db": None, "flat_ok": False, "smooth_ok": False,
        "gain_ok": False, "pass": False,
        "g_3db": None, "p_3db": None,
        "g_flat": None, "p_flat": None,
        "flatness_db": float(flatness_db),
    }
    if len(valid) < 2:
        return out
    f_max, p_max = max(valid, key=lambda x: x[1])
    f_min, p_min = min(valid, key=lambda x: x[1])
    g_max = db_gain(p_max, pin)
    g_min = db_gain(p_min, pin)
    ripple = g_max - g_min
    jumps = []
    gains = [db_gain(p, pin) for _, p in valid]
    for i in range(1, len(gains)):
        if math.isfinite(gains[i]) and math.isfinite(gains[i - 1]):
            jumps.append(abs(gains[i] - gains[i - 1]))
    max_jump = max(jumps) if jumps else 0.0
    flat_ok = ripple <= flatness_db + 1e-9
    smooth_ok = max_jump <= smooth_jump_db + 1e-9
    gain_ok = g_min >= gain_target - 1e-9
    out.update({
        "f_max": f_max, "p_max": p_max, "f_min": f_min, "p_min": p_min,
        "g_max": g_max, "g_min": g_min, "ripple_db": ripple,
        "max_jump_db": max_jump, "flat_ok": flat_ok, "smooth_ok": smooth_ok,
        "gain_ok": gain_ok, "pass": bool(out["ok"] and flat_ok and smooth_ok and gain_ok),
        # 实际“功率减半”的 3 dB 基准固定为 50%；平坦度验收按用户给定
        # flatness_db 单独换算，二者不能混用（flatness_db != 3 时尤其重要）。
        "g_3db": g_max - TARGET_3DB, "p_3db": p_max * 0.5,
        "g_flat": g_max - flatness_db,
        "p_flat": p_max * (10.0 ** (-flatness_db / 10.0)),
    })
    return out


def scale_n_vector(N_init: List[int], total: int,
                   preserve_idx: Optional[List[int]] = None) -> List[int]:
    """按原比例把 N_init 缩放到总和 total, 每段至少 1, 返回整数列表。

    preserve_idx: 这些原始段 (通常是衰减/漂移段) 的 N 保持不变,
    只把剩余段缩放到 total - 固定段总和。
    """
    total = int(total)
    preserve = set()
    if preserve_idx:
        preserve = {int(i) for i in preserve_idx
                    if 0 <= int(i) < len(N_init)}
    if preserve:
        fixed_sum = sum(int(N_init[i]) for i in preserve)
        free = [i for i in range(len(N_init)) if i not in preserve]
        if not free:
            if total != fixed_sum:
                raise GuidedError(
                    "所有段都被固定, 总周期数必须为 %d, 请求 %d"
                    % (fixed_sum, total))
            return [int(x) for x in N_init]
        target_free = total - fixed_sum
        if target_free < len(free):
            raise GuidedError(
                "固定段共 %d 周期, 剩余 %d 段至少各 1 周期, 总周期数至少 %d"
                % (fixed_sum, len(free), fixed_sum + len(free)))
        scaled = scale_n_vector([int(N_init[i]) for i in free], target_free)
        out = [int(x) for x in N_init]
        for i in preserve:
            out[i] = int(N_init[i])
        for j, i in enumerate(free):
            out[i] = int(scaled[j])
        return out
    if total < len(N_init):
        raise GuidedError("总周期数 %d 小于段数 %d" % (total, len(N_init)))
    if len(N_init) == 1:
        return [total]
    s = float(sum(N_init))
    raw = [n * total / s for n in N_init]
    base = [max(1, int(math.floor(x))) for x in raw]
    # 先保证下限, 再按最大余数分配
    diff = total - sum(base)
    if diff > 0:
        frac = sorted(range(len(raw)), key=lambda i: raw[i] - math.floor(raw[i]),
                      reverse=True)
        for i in frac[:diff]:
            base[i] += 1
    elif diff < 0:
        frac = sorted(range(len(raw)), key=lambda i: raw[i] - math.floor(raw[i]))
        for i in frac:
            if diff == 0:
                break
            if base[i] > 1:
                base[i] -= 1
                diff += 1
    # 极端情况仍不等: 调整最大段
    guard = 0
    while sum(base) != total and guard < 10000:
        guard += 1
        if sum(base) < total:
            idx = max(range(len(base)), key=lambda i: base[i])
            base[idx] += 1
        else:
            cand = [i for i in range(len(base)) if base[i] > 1]
            if not cand:
                raise GuidedError("无法按比例缩放 N 向量")
            idx = max(cand, key=lambda i: base[i])
            base[idx] -= 1
    if sum(base) != total:
        raise GuidedError("N 向量缩放失败")
    return base


def discretize_to_chunks(N_init: List[int], p_init: List[float],
                         section_idx: List[int],
                         chunk_len: float = 6.0) -> Tuple[List[int], List[float], List[int], Dict[str, Any]]:
    """
    按块长拆分正常段, 衰减/漂移段原样保留:
      - 正常段按 chunk_len 个周期一块, 余数放该段最后一块;
        例: chunk_len=6, 18 -> [6,6,6]; 36 -> [6,6,6,6,6,6];
            14 -> [6,6,2]; 28 -> [6,6,6,6,4].
      - 衰减段 (section_idx 中 >0 的原始段) 不拆, 其 N/p 原样保留.
      - 衰减段的新索引 = 它前面所有原始段展开后的子段数 (前缀计数);
        例: N=[18,1,36], 衰减[1] -> N9=[6,6,6,1,6,6,6,6,6,6], 衰减[3];
            N=[18,3,18,3,36], 衰减[1,3] -> 14 段, 衰减[3,7].
      - N 总和守恒, p 按子段复制.
    返回 (N9, p9, section9, info).
    """
    K = len(N_init)
    try:
        chunk = int(round(float(chunk_len)))
    except Exception:
        chunk = 6
    if chunk < 1:
        raise GuidedError("正常段离散块长必须 >= 1 周期")
    drift = set(int(i) for i in section_idx if int(i) > 0)

    N9: List[int] = []
    p9: List[float] = []
    orig_start: List[int] = []
    counts: List[int] = []
    for i in range(K):
        orig_start.append(len(N9))
        n = int(N_init[i])
        if n <= 0:
            raise GuidedError("第 %d 段周期数必须为正整数" % i)
        if i in drift:
            parts = [n]
        else:
            parts = []
            remain = n
            while remain > 0:
                part = min(chunk, remain)
                parts.append(part)
                remain -= part
        counts.append(len(parts))
        for part in parts:
            N9.append(int(part))
            p9.append(float(p_init[i]))

    section9 = []
    for i in section_idx:
        i = int(i)
        if 0 <= i < K:
            section9.append(orig_start[i])
    if not section9:
        section9 = [0]

    info = {
        "mode": "chunk",
        "chunk_len": chunk,
        "orig_segments": K,
        "drift_segments": sorted(drift),
        "attenuation9": [orig_start[i] for i in sorted(drift)],
        "subsegments": counts,
        "orig_start": orig_start,
        "N9_sum": sum(N9),
        "N0_sum": sum(N_init),
    }
    return N9, p9, section9, info


# --------------------------------------------------------------------------
# 引擎状态
# --------------------------------------------------------------------------
class GuideState:
    def __init__(self):
        self.stage = 0
        self.done = False
        self.error = None
        self.warnings: List[str] = []

        # ①
        self.Ve0: Optional[float] = None           # 步骤①设计束压 (保持不变)
        self.V_opt: Optional[float] = None         # 当前优化器/最终扫频用束压 (可被步骤⑥调整)
        self.N0_vector: List[int] = []
        self.N0_total: int = 0
        self.p0_vector: List[float] = []
        self.target_lin: Optional[float] = None
        self.lin_grid: List[List[float]] = []
        self.lin_freqs: List[float] = []
        self.lin_pout: List[float] = []
        self.lin_gain: List[float] = []
        self.lin_gmax: Optional[float] = None
        self.lin_fpeak: Optional[float] = None
        self.lin_gA: Optional[float] = None
        self.lin_ripple: Optional[float] = None
        self.lin_edge_dev: Optional[float] = None
        self.lin_peak_inside: Optional[bool] = None
        self.lin_peak_pout: Optional[float] = None
        self.lin_linearity_db: Optional[float] = None
        self.lin_achieved_ok: bool = False

        # ②
        self.A: float = DEFAULT_A
        self.C_user: float = DEFAULT_C
        self.C_final: float = DEFAULT_C
        self.B: float = (DEFAULT_A + DEFAULT_C) / 2.0
        self.C_replaced: bool = False
        self.C_recommend: Optional[float] = None
        self.band_check: Dict[str, Any] = {}
        self.abc_metrics: List[Dict[str, Any]] = []
        self.needs_redesign: bool = False
        self.redesign_count: int = 0

        # ③
        self.N9: List[int] = []                 # 当前优化器使用 (步骤⑥可调整)
        self.N9_step3: List[int] = []           # 步骤③离散结果 (一致性校核依据)
        self.p9: List[float] = []
        self.section9: List[int] = []           # 传给物理核心的衰减段索引 (无衰减时为 [0])
        self.fixed9: List[int] = []             # 真正固定的衰减段子段索引 (无衰减时为空)
        self.interaction_lock_idx: List[int] = []  # 用户锁定的离散后互作用段索引
        self.locked9: List[int] = []            # 全部固定段 = 衰减固定段 ∪ 用户互作用锁定段
        self.split_info: Dict[str, Any] = {}
        self.split_pass: Optional[bool] = None
        self.split_diff_db: Optional[float] = None
        self.split_diff_rel: Optional[float] = None
        self.split_abc: List[Dict[str, Any]] = []

        # ④
        self.opt_pin: Optional[float] = None
        self.opt_loss: Optional[float] = None
        self.opt_losses: List[float] = []
        self.opt_best_p: List[float] = []
        self.opt_pareto_F: List[List[float]] = []
        self.opt_pareto_pop: List[List[float]] = []
        self.opt_best_idx: int = -1
        self.opt_elapsed: float = 0.0
        self.opt_initial_opt: List[float] = []
        self.opt_initial_sweep: List[float] = []
        self.opt_initial_pass: Optional[bool] = None
        self.opt_n_ref: Optional[int] = None
        self.opt_bounds: List[List[float]] = []

        # ⑤
        self.raw_metrics: Optional[Dict[str, Any]] = None
        self.final_metrics: Optional[Dict[str, Any]] = None
        self.final_linear_metrics: Optional[Dict[str, Any]] = None
        self.final_p: List[float] = []
        self.final_N: List[int] = []
        self.final_V: Optional[float] = None
        self.final_alpha: Optional[float] = None
        self.final_method: Optional[str] = None
        self.final_pass: Optional[bool] = None
        self.candidates: List[Dict[str, Any]] = []
        self.final_full: List[Dict[str, float]] = []
        self.final_band: List[Dict[str, float]] = []
        self.band3db: Optional[Dict[str, Any]] = None
        self.summary_lines: List[str] = []
        self.N_adjusted: bool = False
        self.V_adjusted: bool = False


# --------------------------------------------------------------------------
# 主引擎
# --------------------------------------------------------------------------
class GuidedEngine:
    def __init__(self, table: DispersionTable, params: GuideParams,
                 log_cb: Optional[Callable[[str], None]] = None,
                 progress_cb: Optional[Callable[[int, float, str], None]] = None,
                 state_cb: Optional[Callable[[Dict[str, Any]], None]] = None,
                 opt_progress_cb: Optional[Callable[[int, Any], None]] = None):
        self.table = table
        self.params = params.normalize()
        self.log_cb = log_cb
        self.progress_cb = progress_cb
        self.state_cb = state_cb
        self.opt_progress_cb = opt_progress_cb
        self.state = GuideState()
        self.state.A = self.params.A
        self.state.C_user = self.params.C
        self.state.C_final = self.params.C
        self.state.B = (self.params.A + self.params.C) / 2.0
        self._stop = threading.Event()
        self._optimizer: Optional[RVEAOptimizer] = None
        self._opt_progress_hook = None
        self._last_opt_pareto = None

        if self.params.A < table.f_min - 1e-9 or self.params.C > table.f_max + 1e-9:
            raise GuidedError(
                "A~C (%.3f~%.3f GHz) 必须位于色散表范围 %.3f~%.3f GHz 内"
                % (self.params.A, self.params.C, table.f_min, table.f_max))

    # ---------------- 基础设施 ----------------
    def log(self, msg: str):
        if self.log_cb:
            try:
                self.log_cb(str(msg))
            except Exception:
                pass
        else:
            print(str(msg))

    def progress(self, stage: int, pct: float, msg: str = ""):
        if self.progress_cb:
            try:
                self.progress_cb(int(stage), float(max(0.0, min(100.0, pct))), str(msg))
            except Exception:
                pass

    def _emit_state(self):
        if self.state_cb:
            try:
                self.state_cb(self.snapshot())
            except Exception:
                pass

    def _warn(self, msg: str):
        self.state.warnings.append(msg)
        self.log("警告: " + msg)

    def _check_stop(self):
        if self._stop.is_set():
            raise StopRequested()

    def request_stop(self):
        self._stop.set()
        if self._optimizer is not None:
            try:
                self._optimizer.stop()
            except Exception:
                pass

    def reset_stop(self):
        self._stop.clear()

    def spec(self, section_seg_idx: Optional[List[int]] = None) -> PhysicsSpec:
        """物理规格。

        section_seg_idx 为空时使用原始的衰减段索引（步骤①②/原结构）；
        评估离散后的 N9/p9 时必须显式传入映射后的 st.section9，
        否则衰减段会落在错误的位置。
        """
        p = self.params
        sec = p.section_seg_idx if section_seg_idx is None else section_seg_idx
        return PhysicsSpec(
            I=p.I, w=p.w, t=p.t, Fn_K=p.Fn_K,
            loss_attu=p.loss_attu,
            section_seg_idx=[int(v) for v in sec],
            vpc_coeff=p.vpc_coeff, kc_coeff=p.kc_coeff,
            precision=p.precision,
        )

    def _pin_for(self, mode: str) -> float:
        return self.params.Pin_lin if mode == "lin" else self.params.Pin_op

    def _band_grid(self, extra: Optional[List[float]] = None
                   ) -> List[Tuple[float, float, float, float]]:
        st = self.state
        pts = list(extra or [])
        pts += [st.A, st.B, st.C_final]
        return self.table.design_grid(st.A, st.C_final) + [
            self.table.record_at(f) for f in _dedupe_sorted(pts)
            if not (st.A - 1e-9 <= f <= st.C_final + 1e-9)
        ]

    # ---------------- ① 初始设计 ----------------
    def step1_design(self, sw: SweepEngine, C_override: Optional[float] = None):
        self._check_stop()
        p = self.params
        st = self.state
        st.stage = 1
        A = p.A
        C = float(C_override if C_override is not None else p.C)
        if C <= A:
            raise GuidedError("C 必须大于 A")
        if C_override is None:
            st.C_recommend = None
            st.C_replaced = False
        st.C_final = C
        if abs(C - p.C) > 1e-9:
            st.C_replaced = True
        st.B = 0.5 * (A + C)
        self.log("=" * 60)
        self.log("① 初始设计: A=%.3f GHz, C=%.3f GHz, Gneed=%.2f dB, 线性增益余量=%.1f dB"
                 % (A, C, p.Gneed, p.lin_margin))
        target = p.Gneed + p.lin_margin
        st.target_lin = target
        self.log("   线性增益目标: %.2f dB @ Pin_lin=%g W" % (target, p.Pin_lin))

        kc_a, loss_a, vpc_a = self.table.interp(A)
        kc_c, loss_c, vpc_c = self.table.interp(C)
        V_hi = v_sync(vpc_a)
        V_lo = v_sync(vpc_c)
        V_sync_A = float(V_hi)
        if V_hi <= V_lo:
            raise GuidedError("V_sync(A) <= V_sync(C), 检查 Vpc 表是否单调")
        self.log("   束压搜索区间: V_sync(C)=%.2f V ~ V_sync(A)=%.2f V"
                 % (V_lo, V_hi))
        if p.V_init < V_lo * 0.5 or p.V_init > V_hi * 2.0:
            self._warn("V_init=%.1f V 远离频带对应的束压区间, 步骤①会忽略 V_init 自动搜索"
                       % p.V_init)

        grid = self.table.design_grid(A, C)
        grid_freqs = [r[0] for r in grid]
        spec = self.spec()
        N_init = list(p.N_init)
        p_init = list(p.p_init)
        # 衰减/漂移段的 N 固定, 步骤①只缩放正常段
        preserve_idx = sorted({int(i) for i in p.section_seg_idx
                               if 0 <= int(i) < len(N_init) and int(i) > 0})
        fixed_n_sum = sum(N_init[i] for i in preserve_idx)
        n_free = len(N_init) - len(preserve_idx)
        n_min_eff = max(int(p.N_min), fixed_n_sum + n_free)
        if n_free == 0:
            # 全部段都是衰减/漂移段：N 不可再缩放，只能按原 N 设计。
            n_min_eff = fixed_n_sum
            if int(p.N_min) > fixed_n_sum:
                self._warn("N_min=%d 大于全部固定段总周期 %d，步骤①无法调节 N，"
                           "将保持原 N" % (p.N_min, fixed_n_sum))
        if n_min_eff > int(p.N_max):
            raise GuidedError(
                "N 搜索下限 %d 大于上限 %d（固定段 %d + 可调段每段至少 1 周期）"
                % (n_min_eff, p.N_max, fixed_n_sum + n_free))
        if preserve_idx:
            self.log("   衰减段 N 固定: 原始索引 %s, 固定周期数 %s (不参与步骤①缩放)"
                     % (preserve_idx, [N_init[i] for i in preserve_idx]))

        cache: Dict[Tuple[int, int, float], Tuple[float, float, List[float], List[float]]] = {}
        N_guess = max(n_min_eff, min(p.N_max, sum(N_init)))

        def gain_profile(N_total: int, V: float):
            key = (int(N_total), 0, round(V, 4))
            if key in cache:
                return cache[key]
            N_vec = scale_n_vector(N_init, int(N_total), preserve_idx=preserve_idx)
            freqs, pout, errs = sw.sweep(spec, grid, N_vec, p_init, V, p.Pin_lin,
                                         stop_event=self._stop)
            if errs:
                self.log("   [扫频错误] " + errs[0])
            gains = [db_gain(po, p.Pin_lin) for po in pout]
            finite = [(f, g) for f, g in zip(freqs, gains) if math.isfinite(g)]
            if not finite:
                gmax, fpeak = float("-inf"), float("nan")
            else:
                fpeak, gmax = max(finite, key=lambda x: x[1])
            self._check_stop()
            cache[key] = (gmax, fpeak, gains, pout)
            return cache[key]

        def solve_N(V: float, guess: int) -> Tuple[int, float, float, List[float], List[float]]:
            """寻找使带内最大线性增益最接近 target 的整数总周期数。

            若在 N_max 内仍达不到 target，返回已采样点中线性增益最大的 N，
            而不是直接返回 N_max，避免高损耗下把结构无谓拉长、拖慢后续评估。
            """
            guess = max(n_min_eff, min(p.N_max, int(guess)))
            g, fpk, gains, pout = gain_profile(guess, V)
            if not math.isfinite(g):
                # 该点计算失败, 回退到最小合法总周期数
                guess = n_min_eff
                g, fpk, gains, pout = gain_profile(guess, V)

            # 若目标不可达，记录已采样点中线性增益最大的 N。原实现直接返回
            # N_max，在高损耗（增益先升后降或已饱和）时会把结构无谓拉长，
            # 使后续每次物理评估都更慢；返回最佳 N 至少不降低增益且可缩短结构。
            best = (guess, g, fpk, gains, pout)

            if g >= target:
                # 向下扩展, 找到 G<target 的下界
                hi, ghi, fhi = guess, g, fpk
                n = guess
                step = 8
                while True:
                    n2 = max(n_min_eff, n - step)
                    g2, f2, gains2, pout2 = gain_profile(n2, V)
                    if g2 < target:
                        lo, glo, flo = n2, g2, f2
                        break
                    hi, ghi, fhi = n2, g2, f2
                    if n2 <= n_min_eff:
                        return n2, g2, f2, gains2, pout2
                    n = n2
                    step *= 2
            else:
                # 向上扩展, 找到 G>=target 的上界
                lo, glo, flo = guess, g, fpk
                n = guess
                step = 8
                while True:
                    n2 = min(p.N_max, n + step)
                    g2, f2, gains2, pout2 = gain_profile(n2, V)
                    if math.isfinite(g2) and (
                            not math.isfinite(best[1]) or g2 > best[1]):
                        best = (n2, g2, f2, gains2, pout2)
                    if g2 >= target:
                        hi, ghi, fhi = n2, g2, f2
                        break
                    lo, glo, flo = n2, g2, f2
                    if n2 >= p.N_max:
                        if best[0] != n2:
                            self.log(
                                "   N 达上限仍未达线性目标: 采用采样中最大增益 "
                                "N=%d (Gmax=%.3f dB), 而非 N_max=%d"
                                % (best[0], best[1], p.N_max))
                        return best
                    n = n2
                    step *= 2

            # 整数二分 [lo, hi]
            while hi - lo > 1:
                mid = (lo + hi) // 2
                gm, fm, _, _ = gain_profile(mid, V)
                if gm >= target:
                    hi, ghi, fhi = mid, gm, fm
                else:
                    lo, glo, flo = mid, gm, fm
            gl = gain_profile(lo, V)
            gh = gain_profile(hi, V)
            if abs(gl[0] - target) < abs(gh[0] - target):
                return lo, gl[0], gl[1], gl[2], gl[3]
            return hi, gh[0], gh[1], gh[2], gh[3]

        def gain_at_A(gains):
            for f, g in zip(grid_freqs, gains):
                if abs(f - A) < 1e-9:
                    return g
            return float("nan")

        def D(V: float, guess: int):
            n, gm, fm, gains, pout = solve_N(V, guess)
            # G(A): 设计中 A 必在 grid 里
            ga = gain_at_A(gains)
            return ga - gm + TARGET_3DB, n, gm, fm, ga

        def flatness_merit(gm, fm, gains, ga):
            """步骤① V/N 选择评分：A=-3 是软偏好而非硬约束。

            带内起伏是主目标；A=-3 用 `step1_edge_weight*|D|` 作偏好惩罚。
            A 高于 -3（D>0）允许；A 明显低于 -3（D<-0.05）额外强罚，
            因为更低意味着带下边缘已经超出 -3 dB 经验门限。
            """
            finite = [float(g) for g in gains if math.isfinite(g)]
            if (not finite or not math.isfinite(gm)
                    or not math.isfinite(ga)):
                return 1e9, {"ripple": float("nan"), "D": float("nan"),
                             "peak_inside": False}
            gmin = min(finite)
            ripple = float(gm - gmin)
            dv = float(ga - gm + TARGET_3DB)
            peak_inside = bool((fm > A + 1e-9) and (fm < C - 1e-9))
            w = float(p.step1_edge_weight)
            # Gmax 目标允许 ±0.5 dB 的整数 N 实现误差（与后续告警口径一致），
            # 在容差内不拿平坦度/A=-3 偏好去换那一点点增益偏差。
            target_excess = max(0.0, abs(gm - target) - 0.5)
            score = (10.0 * target_excess
                     + ripple
                     + w * abs(dv)
                     + 20.0 * max(0.0, -dv - 0.05)
                     + (100.0 if not peak_inside else 0.0))
            return float(score), {
                "ripple": ripple, "D": dv, "peak_inside": peak_inside,
            }

        # 先求两端点, 再按 D 的符号二分 V。D(V) 的定义是
        #   G(A) - Gmax + 3 dB，
        # 设计目标是 D=0（A 落在峰值左侧 -3 dB）。D<0 表示 A 低于 -3 dB；
        # D>0 表示 A 太靠近峰值。正常情况在低 V 处 D<0、高 V 处 D>0。
        samples = []

        def sample(V, guess):
            d, n, gm, fm, ga = D(V, guess)
            samples.append((float(V), d, n, gm, fm, ga))
            return d, n, gm, fm, ga

        guess = max(n_min_eff, min(p.N_max, N_guess))
        d_lo, n_lo, gm_lo, fm_lo, ga_lo = sample(V_lo, guess)
        self.log("   V=%.2f: D=%.3f dB, N=%d, Gmax=%.2f dB @ %.2f GHz, G(A)=%.2f dB"
                 % (V_lo, d_lo, n_lo, gm_lo, fm_lo, ga_lo))
        d_hi, n_hi, gm_hi, fm_hi, ga_hi = sample(V_hi, n_lo)
        self.log("   V=%.2f: D=%.3f dB, N=%d, Gmax=%.2f dB @ %.2f GHz, G(A)=%.2f dB"
                 % (V_hi, d_hi, n_hi, gm_hi, fm_hi, ga_hi))

        # 若低端 D>0, 说明频带太窄/束压偏高，向低 V 扩展；若高端 D<0,
        # 说明 A 仍偏低，向高 V 扩展。两类扩展都做，避免只在单侧越过目标后
        # 还拿未变号的端点直接二分（原实现会留下一个错误的虚拟符号）。
        # 注意每次扩展都记录样本，若最终仍找不到符号变化，则选 |D| 最小者。
        ext = 0
        while math.isfinite(d_lo) and d_lo > 0.0 and ext < 5:
            Vt = V_lo * (0.98 - 0.02 * ext)
            d2, n2, gm2, fm2, ga2 = sample(Vt, n_lo)
            self.log("   降低 V 到 %.2f: D=%.3f dB, N=%d, Gmax=%.2f @ %.2f"
                     % (Vt, d2, n2, gm2, fm2))
            if math.isfinite(d2):
                V_lo, d_lo, n_lo, gm_lo, fm_lo, ga_lo = Vt, d2, n2, gm2, fm2, ga2
            if math.isfinite(d2) and d2 <= 0.0:
                break
            ext += 1
        ext = 0
        while math.isfinite(d_hi) and d_hi < 0.0 and ext < 5:
            Vt = V_hi * (1.02 + 0.02 * ext)
            d2, n2, gm2, fm2, ga2 = sample(Vt, n_hi)
            self.log("   提高 V 到 %.2f: D=%.3f dB, N=%d, Gmax=%.2f @ %.2f"
                     % (Vt, d2, n2, gm2, fm2))
            if math.isfinite(d2):
                V_hi, d_hi, n_hi, gm_hi, fm_hi, ga_hi = Vt, d2, n2, gm2, fm2, ga2
            if math.isfinite(d2) and d2 >= 0.0:
                break
            ext += 1

        V_hi_limit = float(V_hi)
        finite_samples = [s for s in samples if math.isfinite(s[1])]
        bracketed = (math.isfinite(d_lo) and math.isfinite(d_hi)
                     and d_lo <= 0.0 <= d_hi)
        if not bracketed:
            if not finite_samples:
                raise GuidedError("步骤① V/N 搜索没有得到任何有限增益结果")
            best_s = min(finite_samples, key=lambda s: abs(s[1]))
            best_V = best_s[0]
            prev_N = int(best_s[2])
            self._warn("步骤①未能让 A=-3 dB 的 D(V)=0 出现符号变化"
                       "（最好 |D|=%.3f dB @ V=%.2f）；将用该点作为参考根，"
                       "再按全带平坦度/A 偏好选择 V" % (best_s[1], best_V))
        else:
            best_V = 0.5 * (V_lo + V_hi)
            prev_N = int(n_lo)
            for it in range(12):
                self._check_stop()
                Vmid = 0.5 * (V_lo + V_hi)
                dmid, n, gm, fm, ga = sample(Vmid, prev_N)
                prev_N = n
                self.log("   V 二分 %d: V=%.2f, D=%.3f dB, N=%d, Gmax=%.3f dB @ %.2f, G(A)=%.3f dB"
                         % (it + 1, Vmid, dmid, n, gm, fm, ga))
                self.progress(1, min(95, (it + 1) * 8), "束压/周期数搜索")
                if math.isfinite(dmid) and abs(dmid) <= 0.10:
                    break
                if not math.isfinite(dmid):
                    break
                if dmid > 0.0:
                    V_hi = Vmid
                else:
                    V_lo = Vmid
            # 二分过程可能因为整数 N 导致 D 非单调；在全部有限样本中挑 |D| 最小者，
            # 而不是盲取最后一次 Vmid。
            finite_samples = [s for s in samples if math.isfinite(s[1])]
            best_s = min(finite_samples, key=lambda s: abs(s[1]))
            best_V = best_s[0]
            prev_N = int(best_s[2])

        # ---- 全带平坦度搜索 + A=-3 软偏好 ----
        # A=-3 dB 只是经验推荐：先保留原来的 A≈-3 参考根，再向 A 更高
        # （D=G(A)-Gmax+3 > 0）方向搜索，按“带内起伏 + A 偏差偏好”重新选 V。
        # 这里允许 A 高于 -3 dB 来换取更平坦的 A~C 带；A 明显低于 -3 dB 会被强罚。
        V_ref = float(best_V)
        N_ref = int(prev_N)
        V_top = max(float(V_sync_A), float(V_hi_limit), V_ref * 1.02)
        if V_top <= V_ref + 1e-6:
            V_top = V_ref * 1.02
        self.log("   步骤① A=-3 参考根 V=%.2f V; 开始全带平坦度搜索 "
                 "(V %.2f→%.2f V, A=-3偏好权重=%.2f)"
                 % (V_ref, V_ref, V_top, p.step1_edge_weight))
        design_recs = []

        def eval_design(V, guess_N, N_total=None):
            if N_total is None:
                n, gm, fm, gains_, pout_ = solve_N(float(V), int(guess_N))
            else:
                n = int(N_total)
                gm, fm, gains_, pout_ = gain_profile(n, float(V))
            ga_ = gain_at_A(gains_)
            score_, info_ = flatness_merit(gm, fm, gains_, ga_)
            return {
                "V": float(V), "N": int(n), "gmax": float(gm),
                "fpeak": float(fm), "ga": float(ga_), "score": float(score_),
                "ripple": info_["ripple"], "D": info_["D"],
                "peak_inside": info_["peak_inside"],
                "gains": list(gains_), "pout": list(pout_),
            }

        n_grid = 7
        v_grid = [V_ref + (V_top - V_ref) * j / float(n_grid)
                  for j in range(n_grid + 1)]
        guess_N = N_ref
        for Vt in v_grid:
            self._check_stop()
            rec = eval_design(Vt, guess_N)
            design_recs.append(rec)
            guess_N = rec["N"]
            self.log("   平坦候选 V=%.2f: N=%d, Gmax=%.3f @ %.2f, Gmin=%.3f, "
                     "起伏=%.3f dB, D=%.3f dB, 峰值在带内=%s, score=%.3f"
                     % (rec["V"], rec["N"], rec["gmax"], rec["fpeak"],
                        rec["gmax"] - rec["ripple"], rec["ripple"], rec["D"],
                        rec["peak_inside"], rec["score"]))
        design_sorted = sorted(design_recs, key=lambda r: r["V"])
        best_rec = min(design_sorted, key=lambda r: r["score"])
        b_idx = design_sorted.index(best_rec)
        v_lo_ref = design_sorted[b_idx - 1]["V"] if b_idx > 0 else V_ref
        v_hi_ref = (design_sorted[b_idx + 1]["V"]
                    if b_idx + 1 < len(design_sorted) else V_top)
        if v_hi_ref - v_lo_ref > 1e-6:
            for j in range(1, 5):
                self._check_stop()
                Vt = v_lo_ref + (v_hi_ref - v_lo_ref) * j / 5.0
                rec = eval_design(Vt, best_rec["N"])
                design_recs.append(rec)
                self.log("   平坦细调 V=%.2f: N=%d, 起伏=%.3f dB, D=%.3f dB, "
                         "score=%.3f"
                         % (rec["V"], rec["N"], rec["ripple"], rec["D"],
                            rec["score"]))

        # 在选定 V 上校验相邻整数 N（Gmax 目标权重高于平坦度，避免为平坦牺牲增益目标）
        chosen = min(design_recs, key=lambda r: r["score"])
        base_v = chosen["V"]
        base_n = chosen["N"]
        for n_try in range(max(n_min_eff, base_n - 2),
                           min(int(p.N_max), base_n + 2) + 1):
            if n_try == base_n:
                continue
            self._check_stop()
            rec = eval_design(base_v, base_n, N_total=n_try)
            design_recs.append(rec)
            self.log("   平坦 N 邻域 V=%.2f, N=%d: Gmax=%.3f, 起伏=%.3f dB, "
                     "D=%.3f dB, score=%.3f"
                     % (base_v, n_try, rec["gmax"], rec["ripple"], rec["D"],
                        rec["score"]))
        chosen = min(design_recs, key=lambda r: r["score"])

        best_V = float(chosen["V"])
        N_total = int(chosen["N"])
        gmax2 = float(chosen["gmax"])
        fpeak2 = float(chosen["fpeak"])
        gA = float(chosen["ga"])
        d_final = float(chosen["D"])
        lin_ripple = float(chosen["ripple"])
        lin_peak_inside = bool(chosen["peak_inside"])
        N_vec = scale_n_vector(N_init, int(N_total), preserve_idx=preserve_idx)
        gains = list(chosen["gains"])
        pout = list(chosen["pout"])
        self.log("   → 选定设计: V=%.2f V, N=%d, 起伏=%.3f dB, "
                 "A相对峰值=%.3f dB (A=-3偏好 D=%+.3f dB)"
                 % (best_V, N_total, lin_ripple, gA - gmax2, d_final))

        # 峰值功率与线性度: 在峰值频点用 Pin_lin/100 复算
        peak_pout = None
        for ff, pp in zip([r[0] for r in grid], pout):
            if abs(ff - fpeak2) < 1e-9:
                peak_pout = float(pp)
                break
        lin_linearity = None
        try:
            row_peak = self.table.record_at(fpeak2)
            val_small = evaluate_point(spec, row_peak[0], row_peak[1], row_peak[3],
                                       row_peak[2], N_vec, p_init, best_V,
                                       p.Pin_lin / 100.0)
            g_small = db_gain(val_small, p.Pin_lin / 100.0)
            lin_linearity = gmax2 - g_small
        except Exception as e:
            self.log("   线性度校验失败: %s" % e)

        st.Ve0 = float(best_V)
        st.V_opt = float(best_V)
        st.N0_total = int(N_total)
        st.N0_vector = list(N_vec)
        st.p0_vector = list(p_init)
        st.lin_grid = [list(r) for r in grid]
        st.lin_freqs = [r[0] for r in grid]
        st.lin_pout = list(pout)
        st.lin_gain = list(gains)
        st.lin_gmax = float(gmax2)
        st.lin_fpeak = float(fpeak2)
        st.lin_gA = float(gA)
        st.lin_ripple = float(lin_ripple)
        st.lin_edge_dev = float(d_final)
        st.lin_peak_inside = bool(lin_peak_inside)
        st.lin_peak_pout = float(peak_pout) if peak_pout is not None else None
        st.lin_linearity_db = lin_linearity
        st.lin_achieved_ok = abs(gmax2 - target) <= 0.5

        self.log("   → 初始设计结果: Ve0=%.2f V, N0=%d (%s), p0=%s"
                 % (st.Ve0, st.N0_total, st.N0_vector, ["%.4f" % x for x in st.p0_vector]))
        self.log("     带内最大线性增益=%.3f dB @ %.3f GHz (目标 %.2f dB, 偏差 %+.3f dB)"
                 % (gmax2, fpeak2, target, gmax2 - target))
        self.log("     带内 G(A)=%.3f dB, f_peak-A 的位置: %s"
                 % (gA, "A 在峰值左侧" if fpeak2 > A else "警告: A 不在峰值左侧"))
        self.log("     步骤①带内起伏=%.3f dB, A=-3 偏差 D=%+.3f dB, 峰值在带内=%s"
                 % (lin_ripple, d_final, "是" if lin_peak_inside else "否"))
        if d_final < -0.10:
            self._warn("A 点比经验推荐的 -3 dB 低 %.2f dB；当前 V/N 组合下未能找到"
                       "A 更高的更平坦方案" % (-d_final))
        elif d_final > 0.25:
            self.log("     说明: A 高于 -3 dB 约 %.2f dB（允许；用于换取更平坦的 A~C 带）"
                     % d_final)
        if lin_linearity is not None:
            self.log("     线性度: Pin_lin 与 Pin_lin/100 在峰值处的增益差 = %.3f dB"
                     % lin_linearity)
            if lin_linearity > 0.5:
                self._warn("Pin_lin=%g W 下峰值增益已有 %.2f dB 压缩, 线性增益目标可能偏高"
                           % (p.Pin_lin, lin_linearity))
        if abs(gmax2 - target) > 0.5:
            self._warn("最大线性增益与目标相差 %.2f dB (N 已取最接近的整数)" % (gmax2 - target))
        if fpeak2 <= A:
            self._warn("最大增益频点 %.3f GHz 不在 A=%.3f GHz 的右侧, 无法满足' A 在峰值左侧'"
                       % (fpeak2, A))
        if fpeak2 >= C - 1e-6:
            self._warn("最大增益频点 %.3f GHz 位于频带右端 C=%.3f GHz 边缘, 真实峰值可能在带外"
                       % (fpeak2, C))
        st.stage = 1
        self._emit_state()

    # ---------------- ② 带宽校核 / C 推荐 ----------------
    def step2_check_band(self, sw: SweepEngine, allow_recommend: bool = True
                         ) -> bool:
        self._check_stop()
        p = self.params
        st = self.state
        st.stage = 2
        A = p.A
        C = float(st.C_final)
        B = 0.5 * (A + C)
        st.B = B
        st.needs_redesign = False
        self.log("=" * 60)
        self.log("② 带宽校核: A=%.3f GHz, B=%.3f GHz, C=%.3f GHz (用户 C=%.3f GHz)"
                 % (A, B, C, p.C))

        spec = self.spec()
        N_vec = st.N0_vector
        p_vec = st.p0_vector
        V = st.Ve0

        # 带内扫频 (两套 Pin), 用于求带内最大增益
        grid = self._band_grid()
        band_data = {}
        for mode, pin in (("lin", p.Pin_lin), ("op", p.Pin_op)):
            freqs, pout, errs = sw.sweep(spec, grid, N_vec, p_vec, V, pin,
                                         stop_event=self._stop)
            if errs:
                self._warn("步骤②扫频错误: " + errs[0])
            gains = [db_gain(po, pin) for po in pout]
            finite = [(f, g) for f, g in zip(freqs, gains) if math.isfinite(g)]
            if not finite:
                raise GuidedError("步骤②带内扫频无有效结果")
            fpeak, gmax = max(finite, key=lambda x: x[1])
            band_data[mode] = {
                "freqs": freqs, "pouts": pout, "gains": gains,
                "gmax": gmax, "fpeak": fpeak, "pin": pin,
            }

        # A/B/C 精确点 (两套 Pin)
        abc = []
        for label, f in (("A", A), ("B", B), ("C", C)):
            row = self.table.record_at(f)
            item = {"label": label, "freq": f}
            for mode, pin in (("lin", p.Pin_lin), ("op", p.Pin_op)):
                try:
                    po = evaluate_point(spec, row[0], row[1], row[3], row[2],
                                        N_vec, p_vec, V, pin)
                except Exception as e:
                    po = float("nan")
                    self._warn("步骤② %s 点 %s 计算失败: %s" % (label, mode, e))
                item["pout_" + mode] = po
                item["gain_" + mode] = db_gain(po, pin)
            abc.append(item)
        st.abc_metrics = abc

        # 校核所选的 Pin
        check_mode = p.band_check_pin
        check_pin = self._pin_for(check_mode)
        bd = band_data[check_mode]
        floor = bd["gmax"] - p.flatness_db
        tol = 0.05
        checks = {}
        for item in abc:
            checks[item["label"]] = item["gain_" + check_mode] >= floor - tol
        c_ok = checks.get("C", False)
        a_ok = checks.get("A", False)
        b_ok = checks.get("B", False)
        st.band_check = {
            "mode": check_mode, "pin": check_pin,
            "gmax": bd["gmax"], "fpeak": bd["fpeak"],
            "floor": floor, "tolerance": tol,
            "A": a_ok, "B": b_ok, "C": c_ok,
            "all_pass": bool(a_ok and b_ok and c_ok),
            "band_data": band_data,
        }
        self.log("   校核 Pin=%s (%g W): 带内最大增益 %.3f dB @ %.3f GHz, "
                 "平坦门限 Gmax-%.2f=%.3f dB"
                 % (check_mode, check_pin, bd["gmax"], bd["fpeak"],
                    p.flatness_db, floor))
        for item in abc:
            self.log("   %s=%.3f GHz: Pout(lin)=%.4g W, G(lin)=%.3f dB | "
                     "Pout(op)=%.4g W, G(op)=%.3f dB"
                     % (item["label"], item["freq"], item["pout_lin"],
                        item["gain_lin"], item["pout_op"], item["gain_op"]))
        self.log("   三点是否达到平坦门限: A=%s, B=%s, C=%s (校核 Pin=%s)"
                 % (a_ok, b_ok, c_ok, check_mode))

        if not a_ok or not b_ok:
            self._warn("A 或 B 点未达到平坦门限, 替换 C 无法解决; 请检查频带/增益设计")

        # C 不满足 → 推荐 Kc 减半频点
        if not c_ok and allow_recommend:
            c_rec = self.table.kc_half_frequency(A)
            st.C_recommend = c_rec
            if c_rec is not None and c_rec < C - 1e-6:
                self._warn("当前频带可能无法满足要求: C=%.3f GHz 的增益 %.3f dB 低于平坦门限 %.3f dB; "
                           "系统已按 Kc(C)=Kc(A)/2 重新推荐 C=%.3f GHz (用户指定 C=%.3f GHz), "
                           "B 更新为 %.3f GHz"
                           % (C, abc[2]["gain_" + check_mode], floor, c_rec,
                              p.C, 0.5 * (A + c_rec)))
                st.C_final = c_rec
                st.B = 0.5 * (A + c_rec)
                st.C_replaced = True
            elif c_rec is not None and c_rec >= C - 1e-6:
                self._warn("C 点未达到平坦门限, 但按 Kc(A)/2 得到的频点 %.3f GHz 并不比当前 C=%.3f GHz 更小; "
                           "保留当前 C" % (c_rec, C))
            else:
                self._warn("C 点未达到平坦门限, 但未找到 A 点阻抗减半的频点; 保留当前 C")
            st.C_final = float(st.C_final)
            st.B = 0.5 * (A + st.C_final)
        elif not c_ok and not allow_recommend:
            self._warn("重新推荐后的 C=%.3f GHz 仍不满足平坦门限, 频带可能确实无法满足要求"
                       % C)

        # 若 C 改变, 重新精确计算 A/B/C (两套 Pin) 并判断是否需要重做步骤①
        if st.C_replaced:
            C2 = st.C_final
            B2 = st.B
            abc2 = []
            for label, f in (("A", A), ("B", B2), ("C", C2)):
                row = self.table.record_at(f)
                item = {"label": label, "freq": f}
                for mode, pin in (("lin", p.Pin_lin), ("op", p.Pin_op)):
                    try:
                        po = evaluate_point(spec, row[0], row[1], row[3], row[2],
                                            N_vec, p_vec, V, pin)
                    except Exception:
                        po = float("nan")
                    item["pout_" + mode] = po
                    item["gain_" + mode] = db_gain(po, pin)
                abc2.append(item)
            st.abc_metrics = abc2
            self.log("   新频带 A=%.3f, B=%.3f, C=%.3f 复核:" % (A, B2, C2))
            for item in abc2:
                self.log("     %s=%.3f GHz: G(lin)=%.3f dB, G(op)=%.3f dB"
                         % (item["label"], item["freq"],
                            item["gain_lin"], item["gain_op"]))
            # 判断步骤①的设计在新频带下是否仍然成立:
            # (1) 峰值仍在新 C 之内; (2) A 仍约为新带内最大增益 - 3 dB。
            # 步骤①始终按线性 Pin 设计，因此这里也必须用线性数据复核，不能
            # 因为②的“带宽校核 Pin”选了工作 Pin 就跳过重设计检查。
            f_peak = st.lin_fpeak
            gA_new = abc2[0]["gain_lin"]
            grid2 = self.table.design_grid(A, C2)
            _, po2, err2 = sw.sweep(spec, grid2, N_vec, p_vec, V, p.Pin_lin,
                                    stop_event=self._stop)
            if err2:
                self._warn("步骤②新频带线性复核扫频错误: " + err2[0])
            g2 = [(f, db_gain(po, p.Pin_lin)) for f, po in zip([r[0] for r in grid2], po2)]
            g2 = [(f, g) for f, g in g2 if math.isfinite(g)]
            if not g2:
                st.needs_redesign = True
                st.redesign_count += 1
                self._warn("新频带下无法得到有效的线性增益，将重新执行步骤①")
            else:
                fpk2, gm2 = max(g2, key=lambda x: x[1])
                st.band_check["new_band_lin"] = {
                    "gmax": gm2, "fpeak": fpk2, "gA": gA_new,
                    "peak_inside": (fpk2 > A + 1e-9) and (fpk2 <= C2 + 1e-6),
                }
                # C 已换后，原 band_check 里还是旧频带 A/B/C 的结论；这里用新
                # 频带和新 C 重新给出所选校核 Pin 下的三点结论。
                floor2 = gm2 - p.flatness_db
                checks2 = {
                    it["label"]: it["gain_" + check_mode] >= floor2 - 0.05
                    for it in abc2
                }
                st.band_check.update({
                    "gmax": gm2, "fpeak": fpk2, "floor": floor2,
                    "A": checks2.get("A", False),
                    "B": checks2.get("B", False),
                    "C": checks2.get("C", False),
                    "all_pass": bool(all(checks2.values())),
                    "rechecked_after_C": True,
                })
                # A 高于 -3 dB 是允许的（步骤①软偏好），不能再要求 abs(D)≈0；
                # 只有峰值跑出带外，或 A 低于 -3 dB 超过 0.3 dB 才重做步骤①。
                peak_out = (fpk2 > C2 + 1e-6) or (fpk2 <= A + 1e-9)
                a_too_low = gA_new < (gm2 - TARGET_3DB - 0.3)
                if peak_out or a_too_low:
                    st.needs_redesign = True
                    st.redesign_count += 1
                    self.log("   新频带下步骤①需要重做 (峰值 %.3f GHz, "
                             "G(A)-Gmax=%.3f dB, 峰值越界=%s, A低于-3dB超0.3=%s)"
                             % (fpk2, gA_new - gm2, peak_out, a_too_low))
                else:
                    self.log("   新频带下步骤①设计仍然成立 (峰值 %.3f GHz 在当前带内, "
                             "G(A)-Gmax=%.3f dB；A 高于 -3 dB 允许)"
                             % (fpk2, gA_new - gm2))

        # 更新状态里的线性曲线 (若 C 变了, 只更新到新 C 的范围)
        if st.C_replaced:
            # 重新生成线性曲线用于绘图
            grid3 = self.table.design_grid(A, st.C_final)
            freqs3, po3, _ = sw.sweep(spec, grid3, N_vec, p_vec, V, p.Pin_lin,
                                      stop_event=self._stop)
            g3 = [db_gain(po, p.Pin_lin) for po in po3]
            st.lin_grid = [list(r) for r in grid3]
            st.lin_freqs = list(freqs3)
            st.lin_pout = list(po3)
            st.lin_gain = list(g3)

        # 显示 op 模式校核 (参考)
        bd_op = band_data.get("op")
        if bd_op:
            floor_op = bd_op["gmax"] - p.flatness_db
            vals_op = [it["gain_op"] for it in st.abc_metrics]
            self.log("   参考 (op Pin=%g W): 带内最大增益 %.3f dB @ %.3f GHz, "
                     "平坦门限 %.3f dB; A/B/C 余量: %s"
                     % (p.Pin_op, bd_op["gmax"], bd_op["fpeak"], floor_op,
                        [round(v - floor_op, 3) for v in vals_op]))
        st.stage = 2
        self._emit_state()
        return bool(st.needs_redesign)

    # ---------------- ③ 周期数离散化与一致性 ----------------
    def step3_discretize(self, sw: SweepEngine):
        self._check_stop()
        p = self.params
        st = self.state
        st.stage = 3
        self.log("=" * 60)
        self.log("③ 周期数离散化与一致性校核")
        mode_text = "正常段每 %.1f 周期一块, 衰减段 N/p 原样保留" % p.normal_chunk_len
        N9, p9, section9, info = discretize_to_chunks(
            st.N0_vector, st.p0_vector, p.section_seg_idx,
            chunk_len=p.normal_chunk_len)
        info = dict(info)
        info["mode_text"] = mode_text
        st.N9 = N9
        st.N9_step3 = list(N9)
        st.p9 = p9
        st.section9 = section9
        st.fixed9 = list(info.get("attenuation9", []))
        st.split_info = info
        self.log("   离散化方式: %s" % mode_text)
        self.log("   固定衰减段(新索引): %s (N/p 不参与步骤①缩放/步骤④优化)" % st.fixed9)
        # 用户指定的离散后互作用段锁定：从步骤③之后固定 N/p
        locked = self._refresh_locks(len(N9))
        if st.interaction_lock_idx:
            self.log("   互作用段锁定(离散后索引): %s (N/p 从步骤③之后固定, "
                     "不参与步骤④ p 优化和步骤⑤/⑥ N 调整)" % st.interaction_lock_idx)
        else:
            self.log("   互作用段锁定(离散后索引): 无")
        self.log("   全部固定段(衰减 + 互作用锁定): %s" % locked)
        if any(n <= 0 for n in N9):
            self._warn("N9 中存在非正周期数, 请增大 N0")
        if sum(N9) != sum(st.N0_vector):
            self._warn("N9 总周期数 (%d) 与原结构 (%d) 不一致"
                       % (sum(N9), sum(st.N0_vector)))
        self.log("   原结构: N=%s, p=%s, 段数=%d" % (st.N0_vector, st.p0_vector,
                                                  len(st.N0_vector)))
        self.log("   离散后: N9=%s (段数=%d, sum=%d), p9=%s"
                 % (N9, len(N9), sum(N9), ["%.6f" % x for x in p9]))
        self.log("   段索引映射: 原始段起始子段=%s, 衰减段索引(新)=%s"
                 % (info.get("orig_start"), section9))

        # 原结构用原始衰减段索引；离散结构必须用映射后的 section9。
        # 例: N=[18,1,36], 衰减索引[1] -> 正常段按 6 周期:
        #     N9=[6,6,6,1,6,6,6,6,6,6], 衰减索引[3]。
        spec_orig = self.spec()
        spec_split = self.spec(section9)
        A, B, C = st.A, st.B, st.C_final
        V = st.Ve0
        # 一致性: 原结构与离散结构在带内网格 + A/B/C 上比较
        grid = self.table.design_grid(A, C)
        # A/B/C 若不在设计网格中则并入
        grid = grid + [self.table.record_at(f) for f in (A, B, C)
                       if not any(abs(f - r[0]) < 1e-9 for r in grid)]
        max_diff_db = 0.0
        max_diff_rel = 0.0
        split_abc = []
        split_pairs = 0
        split_bad = 0
        sweep_errors = []
        for mode, pin in (("lin", p.Pin_lin), ("op", p.Pin_op)):
            f1, po1, e1 = sw.sweep(spec_orig, grid, st.N0_vector, st.p0_vector, V, pin,
                                   stop_event=self._stop)
            f2, po2, e2 = sw.sweep(spec_split, grid, N9, p9, V, pin, stop_event=self._stop)
            if e1 or e2:
                sweep_errors.extend(e1 + e2)
            for f, a, b in zip(f1, po1, po2):
                if (math.isfinite(a) and math.isfinite(b) and a > 0 and b > 0):
                    split_pairs += 1
                    max_diff_db = max(max_diff_db, abs(db_gain(b, pin) - db_gain(a, pin)))
                    max_diff_rel = max(max_diff_rel, abs(b / a - 1.0))
                else:
                    split_bad += 1
            # A/B/C 两点对照
            for f in (A, B, C):
                try:
                    row = self.table.record_at(f)
                    a = evaluate_point(spec_orig, row[0], row[1], row[3], row[2],
                                       st.N0_vector, st.p0_vector, V, pin)
                    b = evaluate_point(spec_split, row[0], row[1], row[3], row[2],
                                       N9, p9, V, pin)
                    valid = (math.isfinite(a) and math.isfinite(b)
                             and a > 0 and b > 0)
                    if not valid:
                        split_bad += 1
                    split_abc.append({
                        "mode": mode, "pin": pin, "freq": f,
                        "orig": a, "split": b,
                        "diff_db": (db_gain(b, pin) - db_gain(a, pin))
                        if valid else float("nan"),
                    })
                except Exception as e:
                    split_bad += 1
                    self._warn("步骤③ A/B/C 对照失败: %s" % e)
        if sweep_errors:
            self._warn("步骤③一致性扫频有错误: " + sweep_errors[0])
        st.split_diff_db = max_diff_db
        st.split_diff_rel = max_diff_rel
        # 必须真正比较过且没有任何无效点，不能把“全部 NaN 被跳过”误判成通过。
        st.split_pass = (split_pairs > 0 and split_bad == 0 and not sweep_errors
                         and (max_diff_db <= 0.05) and (max_diff_rel <= 1e-3))
        st.split_abc = split_abc
        self.log("   原结构 vs 离散结构: 最大增益差=%.5f dB, 最大相对功率差=%.3e"
                 % (max_diff_db, max_diff_rel))
        self.log("   A/B/C 对照 (显示 离散 / 原结构):")
        for it in split_abc:
            self.log("     %s=%.3f GHz, Pin=%g W: %.6g / %.6g W, ΔG=%.4f dB"
                     % (it.get("mode") + "/" + ("A" if abs(it["freq"] - A) < 1e-9 else
                                                "B" if abs(it["freq"] - B) < 1e-9 else "C"),
                        it["freq"], it["pin"], it["split"], it["orig"],
                        it["diff_db"]))
        if st.split_pass:
            self.log("   → 离散化正确 (两者输出一致)")
        else:
            self._warn("离散化前后输出不一致, 请检查 N9/p9 或段索引映射; "
                       "后续优化器的初始核对也会给出警告")
        # 线性曲线更新为离散结构 (应相同)
        st.stage = 3
        self._emit_state()

    # ---------------- ④ RVEA ----------------
    def step4_optimize(self):
        self._check_stop()
        p = self.params
        st = self.state
        st.stage = 4
        self.log("=" * 60)
        self.log("④ RVEA 多频点优化 (只优化离散段 p, N9 固定)")
        A, B, C = st.A, st.B, st.C_final
        # 频点插值。RVEA 的 FreqParam 现在支持逐频点 loss_perunit，避免带内
        # Loss_perunit 随频率变化时把优化目标算错（旧实现只取 B 点常数）。
        freq_params = []
        for f in (A, B, C):
            kc, loss, vpc = self.table.interp(f)
            freq_params.append(FreqParam(
                Kc=float(kc), Vpc=float(vpc), freq=float(f),
                loss_perunit=float(loss)))
            self.log("   频点 %.3f GHz: Kc=%.6g Ω, Vpc=%.6g, Loss=%.6g"
                     % (f, kc, vpc, loss))
        # p.opt_loss 是隐藏的手动覆盖项；UI 不暴露。设置后强制三个频点同值，
        # 方便复现旧版/做特殊对比。默认按各频点自己的 Loss_perunit。
        if p.opt_loss is not None:
            for fp in freq_params:
                fp.loss_perunit = float(p.opt_loss)
            self.log("   优化 loss 被手动强制为 %.6g（覆盖逐频点 Loss）" % p.opt_loss)
        opt_losses = [float(fp.loss_perunit) for fp in freq_params]
        st.opt_losses = list(opt_losses)
        st.opt_loss = (opt_losses[0] if all(
            abs(x - opt_losses[0]) <= 1e-15 for x in opt_losses) else None)
        # FixedParams.loss_perunit 保留为第一频点值供旧接口/日志使用；
        # 实际评估由 FreqParam.loss_perunit 覆盖。
        opt_loss = opt_losses[0]
        pin_mode = p.opt_pin_mode
        pin = self._pin_for(pin_mode)
        st.opt_pin = pin
        v_opt = st.V_opt if st.V_opt is not None else st.Ve0
        fixed = FixedParams(
            i=float(p.I), v=float(v_opt), loss_perunit=float(opt_loss),
            section_seg_idx=list(st.section9), n_unit=list(st.N9),
            w=float(p.w), t=float(p.t), Fn_K=float(p.Fn_K),
            p_in=float(pin), loss_attu=float(p.loss_attu),
            vpc_coeff=float(p.vpc_coeff), kc_coeff=float(p.kc_coeff),
            precision=p.precision,
        )
        coeffs = Coeffs(vpc=float(p.vpc_coeff), kc=float(p.kc_coeff))
        p9 = list(st.p9)
        # 每次步骤④都按当前 params 刷新锁定集合（步骤⑥改锁定索引后同样生效）
        self._refresh_locks(len(st.N9))
        fixed_set = set(st.locked9)
        # ★ 可选单峰约束: 仅对可调段 p9 投影; 衰减段和用户锁定段 p 固定, 不参与修复。
        if p.unimodal:
            p9_eff = [float(x) for x in repair_unimodal(
                p9, fixed_indices=st.locked9)]
            if any(abs(p9_eff[i] - p9[i]) > 1e-12 for i in range(len(p9))):
                self.log("   p9 可调段非单峰, 已修复为: %s"
                         % ["%.6f" % x for x in p9_eff])
            self.log("   单峰约束: 启用 (可调段 p 先单调增后单调减; "
                     "衰减段和用户锁定互作用段 p 固定, 不参与投影)")
        else:
            p9_eff = list(p9)
            self.log("   单峰约束: 关闭 (按原版 RVEA 搜索, 不修复 p)")
        # 可调段上下界必须与单峰投影兼容：PAVA 会把某个 p 抬高/压低，若各段
        # 仍沿用自己的逐段倍率，修复后的 p 可能越出该段边界，导致“投影后
        # 的个体”实际上不在 RVEA 搜索盒内。这里改为可调段共享一组覆盖全部
        # 可调段初始 p 的倍率边界；PAVA 的每个输出都在输入 min/max 内，因此
        # 修复/交叉/变异后的个体始终落在盒内。均匀 p 时与旧逐段边界完全相同。
        free_idx = [i for i in range(len(p9_eff)) if i not in fixed_set]
        if free_idx:
            free_vals = [float(p9_eff[i]) for i in free_idx]
            free_lo = p.bounds_lo * min(free_vals)
            free_hi = p.bounds_hi * max(free_vals)
            if not (math.isfinite(free_lo) and math.isfinite(free_hi)
                    and free_lo > 0 and free_hi > free_lo):
                raise GuidedError("可调段 p 上下界无效: %.6g ~ %.6g"
                                  % (free_lo, free_hi))
            bounds = [((float(p9_eff[i]), float(p9_eff[i]))
                       if i in fixed_set else (float(free_lo), float(free_hi)))
                      for i in range(len(p9_eff))]
        else:
            bounds = [(float(x), float(x)) for x in p9_eff]
        st.opt_bounds = [list(b) for b in bounds]
        if st.locked9:
            self.log("   固定段 p (衰减固定 %s; 互作用锁定 %s; 合并索引 %s); "
                     "其上下界相等, 不参与 RVEA 交叉/变异"
                     % (st.fixed9, st.interaction_lock_idx, st.locked9))
        cfg = RVEAConfig(
            n_partitions=int(p.n_partitions),
            pop_size=0,
            max_iter=int(p.max_iter),
            workers=int(p.workers),
            unimodal=bool(p.unimodal),
            fill_population=bool(p.fill_population),
        )
        st.opt_n_ref = cfg.n_ref_dirs_for(len(freq_params))
        if len(set(round(x, 12) for x in opt_losses)) > 1:
            self.log("   优化 Pin: %s (%g W); 逐频点 loss=%s"
                     % (pin_mode, pin, ["%.6g" % x for x in opt_losses]))
        else:
            self.log("   优化 Pin: %s (%g W); 优化 loss=%.6g"
                     % (pin_mode, pin, opt_loss))
        self.log("   变量维度=%d, 频点数=%d, 分区数 p=%d → 参考向量/种群=%d, 迭代=%d, 进程=%d"
                 % (len(p9), len(freq_params), p.n_partitions, st.opt_n_ref,
                    p.max_iter, p.workers))
        self.log("   空槽补满=%s; 单峰约束=%s"
                 % ("启用" if p.fill_population else "关闭(严格一对一)",
                    "启用" if p.unimodal else "关闭"))
        self.log("   p 上下限: %s ~ %s (可调段统一按初始 p 的 %.2f~%.2f 倍；固定段上下界相等)"
                 % (["%.4f" % b[0] for b in bounds],
                    ["%.4f" % b[1] for b in bounds], p.bounds_lo, p.bounds_hi))

        opt = RVEAOptimizer(fixed, freq_params, coeffs, bounds, cfg)
        self._optimizer = opt

        # 初始核对: 优化器 evaluate_initial vs 扫频器
        try:
            init_opt = [float(x) for x in opt.evaluate_initial(p9_eff)]
        except Exception as e:
            raise GuidedError("优化器初始评估失败: %s" % e)
        # 与优化器一致: 用离散结构的衰减段索引 section9、逐频点 loss、
        # 单峰修复后的 p9_eff。这里必须传 p9_eff，而不是未修复的原始 p9。
        spec = self.spec(st.section9)
        init_sw = []
        for idx, f in enumerate((A, B, C)):
            row = self.table.record_at(f)
            init_sw.append(float(evaluate_point(
                spec, row[0], row[1], row[3], float(freq_params[idx].loss_perunit),
                st.N9, p9_eff, v_opt, pin)))
        st.opt_initial_opt = init_opt
        st.opt_initial_sweep = init_sw
        init_valid = (len(init_opt) == len(init_sw) == 3)
        max_rel = 0.0
        for a, b in zip(init_opt, init_sw):
            if not (math.isfinite(a) and math.isfinite(b) and a > 0 and b > 0):
                init_valid = False
                continue
            max_rel = max(max_rel, abs(a / b - 1.0))
        st.opt_initial_pass = bool(init_valid and max_rel <= 1e-6)
        self.log("   初始 A/B/C 输出功率核对 (优化器 vs 扫频器, Pin=%g W):" % pin)
        for label, a, b in zip(("A", "B", "C"), init_opt, init_sw):
            self.log("     %s: 优化器=%.8g W, 扫频器=%.8g W, 相对差=%.3e"
                     % (label, a, b,
                        abs(a / b - 1.0) if (a > 0 and b > 0) else float("nan")))
        if st.opt_initial_pass:
            self.log("   → 优化器初始输出与扫频器一致 (参数映射正确)")
        elif not init_valid:
            self._warn("优化器/扫频器初始 A/B/C 存在无效或非有限功率；"
                       "请检查固定参数/Kc/Vpc/逐频点 Loss 是否一致")
        else:
            self._warn("优化器初始输出与扫频器不一致 (最大相对差 %.3e); "
                       "请检查固定参数/Kc/Vpc/逐频点 Loss 是否一致" % max_rel)

        # 回调
        def opt_log(msg):
            self.log("   [RVEA] " + str(msg))

        def opt_progress(pct, pf_F):
            self._last_opt_pareto = pf_F
            try:
                self.progress(4, float(pct), "RVEA 优化中")
            except Exception:
                pass
            if self.opt_progress_cb:
                try:
                    self.opt_progress_cb(int(pct), pf_F)
                except Exception:
                    pass

        opt._on_log = opt_log
        opt._on_progress = opt_progress

        # 可复现
        try:
            np.random.seed(int(p.seed))
        except Exception:
            pass
        self.log("   RVEA 随机种子=%d; 开始..." % p.seed)
        t0 = time.time()
        result = opt.run(initial_p=p9_eff)
        elapsed = time.time() - t0
        self._optimizer = None
        st.opt_elapsed = elapsed
        self._check_stop_soft()
        if result is None or getattr(result, "n_solutions", 0) == 0:
            raise GuidedError("RVEA 未得到可行解 (检查 p 上下限/评估是否大量失败)")
        st.opt_best_p = [float(x) for x in result.best_p_SWS]
        st.opt_pareto_F = [[float(v) for v in row] for row in result.pareto_F]
        st.opt_pareto_pop = [[float(v) for v in row] for row in result.pareto_pop]
        st.opt_best_idx = int(result.best_idx)
        self.log("   → 优化完成, 用时 %.1f s; Pareto 解 %d 个; 推荐方案 #%d, 总功率 %.3f W"
                 % (elapsed, result.n_solutions, result.best_idx,
                    result.best_total_power))
        self.log("     推荐 p_opted = %s"
                 % ["%.6f" % x for x in st.opt_best_p])
        self.log("     推荐 p_opted 可调段单峰性: %s; 峰值段 %s"
                 % ("是" if self._is_p_unimodal(st.opt_best_p) else "否",
                    self._peak_text(st.opt_best_p, st.locked9)))
        if p.unimodal and not self._is_p_unimodal(st.opt_best_p):
            self._warn("单峰约束已启用, 但返回的 p_opted 可调段非单峰; "
                       "请检查 RVEA_CORE_UNIMODAL 是否被正确导入")
        self.log("     推荐方案 A/B/C 输出功率 = %s"
                 % ["%.4f" % x for x in st.opt_pareto_F[result.best_idx]])
        st.stage = 4
        self._emit_state()

    def _check_stop_soft(self):
        # 若用户在优化中被停止, 不抛异常, 让已有结果继续到步骤⑤
        pass

    # ---------------- ⑤ 最终扫频 / 平滑 / 报告 ----------------
    def _final_band_grid(self):
        # 直接取最终全表网格落在 [A,C] 内的子集，保证步骤⑤候选评估、最终
        # 带内指标、绘图/带宽使用的频点完全一致。旧实现用 A~C 单独均匀网格，
        # 与全表网格起点不同，候选通过与否可能在最终复核时翻转。
        A, C = self.state.A, self.state.C_final
        return [r for r in self._full_grid()
                if A - 1e-9 <= r[0] <= C + 1e-9]

    def _full_grid(self):
        A, B, C = self.state.A, self.state.B, self.state.C_final
        return self.table.uniform_grid(self.table.f_min, self.table.f_max,
                                       self.params.final_step,
                                       include_points=[A, B, C])

    def _eval_candidate(self, sw: SweepEngine, N_list, p_list, V,
                        grid=None, pin=None) -> Dict[str, Any]:
        pin = self.params.Pin_op if pin is None else pin
        grid = self._final_band_grid() if grid is None else grid
        # 候选 N/p 都是离散后的结构，衰减段必须用映射后的 section9。
        spec = self.spec(self.state.section9)
        freqs, pout, errs = sw.sweep(spec, grid, N_list, p_list, V, pin,
                                     stop_event=self._stop)
        if errs:
            self._warn("候选方案扫频错误: " + errs[0])
        m = profile_metrics(freqs, pout, pin, self.params.flatness_db,
                            self.params.smooth_jump_db, self.params.Gneed)
        return {"freqs": freqs, "pouts": pout, "metrics": m}

    def _candidate_record(self, kind, label, p_list, N_list, V, alpha,
                          metrics, **extra) -> Dict[str, Any]:
        rec = {
            "kind": kind, "label": label,
            "p": [float(x) for x in p_list],
            "N": [int(x) for x in N_list],
            "V": float(V),
            "alpha": alpha,
            "metrics": metrics,
        }
        rec.update(extra)
        return rec

    def step5_finalize(self, sw: SweepEngine):
        self._check_stop()
        p = self.params
        st = self.state
        st.stage = 5
        self.log("=" * 60)
        self.log("⑤ 最终扫频、光滑度/平坦度检查与报告")
        A, B, C = st.A, st.B, st.C_final
        N = list(st.N9)
        V = float(st.V_opt if st.V_opt is not None else st.Ve0)
        p_raw = list(st.opt_best_p) if st.opt_best_p else list(st.p9)
        p0 = list(st.p9)
        if p.unimodal:
            raw_before = list(p_raw)
            p_raw = self._repair_p(p_raw)
            p0 = self._repair_p(p0)
            if any(abs(p_raw[i] - raw_before[i]) > 1e-12 for i in range(len(p_raw))):
                self._warn("p_opted 可调段非单峰, 已修复后再用于最终扫频")
        else:
            p_raw = [float(x) for x in p_raw]
            p0 = [float(x) for x in p0]
        st.N_adjusted = False
        st.V_adjusted = False

        band_grid = self._final_band_grid()
        sat_pin = p.Pin_op

        raw = self._eval_candidate(sw, N, p_raw, V, grid=band_grid, pin=sat_pin)
        raw_m = raw["metrics"]
        st.raw_metrics = raw_m
        self.log("   原始优化结果 p_opted 在 A~C 内 (Pin=%g W):" % sat_pin)
        self.log("     min Pout=%.3f W @ %.3f GHz, max Pout=%.3f W @ %.3f GHz, "
                 "起伏=%.3f dB, 最大相邻跳变=%.3f dB, 通过=%s"
                 % (raw_m["p_min"] if raw_m["p_min"] else float("nan"),
                    raw_m["f_min"] if raw_m["f_min"] else float("nan"),
                    raw_m["p_max"] if raw_m["p_max"] else float("nan"),
                    raw_m["f_max"] if raw_m["f_max"] else float("nan"),
                    raw_m["ripple_db"] if raw_m["ripple_db"] is not None else float("nan"),
                    raw_m["max_jump_db"] if raw_m["max_jump_db"] is not None else float("nan"),
                    raw_m["pass"]))

        candidates: List[Dict[str, Any]] = []
        raw_rec = self._candidate_record("raw", "优化器原始推荐 p_opted",
                                         p_raw, N, V, 1.0, raw_m)
        candidates.append(raw_rec)
        chosen: Optional[Dict[str, Any]] = None
        if not p.auto_smooth:
            self.log("   自动平滑已关闭; 直接使用 p_opted")
            chosen = raw_rec
            if not raw_m["pass"]:
                self._warn("p_opted 未通过带内平坦度/光滑度/增益校核 (自动平滑关闭)")
        elif raw_m["pass"]:
            self.log("   p_opted 已通过校核, 直接使用")
            chosen = raw_rec
        else:
            passing = []
            best_fail = None
            # 先用 RVEA 自己的 Pareto 解做全带复核，而不是只拿“总功率最大”的
            # 那一个。A/B/C 三点功率之和最大不等于全带最平坦；但 Pareto 集里
            # 可能已有更平坦的 p，代价只是几百次频点评估。
            self._eval_pareto_alternatives(sw, N, V, band_grid, sat_pin,
                                           candidates, passing)
            self.log("   p_opted 未通过, 开始向初始 p0 阻尼搜索 (alpha=1→0):")
            alphas = []
            a = 1.0
            while a >= -1e-9:
                alphas.append(round(a, 5))
                a -= p.smooth_alpha_step
            for alpha in alphas:
                if abs(alpha - 1.0) < 1e-9:
                    continue
                pv = [p0[i] + alpha * (p_raw[i] - p0[i]) for i in range(len(p0))]
                if p.unimodal:
                    # 凸组合后只对可调段做单峰修复; 衰减段 p 保持固定
                    pv = self._repair_p(pv)
                res = self._eval_candidate(sw, N, pv, V, grid=band_grid, pin=sat_pin)
                m = res["metrics"]
                rec = self._candidate_record("smooth", "p0 + α(p_opt-p0), α=%.2f" % alpha,
                                             pv, N, V, float(alpha), m)
                candidates.append(rec)
                self.log("     α=%.2f: min G=%.3f dB, max G=%.3f dB, 起伏=%.3f dB, "
                         "跳变=%.3f dB, 增益达标=%s, 通过=%s"
                         % (alpha,
                            m["g_min"] if m["g_min"] is not None else float("nan"),
                            m["g_max"] if m["g_max"] is not None else float("nan"),
                            m["ripple_db"] if m["ripple_db"] is not None else float("nan"),
                            m["max_jump_db"] if m["max_jump_db"] is not None else float("nan"),
                            m["gain_ok"], m["pass"]))
                if m["pass"]:
                    passing.append(rec)
                if best_fail is None or self._fail_key(rec) < self._fail_key(best_fail):
                    best_fail = rec
            # N/V 微调的基线应取“全部失败候选”（原始、Pareto 备选、α 阻尼）
            # 中最接近通过的一个，而不是只看 α 数列。
            if candidates:
                best_fail = min(candidates, key=self._fail_key)
            if passing:
                chosen = max(passing, key=self._cand_score)
                self.log("   选择候选: %s (通过, 按最小增益优先)" % chosen["label"])
            elif best_fail is not None:
                self.log("   没有平滑/Pareto 候选通过; 尝试微调 N / V (Option B)")
                base = best_fail
                N_adj, V_adj = self._search_nv(sw, base, band_grid, sat_pin,
                                               candidates, passing)
                if not passing:
                    # N/V 离散枚举仍未通过时，再用真实带内指标做局部精修。
                    # 只改变步骤⑤的候选，不增加 RVEA 三点评估次数。
                    self.log("   N/V 后仍无候选通过; 启动真实 A~C 带内局部精修")
                    base_local = min(candidates, key=self._fail_key)
                    self._local_polish_band(
                        sw, base_local, band_grid, sat_pin, candidates, passing)
                if passing:
                    chosen = max(passing, key=self._cand_score)
                    self.log("   候选通过: %s" % chosen["label"])
                else:
                    # 仍无通过者: 取“最接近验收”的候选
                    chosen = min(candidates, key=self._fail_key)
                    self._warn("自动平滑、N/V 微调与真实带内局部精修后仍无候选通过"
                               "全部校核; 已选取违约量最小的候选 %s" % chosen["label"])
            else:
                chosen = raw_rec
                self._warn("无法生成平滑候选")

        if chosen is None:
            chosen = raw_rec
        st.final_p = [float(x) for x in chosen["p"]]
        if p.unimodal:
            st.final_p = self._repair_p(st.final_p)
        st.final_N = [int(x) for x in chosen["N"]]
        st.final_V = float(chosen["V"])
        st.final_alpha = chosen.get("alpha")
        st.final_method = chosen.get("label")
        st.final_pass = bool(chosen["metrics"]["pass"])
        st.candidates = candidates
        if st.final_N != list(st.N9):
            st.N_adjusted = True
        if abs(st.final_V - st.V_opt) > 1e-9:
            st.V_adjusted = True
        uni_ok = bool(self._is_p_unimodal(st.final_p))
        self.log("   最终 p 可调段单峰性 (先单调增后单调减): %s; 峰值段 %s"
                 % ("是" if uni_ok else "否", self._peak_text(st.final_p, st.locked9)))
        if p.unimodal and not uni_ok:
            self._warn("单峰约束已启用, 但最终可调段 p 仍非单峰, 请检查 repair_unimodal")

        # 最终全表加密扫频 (两套 Pin)；最终 N/p 是离散结构，用 section9
        full_grid = self._full_grid()
        spec = self.spec(st.section9)
        freqs, pout_sat, errs1 = sw.sweep(spec, full_grid, st.final_N, st.final_p,
                                          st.final_V, p.Pin_op,
                                          stop_event=self._stop)
        if errs1:
            self._warn("最终全表扫频(Pin_op)有错误: " + errs1[0])
        _, pout_lin, errs2 = sw.sweep(spec, full_grid, st.final_N, st.final_p,
                                      st.final_V, p.Pin_lin,
                                      stop_event=self._stop)
        if errs2:
            self._warn("最终全表扫频(Pin_lin)有错误: " + errs2[0])
        st.final_full = []
        for f, ps, pl in zip(freqs, pout_sat, pout_lin):
            rec = self.table.record_at(f)
            st.final_full.append({
                "freq": float(f),
                "kc": float(rec[1]),
                "loss": float(rec[2]),
                "vpc": float(rec[3]),
                "pout_sat": float(ps),
                "gain_sat": float(db_gain(ps, p.Pin_op)),
                "pout_lin": float(pl),
                "gain_lin": float(db_gain(pl, p.Pin_lin)),
            })
        band_rows = [r for r in st.final_full if A - 1e-9 <= r["freq"] <= C + 1e-9]
        st.final_band = band_rows
        # 最终带内指标 (用全表网格的带内子集, 与绘图一致)
        bf = [r["freq"] for r in band_rows]
        bp = [r["pout_sat"] for r in band_rows]
        st.final_metrics = profile_metrics(bf, bp, p.Pin_op, p.flatness_db,
                                           p.smooth_jump_db, p.Gneed)
        bl = [r["pout_lin"] for r in band_rows]
        st.final_linear_metrics = profile_metrics(bf, bl, p.Pin_lin,
                                                  p.flatness_db,
                                                  p.smooth_jump_db,
                                                  p.Gneed + p.lin_margin - p.flatness_db)
        # 3 dB 带宽 (相对带内最大饱和功率的一半, 在全表网格上找两侧交点)
        st.band3db = self._find_half_power(freqs, pout_sat, st.final_metrics)
        # 最终带内是否通过。候选筛选现在使用与最终复核相同的频点集合；
        # 若仍不一致，明确警告，而不是悄悄用最后一次结果覆盖前面结论。
        if bool(chosen["metrics"].get("pass")) != bool(st.final_metrics.get("pass")):
            self._warn("候选筛选与最终全表复核的通过性不一致；以最终全表复核为准。"
                       "请检查最终扫频步长/网格是否在筛选后被修改")
        st.final_pass = bool(st.final_metrics["pass"])
        if not st.final_pass:
            self._warn("最终结果未通过带内校核: 起伏=%.3f dB, 相邻跳变=%.3f dB, 最小增益=%.3f dB "
                       "(要求 起伏≤%.1f dB, 跳变≤%.1f dB, 增益≥%.1f dB)"
                       % (st.final_metrics.get("ripple_db", float("nan")) or float("nan"),
                          st.final_metrics.get("max_jump_db", float("nan")) or float("nan"),
                          st.final_metrics.get("g_min", float("nan")) or float("nan"),
                          p.flatness_db, p.smooth_jump_db, p.Gneed))

        st.stage = 5
        st.done = True
        self._build_summary()
        self._emit_state()
        self.log("   最终设计: N=%s (sum=%d), V=%.2f V, p=%s"
                 % (st.final_N, sum(st.final_N), st.final_V,
                    ["%.6f" % x for x in st.final_p]))
        self.log("   最终带内饱和: min=%.3f dB @ %.3f GHz, max=%.3f dB @ %.3f GHz, "
                 "起伏=%.3f dB, 最大跳变=%.3f dB, 通过=%s"
                 % (st.final_metrics.get("g_min", float("nan")) or float("nan"),
                    st.final_metrics.get("f_min", float("nan")) or float("nan"),
                    st.final_metrics.get("g_max", float("nan")) or float("nan"),
                    st.final_metrics.get("f_max", float("nan")) or float("nan"),
                    st.final_metrics.get("ripple_db", float("nan")) or float("nan"),
                    st.final_metrics.get("max_jump_db", float("nan")) or float("nan"),
                    st.final_pass))
        if st.band3db:
            self.log("   饱和功率 3dB 带宽: 左=%s, 右=%s, 宽度=%s"
                     % (self._fmt_freq(st.band3db.get("left")),
                        self._fmt_freq(st.band3db.get("right")),
                        self._fmt_freq(st.band3db.get("width"))))

    def _cand_score(self, rec: Dict[str, Any]) -> float:
        m = rec["metrics"]
        if not m.get("ok"):
            return -1e9
        gmin = m.get("g_min")
        return float(gmin) if gmin is not None else -1e9

    def _fail_key(self, rec: Dict[str, Any]):
        """统一失败/局部搜索排序键。

        通过的解优先；都未通过时按“增益不足+起伏超标+跳变超标”的总 dB 违约量
        排序，再比较起伏和最小增益。与验收是合取条件一致，也给步骤⑤的
        连续局部搜索一个可下降的标量。
        """
        m = rec["metrics"]
        p = self.params
        if not m.get("ok"):
            return (2, 1e9, 1e9, 1e9)
        gmin = m.get("g_min")
        ripple = m.get("ripple_db")
        jump = m.get("max_jump_db")
        if gmin is None or ripple is None or jump is None:
            return (2, 1e9, 1e9, 1e9)
        if m.get("pass"):
            return (0, 0.0, -float(gmin), float(ripple))
        gain_def = max(0.0, float(p.Gneed) - float(gmin))
        flat_def = max(0.0, float(ripple) - float(p.flatness_db))
        jump_def = max(0.0, float(jump) - float(p.smooth_jump_db))
        return (1, gain_def + flat_def + jump_def,
                float(ripple), -float(gmin))

    def _eval_batch_specs(self, sw: SweepEngine, specs, band_grid, pin):
        """批量评估步骤⑤局部候选（每个候选一次真实 A~C 带内扫频）。

        specs 每项含 N/p/V/kind/label/alpha。用 sweep_batch 把多个候选的
        频点任务一次铺满进程池；不会增加 RVEA 的评估次数。
        """
        if not specs:
            return []
        st = self.state
        p = self.params
        spec = self.spec(st.section9)
        cases = [(list(s["N"]), list(s["p"]), float(s["V"])) for s in specs]
        results = sw.sweep_batch(spec, band_grid, cases, pin,
                                 stop_event=self._stop)
        recs = []
        first_err = None
        for s, (freqs, pouts, errors) in zip(specs, results):
            if errors and first_err is None:
                first_err = errors[0]
            m = profile_metrics(freqs, pouts, pin, p.flatness_db,
                                p.smooth_jump_db, p.Gneed)
            recs.append(self._candidate_record(
                s.get("kind", "local"), s.get("label", "局部候选"),
                s["p"], s["N"], s["V"], s.get("alpha"), m))
        if first_err:
            self._warn("步骤⑤批量局部扫频错误: " + first_err)
        return recs

    def _local_polish_band(self, sw: SweepEngine, base, band_grid, pin,
                           candidates, passing, max_rounds=5):
        """真实 A~C 带内指标的局部模式搜索（只精修，不改变三点 RVEA）。

        变量：可调段 p 的坐标扰动、V；N 只做末端可调段 ±1。每个候选都在
        最终带内网格上算真实 min/ripple/jump，用 _fail_key 作为排序键。
        它只在 Pareto/α/N-V 全部失败后启动，因此通常不会运行；一旦运行，
        目标就是把“最接近通过”的候选沿真实带内指标推进到可行域。
        """
        if base is None:
            return None
        p = self.params
        st = self.state
        fixed = set(st.locked9)
        n_len = len(base["p"])
        free_p = [i for i in range(n_len) if i not in fixed]
        bounds = st.opt_bounds if len(st.opt_bounds) == n_len else None
        base_N = list(base["N"])
        free_n_tail = [i for i in range(len(base_N)) if i not in fixed][-3:]
        p_steps = {}
        for i in free_p:
            p_steps[i] = max(0.01 * abs(float(base["p"][i])), 1e-5)
        v_step = max(25.0, 0.0015 * abs(float(base["V"])))
        current = base
        cur_key = self._fail_key(current)
        self.log("   进入真实带内局部精修 (起点: %s; 通过=%s)。"
                 "此步骤使用最终 A~C 网格，不增加 RVEA 三点评估。"
                 % (current.get("label", "?"), current["metrics"].get("pass")))
        for rnd in range(int(max_rounds)):
            if self._stop.is_set():
                raise StopRequested()
            specs = []
            seen = {
                (tuple(current["N"]),
                 tuple(round(float(x), 12) for x in current["p"]),
                 round(float(current["V"]), 6))
            }

            def add_spec(pv, nv, vv, label, kind="local"):
                key = (tuple(nv), tuple(round(float(x), 12) for x in pv),
                       round(float(vv), 6))
                if key in seen:
                    return
                seen.add(key)
                specs.append({"N": list(nv), "p": list(pv), "V": float(vv),
                              "kind": kind, "label": label,
                              "alpha": current.get("alpha")})

            for i in free_p:
                step = p_steps[i]
                for sgn in (-1.0, 1.0):
                    pv = list(current["p"])
                    pv[i] = pv[i] + sgn * step
                    if bounds is not None:
                        lo, hi = float(bounds[i][0]), float(bounds[i][1])
                        pv[i] = max(lo, min(hi, pv[i]))
                    pv = self._repair_p(pv)
                    add_spec(pv, current["N"], current["V"],
                             "局部 p[%d] %+0.2f%%" % (i, 100.0 * sgn * step /
                                                     max(abs(current["p"][i]), 1e-12)))
            for sgn in (-1.0, 1.0):
                add_spec(current["p"], current["N"],
                         max(1000.0, current["V"] + sgn * v_step),
                         "局部 V %+0.0f V" % (sgn * v_step))
            for j in free_n_tail:
                for dn in (-1, 1):
                    nn = list(current["N"])
                    nn[j] = int(nn[j]) + dn
                    if nn[j] <= 0:
                        continue
                    add_spec(current["p"], nn, current["V"],
                             "局部 N[%d] %+d" % (j, dn))
            if not specs:
                break
            recs = self._eval_batch_specs(sw, specs, band_grid, pin)
            if not recs:
                break
            best = min(recs, key=self._fail_key)
            candidates.append(best)
            if best["metrics"].get("pass"):
                passing.append(best)
            self.log("   局部精修第 %d 轮: 评估 %d 个候选, 最佳 %s "
                     "(起伏=%.3f dB, 最小增益=%.3f dB, 跳变=%.3f dB, 通过=%s)"
                     % (rnd + 1, len(recs), best["label"],
                        best["metrics"].get("ripple_db", float("nan")) or float("nan"),
                        best["metrics"].get("g_min", float("nan")) or float("nan"),
                        best["metrics"].get("max_jump_db", float("nan")) or float("nan"),
                        best["metrics"].get("pass")))
            best_key = self._fail_key(best)
            if best["metrics"].get("pass"):
                current = best
                break
            if best_key < cur_key:
                current = best
                cur_key = best_key
            else:
                for i in free_p:
                    p_steps[i] *= 0.5
                v_step *= 0.5
                if (all(p_steps[i] < 1e-6 for i in free_p)
                        and v_step < 1.0):
                    break
        return current

    def _eval_pareto_alternatives(self, sw: SweepEngine, N_list, V, band_grid,
                                  pin, candidates, passing, limit=6):
        """复核 RVEA Pareto 集中除“总功率最大”外的若干备选。

        3 点目标只保证 A/B/C 三个频点的折中，不直接约束 A~C 全带。这里按
        “三点最小功率最大、其次更平坦、再次总功率更大”排序，取前 limit 个
        在完整带内网格上复核；它们仍通过同一个实际带内校核，不达标不会被选。
        """
        st = self.state
        F_rows = st.opt_pareto_F or []
        P_rows = st.opt_pareto_pop or []
        n = min(len(F_rows), len(P_rows))
        if n <= 1:
            return
        ranked = []
        for i in range(n):
            if i == int(st.opt_best_idx):
                continue
            row = [float(x) for x in F_rows[i]]
            if len(row) < 3:
                continue
            key = (-min(row), max(row) - min(row), -sum(row))
            ranked.append((key, i))
        ranked.sort(key=lambda t: t[0])
        seen = set()
        used = 0
        for _key, i in ranked:
            if used >= int(limit):
                break
            p_i = [float(x) for x in P_rows[i]]
            pk = tuple(p_i)
            if pk in seen:
                continue
            seen.add(pk)
            used += 1
            try:
                res = self._eval_candidate(sw, N_list, p_i, V, grid=band_grid,
                                           pin=pin)
            except Exception as e:
                self._warn("Pareto 备选 #%d 扫频失败: %s" % (i, e))
                continue
            m = res["metrics"]
            rec = self._candidate_record(
                "pareto", "Pareto 备选 #%d (3点最小功率排序)" % i,
                p_i, N_list, V, None, m)
            candidates.append(rec)
            if m["pass"]:
                passing.append(rec)
            self.log("     Pareto 备选 #%d: min G=%.3f dB, 起伏=%.3f dB, "
                     "跳变=%.3f dB, 通过=%s"
                     % (i,
                        m.get("g_min", float("nan")) or float("nan"),
                        m.get("ripple_db", float("nan")) or float("nan"),
                        m.get("max_jump_db", float("nan")) or float("nan"),
                        m["pass"]))

    def _search_nv(self, sw: SweepEngine, base: Dict[str, Any], band_grid,
                   pin: float, candidates: List[Dict[str, Any]],
                   passing: List[Dict[str, Any]]) -> Tuple[List[int], float]:
        """在 base p 上尝试末端 N 微调与 V 微调, 把结果追加到 candidates/passing。"""
        p = self.params
        st = self.state
        base_p = list(base["p"])
        base_N = list(base["N"])
        base_V = float(base["V"])
        self.log("   N/V 微调基线: %s, N=%s, V=%.2f" % (base["label"], base_N, base_V))
        # 末端 N 变体 (对末端可调段加/减; 衰减/固定段 N 不动)
        last = len(base_N)
        fixed_set = set(st.locked9)
        free_idx = [i for i in range(last) if i not in fixed_set]
        n_variants = []
        for delta in (1, 2, 3, 4):
            for k in (1, 2, 3):
                if k <= len(free_idx):
                    js = free_idx[-k:]
                    vec = list(base_N)
                    for j in js:
                        vec[j] += delta
                    n_variants.append(("末端%d可调段 +%d" % (k, delta), vec))
                    vec2 = list(base_N)
                    ok = True
                    for j in js:
                        vec2[j] -= delta
                        if vec2[j] <= 0:
                            ok = False
                    if ok:
                        n_variants.append(("末端%d可调段 -%d" % (k, delta), vec2))
        # 去重
        seen = set()
        n_variants_u = []
        for label, vec in n_variants:
            key = tuple(vec)
            if key in seen:
                continue
            seen.add(key)
            n_variants_u.append((label, vec))
        n_records = []
        # 旧实现只取了前 18 个，恰好把 delta=4 全部截掉；这里全部评估
        # （±1~±4、末端 1~3 个可调段），与界面/文档口径一致。
        for label, vec in n_variants_u:
            res = self._eval_candidate(sw, vec, base_p, base_V, grid=band_grid, pin=pin)
            m = res["metrics"]
            rec = self._candidate_record("nv", "N:%s" % label, base_p, vec, base_V,
                                         base.get("alpha"), m)
            candidates.append(rec)
            n_records.append(rec)
            if m["pass"]:
                passing.append(rec)
            self.log("     %-14s: min G=%.3f dB, 起伏=%.3f dB, 跳变=%.3f dB, 通过=%s"
                     % (label, m.get("g_min", float("nan")) or float("nan"),
                        m.get("ripple_db", float("nan")) or float("nan"),
                        m.get("max_jump_db", float("nan")) or float("nan"), m["pass"]))

        # N 和 V 在物理上耦合（N 改变总增益/相位，V 改变同步频点）。只做
        # “固定基线的 N 扫描 + 固定基线的 V 扫描”会漏掉组合。这里先选出
        # 最好的末端 N，再在这个 N 上重复 V 扫描；成本有限，但能真正利用
        # 两者的耦合。若没有 N 变体或最优 N 就是基线，则不重复评估。
        best_n_rec = (min(n_records, key=self._fail_key) if n_records else base)
        n_bases = [(list(base_N), "基线 N")]
        if list(best_n_rec["N"]) != list(base_N):
            n_bases.append((list(best_n_rec["N"]), "最优 N 微调"))
        v_deltas = (-200, -100, -50, -25, 25, 50, 100, 200)
        for vn, vlabel in n_bases:
            for dv in v_deltas:
                V2 = base_V + dv
                if V2 <= 1000:
                    continue
                res = self._eval_candidate(sw, vn, base_p, V2, grid=band_grid, pin=pin)
                m = res["metrics"]
                rec = self._candidate_record(
                    "nv", "V %+d V (%s)" % (dv, vlabel), base_p, vn, V2,
                    base.get("alpha"), m)
                candidates.append(rec)
                if m["pass"]:
                    passing.append(rec)
                self.log("     V%+d V (%s): min G=%.3f dB, 起伏=%.3f dB, 跳变=%.3f dB, 通过=%s"
                         % (dv, vlabel,
                            m.get("g_min", float("nan")) or float("nan"),
                            m.get("ripple_db", float("nan")) or float("nan"),
                            m.get("max_jump_db", float("nan")) or float("nan"),
                            m["pass"]))
        # 返回代表性的选择; 具体 chosen 由调用方在 passing 里选
        return base_N, base_V

    def _find_half_power(self, freqs, pouts, band_metrics) -> Dict[str, Any]:
        """在完整网格上找带内最大功率的一半对应的两个频点。"""
        p = self.params
        st = self.state
        pairs = [(f, po) for f, po in zip(freqs, pouts)
                 if math.isfinite(po) and po > 0]
        pairs.sort(key=lambda x: x[0])
        if len(pairs) < 3 or not band_metrics or band_metrics.get("p_max") is None:
            return {}
        A, C = st.A, st.C_final
        # 带内最大功率的频点
        band_pairs = [(f, po) for f, po in pairs if A - 1e-9 <= f <= C + 1e-9]
        if not band_pairs:
            return {}
        f_max, p_max = max(band_pairs, key=lambda x: x[1])
        half = p_max * 0.5
        # 在 f_max 所在索引向两侧扫描
        f_all = [x[0] for x in pairs]
        idx = min(range(len(f_all)), key=lambda i: abs(f_all[i] - f_max))
        # 向左
        left = None
        i = idx
        while i > 0:
            f1, p1 = pairs[i]
            f0, p0 = pairs[i - 1]
            if p0 < half <= p1:
                left = f0 + (half - p0) / (p1 - p0) * (f1 - f0)
                break
            i -= 1
        # 向右
        right = None
        i = idx
        while i < len(pairs) - 1:
            f1, p1 = pairs[i]
            f2, p2 = pairs[i + 1]
            if p2 < half <= p1:
                right = f1 + (half - p1) / (p2 - p1) * (f2 - f1)
                break
            i += 1
        width = (right - left) if (left is not None and right is not None) else None
        return {
            "f_at_max": f_max, "p_max": p_max, "half": half,
            "left": left, "right": right, "width": width,
            "grid_min": self.table.f_min, "grid_max": self.table.f_max,
            "left_limited": left is None, "right_limited": right is None,
        }

    @staticmethod
    def _fmt_freq(x) -> str:
        return "未在表内找到" if x is None else "%.3f GHz" % x

    @staticmethod
    def _peak_text(p, fixed_indices=None) -> str:
        a, b = unimodality_peak_range(p, fixed_indices=fixed_indices)
        if a < 0:
            return "N/A"
        return "#%d" % (a + 1) if a == b else "#%d~#%d" % (a + 1, b + 1)

    def _repair_p(self, p, allow_endpoint_peak=False):
        """按当前单峰开关修复可调段; 衰减/固定段保持不动。"""
        if not self.params.unimodal:
            return [float(x) for x in p]
        return [float(x) for x in repair_unimodal(
            p, allow_endpoint_peak=allow_endpoint_peak,
            fixed_indices=self.state.locked9)]

    def _is_p_unimodal(self, p) -> bool:
        return bool(is_unimodal(p, fixed_indices=self.state.locked9))

    def _refresh_locks(self, n_len: Optional[int] = None):
        """从 params.interaction_lock_idx 重新计算用户锁定段和总固定段。"""
        st = self.state
        idx = sorted({int(i) for i in (self.params.interaction_lock_idx or [])})
        if any(i < 0 for i in idx):
            raise GuidedError("interaction_lock_idx 不能为负数")
        total = len(st.N9) if n_len is None else int(n_len)
        if total:
            bad = [i for i in idx if i >= total]
            if bad:
                raise GuidedError(
                    "互作用段锁定索引 %s 超出离散后的段数 %d; "
                    "索引按 N9/p9 从 0 开始，衰减段本身无需重复填写"
                    % (bad, total))
        st.interaction_lock_idx = idx
        st.locked9 = sorted(set(st.fixed9) | set(idx))
        return st.locked9

    def _enforce_fixed_n(self, N_adj):
        """步骤⑥手动改 N 时, 衰减段和用户锁定互作用段的 N 强制保持当前 N9 值。"""
        st = self.state
        arr = [int(x) for x in N_adj]
        changed = []
        for i in st.locked9:
            if 0 <= i < len(arr) and arr[i] != int(st.N9[i]):
                changed.append((i, arr[i], int(st.N9[i])))
                arr[i] = int(st.N9[i])
        if changed:
            self.log("   固定段(衰减/互作用锁定) N 固定, 忽略手动修改: %s" % changed)
        return arr

    # ---------------- 汇总文本 ----------------
    def _build_summary(self):
        p = self.params
        st = self.state
        m = st.final_metrics or {}
        ml = st.final_linear_metrics or {}
        lines: List[str] = []
        add = lines.append
        add("=" * 72)
        add("行波管引导优化最终报告")
        add("=" * 72)
        add("【设计目标】")
        add("  A = %.3f GHz, 用户 C = %.3f GHz, 最终 C = %.3f GHz, B = %.3f GHz"
            % (st.A, st.C_user, st.C_final, st.B))
        add("  Gneed = %.2f dB, 线性增益余量 = %.1f dB, 线性目标 = %.2f dB"
            % (p.Gneed, p.lin_margin, p.Gneed + p.lin_margin))
        add("  Pin_lin = %g W, Pin_op = %g W (%s 优化)"
            % (p.Pin_lin, p.Pin_op, "op" if p.opt_pin_mode == "op" else "lin"))
        add("")
        add("【① 初始设计】(色散表 %d 点, %.3f~%.3f GHz)"
            % (len(self.table.rows), self.table.f_min, self.table.f_max))
        add("  Ve0 = %.3f V, N0 = %d (%s)"
            % (st.Ve0, st.N0_total, st.N0_vector))
        add("  带内最大线性增益 = %.3f dB @ %.3f GHz (目标 %.2f dB)"
            % (st.lin_gmax, st.lin_fpeak, st.target_lin))
        add("  G(A) = %.3f dB, A 在峰值左侧: %s"
            % (st.lin_gA, "是" if st.lin_fpeak > st.A else "否"))
        add("  步骤①带内起伏 = %.3f dB; A=-3 dB 偏差 D = %+.3f dB; "
            "峰值在带内: %s"
            % (st.lin_ripple if st.lin_ripple is not None else float("nan"),
               st.lin_edge_dev if st.lin_edge_dev is not None else float("nan"),
               "是" if st.lin_peak_inside else "否"))
        add("  步骤① A=-3 dB偏好权重 = %.2f（0=只追求带内平坦；越大越贴近 -3 dB；"
            "A 明显低于 -3 dB 会被强罚）" % p.step1_edge_weight)
        if st.lin_linearity_db is not None:
            add("  线性度校验 (Pin_lin vs Pin_lin/100 在峰值处): %.3f dB" % st.lin_linearity_db)
        add("")
        add("【② 带宽校核 / C 推荐】")
        add("  C 是否重新推荐: %s" % ("是" if st.C_replaced else "否"))
        if st.C_recommend is not None:
            add("  Kc(A)/2 对应频点 = %.3f GHz" % st.C_recommend)
        for item in st.abc_metrics:
            add("  %s=%.3f GHz: G(lin)=%.3f dB, G(op)=%.3f dB"
                % (item["label"], item["freq"], item["gain_lin"], item["gain_op"]))
        add("")
        add("【③ 周期数离散化】")
        add("  离散化方式: %s"
            % (st.split_info or {}).get("mode_text", "?"))
        add("  衰减段索引(新, 0开始): %s" % st.section9)
        add("  用户锁定互作用段(离散后, 0开始): %s" % st.interaction_lock_idx)
        add("  全部固定段(衰减 + 互作用锁定): %s" % st.locked9)
        n9_step3 = st.N9_step3 or st.N9
        add("  步骤③ N9 = %s (sum=%d)" % (n9_step3, sum(n9_step3)))
        if st.N9_step3 and st.N9 != st.N9_step3:
            add("  步骤⑥ 当前 N9 = %s (sum=%d)  [已调整]"
                % (st.N9, sum(st.N9)))
        add("  p9 = %s" % ["%.6f" % x for x in st.p9])
        add("  原结构 vs 离散结构: 最大增益差 %.5f dB; %s (针对步骤③ N9)"
            % (st.split_diff_db if st.split_diff_db is not None else float("nan"),
               "一致" if st.split_pass else "不一致"))
        add("")
        add("【④ RVEA 优化】")
        add("  分区数 p=%d → 参考向量/种群=%s, 迭代=%d, 种子=%d, 用时=%.1f s"
            % (p.n_partitions, st.opt_n_ref, p.max_iter, p.seed, st.opt_elapsed))
        if p.unimodal:
            add("  单峰约束: 启用 (RVEA_CORE_UNIMODAL; p 先单调增后单调减, 每次评估前投影)")
        else:
            add("  单峰约束: 关闭 (按原版 RVEA 搜索, 不修复 p)")
        if st.opt_losses and len(set(round(x, 12) for x in st.opt_losses)) > 1:
            loss_text = "逐频点 loss=%s" % ["%.6g" % x for x in st.opt_losses]
        else:
            loss_text = "优化 loss=%.6g" % ((st.opt_losses[0] if st.opt_losses
                                          else (st.opt_loss or 0.0)))
        add("  优化器束压 V_opt=%.3f V (步骤①原始 Ve0=%.3f V), 优化 Pin=%g W, %s"
            % (st.V_opt or 0.0, st.Ve0 or 0.0,
               st.opt_pin or p.Pin_op, loss_text))
        add("  RVEA 空槽补满(保持种群规模): %s"
            % ("启用" if p.fill_population else "关闭(严格一对一)"))
        add("  优化器初始 A/B/C 与扫频器一致: %s"
            % ("是" if st.opt_initial_pass else "否/未核对"))
        add("  推荐 p_opted = %s" % ["%.6f" % x for x in st.opt_best_p])
        if st.opt_best_idx >= 0 and st.opt_pareto_F:
            add("  推荐方案 A/B/C 输出功率 = %s W"
                % ["%.4f" % x for x in st.opt_pareto_F[st.opt_best_idx]])
        add("")
        add("【⑤ 最终结果】")
        add("  最终周期数 N = %s (sum=%d)%s"
            % (st.final_N, sum(st.final_N),
               "  [N 已微调]" if st.N_adjusted else ""))
        add("  最终束压 V = %.3f V%s"
            % (st.final_V, "  [V 已微调]" if st.V_adjusted else ""))
        if ((st.N9_step3 and st.N9 != st.N9_step3)
                or (st.V_opt is not None and st.Ve0 is not None
                    and abs(st.V_opt - st.Ve0) > 1e-9)):
            add("  步骤⑥ 调整: 优化器 N9 %s → %s; 优化器束压 %.3f → %.3f V "
                "(步骤①原始 Ve0=%.3f V)"
                % (st.N9_step3 or st.N9, st.N9, st.Ve0 or 0.0,
                   st.V_opt or 0.0, st.Ve0 or 0.0))
        add("  最终周期长度 p = %s" % ["%.6f" % x for x in st.final_p])
        add("  可调段 p 单峰性 (先单调增后单调减): %s; 峰值段 %s; 单峰约束: %s"
            % ("是" if self._is_p_unimodal(st.final_p) else "否",
               self._peak_text(st.final_p, st.locked9),
               "启用" if p.unimodal else "关闭"))
        add("  衰减段固定 p (新索引): %s" % st.fixed9)
        add("  互作用锁定段 p (离散后索引): %s" % st.interaction_lock_idx)
        add("  全部固定段 p (衰减+互作用锁定): %s" % st.locked9)
        add("  选择依据: %s (alpha=%s)" % (st.final_method, st.final_alpha))
        add("  带内最大饱和功率 Pout_opt_max = %.3f W @ %.3f GHz"
            % (m.get("p_max", float("nan")), m.get("f_max", float("nan"))))
        add("  带内最小饱和功率 Pout_opt_min = %.3f W @ %.3f GHz"
            % (m.get("p_min", float("nan")), m.get("f_min", float("nan"))))
        add("  带内最大饱和增益 G_opt_max = %.3f dB @ %.3f GHz"
            % (m.get("g_max", float("nan")), m.get("f_max", float("nan"))))
        add("  带内最小饱和增益 G_opt_min = %.3f dB @ %.3f GHz"
            % (m.get("g_min", float("nan")), m.get("f_min", float("nan"))))
        add("  平坦度要求 = %.2f dB（带内最大-最小增益）；实际起伏 = %.3f dB；最大相邻跳变 = %.3f dB"
            % (p.flatness_db,
               m.get("ripple_db", float("nan")) if m else float("nan"),
               m.get("max_jump_db", float("nan")) if m else float("nan")))
        add("  带内平坦门限 Gmax - %.2f dB = %.3f dB；带内最小增益 ≥ 该门限: %s"
            % (p.flatness_db,
               (m.get("g_flat", float("nan")) if m else float("nan")),
               "是" if m and m.get("flat_ok") else "否"))
        add("  带内平坦功率门限 Pflat = Pmax × 10^(-%.2f/10) = %.3f W；带内最小功率 ≥ 该值: %s"
            % (p.flatness_db,
               (m.get("p_flat", float("nan")) if m else float("nan")),
               "是" if m and m.get("flat_ok") else "否"))
        add("  Gneed = %.2f dB; 带内最小饱和增益 ≥ Gneed: %s (余量 %.3f dB)"
            % (p.Gneed, "是" if m and m.get("gain_ok") else "否",
               (m.get("g_min", float("nan")) - p.Gneed) if m else float("nan")))
        if m:
            add("  Gneed - 3 dB = %.2f dB; 带内最小饱和增益 ≥ 该规格: %s"
                % (p.Gneed - 3.0,
                   "是" if (m.get("g_min") is not None
                            and m["g_min"] >= p.Gneed - 3.0 - 1e-9) else "否"))
        add("  （物理 3 dB 基准，用于 3 dB 带宽：G_opt_3dB = Gmax - 3 = %.3f dB；"
            "Pout_opt_3dB = Pmax/2 = %.3f W）"
            % (m.get("g_3db", float("nan")) if m else float("nan"),
               m.get("p_3db", float("nan")) if m else float("nan")))
        add("  平坦/光滑/增益校核通过: %s"
            % ("是" if m and m.get("pass") else "否"))
        if st.final_linear_metrics:
            lm = st.final_linear_metrics
            add("  小信号参考 (最终 p 下, Pin_lin=%g W): 带内增益 %.3f~%.3f dB, "
                "起伏 %.3f dB; 注: 最终 p 按工作 Pin 的饱和输出优化, 小信号曲线可能出现凹陷"
                % (p.Pin_lin,
                   lm.get("g_min", float("nan")), lm.get("g_max", float("nan")),
                   lm.get("ripple_db", float("nan"))))
        if st.band3db:
            b = st.band3db
            add("  饱和功率 3dB 带宽 (相对 Pout_opt_max/2): 左=%s, 右=%s, 宽度=%s"
                % (self._fmt_freq(b.get("left")), self._fmt_freq(b.get("right")),
                   self._fmt_freq(b.get("width"))))
            if b.get("left_limited") or b.get("right_limited"):
                add("    注: 表格范围 %.3f~%.3f GHz 内未找到%s侧 3dB 点, "
                    "需要扩展色散表才能给出完整 3dB 带宽"
                    % (self.table.f_min, self.table.f_max,
                       "左" if b.get("left_limited") else "右"))
        add("")
        add("【最终 Pout(freq) 表】 (工作 Pin = %g W; 扫频步长 %.3g GHz; "
            "A~C 内表格频点 + A/B/C)" % (p.Pin_op, p.final_step))
        add("  %10s  %12s  %10s  %12s  %10s  %s"
            % ("Freq(GHz)", "Pout_sat(W)", "G_sat(dB)", "Pout_lin(W)",
               "G_lin(dB)", "备注"))
        table_freqs = self.table.frequencies
        for row in st.final_band:
            is_table = any(abs(row["freq"] - tf) < 1e-9 for tf in table_freqs)
            marks = []
            for lab, fv in (("A", st.A), ("B", st.B), ("C", st.C_final)):
                if abs(row["freq"] - fv) < 1e-9:
                    marks.append(lab)
            if not is_table and not marks:
                continue
            add("  %10.3f  %12.4f  %10.3f  %12.6g  %10.3f  %s"
                % (row["freq"], row["pout_sat"], row["gain_sat"],
                   row["pout_lin"], row["gain_lin"], ",".join(marks)))
        add("  (完整网格请查看导出 CSV; Pout_lin/G_lin 为最终 p 的小信号参考, "
            "验收以饱和列为主)")
        if st.warnings:
            add("")
            add("【警告】")
            for w in st.warnings:
                add("  - " + w)
        lines.append("=" * 72)
        st.summary_lines = lines

    def summary_text(self) -> str:
        if not self.state.summary_lines:
            self._build_summary()
        return "\n".join(self.state.summary_lines)

    # ---------------- 快照 ----------------
    def snapshot(self) -> Dict[str, Any]:
        st = self.state
        bd = st.band_check or {}
        return {
            "stage": st.stage, "done": st.done, "error": st.error,
            "warnings": list(st.warnings),
            "params": {
                "A": st.A, "C_user": st.C_user, "C_final": st.C_final,
                "B": st.B, "Gneed": self.params.Gneed,
                "Pin_lin": self.params.Pin_lin, "Pin_op": self.params.Pin_op,
                "lin_margin": self.params.lin_margin,
                "unimodal": bool(self.params.unimodal),
                "fill_population": bool(self.params.fill_population),
                "step1_edge_weight": float(self.params.step1_edge_weight),
                "seed": int(self.params.seed),
                "N0_total": st.N0_total, "Ve0": st.Ve0, "V_opt": st.V_opt,
            },
            "step1": {
                "Ve0": st.Ve0, "N0_total": st.N0_total,
                "N0_vector": list(st.N0_vector), "p0_vector": list(st.p0_vector),
                "lin_freqs": list(st.lin_freqs), "lin_pout": list(st.lin_pout),
                "lin_gain": list(st.lin_gain),
                "gmax": st.lin_gmax, "fpeak": st.lin_fpeak, "gA": st.lin_gA,
                "ripple": st.lin_ripple, "edge_dev": st.lin_edge_dev,
                "peak_inside": st.lin_peak_inside,
                "target": st.target_lin,
            },
            "step2": {
                "C_replaced": st.C_replaced, "C_recommend": st.C_recommend,
                "band_check": bd, "abc": [dict(x) for x in st.abc_metrics],
            },
            "step3": {
                "N9": list(st.N9), "N9_step3": list(st.N9_step3),
                "p9": list(st.p9),
                "section9": list(st.section9), "fixed9": list(st.fixed9),
                "interaction_lock_idx": list(st.interaction_lock_idx),
                "locked9": list(st.locked9),
                "split_pass": st.split_pass,
                "split_diff_db": st.split_diff_db,
                "split_abc": [dict(x) for x in st.split_abc],
            },
            "step4": {
                "best_p": list(st.opt_best_p),
                "opt_losses": list(st.opt_losses),
                "fill_population": bool(self.params.fill_population),
                "pareto_F": [list(r) for r in st.opt_pareto_F],
                "pareto_pop": [list(r) for r in st.opt_pareto_pop],
                "best_idx": st.opt_best_idx, "elapsed": st.opt_elapsed,
                "n_ref": st.opt_n_ref, "initial_opt": list(st.opt_initial_opt),
                "initial_sweep": list(st.opt_initial_sweep),
                "initial_pass": st.opt_initial_pass,
            },
            "step5": {
                "final_p": list(st.final_p), "final_N": list(st.final_N),
                "final_V": st.final_V, "final_alpha": st.final_alpha,
                "final_method": st.final_method, "final_pass": st.final_pass,
                "raw_metrics": st.raw_metrics,
                "final_metrics": st.final_metrics,
                "final_linear_metrics": st.final_linear_metrics,
                "band3db": st.band3db,
                "final_full": [dict(r) for r in st.final_full],
                "final_band": [dict(r) for r in st.final_band],
                "candidates": [
                    {k: v for k, v in c.items() if k in
                     ("kind", "label", "N", "V", "alpha", "metrics", "p")}
                    for c in st.candidates
                ],
                "N_adjusted": st.N_adjusted, "V_adjusted": st.V_adjusted,
                "p_unimodal": (bool(self._is_p_unimodal(st.final_p))
                               if st.final_p else None),
                "peak_text": (self._peak_text(st.final_p, st.locked9)
                              if st.final_p else ""),
                "p_fixed_indices": list(st.locked9),
                "attenuation_fixed_indices": list(st.fixed9),
                "interaction_lock_indices": list(st.interaction_lock_idx),
                "unimodal_constraint": bool(self.params.unimodal),
            },
            "summary": (self.summary_text()
                        if st.final_metrics is not None and st.stage >= 5 else ""),
        }

    # ---------------- 流程编排 ----------------
    def run_all(self):
        """完整执行 ①→⑤。异常写入 state.error 并重新抛出。"""
        try:
            self.reset_stop()
            self.log("=" * 60)
            self.log("引导优化开始")
            self.log("色散表: %d 点, %.3f~%.3f GHz"
                     % (len(self.table.rows), self.table.f_min, self.table.f_max))
            self.log("物理核心: %s" % os.path.basename(_gain_core.__file__))
            self.log("优化器核心: %s"
                     % os.path.join(OPTIMIZER_DIR, "RVEA_CORE_UNIMODAL.py"))
            self.progress(0, 0, "初始化")
            sw = SweepEngine(self.params.workers)
            sw.start()
            try:
                self.step1_design(sw)
                loops = 0
                while True:
                    self._check_stop()
                    need = self.step2_check_band(sw, allow_recommend=(loops == 0))
                    self._emit_state()
                    if not need or loops >= 2:
                        break
                    loops += 1
                    self.log("重新执行步骤① (使用推荐 C=%.3f GHz)..." % self.state.C_final)
                    self.step1_design(sw, C_override=self.state.C_final)
                self.step3_discretize(sw)
            finally:
                sw.close()
            self._check_stop()
            self.step4_optimize()
            self._check_stop()
            sw2 = SweepEngine(self.params.workers)
            sw2.start()
            try:
                self.step5_finalize(sw2)
            finally:
                sw2.close()
            self.state.done = True
            self.state.stage = 5
            self.progress(5, 100, "完成")
            self.log("引导优化完成")
            self._emit_state()
        except StopRequested:
            self.state.error = "用户停止"
            self.log("用户停止, 当前已完成的阶段结果保留")
            raise
        except Exception as e:
            self.state.error = str(e)
            self.log("错误: %s" % e)
            self.log(traceback.format_exc())
            raise

    def rerun_from_nv(self, N_adj: List[int], V_adj: float):
        """用调整后的 N/V 从 ④ 开始重新优化 + ⑤。"""
        try:
            self.reset_stop()
            st = self.state
            if not st.N9 or not st.p9:
                raise GuidedError("尚未执行步骤③, 无法重新优化")
            N_adj = [int(x) for x in N_adj]
            if any(x <= 0 for x in N_adj):
                raise GuidedError("N 必须为正整数")
            if len(N_adj) != len(st.N9):
                raise GuidedError("N 长度必须为 %d" % len(st.N9))
            self._refresh_locks(len(st.N9))
            N_adj = self._enforce_fixed_n(N_adj)
            self.log("=" * 60)
            self.log("重新优化: N %s → %s, V %.2f → %.2f V (步骤①原始设计 Ve0=%.2f V, N0=%d 保持不变)"
                     % (st.N9, N_adj, st.V_opt, V_adj, st.Ve0, st.N0_total))
            st.N9 = N_adj
            st.V_opt = float(V_adj)
            st.done = False
            st.final_p = []
            st.final_N = []
            st.final_V = None
            st.final_metrics = None
            st.final_linear_metrics = None
            st.band3db = None
            st.candidates = []
            st.raw_metrics = None
            st.final_full = []
            st.final_band = []
            st.summary_lines = []
            st.opt_best_p = []
            st.opt_pareto_F = []
            st.opt_pareto_pop = []
            st.opt_best_idx = -1
            st.opt_initial_opt = []
            st.opt_initial_sweep = []
            st.opt_initial_pass = None
            self.step4_optimize()
            self._check_stop()
            sw = SweepEngine(self.params.workers)
            sw.start()
            try:
                self.step5_finalize(sw)
            finally:
                sw.close()
            st.done = True
            self.progress(5, 100, "完成")
            self._emit_state()
        except StopRequested:
            self.state.error = "用户停止"
            raise
        except Exception as e:
            self.state.error = str(e)
            self.log("错误: %s" % e)
            self.log(traceback.format_exc())
            raise

    def rerun_final_only(self, N_adj: List[int], V_adj: float,
                         p_override: Optional[List[float]] = None):
        """仅用当前最终 p (或给定 p) 和新 N/V 重新扫频/报告, 不重新优化。"""
        try:
            self.reset_stop()
            st = self.state
            if not st.final_p and p_override is None:
                raise GuidedError("尚无最终 p, 请先完成步骤④/⑤")
            N_adj = [int(x) for x in N_adj]
            if any(x <= 0 for x in N_adj):
                raise GuidedError("N 必须为正整数")
            if len(N_adj) != len(st.N9):
                raise GuidedError("N 长度必须为 %d" % len(st.N9))
            self._refresh_locks(len(st.N9))
            N_adj = self._enforce_fixed_n(N_adj)
            p_use = list(p_override if p_override is not None else st.final_p)
            if self.params.unimodal:
                p_use = self._repair_p(p_use)
            self.log("=" * 60)
            self.log("仅重新扫频: N=%s, V=%.2f V (p 保持当前最终值)" % (N_adj, V_adj))
            st.final_N = N_adj
            st.final_V = float(V_adj)
            st.final_p = p_use
            st.N_adjusted = (N_adj != list(st.N9))
            st.V_adjusted = abs(float(V_adj) - float(st.V_opt)) > 1e-9
            sw = SweepEngine(self.params.workers)
            sw.start()
            try:
                # 复用 step5 的候选评估, 但固定 p, 不做平滑搜索
                p_save_auto = self.params.auto_smooth
                self.params.auto_smooth = False
                # 伪造一个通过/不通过的基准: 直接用 step5; 它会因为 auto_smooth False
                # 直接用 raw, 但 raw 会从 opt_best_p 取, 不是 p_use. 因此这里直接调用
                # 一个轻量版本:
                self.params.auto_smooth = p_save_auto
                self._reevaluate_final_with_p(sw, p_use, N_adj, float(V_adj))
            finally:
                sw.close()
            st.done = True
            self.progress(5, 100, "完成")
            self._emit_state()
        except StopRequested:
            self.state.error = "用户停止"
            raise
        except Exception as e:
            self.state.error = str(e)
            self.log("错误: %s" % e)
            self.log(traceback.format_exc())
            raise

    def _reevaluate_final_with_p(self, sw: SweepEngine, p_use, N_use, V_use):
        p = self.params
        st = self.state
        A, B, C = st.A, st.B, st.C_final
        if p.unimodal:
            p_use = self._repair_p(p_use)
        band_grid = self._final_band_grid()
        sat = self._eval_candidate(sw, N_use, p_use, V_use, grid=band_grid,
                                   pin=p.Pin_op)
        raw_m = sat["metrics"]
        st.raw_metrics = raw_m
        st.final_metrics = None
        st.final_linear_metrics = None
        st.final_p = [float(x) for x in p_use]
        st.final_N = [int(x) for x in N_use]
        st.final_V = float(V_use)
        st.final_alpha = None
        st.final_method = "手动 N/V + 当前 p"
        st.final_pass = bool(raw_m["pass"])
        st.candidates = [self._candidate_record(
            "manual", "手动调整 N/V + 当前 p", p_use, N_use, V_use, None, raw_m)]
        full_grid = self._full_grid()
        spec = self.spec(st.section9)
        freqs, pout_sat, e1 = sw.sweep(spec, full_grid, N_use, p_use, V_use,
                                       p.Pin_op, stop_event=self._stop)
        _, pout_lin, e2 = sw.sweep(spec, full_grid, N_use, p_use, V_use,
                                   p.Pin_lin, stop_event=self._stop)
        if e1:
            self._warn("手动重扫(Pin_op)错误: " + e1[0])
        if e2:
            self._warn("手动重扫(Pin_lin)错误: " + e2[0])
        st.final_full = []
        for f, ps, pl in zip(freqs, pout_sat, pout_lin):
            rec = self.table.record_at(f)
            st.final_full.append({
                "freq": float(f), "kc": float(rec[1]), "loss": float(rec[2]),
                "vpc": float(rec[3]),
                "pout_sat": float(ps), "gain_sat": float(db_gain(ps, p.Pin_op)),
                "pout_lin": float(pl), "gain_lin": float(db_gain(pl, p.Pin_lin)),
            })
        st.final_band = [r for r in st.final_full if A - 1e-9 <= r["freq"] <= C + 1e-9]
        bf = [r["freq"] for r in st.final_band]
        st.final_metrics = profile_metrics(bf, [r["pout_sat"] for r in st.final_band],
                                           p.Pin_op, p.flatness_db,
                                           p.smooth_jump_db, p.Gneed)
        st.final_linear_metrics = profile_metrics(
            bf, [r["pout_lin"] for r in st.final_band], p.Pin_lin,
            p.flatness_db, p.smooth_jump_db,
            p.Gneed + p.lin_margin - p.flatness_db)
        st.band3db = self._find_half_power(freqs, pout_sat, st.final_metrics)
        st.final_pass = bool(st.final_metrics["pass"])
        if not st.final_pass:
            self._warn("手动 N/V 扫频未通过带内校核")
        st.summary_lines = []
        self._build_summary()

    # ---------------- 导出 ----------------
    def export_csv(self, path: str):
        st = self.state
        p = self.params
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            w.writerow(["行波管引导优化结果"])
            w.writerow(["生成时间", time.strftime("%Y-%m-%d %H:%M:%S")])
            w.writerow(["A (GHz)", st.A, "C_user (GHz)", st.C_user,
                        "C_final (GHz)", st.C_final, "B (GHz)", st.B])
            w.writerow(["Gneed (dB)", p.Gneed, "lin_margin (dB)", p.lin_margin,
                        "Pin_lin (W)", p.Pin_lin, "Pin_op (W)", p.Pin_op])
            w.writerow(["Ve0 (V)", st.Ve0, "V_opt (V)", st.V_opt,
                        "final V (V)", st.final_V])
            w.writerow(["N0_total", st.N0_total, "N9", ",".join(map(str, st.N9)),
                        "final N", ",".join(map(str, st.final_N))])
            w.writerow(["p9", ",".join("%.6f" % x for x in st.p9),
                        "final p", ",".join("%.6f" % x for x in st.final_p)])
            w.writerow(["I", p.I, "w", p.w, "t", p.t, "Fn_K", p.Fn_K,
                        "loss_attu", p.loss_attu,
                        "section_idx", ",".join(map(str, p.section_seg_idx)),
                        "vpc_coeff", p.vpc_coeff, "kc_coeff", p.kc_coeff,
                        "precision", p.precision])
            w.writerow(["final_pass", st.final_pass, "method", st.final_method,
                        "alpha", st.final_alpha])
            w.writerow(["p_unimodal", self._is_p_unimodal(st.final_p),
                        "peak_segments", self._peak_text(st.final_p, st.locked9),
                        "p_fixed_indices", ",".join(map(str, st.locked9)),
                        "attenuation_fixed_indices", ",".join(map(str, st.fixed9)),
                        "interaction_lock_indices", ",".join(map(str, st.interaction_lock_idx)),
                        "locked9", ",".join(map(str, st.locked9)),
                        "unimodal_constraint", p.unimodal,
                        "fill_population", p.fill_population,
                        "opt_losses", ",".join("%.8g" % x for x in st.opt_losses)])
            if st.final_metrics:
                w.writerow(["band metrics (Pin_op)", ""])
                for k in ("g_min", "g_max", "f_min", "f_max", "ripple_db",
                          "max_jump_db", "p_min", "p_max", "p_3db", "g_3db",
                          "g_flat", "p_flat", "flatness_db", "pass"):
                    w.writerow([k, st.final_metrics.get(k)])
            if st.band3db:
                w.writerow(["3dB band", ""])
                for k, v in st.band3db.items():
                    w.writerow([k, v])
            w.writerow([])
            w.writerow(["freq(GHz)", "Kc(ohm)", "Loss_perunit", "Vpc",
                        "Pout_sat(W)", "Gain_sat(dB)", "Pout_lin(W)", "Gain_lin(dB)"])
            for row in st.final_full:
                w.writerow(["%.6f" % row["freq"], "%.8g" % row["kc"],
                            "%.8g" % row["loss"], "%.8g" % row["vpc"],
                            "%.6f" % row["pout_sat"], "%.4f" % row["gain_sat"],
                            "%.8g" % row["pout_lin"], "%.4f" % row["gain_lin"]])
            w.writerow([])
            w.writerow(["最终报告"])
            for line in st.summary_lines or self.summary_text().splitlines():
                w.writerow([line])

    def export_config(self, path: str):
        st = self.state
        data = {
            "params": self.params.to_dict(),
            "table": self.table.to_records(),
            "table_columns": ["Kc", "Loss_perunit", "Freq", "Vpc"],
            "state": {
                "A": st.A, "C_user": st.C_user, "C_final": st.C_final,
                "B": st.B, "C_replaced": st.C_replaced,
                "Ve0": st.Ve0, "V_opt": st.V_opt,
                "N0_vector": st.N0_vector,
                "N0_total": st.N0_total, "p0_vector": st.p0_vector,
                "N9": st.N9, "N9_step3": st.N9_step3,
                "p9": st.p9, "section9": st.section9, "fixed9": st.fixed9,
                "interaction_lock_idx": st.interaction_lock_idx,
                "locked9": st.locked9,
                "opt_best_p": st.opt_best_p,
                "opt_losses": st.opt_losses,
                "fill_population": bool(self.params.fill_population),
                "opt_best_idx": st.opt_best_idx,
                "opt_pareto_F": st.opt_pareto_F,
                "opt_pareto_pop": st.opt_pareto_pop,
                "final_p": st.final_p, "final_N": st.final_N,
                "final_V": st.final_V, "final_alpha": st.final_alpha,
                "final_method": st.final_method, "final_pass": st.final_pass,
                "p_unimodal": self._is_p_unimodal(st.final_p),
                "p_peak_segments": self._peak_text(st.final_p, st.locked9),
                "p_fixed_indices": list(st.locked9),
                "attenuation_fixed_indices": list(st.fixed9),
                "interaction_lock_indices": list(st.interaction_lock_idx),
                "unimodal_constraint": self.params.unimodal,
                "band3db": st.band3db,
                "final_metrics": st.final_metrics,
                "warnings": st.warnings,
            },
            "summary": self.summary_text(),
        }
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False, default=str)


# --------------------------------------------------------------------------
# 主 GUI 配置 -> GuideParams 的辅助
# --------------------------------------------------------------------------
def params_from_main_fixed(fixed: Dict[str, Any], precision: str,
                           A: float, C: float, Gneed: float,
                           Pin_lin: float, Pin_op: float) -> GuideParams:
    """把主 GUI 配置的 fixed 字段转换为 GuideParams (未提供的用默认)。"""
    def parse_ints(s):
        return [int(float(x)) for x in str(s).split(",") if str(x).strip()]

    def parse_floats(s):
        return [float(x) for x in str(s).split(",") if str(x).strip()]

    p = GuideParams()
    p.I = float(fixed.get("i", p.I))
    p.V_init = float(fixed.get("v", p.V_init))
    p.p_init = parse_floats(fixed.get("p_sws", "0.5")) or [0.5]
    p.N_init = parse_ints(fixed.get("n_unit", "50")) or [50]
    p.w = float(fixed.get("w", p.w))
    p.t = float(fixed.get("t", p.t))
    p.Fn_K = float(fixed.get("Fn_K", p.Fn_K))
    p.loss_attu = float(fixed.get("loss_attu", p.loss_attu))
    p.section_seg_idx = parse_ints(fixed.get("section_seg_idx", "0")) or [0]
    p.vpc_coeff = float(fixed.get("vpc_coeff", p.vpc_coeff))
    p.kc_coeff = float(fixed.get("kc_coeff", p.kc_coeff))
    p.precision = precision if precision in PRECISION_LIST else p.precision
    p.A, p.C, p.Gneed = float(A), float(C), float(Gneed)
    p.Pin_lin, p.Pin_op = float(Pin_lin), float(Pin_op)
    return p.normalize()


__all__ = [
    "DispersionTable", "GuideParams", "PhysicsSpec", "GuidedEngine",
    "GuidedError", "StopRequested", "SweepEngine", "evaluate_point",
    "profile_metrics", "scale_n_vector", "discretize_to_chunks",
    "params_from_main_fixed", "read_text_auto", "v_sync", "vpc_calc",
    "PRECISION_LIST",
]
