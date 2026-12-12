# -*- coding: utf-8 -*-
"""
周期永磁聚焦系统 (PPM) — 倒T型极靴 轴线磁场计算 GUI
物理内核: 自洽积分方程法 (IEM)
  - 所有场核公式均为解析精确式(见各函数docstring), 无经验退磁因子
  - 软磁极靴与永磁环统一求解: M = Mr + chi*H, H 由全部束缚电流(Biot-Savart)给出
  - 每个材料单元解 (Mz, Mr) 两个磁化分量(轴向+径向)
  - 磁环: 线性回复模型 M = Br/mu0 + (mu_rec-1)*H (自退磁严格包含)
  - 极靴饱和: Picard迭代, |B| 封顶于 Bs
  - 剖分误差随网格加密收敛; 启动时自动公式自检
依赖: numpy, PyQt5, matplotlib (无需 scipy)
"""

import sys
import time
import numpy as np
import matplotlib
matplotlib.use('Qt5Agg')
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle, Patch
from matplotlib.colors import Normalize
from matplotlib import rcParams

from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QGridLayout, QLabel, QDoubleSpinBox, QSpinBox, QPushButton,
    QGroupBox, QStatusBar, QFileDialog, QScrollArea
)
from PyQt5.QtCore import Qt

rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
rcParams['axes.unicode_minus'] = False

try:
    CM = matplotlib.colormaps['RdYlBu_r']
except Exception:
    CM = matplotlib.cm.get_cmap('RdYlBu_r')

MU0 = 4 * np.pi * 1e-7

# 剖分参数 (加密可提高精度, 代价是计算时间)
NZ_MAG, NZ_BODY, NR_BODY = 4, 4, 2     # 磁环z层数 / 极靴主体 z×r
NZ_FOOT, NR_FOOT, N_SUB = 3, 2, 3      # 极脚 z×r / 面电流环离散数
FULL_CELLS, WIN_MAGS, PICARD = 230, 12, 40  # 全求解单元上限 / 窗口磁环数 / 饱和迭代上限

# ======================== 精确解析核 ========================

def _ellip_ke(k):
    """完全椭圆积分 K(k), E(k), AGM 算法(精确, 向量化).
    自检: k=sqrt(0.5): K=1.8540746773013719, E=1.3506438810476756
          k=0.5:       K=1.6857503548125961, E=1.4674622093394272"""
    k = np.clip(np.abs(np.asarray(k, float)), 0.0, 1.0 - 1e-14)
    a = np.ones_like(k)
    b = np.sqrt(1.0 - k * k)
    c = k.copy()
    w = 0.5
    S = w * c * c                       # Σ 2^(n-1) c_n²,  c_0=k
    for _ in range(12):
        a, b, c = 0.5 * (a + b), np.sqrt(a * b), 0.5 * (a - b)
        w *= 2.0
        S += w * c * c
    K = np.pi / (2.0 * a)
    E = K * (1.0 - S)
    return K, E

def loop_field(rho, z, a, I):
    """圆电流环的精确磁场 (Br, Bz) [T]. 半径 a [m], 电流 I [A] (I>0 为 +φ 方向),
    环心在 z=0, 场点柱坐标 (rho, z). Jackson 标准结果:
      Bρ = μ0I/2π · z/(ρ√Q) · [ (a²+ρ²+z²)/D·E(k) − K(k) ]
      Bz = μ0I/2π · 1/√Q  · [ K(k) + (a²−ρ²−z²)/D·E(k) ]
      Q=(a+ρ)²+z², D=(a−ρ)²+z², k²=4aρ/Q
    ρ→0 极限还原 Bz=μ0Ia²/(2(a²+z²)^{3/2}) (自检验证)."""
    rho = np.asarray(rho, float)
    z = np.asarray(z, float)
    Br = np.zeros(rho.shape)
    Bz = np.zeros(rho.shape)
    on = rho < 1e-10
    if np.any(on):
        d2 = a * a + z[on] * z[on]
        Bz[on] = MU0 * I * a * a / (2.0 * np.power(d2, 1.5))
    off = ~on
    if np.any(off):
        r = rho[off]; zz = z[off]
        r2 = r * r; z2 = zz * zz; a2 = a * a
        Q = (a + r) ** 2 + z2
        D = (a - r) ** 2 + z2
        k = np.sqrt(4.0 * a * r / Q)
        K, E = _ellip_ke(k)
        C = MU0 * I / (2.0 * np.pi * np.sqrt(Q))
        Br[off] = C * (zz / r) * ((a2 + r2 + z2) / D * E - K)
        Bz[off] = C * (K + (a2 - r2 - z2) / D * E)
    return Br, Bz

def ring_Bz_axis(z, zc, L, r1, r2, M):
    """轴向均匀磁化圆环(内r1外r2, 长L, 中心zc)的轴线 Bz — 解析精确.
    = 两个等效螺线管之差: Bz=(μ0M/2)[f(z1,r2)−f(z1,r1)−f(z2,r2)+f(z2,r1)],
      f(ζ,R)=ζ/√(ζ²+R²), z1=z−zc+L/2(下端), z2=z−zc−L/2(上端)."""
    z1 = z - zc + L / 2.0
    z2 = z - zc - L / 2.0
    def f(zz, R):
        return zz / np.sqrt(zz * zz + R * R)
    return (MU0 * M / 2.0) * (
        f(z1, r2) - f(z1, r1) - f(z2, r2) + f(z2, r1))

def radcell_Bz_axis(z, z1, z2, r1, r2, Mr):
    """径向均匀磁化单元(r1..r2, z1..z2, 磁化 Mr·r̂)的轴线 Bz — 解析精确.
    束缚面电流: 底面(z1) K=+Mr·φ̂, 顶面(z2) K=−Mr·φ̂, 轴线场为环电流积分:
      Bz = (μ0·Mr/2)[G(z−z1) − G(z−z2)],  G(ζ)=∫r1..r2 r²/(r²+ζ²)^{3/2}dr
                            = [ln(r+√(r²+ζ²)) − r/√(r²+ζ²)] |r1..r2  (精确原函数)"""
    def F(r, zz):
        s = np.sqrt(r * r + zz * zz)
        return np.log(r + s) - r / s
    def Gint(zz):
        return F(r2, zz) - F(r1, zz)
    return (MU0 * Mr / 2.0) * (Gint(z - z1) - Gint(z - z2))

def ppm_field_no_pole(z, n_mag, period, mag_len, ri_m, ro_m, Br):
    """理想冻结磁矩叠加 (μr=1, 无自退磁, 无极靴) — 每一项均为解析精确式.
    仅作对照基线; 自洽结果见 solve_system(include_poles=False)."""
    M = Br / MU0
    sp = period / 2.0
    Bz = np.zeros_like(z)
    for i in range(n_mag):
        Bz += ring_Bz_axis(z, i * sp, mag_len, ri_m, ro_m, ((-1) ** i) * M)
    return Bz

# ======================== 自洽积分方程求解器 (IEM) ========================

def _cell_loops(c, comp, n_sub):
    """把单元的单位磁化(1 A/m)化为精确等效电流环 (半径, 环z位置, 电流).
    Mz: 束缚电流在内/外柱面上, K=±Mz·φ̂  → 环电流 I=±Mz·Δz
    Mr: 束缚电流在上/下端面上, K=∓Mr·φ̂  → 环电流 I=±Mr·Δr
    (J_b=∇×M=0 对均匀M成立; 连续剖分极限下精确)"""
    z1, z2, r1, r2 = c['z1'], c['z2'], c['r1'], c['r2']
    loops = []
    if comp == 'z':
        dz = (z2 - z1) / n_sub
        for r, sgn in ((r2, +1.0), (r1, -1.0)):
            for s in range(n_sub):
                loops.append((r, z1 + (s + 0.5) * dz, sgn * dz))
    else:
        dr = (r2 - r1) / n_sub
        for zf, sgn in ((z1, +1.0), (z2, -1.0)):
            for s in range(n_sub):
                loops.append((r1 + (s + 0.5) * dr, zf, sgn * dr))
    return loops

def _make_magnet_cells(i0, i1, p, nz):
    """磁环单元 (线性回复模型: Mr=±Br/μ0, χ=μrec−1)"""
    cells = []
    sp = p['period'] / 2.0
    L, ri, ro = p['mag_len'], p['ri_m'], p['ro_m']
    Mr = p['Br'] / MU0
    for i in range(i0, i1):
        sgn = 1.0 if i % 2 == 0 else -1.0     # 轴向相对充磁: 相邻反平行
        zc = i * sp
        for s in range(nz):
            z1 = zc - L / 2 + s * L / nz
            cells.append(dict(kind='mag', z1=z1, z2=z1 + L / nz,
                              r1=ri, r2=ro, mr=sgn * Mr,
                              chi=p['mu_rec'] - 1.0))
    return cells

def _make_pole_cells(i0, i1, p):
    """极靴单元: 主体(ri..ro, 厚tb) + 极脚(rt..ri, 厚tf), 径向不相交=T形"""
    cells = []
    sp = p['period'] / 2.0
    tb, tf, rt = p['t_body'], p['t_foot'], p['r_tip']
    ri, ro = p['ri_m'], p['ro_m']
    nrf = NR_FOOT if (ri - rt) > 0.3e-3 else 1
    chi = p['mu_r'] - 1.0
    for i in range(i0, i1):
        zp = (i + 0.5) * sp
        for s in range(NZ_BODY):
            z1 = zp - tb / 2 + s * tb / NZ_BODY
            for q in range(NR_BODY):
                r1 = ri + q * (ro - ri) / NR_BODY
                cells.append(dict(kind='pole', z1=z1, z2=z1 + tb / NZ_BODY,
                                  r1=r1, r2=r1 + (ro - ri) / NR_BODY,
                                  mr=0.0, chi=chi))
        for s in range(NZ_FOOT):
            z1 = zp - tf / 2 + s * tf / NZ_FOOT
            for q in range(nrf):
                r1 = rt + q * (ri - rt) / nrf
                cells.append(dict(kind='pole', z1=z1, z2=z1 + tf / NZ_FOOT,
                                  r1=r1, r2=r1 + (ri - rt) / nrf,
                                  mr=0.0, chi=chi))
    return cells

def _build_G(cells, n_sub):
    """几何作用量矩阵: G[c_t, c_s, comp_t, comp_s] = 单位磁化源单元s在场点
    (单元s外的单元i中心)产生的 H = B/μ0. 全部由精确电流环公式叠加."""
    U = len(cells)
    rc = np.array([0.5 * (c['r1'] + c['r2']) for c in cells])
    zc = np.array([0.5 * (c['z1'] + c['z2']) for c in cells])
    Gzz = np.zeros((U, U)); Gzr = np.zeros((U, U))
    Grz = np.zeros((U, U)); Grr = np.zeros((U, U))
    for j, c in enumerate(cells):
        for (a, zl, cur) in _cell_loops(c, 'z', n_sub):
            Br, Bz = loop_field(rc, zc - zl, a, cur)
            Gzz[:, j] += Bz / MU0
            Grz[:, j] += Br / MU0
        for (a, zl, cur) in _cell_loops(c, 'r', n_sub):
            Br, Bz = loop_field(rc, zc - zl, a, cur)
            Gzr[:, j] += Bz / MU0
            Grr[:, j] += Br / MU0
    return Gzz, Gzr, Grz, Grr

def _remanent_S(cells, out_mags, n_sub):
    """窗口外磁环的剩磁场 H (在窗口单元中心处), 用精确电流环公式."""
    U = len(cells)
    rc = np.array([0.5 * (c['r1'] + c['r2']) for c in cells])
    zc = np.array([0.5 * (c['z1'] + c['z2']) for c in cells])
    Sz = np.zeros(U); Sr = np.zeros(U)
    for (zcm, L, ri, ro, M) in out_mags:
        dz = L / n_sub
        for r, sgn in ((ro, +1.0), (ri, -1.0)):
            for s in range(n_sub):
                zl = zcm - L / 2 + (s + 0.5) * dz
                Br, Bz = loop_field(rc, zc - zl, r, sgn * M * dz)
                Sz += Bz / MU0
                Sr += Br / MU0
    return Sz, Sr

def _tile_cells(cells, zref, p):
    """把解出的参考周期 (长度 Lp) 平铺到全系统, 只保留真实存在的
    磁环/极靴位置 (剔除入口/出口侧的虚像). 无限周期结构的解严格满足
    M(z+Lp)=M(z), 故窗口中部周期即代表体内行为."""
    sp = p['period'] / 2.0
    Lp = p['period']
    n = p['n_mag']
    ref = [c for c in cells
           if zref - 1e-9 <= 0.5 * (c['z1'] + c['z2']) < zref + Lp - 1e-9]
    out = []
    kmin = int(np.floor((-2.0 * sp - zref) / Lp)) - 1
    kmax = int(np.ceil((n * sp + 2.0 * sp - zref) / Lp)) + 1
    for k in range(kmin, kmax + 1):
        sh = k * Lp
        for c in ref:
            d = dict(c)
            d['z1'] = c['z1'] + sh
            d['z2'] = c['z2'] + sh
            zcc = 0.5 * (d['z1'] + d['z2'])
            if d['kind'] == 'mag':
                ii = int(round(zcc / sp))
                if abs(zcc - ii * sp) > 1e-6 * sp or not (0 <= ii <= n - 1):
                    continue
            else:
                ii = int(round(zcc / sp - 0.5))
                if abs(zcc - (ii + 0.5) * sp) > 1e-6 * sp or not (-1 <= ii <= n - 1):
                    continue
            out.append(d)
    return out

def solve_system(p, include_poles=True):
    """自洽求解材料内磁化分布, 返回 (输出单元列表, 求解信息).
    方程(每个单元两个分量, 精确离散化的轴对称静磁积分方程):
        M_i = Mr_i + chi_i * H_i,   H_i = Σ_j B(M_j)(r_i)/mu0 − M_i + S_i
    其中 B(M_j) 为单元 j 束缚电流(精确电流环)的 Biot-Savart 场, S_i 为
    窗口外磁环剩磁场. 饱和: 极靴单元 |B|>Bs 时按 mu_eff=Bs/(mu0|H|) 折减
    (Picard 迭代至收敛). 退磁场由几何自动给出, 无任何经验公式."""
    n = p['n_mag']
    sp = p['period'] / 2.0
    n_cell_full = n * NZ_MAG + (n + 1) * (NZ_BODY * NR_BODY + NZ_FOOT * NR_FOOT)
    windowed = (not include_poles) and (n * NZ_MAG > FULL_CELLS) or \
               (include_poles and n_cell_full > FULL_CELLS)
    out_mags = []
    zref = 0.0
    if not windowed:
        mags = _make_magnet_cells(0, n, p, NZ_MAG)
        poles = _make_pole_cells(-1, n, p) if include_poles else []
    else:
        Wm = WIN_MAGS if WIN_MAGS % 2 == 0 else WIN_MAGS - 1
        Wm = min(Wm, n)
        i0 = max(0, (n - Wm) // 2)
        i1 = i0 + Wm
        mags = _make_magnet_cells(i0, i1, p, NZ_MAG)
        poles = _make_pole_cells(i0 - 1, i1, p) if include_poles else []
        out_mags = [(i * sp, p['mag_len'], p['ri_m'], p['ro_m'],
                     (1.0 if i % 2 == 0 else -1.0) * p['Br'] / MU0)
                    for i in range(n) if not (i0 <= i < i1)]
        zref = (i0 + Wm // 2 - 1) * sp      # 参考周期起点(磁环格点上)

    cells = mags + poles
    U = len(cells)
    Gzz, Gzr, Grz, Grr = _build_G(cells, N_SUB)
    G2 = np.zeros((2 * U, 2 * U))
    G2[0::2, 0::2] = Gzz; G2[0::2, 1::2] = Gzr
    G2[1::2, 0::2] = Grz; G2[1::2, 1::2] = Grr
    mr2 = np.zeros(2 * U)
    mr2[0::2] = [c['mr'] for c in cells]
    S2 = np.zeros(2 * U)
    if out_mags:
        Sz, Sr = _remanent_S(cells, out_mags, N_SUB)
        S2[0::2] = Sz; S2[1::2] = Sr

    chi = np.array([c['chi'] for c in cells], float)
    is_pole = np.array([c['kind'] == 'pole' for c in cells])
    Bs = p['Bsat']
    m = None; Bmag = np.zeros(U); it = 0
    for it in range(PICARD):
        X = np.repeat(chi, 2)
        A = np.eye(2 * U) + np.diag(X) - X[:, None] * G2
        b = mr2 + X * S2
        m = np.linalg.solve(A, b)
        H2 = G2.dot(m) + S2 - m
        Hz, Hr = H2[0::2], H2[1::2]
        Bmag = MU0 * np.hypot(Hz + m[0::2], Hr + m[1::2])
        Hmag = np.hypot(Hz, Hr)
        chi_t = chi.copy()
        sat = is_pole & (Bmag > Bs)
        if np.any(sat):
            mur_eff = Bs / (MU0 * np.maximum(Hmag, 1e-9)) - 1.0
            chi_t[sat] = np.minimum(chi[sat], np.maximum(mur_eff[sat], 0.0))
            chi_t = 0.5 * chi + 0.5 * chi_t          # 阻尼
        d = float(np.max(np.abs(chi_t - chi)))
        chi = chi_t
        if d < 1e-4:
            break

    for i, c in enumerate(cells):
        c['Mz'] = float(m[2 * i])
        c['Mr'] = float(m[2 * i + 1])
        c['Bmag'] = float(Bmag[i])

    pole_B = Bmag[is_pole] if np.any(is_pole) else np.array([0.0])
    info = dict(mode='窗口周期近似' if windowed else '全结构精确',
                unknowns=2 * U, iters=it + 1,
                max_pole_B=float(np.max(pole_B)),
                n_sat=int(np.sum(is_pole & (Bmag > Bs))),
                n_pole=int(np.sum(is_pole)))
    out = _tile_cells(cells, zref, p) if windowed else cells
    return out, info

def field_on_axis(z, cells):
    """轴线 Bz: 每个单元的 (Mz,Mr) 用解析精确式叠加(给定单元磁化为精确)."""
    Bz = np.zeros_like(z)
    for c in cells:
        Mz = c.get('Mz', 0.0)
        Mr = c.get('Mr', 0.0)
        if Mz != 0.0:
            Bz += ring_Bz_axis(z, 0.5 * (c['z1'] + c['z2']),
                               c['z2'] - c['z1'], c['r1'], c['r2'], Mz)
        if Mr != 0.0:
            Bz += radcell_Bz_axis(z, c['z1'], c['z2'], c['r1'], c['r2'], Mr)
    return Bz

def validate_params(p):
    sp = p['period'] / 2.0
    if p['r_tip'] >= p['ri_m']:
        raise ValueError("极脚尖端半径必须小于磁环内半径 (r_tip < ri_m)")
    gap = sp - p['mag_len']
    if gap <= 0:
        raise ValueError("磁路周期/2 必须大于磁环长度 (磁环不能重叠)")
    if max(p['t_body'], p['t_foot']) > gap:
        raise ValueError(f"极靴厚度超过磁环间隙 ({gap*1e3:.2f}mm), 结构重叠")
    if p['mu_rec'] < 1.0:
        raise ValueError("回复磁导率 μrec ≥ 1")

# ======================== 物理内核自检 ========================

def self_test():
    """启动自检: 精确公式之间互相独立对拍, 任何不一致即抛错."""
    # 1) 椭圆积分 (AGM) 对拍已知值
    K, E = _ellip_ke(np.sqrt(0.5))
    assert abs(K - 1.8540746773013719) < 1e-9, "K(k) 公式错误"
    assert abs(E - 1.3506438810476756) < 1e-9, "E(k) 公式错误"
    K, E = _ellip_ke(0.5)
    assert abs(K - 1.6857503548125961) < 1e-9
    assert abs(E - 1.4674622093394272) < 1e-9
    # 2) 电流环: 离轴公式 ρ→0 连续性 + z 镜像对称 Bρ(−z)=−Bρ(z)
    a, I = 0.01, 100.0
    z = 0.003
    _, Bz = loop_field(np.array([1e-9]), np.array([z]), a, I)
    ref = MU0 * I * a * a / (2 * (a * a + z * z) ** 1.5)
    assert abs(Bz[0] - ref) / abs(ref) < 1e-6, "环公式轴线极限不符"
    Br1, Bz1 = loop_field(np.array([0.005]), np.array([0.003]), a, I)
    Br2, Bz2 = loop_field(np.array([0.005]), np.array([-0.003]), a, I)
    assert abs(Bz1[0] - Bz2[0]) < 1e-15 and abs(Br1[0] + Br2[0]) < 1e-15, "环公式对称性错误"
    # 3) Mz 单元: 电流环求和(n=200) vs 解析环公式
    c = dict(z1=0.001, z2=0.004, r1=0.003, r2=0.006)
    zz = np.linspace(-0.02, 0.02, 101)
    M = 8e5
    Bs_ = np.zeros_like(zz)
    for (aa, zl, cur) in _cell_loops(c, 'z', 200):
        _, Bz = loop_field(np.zeros_like(zz), zz - zl, aa, M * cur)
        Bs_ += Bz
    Bex = ring_Bz_axis(zz, 0.0025, 0.003, 0.003, 0.006, M)
    err = np.max(np.abs(Bs_ - Bex)) / np.max(np.abs(Bex))
    assert err < 2e-3, f"Mz 束缚电流模型与解析式不符 ({err:.2e})"
    # 4) Mr 单元: 电流环求和 vs 解析闭式
    Bs_ = np.zeros_like(zz)
    for (aa, zl, cur) in _cell_loops(c, 'r', 200):
        _, Bz = loop_field(np.zeros_like(zz), zz - zl, aa, M * cur)
        Bs_ += Bz
    Bex = radcell_Bz_axis(zz, 0.001, 0.004, 0.003, 0.006, M)
    err = np.max(np.abs(Bs_ - Bex)) / np.max(np.abs(Bex))
    assert err < 5e-3, f"Mr 束缚电流模型与解析式不符 ({err:.2e})"
    return True

# ======================== 参数说明 ========================

PARAM_INFO = {
    'n_mag'  : ('磁环数量',     '沿轴向周期排列的永磁环总数(轴向相对充磁, 相邻反平行)'),
    'period' : ('磁路周期 Lp',  '相邻同极性磁环中心距 = 2×磁环中心间距'),
    'mag_len': ('磁环长度',     '单个磁环的轴向厚度'),
    'ri_m'   : ('磁环内半径',   '磁环内孔半径，极靴主体内径与其齐平'),
    'ro_m'   : ('磁环外半径',   '磁环外半径，极靴主体外径与其齐平'),
    'Br'     : ('剩磁 Br',      '永磁体剩磁 (钕铁硼约 1.2~1.4 T)'),
    't_body' : ('极靴主体厚度', '极靴宽体的轴向厚度，位于磁环间隙中'),
    't_foot' : ('极脚厚度',     '极靴小脚(极颈)的轴向厚度'),
    'r_tip'  : ('极脚尖端半径', '极脚最靠近轴线的半径，即极靴内孔半径'),
    'mu_r'   : ('极靴磁导率 μr','软磁材料初始相对磁导率(线性段), 纯铁≈2000'),
    'mu_rec' : ('回复磁导率 μrec','磁环材料回复磁导率, NdFeB≈1.02~1.08, 自退磁由它决定'),
    'Bsat'   : ('极靴饱和磁密 Bs','|B|超过此值后 μr 自动折减 (纯铁≈1.6~2.1 T)'),
}

class ParamSpin(QDoubleSpinBox):
    def __init__(self, v, mn=0.001, mx=999999, dec=3, suffix='', step=0.1):
        super().__init__()
        self.setRange(mn, mx); self.setDecimals(dec)
        self.setValue(v); self.setSuffix(suffix)
        self.setSingleStep(step); self.setAlignment(Qt.AlignCenter)

# ======================== 结构图 (真实mm尺寸, 等比缩放) ========================

class SketchCanvas(FigureCanvas):
    """用真实参数(mm)绘制 r-z 截面, 1.5个周期, 等比例"""
    def __init__(self, parent=None, get_params=None):
        self.fig = Figure(figsize=(4.6, 3.6), dpi=90)
        super().__init__(self.fig)
        self.setParent(parent)
        self._get_params = get_params
        self._highlight = None

    def redraw(self):
        if self._get_params is None:
            return
        try:
            p = self._get_params()
        except AttributeError:
            return
        key = self._highlight
        ax = self.fig.clear()
        ax = self.fig.add_subplot(111)

        L, ri, ro = p['mag_len'], p['ri_m'], p['ro_m']
        tb, tf, rt = p['t_body'], p['t_foot'], p['r_tip']
        gap = max(p['period'] / 2 - L, 0.2)

        hi_mag  = key in ('mag_len', 'ri_m', 'ro_m', 'Br', 'period', 'n_mag', 'mu_rec')
        hi_body = key in ('t_body', 'mu_r')
        hi_foot = key in ('t_foot', 'r_tip')

        z1 = 0.0
        zp = L / 2 + gap / 2
        z2 = L + gap

        chan_h = max(rt * 0.5, 0.6)
        ax.add_patch(Rectangle((z1 - L * 0.7, rt), (z2 - z1) + L * 1.4, chan_h,
                               facecolor='#FFF3B0', edgecolor='none'))
        ax.axhline(0, color='#B8860B', lw=1.5, ls='--')

        for zc, c, tag in [(z1, '#FF6B6B', 'N'), (z2, '#4ECDC4', 'S')]:
            ax.add_patch(Rectangle((zc - L / 2, ri), L, ro - ri,
                facecolor='gold' if hi_mag else c,
                alpha=1.0 if hi_mag else 0.8, edgecolor='k', lw=1.2))
            ax.text(zc, (ri + ro) / 2, f'磁环{tag}', ha='center', va='center',
                    fontsize=9, fontweight='bold')

        ax.add_patch(Rectangle((zp - tb / 2, ri), tb, ro - ri,
            facecolor='#7FE57F' if hi_body else '#9E9E9E',
            alpha=1.0 if hi_body else 0.95, edgecolor='k', lw=1.2))
        ax.add_patch(Rectangle((zp - tf / 2, rt), tf, ri - rt,
            facecolor='#7FE57F' if hi_foot else '#D6D6D6',
            alpha=1.0 if hi_foot else 0.95, edgecolor='k', lw=1.2))

        ann = dict(fontsize=8.5, color='#0050C8', fontweight='bold')
        def dim_z(x1, x2, y, txt):
            ax.annotate('', xy=(x2, y), xytext=(x1, y),
                        arrowprops=dict(arrowstyle='<->', color='#0050C8', lw=1.2))
            ax.text((x1 + x2) / 2, y, txt, ha='center', va='bottom', **ann)
        def dim_r(x, y1, y2, txt, side=1):
            ax.annotate('', xy=(x, y2), xytext=(x, y1),
                        arrowprops=dict(arrowstyle='<->', color='#0050C8', lw=1.2))
            ax.text(x + side * 0.4, (y1 + y2) / 2, txt,
                    ha='left' if side > 0 else 'right', va='center', **ann)

        pad = ro * 0.06 + 0.4
        if key == 'mag_len':
            dim_z(z2 - L / 2, z2 + L / 2, ro + pad, f'L={L:.1f}mm')
        if key == 't_body':
            dim_z(zp - tb / 2, zp + tb / 2, ro + pad, f'tb={tb:.1f}mm')
        if key == 't_foot':
            dim_z(zp - tf / 2, zp + tf / 2, ri + pad * 0.5, f'tf={tf:.1f}mm')
        if key == 'period':
            dim_z(z1, z2, ro + pad, f'Lp={p["period"]:.1f}mm')
        if key == 'ri_m':
            dim_r(z2 + L / 2 + 0.3, 0, ri, f'ri={ri:.1f}')
        if key == 'ro_m':
            dim_r(z2 + L / 2 + 0.3, 0, ro, f'ro={ro:.1f}')
        if key == 'r_tip':
            dim_r(zp + tf / 2 + 0.3, 0, rt, f'rt={rt:.1f}')

        ax.annotate('极靴主体', xy=(zp, ro * 0.97),
                    xytext=(zp + gap * 0.8 + L * 0.5, ro + pad * 1.4),
                    fontsize=9, fontweight='bold', color='#333',
                    arrowprops=dict(arrowstyle='->', color='#333', lw=1))
        ax.annotate('极脚', xy=(zp, (rt + ri) / 2),
                    xytext=(zp + gap * 0.8 + L * 0.7, rt + (ri - rt) * 0.2),
                    fontsize=9, fontweight='bold', color='#333',
                    arrowprops=dict(arrowstyle='->', color='#333', lw=1))
        ax.text(z1 - L * 0.55, rt + chan_h * 0.5, '电子注', fontsize=8.5,
                color='#8B6508', ha='center')

        xmax = z2 + L / 2 + (pad * 2.5 if key in ('ri_m', 'ro_m') else pad * 0.8)
        ax.set_xlim(z1 - L * 0.75, xmax)
        ax.set_ylim(min(0, -0.3), max(ro, ri + pad * 2) * 1.12)
        ax.set_aspect('equal')
        ax.axis('off')
        ax.set_title('结构示意 (真实比例, 单位mm)', fontsize=10)
        self.fig.tight_layout()
        self.draw_idle()

# ======================== 主窗口 ========================

class PPMGUI(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("PPM 周期永磁聚焦系统 — 倒T型极靴 (自洽积分方程求解)")
        self.resize(1500, 880)
        self._data = None
        self._cells = None
        self._info = None
        self._build_ui()
        self.statusBar().showMessage("物理内核自检通过: 解析公式与数值核对拍一致 ✓", 8000)
        self._calculate()

    def _build_ui(self):
        central = QWidget(); self.setCentralWidget(central)
        main = QHBoxLayout(central)

        left = QWidget(); left.setFixedWidth(410)
        lv = QVBoxLayout(left)

        grp_p = QGroupBox("系统参数")
        gl = QGridLayout(grp_p); gl.setVerticalSpacing(5)
        self.spins = {
            'n_mag' : QSpinBox(),
            'period': ParamSpin(24.0, suffix=' mm', step=1.0),
            'mag_len': ParamSpin(5.0, suffix=' mm', step=0.5),
            'ri_m'  : ParamSpin(4.5, suffix=' mm', step=0.5),
            'ro_m'  : ParamSpin(9.0, suffix=' mm', step=0.5),
            'Br'    : ParamSpin(1.20, mn=0.01, mx=3.0, suffix=' T', step=0.05),
            't_body': ParamSpin(3.0, suffix=' mm', step=0.5),
            't_foot': ParamSpin(1.5, suffix=' mm', step=0.5),
            'r_tip' : ParamSpin(2.0, suffix=' mm', step=0.5),
            'mu_r'  : ParamSpin(2000, mn=1, mx=100000, dec=0, step=100),
            'mu_rec': ParamSpin(1.05, mn=1.0, mx=2.0, dec=3, step=0.01),
            'Bsat'  : ParamSpin(1.50, mn=0.2, mx=2.5, dec=2, suffix=' T', step=0.1),
        }
        self.spins['n_mag'].setRange(2, 200); self.spins['n_mag'].setValue(10)
        self.spins['n_mag'].setAlignment(Qt.AlignCenter)

        order = ['n_mag', 'period', 'mag_len', 'ri_m', 'ro_m', 'Br',
                 't_body', 't_foot', 'r_tip', 'mu_r', 'mu_rec', 'Bsat']
        for row, key in enumerate(order):
            title, desc = PARAM_INFO[key]
            lbl = QLabel(title); lbl.setStyleSheet("font-weight:bold;")
            w = self.spins[key]
            w.valueChanged.connect(lambda _, k=key: self._on_param(k))
            gl.addWidget(lbl, row, 0); gl.addWidget(w, row, 1)

        grp_s = QGroupBox("结构示意图 (按参数真实mm尺寸等比绘制)")
        sv = QVBoxLayout(grp_s)
        self.sketch = SketchCanvas(self, self._params_mm)
        sv.addWidget(self.sketch)
        self.info = QLabel("修改参数 → 高亮对应部位 + 显示真实尺寸标注")
        self.info.setWordWrap(True)
        self.info.setStyleSheet("background:#f0f0f0;padding:5px;border-radius:4px;font-size:11px;")
        sv.addWidget(self.info)
        self.sketch.redraw()

        lv.addWidget(grp_s)
        lv.addWidget(grp_p)

        btns = QHBoxLayout()
        b1 = QPushButton("📊 重新计算 (自洽求解)")
        b1.setStyleSheet("background:#4CAF50;color:white;font-weight:bold;padding:7px;border-radius:4px;")
        b1.clicked.connect(self._calculate)
        b2 = QPushButton("💾 导出CSV")
        b2.setStyleSheet("background:#2196F3;color:white;padding:7px;border-radius:4px;")
        b2.clicked.connect(self._export)
        btns.addWidget(b1); btns.addWidget(b2)
        lv.addLayout(btns)

        self.result = QLabel("等待计算...")
        self.result.setWordWrap(True)
        self.result.setStyleSheet("font-family:Consolas;font-size:11px;background:#f5f5f5;padding:8px;border-radius:4px;")
        lv.addWidget(self.result); lv.addStretch()
        main.addWidget(left)

        self.fig = Figure(figsize=(9, 7), dpi=100)
        self.canvas = FigureCanvas(self.fig)
        self.scroll = QScrollArea()
        self.scroll.setWidget(self.canvas)
        self.scroll.setWidgetResizable(True)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self.scroll.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        main.addWidget(self.scroll, 1)
        self.setStatusBar(QStatusBar())

    def _on_param(self, key):
        self.sketch._highlight = key
        self.sketch.redraw()
        self.info.setText(f"<b>{PARAM_INFO[key][0]}</b>：{PARAM_INFO[key][1]}")

    def _params_mm(self):
        s = self.spins
        return dict(mag_len=s['mag_len'].value(), ri_m=s['ri_m'].value(),
                    ro_m=s['ro_m'].value(), period=s['period'].value(),
                    t_body=s['t_body'].value(), t_foot=s['t_foot'].value(),
                    r_tip=s['r_tip'].value())

    def _params(self):
        p = self._params_mm()
        p.update(n_mag=self.spins['n_mag'].value(), Br=self.spins['Br'].value(),
                 mu_r=self.spins['mu_r'].value(),
                 mu_rec=self.spins['mu_rec'].value(),
                 Bsat=self.spins['Bsat'].value())
        for k in ('period', 'mag_len', 'ri_m', 'ro_m', 't_body', 't_foot', 'r_tip'):
            p[k] *= 1e-3
        return p

    def _calculate(self):
        try:
            p = self._params()
            validate_params(p)
        except ValueError as e:
            self.result.setText(f"⚠ 参数错误:\n{e}")
            self.statusBar().showMessage(str(e), 6000)
            return
        self.result.setText("计算中: 自洽积分方程求解 (含径向磁化+饱和迭代)...")
        QApplication.processEvents()
        t0 = time.time()
        try:
            cells_np, info_np = solve_system(p, include_poles=False)
            cells, info = solve_system(p, include_poles=True)
        except np.linalg.LinAlgError as e:
            self.result.setText(f"⚠ 线性系统求解失败: {e}")
            return

        z = np.linspace(-15e-3, p['n_mag'] * p['period'] / 2 + 15e-3, 3000)
        B_ideal = ppm_field_no_pole(z, p['n_mag'], p['period'], p['mag_len'],
                                    p['ri_m'], p['ro_m'], p['Br'])
        B_npole = field_on_axis(z, cells_np)
        B_pole  = field_on_axis(z, cells)
        dt = time.time() - t0

        self._data = (z, B_ideal, B_npole, B_pole)
        self._cells = cells; self._info = info; self._p = p

        m = (z > 2 * p['period']) & (z < z[-1] - 2 * p['period'])
        if not np.any(m):
            m = np.ones_like(z, bool)
        pk_i = np.max(np.abs(B_ideal[m]))
        pk_n = np.max(np.abs(B_npole[m]))
        pk_p = np.max(np.abs(B_pole[m]))

        sat_txt = (f"饱和单元 {info['n_sat']}/{info['n_pole']}, 极靴最大|B|={info['max_pole_B']:.2f} T"
                   if info['n_pole'] else "无极靴")
        self.result.setText(
            f"求解: {info['mode']} | 未知量 {info['unknowns']} (Mz,Mr×单元) | "
            f"迭代 {info['iters']} | {sat_txt}\n"
            f"峰值 理想冻结M    : {pk_i*1e3:7.1f} mT ({pk_i*1e4:.0f} Gs)\n"
            f"峰值 无极靴自洽   : {pk_n*1e3:7.1f} mT ({pk_n*1e4:.0f} Gs)  ← 含磁环自退磁\n"
            f"峰值 含极靴自洽   : {pk_p*1e3:7.1f} mT ({pk_p*1e4:.0f} Gs)  ← 极靴增强\n"
            f"极靴增益(自洽/无) : {pk_p/pk_n:.2f}x | 耗时 {dt:.1f}s")

        self._plot(z, B_ideal, B_npole, B_pole, cells, info, p)

    def _plot(self, z, B_ideal, B_npole, B_pole, cells, info, p):
        self.fig.clear()
        gs = self.fig.add_gridspec(2, 1, height_ratios=[1, 2.2])
        ax1 = self.fig.add_subplot(gs[0])
        ax2 = self.fig.add_subplot(gs[1])
        sc = 1e3

        ax1.plot(z * sc, B_ideal * 1e3, color='#888888', lw=1.0, ls=':',
                 label='理想冻结M (μr=1, 解析)')
        ax1.plot(z * sc, B_npole * 1e3, 'b--', lw=1.2, label='无极靴·自洽(含磁环退磁)')
        ax1.plot(z * sc, B_pole * 1e3, 'r-', lw=1.6, label='含倒T极靴·自洽')
        ax1.set_xlabel('z (mm)'); ax1.set_ylabel('Bz (mT)')
        ax1.set_title('轴线磁场分布 (自洽积分方程解)')
        ax1.legend(fontsize=9); ax1.grid(alpha=0.3)

        # 结构截面: 极靴按 |B|/Bs 着色 (饱和图)
        Bs = p['Bsat']
        for c in cells:
            w = (c['z2'] - c['z1']) * sc
            h = (c['r2'] - c['r1']) * sc
            x0 = c['z1'] * sc; y0 = c['r1'] * sc
            if c['kind'] == 'mag':
                fc = '#FF6B6B' if c['mr'] > 0 else '#4ECDC4'
                al = 0.8
            else:
                fc = CM(min(c.get('Bmag', 0.0) / Bs, 1.0))
                al = 1.0
            ax2.add_patch(Rectangle((x0, y0), w, h, facecolor=fc,
                                    alpha=al, edgecolor='k', lw=0.3))
        ax2.axhline(0, color='y', lw=3, alpha=0.6)

        z_min, z_max = z[0] * sc, z[-1] * sc
        r_top = p['ro_m'] * sc + 1.5
        ax2.set_xlim(z_min, z_max)
        ax2.set_ylim(-1.0, r_top)
        ax2.set_aspect('equal', adjustable='box')       # 全周期可见 + 真实等比
        ax2.set_xlabel('z (mm)'); ax2.set_ylabel('r (mm)')
        ax2.set_title(f"全系统结构截面 (真实等比, {info['mode']}; 极靴颜色=|B|/Bs)")
        ax2.grid(alpha=0.3)
        ax2.legend(handles=[Patch(fc='#FF6B6B', label='磁环 N'),
                            Patch(fc='#4ECDC4', label='磁环 S'),
                            Patch(fc=CM(0.2), label='极靴(低B)'),
                            Patch(fc=CM(0.95), label='极靴(近饱和)')],
                   fontsize=8, loc='upper left', ncol=2)
        sm = matplotlib.cm.ScalarMappable(cmap=CM, norm=Normalize(0, 1))
        self.fig.colorbar(sm, ax=ax2, fraction=0.025, pad=0.01,
                          label='|B|/Bs')

        # figure 高度随数据宽高比自适应 (防压扁)
        data_w = z_max - z_min
        data_h = r_top + 1.0
        need_h = 8.0 * data_h / data_w
        need_h = max(2.0, min(need_h, 30))
        self.fig.set_size_inches(9, 3.2 + need_h)
        self.fig.tight_layout()
        self.canvas.draw_idle()
        self.canvas.setGeometry(0, 0, int(self.fig.get_size_inches()[0] * self.fig.dpi),
                                      int(self.fig.get_size_inches()[1] * self.fig.dpi))
        self.scroll.updateGeometry()

    def _export(self):
        if self._data is None: return
        path, _ = QFileDialog.getSaveFileName(self, "导出", "ppm.csv", "CSV (*.csv)")
        if path:
            z, Bi, Bn, Bp = self._data
            np.savetxt(path, np.column_stack([z * 1e3, Bi * 1e3, Bn * 1e3, Bp * 1e3]),
                       delimiter=',',
                       header='z(mm),Bz_ideal(mT),Bz_nopole_iem(mT),Bz_pole_iem(mT)',
                       comments='')

if __name__ == '__main__':
    self_test()      # 公式自检: 任一断言失败即终止, 保证公式无误
    app = QApplication(sys.argv)
    win = PPMGUI(); win.show()
    sys.exit(app.exec_())
