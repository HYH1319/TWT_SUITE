# -*- coding: utf-8 -*-
"""
PPM 轴场计算器 v2.2 — 倒T型极靴（极脚可超间隙）+ 工程制图示意
改进：
  - 极脚 tf 允许 > gap（极脚和磁环径向不重叠，只约束 tf < period/2）
  - 单周期示意图采用工程制图标注（尺寸线/箭头/文字分层，比例严格）
"""
import sys, time
import numpy as np
import matplotlib
matplotlib.use('Qt5Agg')
from matplotlib import rcParams
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle, Patch
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QGridLayout, QLabel, QDoubleSpinBox, QSpinBox, QPushButton,
    QGroupBox, QFileDialog, QScrollArea, QMessageBox
)
from PyQt5.QtCore import Qt, QTimer

rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
rcParams['axes.unicode_minus'] = False

MU0 = 4 * np.pi * 1e-7
try:
    CMAP = matplotlib.colormaps['RdYlBu_r']
except Exception:
    CMAP = matplotlib.cm.get_cmap('RdYlBu_r')


# ===================== 物理内核 =====================

def ellip_ke(k):
    k = np.clip(np.abs(np.asarray(k, float)), 0.0, 1.0 - 1e-14)
    a = np.ones_like(k); b = np.sqrt(1.0 - k*k); c = k.copy()
    w = 0.5; S = w*c*c
    for _ in range(12):
        a, b, c = 0.5*(a+b), np.sqrt(a*b), 0.5*(a-b)
        w *= 2.0; S += w*c*c
    K = np.pi / (2.0*a)
    return K, K*(1.0 - S)


def loop_field(rho, z, a, I):
    rho = np.asarray(rho, float); z = np.asarray(z, float)
    Br = np.zeros(rho.shape); Bz = np.zeros(rho.shape)
    on = rho < 1e-10
    if np.any(on):
        d2 = a*a + z[on]**2
        Bz[on] = MU0*I*a*a/(2.0*d2**1.5)
    off = ~on
    if np.any(off):
        r = rho[off]; zz = z[off]
        r2 = r*r; z2 = zz*zz; a2 = a*a
        Q = (a+r)**2 + z2; D = (a-r)**2 + z2
        k = np.sqrt(4.0*a*r/Q)
        K, E = ellip_ke(k)
        C = MU0*I/(2.0*np.pi*np.sqrt(Q))
        Br[off] = C*(zz/r)*((a2+r2+z2)/D*E - K)
        Bz[off] = C*(K + (a2-r2-z2)/D*E)
    return Br, Bz


def ring_Bz_axis(z, zc, L, r1, r2, M):
    z1 = z - zc + L/2; z2 = z - zc - L/2
    def f(zz, R): return zz/np.sqrt(zz*zz + R*R)
    return MU0*M/2 * (f(z1, r2) - f(z1, r1) - f(z2, r2) + f(z2, r1))


def radcell_Bz_axis(z, z1, z2, r1, r2, Mr):
    def F(r, zz):
        s = np.sqrt(r*r + zz*zz)
        return np.log(r+s) - r/s
    def G(zz): return F(r2, zz) - F(r1, zz)
    return MU0*Mr/2 * (G(z - z1) - G(z - z2))


def cell_loops(c, comp, n_sub):
    z1, z2, r1, r2 = c['z1'], c['z2'], c['r1'], c['r2']
    loops = []
    if comp == 'z':
        dz = (z2 - z1)/n_sub
        for r, sgn in ((r2, +1.0), (r1, -1.0)):
            for s in range(n_sub):
                loops.append((r, z1 + (s+0.5)*dz, sgn*dz))
    else:
        dr = (r2 - r1)/n_sub
        for zf, sgn in ((z1, +1.0), (z2, -1.0)):
            for s in range(n_sub):
                loops.append((r1 + (s+0.5)*dr, zf, sgn*dr))
    return loops


def make_cells(p, include_poles=True):
    """极靴主体厚度 = 间隙（紧贴磁环）；极脚厚度 tf 自由（仅受 tf<period/2 约束）。"""
    n = p['n_mag']; sp = p['period']/2.0
    cells = []
    nz_mag = 4
    L, ri, ro = p['mag_len'], p['ri_m'], p['ro_m']
    Mr0 = p['Br']/MU0; chi_m = p['mu_rec'] - 1.0
    for i in range(n):
        sgn = 1.0 if i % 2 == 0 else -1.0
        zc = i*sp
        for s in range(nz_mag):
            z1 = zc - L/2 + s*L/nz_mag
            cells.append(dict(kind='mag', z1=z1, z2=z1+L/nz_mag,
                              r1=ri, r2=ro, mr=sgn*Mr0, chi=chi_m))
    if include_poles:
        tb = sp - L                       # 主体厚 = 间隙（自动紧贴）
        tf, rt = p['t_foot'], p['r_tip']  # 极脚厚自由
        chi_p = p['mu_r'] - 1.0
        nzb, nrb, nzf = 4, 2, 4           # 极脚 z 分 4 层（tf 可大）
        nrf = 2 if (ri - rt) > 0.3e-3 else 1
        for i in range(-1, n):
            zp = (i+0.5)*sp
            # 主体
            for s in range(nzb):
                z1 = zp - tb/2 + s*tb/nzb
                for q in range(nrb):
                    r1 = ri + q*(ro-ri)/nrb
                    cells.append(dict(kind='pole', z1=z1, z2=z1+tb/nzb,
                                      r1=r1, r2=r1+(ro-ri)/nrb,
                                      mr=0.0, chi=chi_p))
            # 极脚：z 范围 [zp-tf/2, zp+tf/2]，允许 tf > gap
            for s in range(nzf):
                z1 = zp - tf/2 + s*tf/nzf
                for q in range(nrf):
                    r1 = rt + q*(ri-rt)/nrf
                    cells.append(dict(kind='pole', z1=z1, z2=z1+tf/nzf,
                                      r1=r1, r2=r1+(ri-rt)/nrf,
                                      mr=0.0, chi=chi_p))
    return cells


def build_G(cells, n_sub=4):
    U = len(cells)
    rc = np.array([0.5*(c['r1']+c['r2']) for c in cells])
    zc = np.array([0.5*(c['z1']+c['z2']) for c in cells])
    G = np.zeros((2*U, 2*U))
    for j, c in enumerate(cells):
        for comp, off in (('z', 0), ('r', 1)):
            for (a, zl, cur) in cell_loops(c, comp, n_sub):
                Br, Bz = loop_field(rc, zc - zl, a, cur)
                G[0::2, 2*j+off] += Bz/MU0
                G[1::2, 2*j+off] += Br/MU0
    return G


def solve_iem(p, include_poles=True, n_sub=4, max_iter=40):
    t0 = time.time()
    cells = make_cells(p, include_poles)
    U = len(cells)
    G = build_G(cells, n_sub)
    mr2 = np.zeros(2*U); mr2[0::2] = [c['mr'] for c in cells]
    chi = np.array([c['chi'] for c in cells], float)
    is_pole = np.array([c['kind'] == 'pole' for c in cells])
    Bs = p['Bsat']
    m = None; Bmag = np.zeros(U); it = 0
    I2 = np.eye(2*U)
    for it in range(max_iter):
        X = np.repeat(chi, 2)
        A = I2 + np.diag(X) - X[:, None] * G
        m = np.linalg.solve(A, mr2)
        H2 = G.dot(m) - m
        Hz, Hr = H2[0::2], H2[1::2]
        Bmag = MU0 * np.hypot(Hz + m[0::2], Hr + m[1::2])
        Hmag = np.hypot(Hz, Hr)
        chi_new = chi.copy()
        sat = is_pole & (Bmag > Bs)
        if np.any(sat):
            mur_eff = Bs/(MU0*np.maximum(Hmag, 1e-9)) - 1.0
            chi_new[sat] = np.minimum(chi[sat], np.maximum(mur_eff[sat], 0.0))
            chi_new = 0.5*chi + 0.5*chi_new
        d = float(np.max(np.abs(chi_new - chi)))
        chi = chi_new
        if d < 1e-4:
            break
    for i, c in enumerate(cells):
        c['Mz'] = float(m[2*i]); c['Mr'] = float(m[2*i+1])
        c['Bmag'] = float(Bmag[i])
    pole_B = Bmag[is_pole] if np.any(is_pole) else np.array([0.0])
    info = dict(iters=it+1, unknowns=2*U,
                max_pole_B=float(np.max(pole_B)),
                n_sat=int(np.sum(is_pole & (Bmag > Bs))),
                n_pole=int(np.sum(is_pole)),
                time=time.time()-t0)
    return cells, info


def field_on_axis(z, cells):
    Bz = np.zeros_like(z)
    for c in cells:
        Mz = c.get('Mz', 0.0); Mr = c.get('Mr', 0.0)
        if abs(Mz) > 1e-3:
            Bz += ring_Bz_axis(z, 0.5*(c['z1']+c['z2']), c['z2']-c['z1'],
                               c['r1'], c['r2'], Mz)
        if abs(Mr) > 1e-3:
            Bz += radcell_Bz_axis(z, c['z1'], c['z2'], c['r1'], c['r2'], Mr)
    return Bz


def ideal_field(z, p):
    Mr0 = p['Br']/MU0; sp = p['period']/2
    Bz = np.zeros_like(z)
    for i in range(p['n_mag']):
        sgn = 1.0 if i % 2 == 0 else -1.0
        Bz += ring_Bz_axis(z, i*sp, p['mag_len'], p['ri_m'], p['ro_m'], sgn*Mr0)
    return Bz


def validate(p):
    """**极脚 tf 只受 tf < period/2 约束**（和磁环径向不重叠，可超 gap）。"""
    sp = p['period']/2
    gap = sp - p['mag_len']
    if gap <= 0:
        raise ValueError(f"周期/2 ({sp*1e3:.2f}mm) 必须大于磁环长度 ({p['mag_len']*1e3:.2f}mm)")
    if p['t_foot'] >= sp:
        raise ValueError(f"极脚厚度({p['t_foot']*1e3:.2f}mm)必须小于周期/2({sp*1e3:.2f}mm)，否则相邻极脚重叠")
    if p['r_tip'] >= p['ri_m']:
        raise ValueError("极脚尖端半径必须小于磁环内半径")
    if p['mu_rec'] < 1.0:
        raise ValueError("回复磁导率 μrec ≥ 1")


def self_test():
    K, E = ellip_ke(np.sqrt(0.5))
    assert abs(K - 1.8540746773013719) < 1e-9
    assert abs(E - 1.3506438810476756) < 1e-9
    a, I = 0.01, 100.0; z = 0.003
    _, Bz = loop_field(np.array([1e-9]), np.array([z]), a, I)
    ref = MU0*I*a*a/(2*(a*a+z*z)**1.5)
    assert abs(Bz[0]-ref)/abs(ref) < 1e-6
    c = dict(z1=0.001, z2=0.004, r1=0.003, r2=0.006)
    zz = np.linspace(-0.02, 0.02, 101); M = 8e5
    Bs_ = np.zeros_like(zz)
    for (aa, zl, cur) in cell_loops(c, 'z', 300):
        _, Bz = loop_field(np.zeros_like(zz), zz-zl, aa, M*cur); Bs_ += Bz
    Bex = ring_Bz_axis(zz, 0.0025, 0.003, 0.003, 0.006, M)
    assert np.max(np.abs(Bs_-Bex))/np.max(np.abs(Bex)) < 2e-3
    Bs_ = np.zeros_like(zz)
    for (aa, zl, cur) in cell_loops(c, 'r', 300):
        _, Bz = loop_field(np.zeros_like(zz), zz-zl, aa, M*cur); Bs_ += Bz
    Bex = radcell_Bz_axis(zz, 0.001, 0.004, 0.003, 0.006, M)
    assert np.max(np.abs(Bs_-Bex))/np.max(np.abs(Bex)) < 5e-3
    print("✓ 物理内核自检通过")


# ===================== 工程制图风格尺寸标注 =====================

_DIM_C = '#1565C0'      # 尺寸标注统一蓝色

def _dim_h(ax, x1, x2, y_line, text, y_from=None):
    """水平尺寸线: 双向实心箭头 + 居中文字。y_from 给定时画尺寸界线。"""
    if y_from is not None:
        sgn = 1 if y_line > y_from else -1
        ax.plot([x1, x1], [y_from, y_line - sgn*0.3],
                color=_DIM_C, lw=0.6, alpha=0.7, zorder=5)
        ax.plot([x2, x2], [y_from, y_line - sgn*0.3],
                color=_DIM_C, lw=0.6, alpha=0.7, zorder=5)
    ax.annotate('', xy=(x2, y_line), xytext=(x1, y_line),
                arrowprops=dict(arrowstyle='<|-|>', color=_DIM_C, lw=1.0,
                                shrinkA=0, shrinkB=0, mutation_scale=8),
                zorder=6)
    ax.text((x1+x2)/2, y_line + 0.25, text, ha='center', va='bottom',
            fontsize=8.5, color=_DIM_C, fontweight='bold', zorder=7)


def _dim_v(ax, y1, y2, x_line, text, x_from=None):
    """竖直尺寸线: 双向实心箭头 + 右侧文字。"""
    if x_from is not None:
        sgn = 1 if x_line > x_from else -1
        ax.plot([x_from, x_line - sgn*0.3], [y1, y1],
                color=_DIM_C, lw=0.6, alpha=0.7, zorder=5)
        ax.plot([x_from, x_line - sgn*0.3], [y2, y2],
                color=_DIM_C, lw=0.6, alpha=0.7, zorder=5)
    ax.annotate('', xy=(x_line, y2), xytext=(x_line, y1),
                arrowprops=dict(arrowstyle='<|-|>', color=_DIM_C, lw=1.0,
                                shrinkA=0, shrinkB=0, mutation_scale=8),
                zorder=6)
    ax.text(x_line + 0.4, (y1+y2)/2, text, ha='left', va='center',
            fontsize=8.5, color=_DIM_C, fontweight='bold', zorder=7)


def draw_cycle_sketch(ax, p):
    """单周期结构 (z ∈ [-Lp/2, +Lp/2]) 工程制图风格示意图。"""
    ax.clear()
    Lp = p['period']*1e3; sp = Lp/2
    L  = p['mag_len']*1e3
    ri = p['ri_m']*1e3; ro = p['ro_m']*1e3
    rt = p['r_tip']*1e3; tf = p['t_foot']*1e3
    gap = sp - L

    C_N, C_S  = '#E85D3A', '#4A90E2'   # 磁环 N/S
    C_PB, C_PF = '#5D6D7E', '#A8B4C0'  # 极靴主体 / 极脚
    EC = '#2C3E50'; LW = 1.1

    # ---- 磁环 ----
    ax.add_patch(Rectangle((-sp, ri), L/2, ro-ri, facecolor=C_S,
                           alpha=0.9, edgecolor=EC, lw=LW, zorder=2))   # 磁环 -1 右半
    ax.add_patch(Rectangle((-L/2, ri), L, ro-ri, facecolor=C_N,
                           alpha=0.9, edgecolor=EC, lw=LW, zorder=2))   # 磁环 0
    ax.add_patch(Rectangle((sp-L/2, ri), L/2, ro-ri, facecolor=C_S,
                           alpha=0.9, edgecolor=EC, lw=LW, zorder=2))   # 磁环 1 左半

    # ---- 极靴 -1（中心 -sp/2）与 0（中心 +sp/2）----
    for zc in (-sp/2, sp/2):
        # 主体（紧贴磁环，z 厚 = gap）
        ax.add_patch(Rectangle((zc - gap/2, ri), gap, ro-ri,
                               facecolor=C_PB, alpha=0.95,
                               edgecolor=EC, lw=LW, zorder=3))
        # 极脚（r ∈ [rt, ri]，z 厚 = tf，可超 gap）
        ax.add_patch(Rectangle((zc - tf/2, rt), tf, ri-rt,
                               facecolor=C_PF, alpha=0.95,
                               edgecolor=EC, lw=LW, zorder=4))

    # 轴线
    ax.axhline(0, color='#B8860B', lw=2.2, alpha=0.85, zorder=1)
    ax.text(-sp - 3.2, 0.35, '轴', fontsize=8.5, color='#8B6914',
            va='bottom', style='italic')

    # ---- 结构内文字标注 ----
    if (L/2 + sp) > 2.5:
        ax.text(-sp + L/4, (ri+ro)/2, 'S', ha='center', va='center',
                fontsize=14, fontweight='bold', color='white', zorder=10)
    ax.text(0, (ri+ro)/2, 'N', ha='center', va='center',
            fontsize=16, fontweight='bold', color='white', zorder=10)
    if (sp - L/2) > 2.5:
        ax.text(sp - L/4, (ri+ro)/2, 'S', ha='center', va='center',
                fontsize=14, fontweight='bold', color='white', zorder=10)
    if gap > 1.8:
        ax.text(sp/2, (ri+ro)/2 + 0.4, '极靴', ha='center', va='center',
                fontsize=8, color='white', style='italic', zorder=10)
    if tf > 1.5 and (ri - rt) > 1.0:
        ax.text(sp/2, (rt+ri)/2, '极脚', ha='center', va='center',
                fontsize=7.5, color=EC, style='italic', zorder=10)

    # ---- 尺寸标注 ----
    # 顶部：Lp（最高层）
    yLp = ro + 10.5
    _dim_h(ax, -sp, sp, yLp, f'Lp = {Lp:.2f}')
    # 第二层：L（中磁环）+ gap（右间隙）
    ymg = ro + 5.5
    _dim_h(ax, -L/2, L/2, ymg, f'L = {L:.2f}')
    _dim_h(ax, L/2, sp - L/2, ymg, f'gap = {gap:.2f}')
    # 底部：tf（标极靴 0 极脚，从极脚底边画界线）
    ytf = -2.8
    _dim_h(ax, sp/2 - tf/2, sp/2 + tf/2, ytf, f'tf = {tf:.2f}', y_from=rt)
    # 右侧竖直：rt / ri / ro
    x_rt = sp + 2.0
    x_ri = sp + 6.0
    x_ro = sp + 10.0
    _dim_v(ax, 0, rt, x_rt, f'rt={rt:.2f}')
    _dim_v(ax, 0, ri, x_ri, f'ri={ri:.2f}')
    _dim_v(ax, 0, ro, x_ro, f'ro={ro:.2f}')

    # ---- 坐标轴样式 ----
    ax.set_aspect('equal')
    ax.set_xlim(-sp - 4.5, sp + 14.5)
    ax.set_ylim(-5.0, ro + 13.0)
    ax.set_xlabel('z (mm)', fontsize=9)
    ax.set_ylabel('r (mm)', fontsize=9)
    title = '单周期结构示意'
    if tf > gap:
        title += f'（tf={tf:.2f} > gap={gap:.2f}，倒T型）'
    ax.set_title(title, fontsize=10, color='#222')
    ax.grid(alpha=0.18, ls=':', lw=0.5)
    ax.tick_params(labelsize=7.5)
    ax.axhline(0, color='#B8860B', lw=2.2, alpha=0.85, zorder=1)


# ===================== GUI =====================

PARAM_DEFS = [
    ('n_mag',  '磁环数量',     10,   2,   50,  1,    '',   0),
    ('period', '周期 Lp',     24.0, 5,  100, 1.0, ' mm', 1),
    ('mag_len','磁环长度',      5.0, 1,   30, 0.5, ' mm', 1),
    ('ri_m',   '磁环内半径',    4.5, 1,   30, 0.5, ' mm', 1),
    ('ro_m',   '磁环外半径',    9.0, 2,   50, 0.5, ' mm', 1),
    ('Br',     '剩磁 Br',       1.2, 0.1, 2.5, 0.05, ' T',  2),
    ('t_foot', '极脚厚度',      1.5, 0.2, 15, 0.2, ' mm', 1),
    ('r_tip',  '极脚尖端半径',  2.0, 0.5, 15, 0.2, ' mm', 1),
    ('mu_r',   '极靴 μr',     2000, 10, 100000, 100, '', 0),
    ('mu_rec', '回复 μrec',    1.05, 1.0, 2.0, 0.01, '', 3),
    ('Bsat',   '饱和 Bs',       1.5, 0.3, 2.5, 0.1, ' T', 2),
]


class PPMWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("PPM 轴场计算器 v2.2 — 倒T型极靴")
        self.resize(1550, 960)
        self._cells = self._info = self._data = None
        self._build_ui()
        self._update_sketch()
        self.statusBar().showMessage("点击 🔬 计算")

    def _build_ui(self):
        central = QWidget(); self.setCentralWidget(central)
        main = QHBoxLayout(central); main.setContentsMargins(5, 5, 5, 5)

        # ---- 左侧 ----
        left = QWidget(); left.setFixedWidth(540)
        lv = QVBoxLayout(left); lv.setContentsMargins(0, 0, 0, 0)

        grp_sk = QGroupBox("📐 单周期结构示意（工程制图）")
        sv = QVBoxLayout(grp_sk); sv.setContentsMargins(2, 2, 2, 2)
        self.sk_fig = Figure(figsize=(5.6, 4.6), dpi=90)
        self.sk_canvas = FigureCanvas(self.sk_fig)
        self.sk_ax = self.sk_fig.add_subplot(111)
        sv.addWidget(self.sk_canvas)
        lv.addWidget(grp_sk)

        grp_p = QGroupBox("⚙ 系统参数")
        gp = QGridLayout(grp_p); gp.setVerticalSpacing(4)
        self.spins = {}
        for row, (key, lbl, val, mn, mx, step, suf, dec) in enumerate(PARAM_DEFS):
            t = QLabel(lbl); t.setStyleSheet("font-weight:bold;font-size:11px;")
            gp.addWidget(t, row, 0)
            if key == 'n_mag':
                sp = QSpinBox(); sp.setRange(int(mn), int(mx)); sp.setValue(val)
            else:
                sp = QDoubleSpinBox()
                sp.setRange(mn, mx); sp.setDecimals(dec)
                sp.setValue(val); sp.setSingleStep(step)
                if suf: sp.setSuffix(suf)
            sp.setAlignment(Qt.AlignCenter)
            sp.valueChanged.connect(self._on_param_change)
            self.spins[key] = sp
            gp.addWidget(sp, row, 1)
        # 只读显示 gap / tf 关系
        row = len(PARAM_DEFS)
        t = QLabel("主体厚 gap / 极脚 tf"); t.setStyleSheet(
            "font-weight:bold;font-size:11px;color:#666;")
        self.gap_label = QLabel("—")
        self.gap_label.setStyleSheet(
            "font-family:Consolas;font-size:11px;padding:3px;color:#0a0;")
        self.gap_label.setAlignment(Qt.AlignCenter)
        gp.addWidget(t, row, 0); gp.addWidget(self.gap_label, row, 1)
        lv.addWidget(grp_p)

        btns = QHBoxLayout()
        b_calc = QPushButton("🔬 计算")
        b_calc.setStyleSheet(
            "QPushButton{background:#2196F3;color:white;font-weight:bold;"
            "padding:9px;border-radius:4px;font-size:13px;}")
        b_calc.clicked.connect(self._calculate)
        b_exp = QPushButton("💾 CSV")
        b_exp.setStyleSheet(
            "QPushButton{background:#4CAF50;color:white;font-weight:bold;"
            "padding:9px;border-radius:4px;font-size:13px;}")
        b_exp.clicked.connect(self._export)
        btns.addWidget(b_calc); btns.addWidget(b_exp)
        lv.addLayout(btns)

        self.result_label = QLabel("等待计算...")
        self.result_label.setWordWrap(True)
        self.result_label.setStyleSheet(
            "font-family:Consolas;font-size:11px;background:#F5F5F5;"
            "padding:8px;border-radius:4px;color:#333;")
        lv.addWidget(self.result_label)
        lv.addStretch()
        main.addWidget(left)

        # ---- 右侧结果 ----
        right = QWidget(); rv = QVBoxLayout(right); rv.setContentsMargins(0, 0, 0, 0)
        self.fig = Figure(figsize=(10, 8), dpi=100)
        self.fig.patch.set_facecolor('#F5F5F5')
        self.canvas = FigureCanvas(self.fig)
        scroll = QScrollArea(); scroll.setWidget(self.canvas)
        scroll.setWidgetResizable(True)
        rv.addWidget(scroll)
        main.addWidget(right, 1)

        self._timer = QTimer(); self._timer.setSingleShot(True)
        self._timer.timeout.connect(self._update_sketch)

    def _on_param_change(self):
        self._timer.start(250)

    def _params(self):
        p = {k: sp.value() for k, sp in self.spins.items()}
        for k in ('period', 'mag_len', 'ri_m', 'ro_m', 't_foot', 'r_tip'):
            p[k] *= 1e-3
        return p

    def _update_sketch(self):
        p = self._params()
        try:
            validate(p)
        except ValueError as e:
            self.gap_label.setText("⚠ 参数冲突")
            self.gap_label.setStyleSheet(
                "font-family:Consolas;font-size:11px;color:red;padding:3px;")
            self.sk_ax.clear()
            self.sk_ax.text(0.5, 0.5, str(e), ha='center', va='center',
                            transform=self.sk_ax.transAxes, color='red',
                            fontsize=10, wrap=True)
            self.sk_ax.set_axis_off()
            self.sk_canvas.draw_idle()
            return
        gap_mm = (p['period']/2 - p['mag_len'])*1e3
        tf_mm = p['t_foot']*1e3
        if tf_mm > gap_mm:
            self.gap_label.setText(f"gap={gap_mm:.2f} | tf={tf_mm:.2f} (倒T)")
            self.gap_label.setStyleSheet(
                "font-family:Consolas;font-size:11px;color:#e67e22;"
                "padding:3px;font-weight:bold;")
        else:
            self.gap_label.setText(f"gap={gap_mm:.2f} | tf={tf_mm:.2f}")
            self.gap_label.setStyleSheet(
                "font-family:Consolas;font-size:11px;color:#0a0;padding:3px;")
        draw_cycle_sketch(self.sk_ax, p)
        self.sk_fig.tight_layout(pad=0.5)
        self.sk_canvas.draw_idle()

    def _calculate(self):
        try:
            p = self._params(); validate(p)
        except ValueError as e:
            self.result_label.setText(f"⚠ 参数错误:\n{e}")
            return
        self.result_label.setText("⏳ 自洽求解中...")
        self.statusBar().showMessage("计算中...")
        QApplication.processEvents()
        try:
            cells_np, _ = solve_iem(p, include_poles=False)
            cells_fp, info_fp = solve_iem(p, include_poles=True)
        except np.linalg.LinAlgError as e:
            self.result_label.setText(f"⚠ 求解失败: {e}")
            return

        z = np.linspace(-10e-3, p['n_mag']*p['period']/2 + 10e-3, 2000)
        B_ideal = ideal_field(z, p)
        B_npole = field_on_axis(z, cells_np)
        B_pole = field_on_axis(z, cells_fp)
        dt = info_fp['time']

        self._data = (z, B_ideal, B_npole, B_pole)
        self._cells = cells_fp; self._info = info_fp
        self._draw_results(z, B_ideal, B_npole, B_pole, cells_fp, info_fp, p)

        m = (z > 2*p['period']) & (z < z[-1] - 2*p['period'])
        if not np.any(m): m = np.ones_like(z, bool)
        pk_i = np.max(np.abs(B_ideal[m]))*1e3
        pk_n = np.max(np.abs(B_npole[m]))*1e3
        pk_p = np.max(np.abs(B_pole[m]))*1e3
        gain = pk_p/pk_n if pk_n > 1e-6 else 0
        sat = ""
        if info_fp['n_pole'] > 0:
            sat = f"饱和: {info_fp['n_sat']}/{info_fp['n_pole']} | " \
                  f"max|B|={info_fp['max_pole_B']:.2f}T\n"
        self.result_label.setText(
            f"<b>求解完成</b> ({dt:.1f}s)\n"
            f"未知量: {info_fp['unknowns']} | 迭代: {info_fp['iters']}\n{sat}"
            f"<br>"
            f"峰值(理想):  {pk_i:7.1f} mT\n"
            f"峰值(无极靴): {pk_n:7.1f} mT\n"
            f"峰值(含极靴): {pk_p:7.1f} mT\n"
            f"<b>极靴增益: {gain:.2f}×</b>"
        )
        self.statusBar().showMessage(f"完成 ✓ {dt:.1f}s", 5000)

    def _draw_results(self, z, B_ideal, B_npole, B_pole, cells, info, p):
        self.fig.clear()
        gs = self.fig.add_gridspec(2, 1, height_ratios=[1, 1.2], hspace=0.3)
        ax1 = self.fig.add_subplot(gs[0])
        ax2 = self.fig.add_subplot(gs[1])

        zm = z*1e3
        ax1.plot(zm, B_ideal*1e3, ':', color='#888', lw=1.2,
                 label='理想(μr=1, 解析)')
        ax1.plot(zm, B_npole*1e3, '--', color='#2196F3', lw=1.4,
                 label='磁环自洽(含退磁)')
        ax1.plot(zm, B_pole*1e3, '-', color='#E53935', lw=1.8,
                 label='含极靴(自洽)')
        ax1.axhline(0, color='k', lw=0.5, alpha=0.3)
        ax1.set_xlabel('z (mm)'); ax1.set_ylabel('Bz (mT)')
        ax1.set_title('轴线磁场分布 (自洽积分方程解)')
        ax1.legend(fontsize=9); ax1.grid(alpha=0.3)

        sc = 1e3; Bs = p['Bsat']
        for c in cells:
            w = (c['z2']-c['z1'])*sc; h = (c['r2']-c['r1'])*sc
            x0 = c['z1']*sc; y0 = c['r1']*sc
            if c['kind'] == 'mag':
                fc = '#E85D3A' if c['mr'] > 0 else '#4A90E2'; al = 0.85
            else:
                fc = CMAP(min(c.get('Bmag', 0)/Bs, 1.0)); al = 1.0
            ax2.add_patch(Rectangle((x0, y0), w, h, facecolor=fc,
                                    alpha=al, edgecolor='k', lw=0.2))
        ax2.axhline(0, color='gold', lw=3, alpha=0.6)
        z_min = zm[0]; z_max = zm[-1]
        r_top = p['ro_m']*sc + 1.5
        ax2.set_xlim(z_min, z_max)
        ax2.set_ylim(-0.5, r_top)
        ax2.set_aspect('equal', adjustable='box')
        ax2.set_xlabel('z (mm)'); ax2.set_ylabel('r (mm)')
        ax2.set_title('全结构截面 (真实等比; 极靴颜色 = |B|/Bs)')
        ax2.grid(alpha=0.25)
        handles = [Patch(fc='#E85D3A', label='磁环 N'),
                   Patch(fc='#4A90E2', label='磁环 S'),
                   Patch(fc=CMAP(0.15), label='极靴(低B)'),
                   Patch(fc=CMAP(0.92), label='极靴(近饱和)')]
        ax2.legend(handles=handles, fontsize=8, loc='upper right', ncol=2)
        sm = matplotlib.cm.ScalarMappable(
            cmap=CMAP, norm=matplotlib.colors.Normalize(0, 1))
        self.fig.colorbar(sm, ax=ax2, fraction=0.025, pad=0.01, label='|B|/Bs')

        data_w = max(z_max - z_min, 1); data_h = r_top + 0.5
        need_h = max(2.0, min(8.0 * data_h / data_w, 26))
        self.fig.set_size_inches(10, 3.2 + need_h)
        self.fig.tight_layout()
        self.canvas.draw_idle()
        self.canvas.setGeometry(0, 0,
            int(self.fig.get_size_inches()[0]*self.fig.dpi),
            int(self.fig.get_size_inches()[1]*self.fig.dpi))

    def _export(self):
        if self._data is None:
            QMessageBox.information(self, "提示", "请先计算")
            return
        path, _ = QFileDialog.getSaveFileName(self, "导出", "ppm_axis.csv",
                                              "CSV (*.csv)")
        if path:
            z, Bi, Bn, Bp = self._data
            np.savetxt(path, np.column_stack([z*1e3, Bi*1e3, Bn*1e3, Bp*1e3]),
                       delimiter=',',
                       header='z(mm),Bz_ideal(mT),Bz_nopole(mT),Bz_pole(mT)',
                       comments='')


if __name__ == '__main__':
    self_test()
    app = QApplication(sys.argv)
    win = PPMWindow(); win.show()
    sys.exit(app.exec_())