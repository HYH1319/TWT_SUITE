# -*- coding: utf-8 -*-
"""
TWT 非线性带状束流求解器（Numba + 角度递推加速版）

基于 ``_TWT_CORE_NOLINE_COMPLEX_VSHEETBEAM_VFTSS.py``，移植参考求解器的
性能优化框架，但保持带状束流物理模型、公共函数签名和返回结构不变。

加速策略:
1. ODE RHS 使用 Numba JIT 编译，未启用 fastmath。
2. 空间电荷场 F1z_integral 使用 n=0 起步的角度递推，
   只对基础相位计算一次 sin/cos，避免生成 (Space_CUT-1) x m 的
   高次谐波矩阵以及逐谐波三角函数调用。
3. 相位网格、delta_phi0 与 Space_CUT 相关的系数在段入口预计算并缓存。
4. 使用 DOP853 + dense_output 求解，输出点由稠密插值得到。

带状束的双重级数空间电荷核仍由
``calculate_sheet_beam_space_charge_factor`` 计算；公式与外部接口未改变。

依赖:
- numpy
- scipy
- numba
"""

import os
from functools import lru_cache

import numpy as np
from numba import njit
from scipy.integrate import solve_ivp


# Nuitka onefile 中源文件位于临时解压目录，关闭 Numba 磁盘缓存，避免多进程
# 同时写缓存/临时路径失效；源码运行默认仍启用缓存。
_NUMBA_CACHE = os.environ.get("TWT_NUMBA_CACHE", "1") != "0"


# R_n² 只由 (w,t,FNK,beta,Space_CUT) 决定，与 ODE 状态无关：
# 缓存住，一次求解里不再重复计算 3600+ 次。
@lru_cache(maxsize=128)
def calculate_sheet_beam_space_charge_factor(
    beam_width: float,
    beam_thickness: float,
    FNK: float,
    beta: float,
    harmonic_count: int = 20,
    mode_limit: int = 101,
) -> float:
    """计算带状束空间电荷谐波约化因子 R_n²（n=1,...,Space_CUT-1）。"""

    if beam_width <= 0 or beam_thickness <= 0:
        raise ValueError("Beam dimensions must be positive.")

    if FNK < 1 or beta <= 0 or mode_limit < 1:
        raise ValueError("Invalid input parameters.")

    beam_width *= 1e-3
    beam_thickness *= 1e-3
    harmonic_count = harmonic_count - 1

    # Drift-tube dimensions
    drift_width = FNK * beam_width
    drift_height = FNK * beam_thickness

    # Odd transverse mode indices
    modes = np.arange(1, mode_limit + 1, 2, dtype=float)
    m, l = np.meshgrid(modes, modes, indexing="ij")

    # Transverse Fourier coefficients
    coefficient_x = np.sin(np.pi * m / (2 * FNK)) / m
    coefficient_y = np.sin(np.pi * l / (2 * FNK)) / l

    # Transverse wavenumbers
    kx_squared = (np.pi * m / drift_width) ** 2
    ky_squared = (np.pi * l / drift_height) ** 2

    # Precompute transverse-mode numerator
    numerator = coefficient_x * coefficient_y

    # Calculate R_n^2 for each axial harmonic
    reduction_factors = np.empty(harmonic_count, dtype=float)

    for n in range(1, harmonic_count + 1):

        # Axial wavenumber of the nth harmonic
        axial_wavenumber = n * beta

        # Double-series denominator
        denominator = kx_squared + ky_squared + axial_wavenumber ** 2

        # Truncated double-series summation
        series_sum = np.sum(numerator / denominator)

        # Space-charge reduction factor
        reduction_factors[n - 1] = (
            16.0 * axial_wavenumber ** 2 / np.pi ** 2 * series_sum
        )

    return reduction_factors


@njit(cache=_NUMBA_CACHE)
def _compute_space_charge_field(cos_phi, sin_phi, denominator, coeff):
    """无损角度递推计算空间电荷场积分项 F1z_integral。

    coeff[k] 对应第 n=k+1 阶谐波。递推从 n=0 开始，每轮先由角度加法
    公式更新到第 n 阶，再累加该阶的 S_n/C_n，最后更新观察点积分。
    """
    m = cos_phi.shape[0]
    inv_denom = 1.0 / denominator
    cos_n = np.ones(m)
    sin_n = np.zeros(m)
    F1z_integral = np.zeros(m)

    for k in range(len(coeff)):
        S_n = 0.0
        C_n = 0.0
        for j in range(m):
            cos_n[j], sin_n[j] = (
                cos_n[j] * cos_phi[j] - sin_n[j] * sin_phi[j],
                sin_n[j] * cos_phi[j] + cos_n[j] * sin_phi[j],
            )
            S_n += sin_n[j] * inv_denom[j]
            C_n += cos_n[j] * inv_denom[j]

        for j in range(m):
            F1z_integral[j] += coeff[k] * (S_n * cos_n[j] - C_n * sin_n[j])

    return F1z_integral


@njit(cache=_NUMBA_CACHE)
def _ode_rhs_interaction(state, C, b, d, wp_w, coeff, delta_phi0):
    """互作用区 ODE 右端项（Numba 加速，公式与原实现一致）。"""
    m = (state.shape[0] - 4) // 2
    A = state[0]
    dA_dy = state[1]
    theta = state[2]
    dtheta_dy = state[3]
    u = state[4 : 4 + m]
    phi = state[4 + m : 4 + 2 * m]

    denominator = 1 + 2 * C * u
    cos_phi = np.cos(phi)
    sin_phi = np.sin(phi)
    sum_cos = np.sum(cos_phi / denominator) * delta_phi0
    sum_sin = np.sum(sin_phi / denominator) * delta_phi0

    term1 = A * ((1 / C - dtheta_dy) ** 2 - ((1 + C * b) / C) ** 2)
    rhs1 = (1 + C * b) / (np.pi * C) * (sum_cos + 2 * C * d * sum_sin)
    d2A_dy2 = term1 + rhs1

    term_theta = (1 + C * b) / (np.pi * C) * (sum_sin - 2 * C * d * sum_cos)
    d2theta_dy2 = (term_theta - 2 * dA_dy * (dtheta_dy - 1 / C)) / A + 2 * d / C * (
        1 + C * b
    ) ** 2

    F1z_integral = _compute_space_charge_field(
        cos_phi, sin_phi, denominator, coeff
    )

    term_u = (
        A * (1 - C * dtheta_dy) * sin_phi
        - C * dA_dy * cos_phi
        - ((wp_w / C) ** 2) / (1 + C * b) * F1z_integral
    )
    du_dy = term_u / denominator
    dphi_dy = (2 * u) / (1 + 2 * C * u) - dtheta_dy

    d_state = np.empty(4 + 2 * m)
    d_state[0] = dA_dy
    d_state[1] = d2A_dy2
    d_state[2] = dtheta_dy
    d_state[3] = d2theta_dy2
    d_state[4 : 4 + m] = du_dy
    d_state[4 + m : 4 + 2 * m] = dphi_dy
    return d_state


@njit(cache=_NUMBA_CACHE)
def _ode_rhs_drift(state, C, b, wp_w, coeff):
    """漂移区 ODE 右端项（Numba 加速，公式与原实现一致）。"""
    m = (state.shape[0] - 4) // 2
    dA_dy = state[1]
    dtheta_dy = state[3]
    u = state[4 : 4 + m]
    phi = state[4 + m : 4 + 2 * m]

    denominator = 1 + 2 * C * u
    cos_phi = np.cos(phi)
    sin_phi = np.sin(phi)
    F1z_integral = _compute_space_charge_field(
        cos_phi, sin_phi, denominator, coeff
    )

    term_u = 0.0 - ((wp_w / C) ** 2) / (1 + C * b) * F1z_integral
    du_dy = term_u / denominator
    dphi_dy = (2 * u) / (1 + 2 * C * u) - dtheta_dy

    d_state = np.empty(4 + 2 * m)
    d_state[0] = dA_dy
    d_state[1] = 0.0
    d_state[2] = dtheta_dy
    d_state[3] = 0.0
    d_state[4 : 4 + m] = du_dy
    d_state[4 + m : 4 + 2 * m] = dphi_dy
    return d_state


@lru_cache(maxsize=256)
def _static_for_segment(
    beam_width, beam_thickness, FNK, beta_space, Space_cut, m
):
    """缓存只依赖几何、频率、截断和网格数的段内静态量。"""
    phi0_grid = np.linspace(0, 2 * np.pi, m, endpoint=False)
    delta_phi0 = 2 * np.pi / m
    n_values = np.arange(1, Space_cut)
    Rn_sqr_values = calculate_sheet_beam_space_charge_factor(
        beam_width, beam_thickness, FNK, beta_space, Space_cut
    )
    coeff = Rn_sqr_values * delta_phi0 / (2 * np.pi * n_values)
    return phi0_grid, delta_phi0, coeff


# ==============================================================================
# 公共 API 函数 (接口与原始版本完全一致)
# ==============================================================================


def solveTWTNOLINE_INIT(C, b, d, beam_params, m, A0, y_end, N_steps=1000):
    """四阶龙格库塔法求解行波管非线性方程组（Numba + 角度递推版）"""
    # ========================= 初始化设置 =========================
    y_start = 0
    y_span = (y_start, y_end)

    phi0_grid, delta_phi0, coeff = _static_for_segment(
        float(beam_params[0]),
        float(beam_params[1]),
        float(beam_params[2]),
        float(beam_params[3]),
        int(beam_params[5]),
        int(m),
    )

    # ========================= 初始条件 =========================
    state0 = np.zeros(4 + 2 * m)
    state0[0] = A0
    state0[1] = 0.0
    state0[2] = 0.0
    state0[3] = -b
    state0[4 : 4 + m] = 0.0
    state0[4 + m : 4 + 2 * m] = phi0_grid

    # ========================= ODE系统 (Numba RHS) =========================
    def ode_system(y, state):
        """ODE系统定义 (Numba 加速，公式与原实现一致)"""
        return _ode_rhs_interaction(
            state,
            C,
            b,
            d,
            beam_params[4],
            coeff,
            delta_phi0,
        )

    # ========================= Scipy求解 =========================
    sol = solve_ivp(
        ode_system,
        y_span,
        state0,
        method="DOP853",  # 使用经典的 DOP853 方法
        rtol=1e-6,
        atol=1e-8,
        dense_output=True,
    )

    # 用 dense_output 插值到用户需要的输出点
    t_eval = np.linspace(y_start, y_end, N_steps + 1)
    state_values = sol.sol(t_eval)

    # ========================= 提取结果 =========================
    y_values = t_eval
    A_values = state_values[0, :]
    theta_values = state_values[2, :]
    dA_dy_values = state_values[1, :]
    dtheta_dy_values = state_values[3, :]
    u_now = state_values[4 : 4 + m, :].T


    return {
        "y": y_values,
        "A": A_values,
        "theta": theta_values,
        "u_now": u_now,
        "A_Ends": A_values[-1],
        "theta_Ends": theta_values[-1],
        "dA_dy_Ends": dA_dy_values[-1],
        "dtheta_dy_Ends": dtheta_dy_values[-1],
        "u_final": state_values[4 : 4 + m, -1],
        "phi_final": state_values[4 + m : 4 + 2 * m, -1],
        "phi0_grid": phi0_grid,
        "phi_now": state_values[4 + m : 4 + 2 * m, :].T,
    }


def solveTWTNOLINE_OUTPUT(
    C,
    b,
    d,
    beam_params,
    m,
    result_y_ends,
    result_A_ends,
    result_dA_dy,
    result_theta,
    result_dtheta_dy,
    result_u_finnal,
    result_phi_finnal,
    y_end,
    N_steps=1000,
):
    """四阶龙格库塔法求解行波管非线性方程组（Numba + 角度递推版-输出段）"""
    y_start = result_y_ends
    y_span = (y_start, y_end)

    phi0_grid, delta_phi0, coeff = _static_for_segment(
        float(beam_params[0]),
        float(beam_params[1]),
        float(beam_params[2]),
        float(beam_params[3]),
        int(beam_params[5]),
        int(m),
    )

    state0 = np.zeros(4 + 2 * m)
    state0[0] = result_A_ends
    state0[1] = result_dA_dy
    state0[2] = result_theta
    state0[3] = result_dtheta_dy
    state0[4 : 4 + m] = result_u_finnal
    state0[4 + m : 4 + 2 * m] = result_phi_finnal

    def ode_system(y, state):
        """ODE系统定义 (Numba 加速，公式与原实现一致)"""
        return _ode_rhs_interaction(
            state,
            C,
            b,
            d,
            beam_params[4],
            coeff,
            delta_phi0,
        )

    sol = solve_ivp(
        ode_system,
        y_span,
        state0,
        method="DOP853",
        rtol=1e-6,
        atol=1e-8,
        dense_output=True,
    )

    t_eval = np.linspace(y_start, y_end, N_steps + 1)
    state_values = sol.sol(t_eval)

    y_values = t_eval
    A_values = state_values[0, :]
    theta_values = state_values[2, :]
    dA_dy_values = state_values[1, :]
    dtheta_dy_values = state_values[3, :]
    u_now = state_values[4 : 4 + m, :].T


    return {
        "y": y_values,
        "A": A_values,
        "theta": theta_values,
        "u_now": u_now,
        "A_Ends": A_values[-1],
        "theta_Ends": theta_values[-1],
        "dA_dy_Ends": dA_dy_values[-1],
        "dtheta_dy_Ends": dtheta_dy_values[-1],
        "u_final": state_values[4 : 4 + m, -1],
        "phi_final": state_values[4 + m : 4 + 2 * m, -1],
        "phi0_grid": phi0_grid,
        "phi_now": state_values[4 + m : 4 + 2 * m, :].T,
    }


def solveTWTNOLINE_Drift(
    C,
    b,
    d,
    beam_params,
    m,
    result_y_ends,
    result_A_ends,
    result_dA_dy,
    result_theta,
    result_dtheta_dy,
    result_u_finnal,
    result_phi_finnal,
    y_end,
    N_steps=1000,
):
    """四阶龙格库塔法求解行波管非线性方程组（Numba + 角度递推版-漂移段）"""
    y_start = result_y_ends
    y_span = (y_start, y_end)

    phi0_grid, delta_phi0, coeff = _static_for_segment(
        float(beam_params[0]),
        float(beam_params[1]),
        float(beam_params[2]),
        float(beam_params[3]),
        int(beam_params[5]),
        int(m),
    )

    state0 = np.zeros(4 + 2 * m)
    state0[0] = result_A_ends
    state0[1] = result_dA_dy
    state0[2] = result_theta
    state0[3] = result_dtheta_dy
    state0[4 : 4 + m] = result_u_finnal
    state0[4 + m : 4 + 2 * m] = result_phi_finnal

    def ode_system(y, state):
        """ODE系统定义（漂移区，Numba 加速）"""
        return _ode_rhs_drift(state, C, b, beam_params[4], coeff)

    sol = solve_ivp(
        ode_system,
        y_span,
        state0,
        method="DOP853",
        rtol=1e-6,
        atol=1e-8,
        dense_output=True,
    )

    t_eval = np.linspace(y_start, y_end, N_steps + 1)
    state_values = sol.sol(t_eval)

    y_values = t_eval
    A_values = state_values[0, :]
    theta_values = state_values[2, :]
    dA_dy_values = state_values[1, :]
    dtheta_dy_values = state_values[3, :]
    u_now = state_values[4 : 4 + m, :].T


    return {
        "y": y_values,
        "A": A_values,
        "theta": theta_values,
        "u_now": u_now,
        "A_Ends": A_values[-1],
        "theta_Ends": theta_values[-1],
        "dA_dy_Ends": dA_dy_values[-1],
        "dtheta_dy_Ends": dtheta_dy_values[-1],
        "u_final": state_values[4 : 4 + m, -1],
        "phi_final": state_values[4 + m : 4 + 2 * m, -1],
        "phi0_grid": phi0_grid,
        "phi_now": state_values[4 + m : 4 + 2 * m, :].T,
    }
