import numpy as np
from scipy.integrate import solve_ivp
from scipy.special import iv, kv, jv  # 仅导入贝塞尔函数

# =====================================================================================
#  性能优化策略：DOP853 + dense_output + 三角恒等式消除 m×m 矩阵
#
#  改动说明：
#  1. F1z 积分利用 sin(a-b)=sin(a)cos(b)-cos(a)sin(b) 消除 m×m 矩阵
#     sin 计算量从 O(Space_cut×m²) 降到 O(Space_cut×m)
#  2. method='DOP853' (8阶方法，步长更大，总评估次数更少)
#  3. dense_output=True (去除 t_eval 对步长的束缚)
#
#  空间电荷积分核按源点 j 加权（权重为 1 + 2Cu_j），符号保持 T 版本原实现不变。
# =====================================================================================


def solveTWTNOLINE_INIT(
    C,
    b,
    d,
    wp_w,
    beta_space,
    r_beam,
    Fill_Rate,
    m,
    A0,
    y_end,
    Space_cut,
    N_steps=1000,
):
    """四阶龙格库塔法求解行波管非线性方程组（DOP853 + 三角恒等式极速版）"""
    # ========================= 初始化设置 =========================
    y_start = 0
    y_span = (y_start, y_end)

    phi0_grid = np.linspace(0, 2 * np.pi, m, endpoint=False)
    delta_phi0 = 2 * np.pi / m

    n_values = np.arange(1, Space_cut)
    Rn_sqr_values = calc_Rn_sqr_values(beta_space, Space_cut, r_beam, Fill_Rate)

    # ========================= 初始条件 =========================
    state0 = np.zeros(4 + 2 * m)
    state0[0] = A0
    state0[1] = 0.0
    state0[2] = 0.0
    state0[3] = -b
    state0[4 : 4 + m] = 0.0
    state0[4 + m : 4 + 2 * m] = phi0_grid

    # ========================= ODE系统 =========================
    def ode_system(y, state):
        """ODE系统定义"""
        A, dA_dy, theta, dtheta_dy = state[0], state[1], state[2], state[3]
        u = state[4 : 4 + m]
        phi = state[4 + m : 4 + 2 * m]

        # 计算积分项
        denominator = 1 + 2 * C * u
        sum_cos = np.sum(np.cos(phi) / denominator) * delta_phi0
        sum_sin = np.sum(np.sin(phi) / denominator) * delta_phi0

        # 方程1: d²A/dy²
        term1 = A * ((1 / C - dtheta_dy) ** 2 - ((1 + C * b) / C) ** 2)
        rhs1 = (1 + C * b) / (np.pi * C) * (sum_cos + 2 * C * d * sum_sin)
        d2A_dy2 = term1 + rhs1

        # 方程2: d²θ/dy²
        term_theta = (1 + C * b) / (np.pi * C) * (sum_sin - 2 * C * d * sum_cos)
        d2theta_dy2 = (term_theta - 2 * dA_dy * (dtheta_dy - 1 / C)) / A + 2 * d / C * (
            1 + C * b
        ) ** 2

        # 方程3: ∂u/∂y (含空间电荷项)
        # 空间电荷积分核：先按源点 j 的 (1+2Cu_j) 加权，再对 j 求和；
        # sin(n(φi-φj)) = sin(nφi)cos(nφj) - cos(nφi)sin(nφj)
        n_phi = n_values[:, np.newaxis] * phi[np.newaxis, :]  # (Space_cut, m)
        sin_mat = np.sin(n_phi)  # (Space_cut, m)
        cos_mat = np.cos(n_phi)  # (Space_cut, m)
        weighted_sin = sin_mat / denominator[np.newaxis, :]
        weighted_cos = cos_mat / denominator[np.newaxis, :]
        S_n = np.sum(weighted_sin, axis=1)  # (Space_cut,) = Σ_j sin(nφj)/den_j
        C_n = np.sum(weighted_cos, axis=1)  # (Space_cut,) = Σ_j cos(nφj)/den_j
        coeff = Rn_sqr_values * delta_phi0 / (2 * np.pi * n_values)  # (Space_cut,)
        F1z_integral = ((coeff * S_n) @ cos_mat - (coeff * C_n) @ sin_mat)

        term_u = (
            A * (1 - C * dtheta_dy) * np.sin(phi)
            - C * dA_dy * np.cos(phi)
            - ((wp_w / C) ** 2) / (1 + C * b) * F1z_integral
        )
        du_dy = term_u / denominator

        # 方程4: ∂ϕ/∂y
        dphi_dy = (2 * u) / (1 + 2 * C * u) - dtheta_dy

        # 组合导数向量
        d_state = np.zeros_like(state)
        d_state[0] = dA_dy
        d_state[1] = d2A_dy2
        d_state[2] = dtheta_dy
        d_state[3] = d2theta_dy2
        d_state[4 : 4 + m] = du_dy
        d_state[4 + m : 4 + 2 * m] = dphi_dy
        return d_state

    # ========================= scipy求解 =========================
    sol = solve_ivp(
        ode_system,
        y_span,
        state0,
        method="DOP853",
        rtol=1e-6,
        atol=1e-8,
        dense_output=True,
    )

    # 用 dense_output 插值到用户需要的输出点
    t_eval = np.linspace(y_start, y_end, N_steps + 1)
    state_values = sol.sol(t_eval)

    y_values = t_eval
    A_values = state_values[0, :]
    theta_values = state_values[2, :]
    dA_dy_values = state_values[1, :]
    dtheta_dy_values = state_values[3, :]
    u_now = state_values[4 : 4 + m, :].T

    final_derivatives = ode_system(y_values[-1], state_values[:, -1])
    dphi_dy_final = final_derivatives[4 + m : 4 + 2 * m]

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
        "dphi_dy": dphi_dy_final,
    }


def solveTWTNOLINE_OUTPUT(
    C,
    b,
    d,
    wp_w,
    beta_space,
    r_beam,
    Fill_Rate,
    m,
    result_y_ends,
    result_A_ends,
    result_dA_dy,
    result_theta,
    result_dtheta_dy,
    result_u_finnal,
    result_phi_finnal,
    y_end,
    Space_cut,
    N_steps=1000,
):
    """四阶龙格库塔法求解行波管非线性方程组（DOP853 + 三角恒等式极速版-输出段）"""
    y_start = result_y_ends
    y_span = (y_start, y_end)

    phi0_grid = np.linspace(0, 2 * np.pi, m, endpoint=False)
    delta_phi0 = 2 * np.pi / m

    n_values = np.arange(1, Space_cut)
    Rn_sqr_values = calc_Rn_sqr_values(beta_space, Space_cut, r_beam, Fill_Rate)

    state0 = np.zeros(4 + 2 * m)
    state0[0] = result_A_ends
    state0[1] = result_dA_dy
    state0[2] = result_theta
    state0[3] = result_dtheta_dy
    state0[4 : 4 + m] = result_u_finnal
    state0[4 + m : 4 + 2 * m] = result_phi_finnal

    def ode_system(y, state):
        """ODE系统定义"""
        A, dA_dy, theta, dtheta_dy = state[0], state[1], state[2], state[3]
        u = state[4 : 4 + m]
        phi = state[4 + m : 4 + 2 * m]

        denominator = 1 + 2 * C * u
        sum_cos = np.sum(np.cos(phi) / denominator) * delta_phi0
        sum_sin = np.sum(np.sin(phi) / denominator) * delta_phi0

        term1 = A * ((1 / C - dtheta_dy) ** 2 - ((1 + C * b) / C) ** 2)
        rhs1 = (1 + C * b) / (np.pi * C) * (sum_cos + 2 * C * d * sum_sin)
        d2A_dy2 = term1 + rhs1

        term_theta = (1 + C * b) / (np.pi * C) * (sum_sin - 2 * C * d * sum_cos)
        d2theta_dy2 = (term_theta - 2 * dA_dy * (dtheta_dy - 1 / C)) / A + 2 * d / C * (
            1 + C * b
        ) ** 2

        # 空间电荷积分核：先按源点 j 的 (1+2Cu_j) 加权，再对 j 求和
        n_phi = n_values[:, np.newaxis] * phi[np.newaxis, :]
        sin_mat = np.sin(n_phi)
        cos_mat = np.cos(n_phi)
        weighted_sin = sin_mat / denominator[np.newaxis, :]
        weighted_cos = cos_mat / denominator[np.newaxis, :]
        S_n = np.sum(weighted_sin, axis=1)  # (Space_cut,) = Σ_j sin(nφj)/den_j
        C_n = np.sum(weighted_cos, axis=1)  # (Space_cut,) = Σ_j cos(nφj)/den_j
        coeff = Rn_sqr_values * delta_phi0 / (2 * np.pi * n_values)
        F1z_integral = ((coeff * S_n) @ cos_mat - (coeff * C_n) @ sin_mat)

        term_u = (
            A * (1 - C * dtheta_dy) * np.sin(phi)
            - C * dA_dy * np.cos(phi)
            - ((wp_w / C) ** 2) / (1 + C * b) * F1z_integral
        )
        du_dy = term_u / denominator

        dphi_dy = (2 * u) / (1 + 2 * C * u) - dtheta_dy

        d_state = np.zeros_like(state)
        d_state[0] = dA_dy
        d_state[1] = d2A_dy2
        d_state[2] = dtheta_dy
        d_state[3] = d2theta_dy2
        d_state[4 : 4 + m] = du_dy
        d_state[4 + m : 4 + 2 * m] = dphi_dy
        return d_state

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

    final_derivatives = ode_system(y_values[-1], state_values[:, -1])
    dphi_dy_final = final_derivatives[4 + m : 4 + 2 * m]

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
        "dphi_dy": dphi_dy_final,
    }


def solveTWTNOLINE_Drift(
    C,
    b,
    d,
    wp_w,
    beta_space,
    r_beam,
    Fill_Rate,
    m,
    result_y_ends,
    result_A_ends,
    result_dA_dy,
    result_theta,
    result_dtheta_dy,
    result_u_finnal,
    result_phi_finnal,
    y_end,
    Space_cut,
    N_steps=1000,
):
    """四阶龙格库塔法求解行波管非线性方程组（DOP853 + 三角恒等式极速版-漂移段）"""
    y_start = result_y_ends
    y_span = (y_start, y_end)

    phi0_grid = np.linspace(0, 2 * np.pi, m, endpoint=False)
    delta_phi0 = 2 * np.pi / m

    n_values = np.arange(1, Space_cut)
    Rn_sqr_values = calc_Rn_sqr_values(beta_space, Space_cut, r_beam, Fill_Rate)

    state0 = np.zeros(4 + 2 * m)
    state0[0] = result_A_ends
    state0[1] = result_dA_dy
    state0[2] = result_theta
    state0[3] = result_dtheta_dy
    state0[4 : 4 + m] = result_u_finnal
    state0[4 + m : 4 + 2 * m] = result_phi_finnal

    def ode_system(y, state):
        """ODE系统定义（漂移区）"""
        A, dA_dy, theta, dtheta_dy = state[0], state[1], state[2], state[3]
        u = state[4 : 4 + m]
        phi = state[4 + m : 4 + 2 * m]

        denominator = 1 + 2 * C * u

        d2A_dy2 = 0
        d2theta_dy2 = 0

        # 空间电荷积分核：先按源点 j 的 (1+2Cu_j) 加权，再对 j 求和
        n_phi = n_values[:, np.newaxis] * phi[np.newaxis, :]
        sin_mat = np.sin(n_phi)
        cos_mat = np.cos(n_phi)
        weighted_sin = sin_mat / denominator[np.newaxis, :]
        weighted_cos = cos_mat / denominator[np.newaxis, :]
        S_n = np.sum(weighted_sin, axis=1)  # (Space_cut,) = Σ_j sin(nφj)/den_j
        C_n = np.sum(weighted_cos, axis=1)  # (Space_cut,) = Σ_j cos(nφj)/den_j
        coeff = Rn_sqr_values * delta_phi0 / (2 * np.pi * n_values)
        F1z_integral = ((coeff * S_n) @ cos_mat - (coeff * C_n) @ sin_mat)

        term_u = 0 - ((wp_w / C) ** 2) / (1 + C * b) * F1z_integral
        du_dy = term_u / denominator

        dphi_dy = (2 * u) / (1 + 2 * C * u) - dtheta_dy

        d_state = np.zeros_like(state)
        d_state[0] = dA_dy
        d_state[1] = d2A_dy2
        d_state[2] = dtheta_dy
        d_state[3] = d2theta_dy2
        d_state[4 : 4 + m] = du_dy
        d_state[4 + m : 4 + 2 * m] = dphi_dy
        return d_state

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

    final_derivatives = ode_system(y_values[-1], state_values[:, -1])
    dphi_dy_final = final_derivatives[4 + m : 4 + 2 * m]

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
        "dphi_dy": dphi_dy_final,
    }

def calc_Rn_sqr_values(beta_space, Space_cut, r_beam, Fill_Rate):
    n_values = np.arange(1, Space_cut)
    beta_n_values = beta_space*n_values
    a = r_beam * Fill_Rate

    Iv0_beta_n_a = iv(0, beta_n_values * a)
    Iv1_beta_n_r_beam = iv(1, beta_n_values * r_beam)
    Kv0_beta_n_a = kv(0, beta_n_values * a)
    Kv1_beta_n_r_beam = kv(1, beta_n_values * r_beam)

    Bes_values = Iv1_beta_n_r_beam * Kv0_beta_n_a + Iv0_beta_n_a * Kv1_beta_n_r_beam
    Rn_sqr_values = 1 - (n_values * beta_space * r_beam * Bes_values) / Iv0_beta_n_a
    return Rn_sqr_values