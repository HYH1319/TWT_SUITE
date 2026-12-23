# twt_core.py（核心计算模块）
import math as m
import numpy as np
from scipy.special import iv, kv, jv  # 仅导入贝塞尔函数
from scipy.optimize import root
from _TWT_CORE_NOLINE_COMPLEX_VSUPER_MIX_VFTSS_T import calc_Rn_sqr_values


def simple_calculation(
    I, V, Kc, Loss_perunit, p_SWS, N_unit, w, t, Fill_Rate, f0_GHz, Vpc
):
    try:
        # 单位转换
        p_SWS *= 1e-3  # mm转m
        w *= 1e-3
        t *= 1e-3
        # ========== 核心计算逻辑（与图片严格一致） ==========

        # 计算C = (I*Kc/(4V))^(1/3) （图片公式4）
        C = m.pow(I * Kc / (4 * V), 1 / 3)

        # 计算omega和Wq （图片等离子体频率公式）
        f0_Hz = f0_GHz * 1e9
        omega = 2 * m.pi * f0_Hz

        yita = 1.7588e11
        erb = 8.854e-12
        S = (w * t * m.pi) / 4

        Vec = Vpc_calc(V)  # 归一化电子速度Vec
        Ue = Vec * 299792458
        numerator = I * yita
        denominator = S * erb * np.sqrt(2*yita*V)
        Wp = np.sqrt(numerator / denominator)

        # 计算电子波数Beta_e,gamma0与束流归一化尺寸
        beta_e = omega / Ue  # 电子波数Beta_e

        K_wave = omega / 299792458
        gamma0 = np.sqrt(beta_e**2 - K_wave**2)

        r_beam = np.sqrt((w * t / 4))  # 束流归一化尺寸

        # 计算非同步参量b
        b = 1 / C * (Vec - Vpc) / Vpc  # 非同步参量b
        # 慢空间电荷波数Beta_Space
        beta_Space = beta_e  # (omega-Wp) / (Vec * 299792458)
        # 计算等离子体频率降Fn
        ##圆形束流等离子体频率降特征方程-特征值数值求解
        if Fill_Rate == 1:
            Fn_tmp = 2.405 / r_beam  # 圆形束流等离子体频率降特征方程-特征值
        else:
            Fn_tmp = calculate_R(gamma_0=gamma0, a=r_beam * Fill_Rate, b=r_beam)
        Fn = 1 / np.sqrt(1 + m.pow((Fn_tmp / beta_e), 2))

        R = np.sqrt(calc_Rn_sqr_values(beta_Space, 2, r_beam, Fill_Rate)[0])  # R=Fn

        # 计算N=beta_e*p_SWS/(2*m.pi) * N_unit （图片公式3）
        N = beta_e * p_SWS / (2 * m.pi) * N_unit

        # 计算L = Loss/N （图片公式2）
        Loss = Loss_perunit * N_unit
        L = Loss / N
        # 计算d = 0.01836*L/C （图片公式2）
        d = 0.01836 * L / C

        # 空间电荷因子4QC
        Wq_over_omegaC_sq = (Fn * Wp / (omega * C)) ** 2

        return {
            "小信号增益因子C": C,
            "互作用长度N": N,
            "慢波线单位互作用长度损耗L": L,
            "损耗因子d": d,
            "等离子体频率降低因子Fn": Fn,
            "等离子体频率Wp": Wp,
            "空间电荷参量4QC": Wq_over_omegaC_sq,
            "非同步参量b": b,
            "归一化电子速度Vec": Vec,
            "束流归一化尺寸r_beam": r_beam,
            "beta_Space": beta_Space,
            "Rowe特征值R": R,
        }

    except Exception as e:
        raise ValueError(f"计算错误: {str(e)}")


def calculate_R(gamma_0, a, b):
    def equation(T, b, a, gamma0):
        Tb = T * b
        gamma0b = gamma0 * b
        gamma0a = gamma0 * a

        # 左侧计算
        J0 = jv(0, Tb)
        J1 = jv(1, Tb)
        lhs = -Tb * J1 / J0

        # 右侧计算
        numerator = gamma0b * (
            iv(1, gamma0b) * kv(0, gamma0a) + iv(0, gamma0a) * kv(1, gamma0b)
        )
        denominator = iv(0, gamma0b) * kv(0, gamma0a) - iv(0, gamma0a) * kv(0, gamma0b)
        rhs = numerator / denominator

        return lhs - rhs

    initial_guess = 1.0  # 初始猜测值

    # 求解
    sol = root(equation, initial_guess, args=(b, a, gamma_0))
    return sol.x[0]


def Vpc_calc(U):
    gamma = U / 5.11e5
    Vp_c = 1 * m.pow(1 - 1 / m.pow(1 + gamma, 2), 0.5)

    return Vp_c


if __name__ == "__main__":
    # 计算物理参数
    inputP = [
        0.3,  # I: Any
        23000,  # V: Any
        3.9233239681172103,  # Kc: Any
        0,  # Loss: Any
        0.5,  # p_SWS: Any
        32,  # N_unit: Any
        0.2,  # w: Any
        0.2,  # t: Any
        1,  # Fill_Rate: Any
        211,  # f0_GHz: Any
        0.2893778968136611,  # Vpc: Any
    ]
    print(simple_calculation(*inputP))
