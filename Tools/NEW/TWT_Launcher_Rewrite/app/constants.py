"""全局常量：应用信息、默认目录、图标与描述规则。"""
from __future__ import annotations

import re

APP_NAME = "TWT Launcher Studio"
APP_TITLE = "行波管计算程序工作台"
APP_SUBTITLE = "TWT Computation Suite Launcher"
APP_VERSION = "3.1.9"

# 默认程序根目录（可在设置中修改）
DEFAULT_BASE_PATH = r"E:\Documents\Coding\Python_TWT_EXE\TWT可执行程序"

# 启动器自身，扫描时忽略，避免“启动器启动启动器”
SKIP_EXE_NAMES = {"twt_laucher.exe", "twt_launcher.exe", "twt_launcher_studio.exe"}

# 大标签页识别：形如 “0-数据前处理”“1-线性理论” 的一级功能阶段目录
STAGE_DIR_RE = re.compile(r"^\s*\d{1,2}\s*[-_—.、)）]\s*(.+)$")

# 大标签页的标题与副标题（key 为相对路径，使用 / 分隔）
TAB_META = {
    "EOS": ("⚛️", "电子光学系统 · 电子枪、磁系统与结果后处理"),
    "HF/0-数据前处理": ("🧾", "HFSS / CST 仿真数据整理与等效束参数计算"),
    "HF/1-线性理论": ("📈", "小信号线性理论、增益带宽乘积优化与同步频点计算"),
    "HF/2-圆形束大信号": ("⭕", "圆形束（普通 / 混合色散 / 谐波倍频）大信号分析"),
    "HF/3-带状束流大信号": ("▬", "带状束（普通 / 混合色散 / 谐波倍频）大信号分析"),
}

DEFAULT_TAB_ICON = "📁"

# 图标匹配规则：按顺序命中第一个即用
ICON_RULES = [
    (("后处理", "hfss", "cst", "advance"), "🧾"),
    (("优化器", "优化", "opt"), "🎯"),
    (("相速", "相位速度", "pvt"), "🎛️"),
    (("全频域", "扫频", "频域分析"), "📊"),
    (("线性", "linear"), "📈"),
    (("大信号", "非线性", "nonline"), "📡"),
    (("谐波", "harmonic", "倍频"), "🌀"),
    (("混合色散", "色散", "dispersion", "mixd"), "〰️"),
    (("圆形", "circular"), "⭕"),
    (("带状", "sheet", "ribbon"), "▬"),
    (("电子枪", "gun", "皮尔斯"), "🔫"),
    (("磁场", "磁系统", "ppm", "pcm", "magnet"), "🧲"),
    (("容差", "particle"), "🧪"),
    (("工具", "tool", "calc", "计算器"), "🧮"),
    (("束", "beam", "电子光学"), "⚛️"),
]
DEFAULT_ICON = "🔬"

# 描述片段规则：(关键词, 领域名, 功能名)
DESC_RULES = [
    (("hfss数据后处理", "hfss数据后处理_simple"), "HFSS 数据", "数据表后处理"),
    (("hfss_cst", "advance"), "HFSS / CST", "数据后处理（高级）"),
    (("数据后处理", "数据前处理"), "仿真数据", "数据整理与后处理"),
    (("相速度跳变", "pvt系数"), "相速度跳变", "PVT 系数计算"),
    (("等效节电常数", "等效介电常数", "equiperb"), "电子束", "等效介电常数计算"),
    (("线性理论频域优化", "gainfreqproduct"), "线性理论", "增益带宽乘积优化"),
    (("单频点线性理论", "vclassic"), "线性理论", "单频点同步计算"),
    (("线性理论频域计算器", "line_gain_main"), "线性理论", "频域增益计算"),
    (("线性理论单频点计算器", "mixd-simple"), "线性理论", "单频点增益计算"),
    (("多频点全周期相速优化", "pvtopt-mutilfreq"), "全周期相速度", "多频点功率优化"),
    (("单频点全周期相速优化", "pvtopt-ddeal", "pvtopt-dde"), "全周期相速度", "单频点功率优化"),
    (("单频点分析", "single_frequncy", "单频点计算", "单频点"), "大信号", "单频点分析"),
    (("全频域分析器", "全频域分析", "扫频分析", "频域分析器"), "大信号", "全频域扫频分析"),
    (("电子枪", "pierced_gun"), "电子光学", "皮尔斯电子枪设计"),
    (("ppm磁系统", "ppm_gui"), "磁系统", "PPM 轴线磁场分析"),
    (("pcm磁场", "billio_mag"), "磁系统", "PCM 磁场初步设计"),
    (("横向磁场", "calc_ex_space"), "磁系统", "带状束横向磁场计算"),
    (("容差分析结果后处理", "eos_result_process"), "电子光学", "容差分析结果后处理"),
    (("particleglmd",), "电子光学", "粒子轨迹可视化"),
    (("fn_need", "sheet_beam_fn"), "带状束", "Fn 需求计算"),
    (("useful_tool", "cn_calc"), "通用", "工程计算辅助工具"),
]

# 大标签页的默认优先顺序提示（同名前缀仍按自然序）
TAB_ORDER_HINT = ["EOS", "HF"]
