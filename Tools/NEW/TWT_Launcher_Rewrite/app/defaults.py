"""内置默认数据：标准工作流预设。"""
from __future__ import annotations

import os

from .constants import DEFAULT_BASE_PATH
from .models import Workflow, WorkflowStep


def _p(*parts: str) -> str:
    return os.path.join(DEFAULT_BASE_PATH, *parts)


CIRCULAR_SUPER_WORKFLOW_ID = "preset-circular-multifreq-standard"

CIRCULAR_SUPER_STEPS = [
    WorkflowStep(
        title="数据前处理 · 生成数据表 A",
        path=_p("HF", "0-数据前处理", "HFSS数据后处理_Simple.exe"),
        hint=(
            "提示用户操作：启动「HFSS 数据后处理（Simple）」，导入 HFSS 导出的仿真数据并完成数据后处理，"
            "得到后续计算所需的数据表 A（色散特性、耦合阻抗等）。完成后请记录数据表 A 的保存路径与文件名。"
        ),
        note="产出：数据表 A",
    ),
    WorkflowStep(
        title="线性理论频域优化 · 收敛工作电压 Ve",
        path=_p(
            "HF",
            "1-线性理论",
            "单端行波管线性理论频域优化器_PYQT_Line_GainFreqProductOPT_SINGLE-PYQT.exe",
        ),
        hint=(
            "提示用户操作：将数据表 A 载入「单端行波管线性理论频域优化器」，以工作电压 Ve 为优化变量，"
            "使双边增益收敛，并使「增益带宽乘积 G·B」达到最大。完成后记录最优工作电压 Ve。"
        ),
        note="产出：最优工作电压 Ve",
    ),
    WorkflowStep(
        title="单频点同步计算 · 确定完全同步频点 M",
        path=_p("HF", "1-线性理论", "单频点线性理论计算器Line_Gain_GUI_VCLASSIC-PYQT5.exe"),
        hint=(
            "提示用户操作：将上一步优化得到的工作电压 Ve 输入「单频点线性理论计算器」，"
            "计算同步条件并确定完全同步频点 M（中心频率）。完成后记录频点 M 的数值。"
        ),
        note="产出：同步频点 M",
    ),
    WorkflowStep(
        title="大信号扫频 · 定位 Ma / M / Mb 三频点",
        path=_p(
            "HF",
            "2-圆形束大信号",
            "普通圆形束行波管",
            "Version_2026",
            "扫频分析",
            "多腔行波管全频域分析器_PYQT_NOLine__MAINGUI_MIXD_WITH_PVT-VCEAM_SUPER.exe",
        ),
        hint=(
            "提示用户操作：启动「多腔行波管全频域分析器」，输入优化后的工作电压 Ve 与数据表 A；"
            "以同步频点 M 的耦合阻抗为几何中心，选取三个频点 Ma、M、Mb，并调整优化周期数，"
            "使在指定输入功率 Pin 下 Ma、M、Mb 三个频点的输出功率到达第一个极小值。"
        ),
        note="产出：三频点 Ma、M、Mb 与优化周期数",
    ),
    WorkflowStep(
        title="多频点全周期相速度优化",
        path=_p(
            "HF",
            "2-圆形束大信号",
            "普通圆形束行波管",
            "Version_2026",
            "全周期相速度优化",
            "多腔行波管多频点全周期相速优化器_PYQT_NOLine__PVTOPT-MUTILFREQ-MORVEA_AL_VCBEAM-SUPER.exe",
        ),
        hint=(
            "提示用户操作：启动「多频点全周期相速优化器（MORVEA_AL_VCBEAM-SUPER）」，"
            "输入 Ma、M、Mb 三个频点的色散数据、耦合阻抗数据以及电子束电压、电流、填充比等固定参数，"
            "执行全周期相速度优化，使 Ma、M、Mb 三个频点的输出功率最大化。"
        ),
        note="产出：优化后的周期相速度分布",
    ),
]


def default_workflows() -> list[Workflow]:
    workflow = Workflow(
        name="圆形束行波管多频点全周期相速度优化标准流",
        description=(
            "从 HFSS 数据后处理到三频点全周期相速度优化的标准计算链路，"
            "适用于普通圆形束多腔行波管：生成数据表 A → 优化 Ve → 确定同步频点 M → 定位 Ma/M/Mb → 三频点相速优化。"
        ),
        steps=list(CIRCULAR_SUPER_STEPS),
        id=CIRCULAR_SUPER_WORKFLOW_ID,
        builtin=True,
    )
    workflow.normalize()
    return [workflow]
