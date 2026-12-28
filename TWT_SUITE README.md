# TWT_SUITE

[![Latest Release](https://img.shields.io/github/v/release/HYH1319/TWT_SUITE?label=Latest%20Release&color=0052cc)](https://github.com/HYH1319/TWT_SUITE/releases)
[![Speedup](https://img.shields.io/badge/Speedup-10~100%C3%97%20vs%20CST%20PIC-2e7d32)](#核心性能与科研优势)
[![Accuracy](https://img.shields.io/badge/In--Band%20Avg%20Error-%3C10%25-1565c0)](#核心性能与科研优势)
[![Acceleration](https://img.shields.io/badge/Backend-NumPy%20%2B%20Numba%20JIT-ff8f00)](#重要版本动态)

**TWT_SUITE** 是一套面向毫米波与太赫兹行波管（TWT）高频注波互作用的**线性小信号分析、非线性大信号求解、复杂混合色散建模及多目标全局优化**科研计算套件，完整覆盖圆形电子束（Circular Beam）与带状电子束（Sheet Beam）体系。

> [!IMPORTANT]
> **🚀 重要版本动态**
> - **最新版本 `2612`（当前推荐）**：正式引入 **Numba JIT 加速模块**（`NolineTheroy_VSBEAM-NUMBA_ACC`），在特定计算密集场景下带来极大性能提升；新增引导优化（Guided Opt）、统一启动器（TWT Launcher Studio）及 SWS/PIC 稳定性分析工具，并完成了多项底层数值与逻辑 Bug 修复。
> - **里程碑版本 `2604`**：完成底层求解器架构级重构，实现了**革命性的性能进步**，大幅提升整体运行效率。
>
> 👉 [**点击前往 Releases 页面下载发行版与查看完整更新日志**](https://github.com/HYH1319/TWT_SUITE/releases)

---

## 核心性能与科研优势

与三维粒子仿真软件（如 CST Particle Studio PIC）及传统一维大信号程序相比，本套件在计算效率、工程精度与复杂慢波结构建模能力上具备显著优势：

| 对比维度 | 对比基准 | TWT_SUITE 表现与优势 |
| :--- | :--- | :--- |
| **计算速度** | 3D PIC 仿真（CST） | **提速 10–100 倍**，支持多核并行扫频与大规模全局寻优迭代 |
| **工程精度** | 3D PIC 仿真（CST） | **带内平均误差稳定控制在 10% 以内**，满足快速设计与物理趋势预测需求 |
| **数值性能** | 同类一维大信号程序 | 计算精度保持同一水准，凭借 `2604` 底层重构与 `2612` **Numba JIT 加速**，具备显著的计算性能优势 |
| **功能覆盖** | 同类一维大信号程序 | 原生支持**色散强突变结构（VF）**与**变周期/变色散/变耦合/变填充极端混合结构（MUTILSESAN）**，内置 **CMA-ES / DDE / MODE / MORVEA / Guided Opt** 多频点优化引擎 |

---

## 系统分层架构与调用流程图

本套件的大信号非线性模块严格遵循 **“底层物理求解器 → 场景封装计算层 → 上层可视化与优化交互层”** 的三层解耦架构。以下以圆形束非线性体系（`NolineTheroy_VCBEAM`）为例展示完整的数据流与调用关系（带状束 `VSBEAM` 与 `VSBEAM-NUMBA_ACC` 遵循完全一致的分层范式）：

```mermaid
flowchart TB
    %% 科研风格配色方案
    classDef layerBox fill:#f8fafc,stroke:#94a3b8,stroke-width:1.5px,color:#0f172a
    classDef guiNode fill:#eff6ff,stroke:#2563eb,stroke-width:1.5px,color:#1e3a8a
    classDef midNode fill:#f0fdf4,stroke:#16a34a,stroke-width:1.5px,color:#14532d
    classDef coreNode fill:#fffbeb,stroke:#d97706,stroke-width:1.5px,color:#78350f
    classDef optNode fill:#faf5ff,stroke:#7c3aed,stroke-width:1.5px,color:#4c1d95

    subgraph L3 ["Layer 3 · 上层交互、并行扫频与全局优化层 (PyQt GUIs & Optimization Engines)"]
        direction LR
        G1["<b>单频点深度分析 GUI</b><br/>PYQT_MAINGUI_SINGLE_FREQUNCY_*.py<br/>相空间 / 速度分布 / 振幅与功率演化"]:::guiNode
        G2["<b>多核并行扫频 GUI</b><br/>PYQT_NOLine__MAINGUI_MIXD_WITH_PVT-VCEAM_SUPER.py<br/>宽带幅频特性与饱和输出快速评估"]:::guiNode
        G3["<b>多频点 PVO/PVT 全局优化 GUI</b><br/>PYQT_NOLine__PVTOPT-MUTILFREQ-CMA_ES-VCBEAM-DEV.py<br/>集成 CMA-ES / DDE / MODE / MORVEA"]:::optNode
        G4["<b>双突变色散扫频与优化 GUI</b><br/>PYQT_NOLine__MAINGUI_MIXD_WITH_PVT-VCBMUTILPLY_VF.py<br/>PYQT_NOLine__PVTOPT-DDE_AL_*_VFDEVS.py"]:::guiNode
        G5["<b>极端混合色散配套 GUI</b><br/>PYQT_NOLine__MAINGUI_MIXD_WITH_PVT-VCBMUTILPLY_VMUTILSESAN-SUPER.py<br/>多段变参幅频特性联合仿真"]:::guiNode
    end

    subgraph L2 ["Layer 2 · 物理场景封装与多段调度计算层 (Scenario Encapsulation & MainCall)"]
        direction LR
        M1["<b>常规与标准相速跳变场景</b><br/>Noline_GAIN_MAINCALL_VCBEAMCORE_*.py<br/>均匀段 / 漂移段 / 衰减段 / 常规 PVT 拼接"]:::midNode
        M2["<b>双混合强突变色散场景 (VF)</b><br/>Noline_GAIN_MAINCALL_VCBMULTIPLIER_CORE_MIXED_WITH_PVT.py<br/>前段强耦合 + 后段折叠波导等色散剧烈跳变结构"]:::midNode
        M3["<b>极端复杂多段混合场景 (MUTILSESAN)</b><br/>Noline_GAIN_MAINCALL_VCBMULTIPLIER_MUTILSESAN_CORE_MIXPVT_SUPER.py<br/>变周期 / 变色散 / 变耦合阻抗 / 变填充比复合建模"]:::midNode
    end

    subgraph L1 ["Layer 1 · 底层大信号物理内核与基础参数库 (Core Solvers & Physics Kernels)"]
        direction LR
        C1["<b>非线性注波互作用核心求解器</b><br/>_TWT_CORE_NOLINE_COMPLEX_VSUPER_MIX_VFTSS.py<br/>(及 _VFTSSM / _VFTSS_T 变体；带状束对应 _NUMBAOPT.py)<br/>一维大信号工作方程与空间电荷场谐波积分"]:::coreNode
        C2["<b>基础物理参数与色散计算库</b><br/>TWT_CORE_SIMP.py / TWT_CORE_SIMP_SEB.py<br/>皮尔斯参量 C / 空间电荷参量 QC / 非同步参量 b / 损耗 d"]:::coreNode
    end

    %% 层级调用关系
    G1 --> M1
    G2 --> M1
    G3 --> M1
    G4 --> M2
    G5 --> M3

    M1 --> C1
    M2 --> C1
    M3 --> C1
    M1 -.-> C2
    M2 -.-> C2
    M3 -.-> C2

    class L3,L2,L1 layerBox
```

---

## 核心模块与物理场景映射详解

为便于科研人员快速定位脚本与二次开发，下表列出各层级代表性文件及其对应的物理建模场景：

| 层级 | 核心文件 / 命名模式 | 物理功能与适用场景 |
| :--- | :--- | :--- |
| **底层内核** | `_TWT_CORE_NOLINE_COMPLEX_VSUPER_MIX_VFTSS.py`<br/>`TWT_CORE_SIMP.py`（圆形束） / `TWT_CORE_SIMP_SEB.py`（带状束） | 大信号互作用底层求解引擎与行波管基础物理参数（$C, Q, b, d$ 等）计算核心。在 `NUMBA_ACC` 目录中已替换为 `@njit` 编译加速内核（`*_NUMBAOPT.py`）。 |
| **中层封装** | `Noline_GAIN_MAINCALL_VCBEAMCORE_*.py` | 面向常规圆形束行波管的多段拼接计算函数，涵盖单段、含漂移段/衰减段（`Drift`/`ATTU`）及标准相速跳变（`PVT`）结构。 |
| **中层封装** | `Noline_GAIN_MAINCALL_VCBMULTIPLIER_CORE_MIXED_WITH_PVT.py` | **双混合强突变色散专用求解封装**。专门处理前后段慢波结构发生剧烈色散跳变的复合器件（例如：前段强耦合慢波结构 + 后段折叠波导）。 |
| **中层封装** | `Noline_GAIN_MAINCALL_VCBMULTIPLIER_MUTILSESAN_CORE_MIXPVT_SUPER.py` | **极端复杂混合色散求解封装**。支持多段完全不同的色散特性、变周期、变耦合阻抗与变电子束填充比等复杂组合的幅频特性求解。 |
| **上层应用** | `PYQT_MAINGUI_SINGLE_FREQUNCY_*` | **单频点物理诊断 GUI**。输出轴向功率/增益演化、电子相空间轨迹、速度分布及相位聚束演化图谱。 |
| **上层应用** | `PYQT_NOLine__MAINGUI_MIXD_WITH_PVT-VCEAM_SUPER.py` | **多核并行扫频 GUI**。面向常规及 PVT 结构的全频带功率、增益与电子效率快速扫描。 |
| **上层应用** | `PYQT_NOLine__PVTOPT-MUTILFREQ-CMA_ES-VCBEAM-DEV.py` | **多频点相速优化（PVO/PVT）引擎**。基于 **CMA-ES**（同目录亦提供 **DDE**、**MODE**、**MORVEA**）实现宽带高效率/高功率带宽积全局寻优。 |
| **上层应用** | `PYQT_NOLine__MAINGUI_MIXD_WITH_PVT-VCBMUTILPLY_VMUTILSESAN-SUPER.py` | `Noline_GAIN_MAINCALL_VCBMULTIPLIER_MUTILSESAN_CORE_MIXPVT_SUPER.py` 的**专用配套可视化 GUI**，用于极端复杂混合色散结构的交互式建模与扫频分析。 |

---

## 特殊模块与命名规范说明

在浏览或调用各模块脚本时，可通过文件名关键字快速识别其物理定位：

* **`MULTIDESP` / `MULTIP`（混合色散体系）**
  专门面向**变耦合阻抗、变周期、变色散、变填充比**等极端复杂慢波结构的扫频与优化：
  * **`MUTILSESAN`**：用于解决包含**多段不同色散与耦合特性**的行波管幅频特性联合分析。
  * **`VF`**：重点针对**双段色散强突变结构**（如前段强耦合结构衔接后段折叠波导）。
* **`NUMBA`（加速优化版）**
  基于 Numba JIT 编译优化的大信号计算核心与优化框架，在特定计算密集型场景下具备显著加速效果。
* **`HARMONIC`（谐波模块）**
  位于 `CBEAM_HARMOIC_TH-DEV/`，用于谐波互作用探索。**当前版本功能非常粗糙，仅作实验性参考。**
* **`OLD`（归档包）**
  包含历史遗留或已废弃的旧版代码，不建议在新项目中直接使用。

---

## 仓库目录全景

```text
TWT_SUITE/
├── LineTheroy/                     # 线性小信号理论：色散特征方程求解、小信号增益分析与增益-带宽积优化 GUI
├── NolineTheroy_VCBEAM/            # 圆形电子束（Circular Beam）大信号非线性体系
│   ├── CicularBEAM_THEROY/         #   ├── VFSOLVER（单频/并行扫频）与 VFSOLVER-MUTLFREQ（多频优化）
│   ├── CBEAM_MULTIDESP_THEROY/     #   ├── 混合色散与色散强突变（MUTILSESAN / VF）专用模块
│   └── CBEAM_HARMOIC_TH-DEV/       #   └── 谐波互作用实验性模块（⚠️ 当前功能尚较粗糙，仅作探索参考）
├── NolineTheroy_VSBEAM/            # 带状电子束（Sheet Beam）大信号非线性体系
│   ├── UNIVERSAL-ALGORITHM-DEV/    #   ├── 通用大信号求解器与多频优化（CMA-ES / DDE / MODE / MORVEA）
│   ├── UNIVERSAL-MULTIP-DEV/       #   ├── 带状束混合色散与强突变色散模块
│   └── NolineTheroy_VSBEAM_OLD.7z  #   └── [已归档] 历史过期旧版代码
├── NolineTheroy_VSBEAM-NUMBA_ACC/  # 🔥 [2612 核心亮点] 带状束 Numba JIT 加速引擎、Guided Opt 与 RVEA 核心
└── Tools/                          # 工程辅助分析工具链与统一启动器
    ├── NEW/TWT_Launcher_Rewrite/   #   ├── TWT Launcher Studio（含预编译 .exe），支持套件统一管理与工作流编排
    ├── NEW/sws_pic_suite/          #   ├── 慢波结构（SWS）与 PIC 仿真数据后处理、稳定性分析套件
    └── PPM.py / Calc_Beam_* / ...  #   └── 周期永磁（PPM）聚焦设计、等效束参量与 C/N 计算、CSV 数据合并工具
```