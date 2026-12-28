# -*- coding: utf-8 -*-
"""
行波管引导优化器入口 (PyQt5)。

运行:
    python PYQT_NOLine__GUIDED_OPT_VCBEAM_GUI.py

本文件故意保持轻量: multiprocessing 在 Windows 上 spawn 子进程时会重新导入
主脚本, 这里只导入 GUIDED_OPT_CORE (用于静音/统一物理核心并设置 sys.path),
不导入 PyQt5 / matplotlib / 界面类, 因此优化 worker 启动更快也更稳定。

界面与算法:
    GUIDED_OPT_UI.py     新布局: 顶部菜单/工具栏 + 左侧项目导航树 + 中间单页属性
                         编辑 + 右侧曲线/日志/最终报告/候选/Pareto + 状态栏
    GUIDED_OPT_CORE.py   色散表 / 步骤①~⑤ / RVEA 封装 / 报告与导出
    ../rvea/RVEA_CORE_UNIMODAL.py
                        本仓库的 RVEA 计算核心 (单峰周期约束可开关)

本仓库对优化器的微调:
    - 新增可选单峰约束: RVEAConfig.unimodal=True (界面默认勾选) 时, 每次评估前
      只用 PAVA 把**可调段 p** 投影为“先单调增加、后单调减少”的单峰序列
      (repair_unimodal); 衰减/漂移段 p 固定, 不参与投影;
    - 衰减段 N/p 固定: 步骤①不缩放衰减段 N, 步骤④只优化正常段 p,
      步骤⑤末端 N 微调和步骤⑥手动 N 都不改衰减段;
    - 互作用段锁定: 在“高级: 周期离散化”的锁定互作用段输入框填离散后 N9/p9 索引
      (0 开始, 逗号分隔); 锁定段从步骤③后与衰减段一样固定 N/p, 步骤④/⑤/⑥不改;
    - 取消“单峰约束”复选框后, unimodal=False, 按原版 RVEA 搜索 (可调段 p 任意形状);
    - 优化器仍只优化可调段 p, 目标/算法/接口与原版一致; 原始 CORE 仍保留作参考。

随机数:
    RVEA 是随机进化算法; 界面默认固定随机种子 2024 (结果可复现), 数值种子输入已
    从主界面移除。高级设置里可取消“固定随机种子”以获得每次随机起点。

主GUI配置目录:
    单文件版默认优先读 exe 同级 config/，找不到再用打包内置资源；界面可手动
    选择任意含 TWT_Config_*.json 的目录（或项目根），也支持 --config-dir PATH
    和环境变量 TWT_GUIDED_CONFIG_DIR。

快速说明:
  1) 一键执行: ① 用色散表设计 Ve0/N0 (小信号线性最大增益 = Gneed+lin_margin,
     以 A 在峰值左侧 -3 dB 为经验偏好、按全带起伏选择 V; 只缩放正常段 N)
     → ② 校核 A/B/C 并可能按 Kc(A)/2 推荐新 C
     → ③ 正常段按 6 周期一块离散, 衰减段 N/p 保留并重映射索引, 核对响应一致
     → ④ 用 RVEA 只优化可调段 p (衰减段和用户互作用锁定段 p 固定)
     (默认 50 代, 分区数 p=12 → 91 参考向量, 单峰约束默认开) → ⑤ 全表加密
     扫频、平坦度/光滑度检查、报告。
  2) 步骤⑥: 可微调末端 N 或 V, 重新优化或仅重新扫频。
"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

# 必须尽早导入: 它会把 core/ 和 rvea/ 加入搜索路径, 使扫描器与优化器使用
# 同一套 sheet-beam 物理核心, 并把物理核心的 print 静音。
import GUIDED_OPT_CORE  # noqa: F401,E402


def main():
    from GUIDED_OPT_UI import run
    run()


if __name__ == "__main__":
    main()
