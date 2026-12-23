# TWT_GUIDED_OPT_REPO — 行波管引导优化器（单峰约束可选 + 衰减段离散 + 工程化界面）

本文件夹是把引导优化流程**完整复制出来的独立仓库**：包含运行所需的全部代码、
物理核心、原始主 GUI / RVEA 代码参考、最新一份色散表配置，以及一个**新增的可选单峰
约束优化器文件**。原工作区 `VFSOLVER` / `VFSOLVER-MUTLFREQ` 里的文件没有被修改；那里原有的
引导程序仍使用原版 RVEA，本仓库内的引导程序使用新优化器。

本仓库相对上一版的四点更新：
1. **单峰约束改为可选项**：界面“④ 优化设置”里可勾选/取消（默认勾选）；
   取消后按原版 RVEA 搜索，p 可出现任意形状；
2. **界面重做**：顶部菜单/工具栏 + 左侧项目导航树 + 中间单页属性编辑 + 右侧结果视图/
   日志/最终报告/候选/Pareto，不再把所有参数叠在同一个滚动面板里；
3. **随机数处理**：主界面的“随机种子”数值输入已移除，默认固定种子 2024（结果可复现）；
   高级设置里可关闭“固定随机种子”，改用每次随机种子（日志记录）。原因见 3.4 节。
4. **衰减段处理**：正常段按块长（默认 6 周期）离散，衰减/漂移段原样保留；
   衰减段新索引按“它前面所有原始段展开后的子段数”重映射。离散后的所有扫频/优化
   一律使用映射后的 `section9`，原始结构仍用原始索引。例：
   `N=[18,1,36]`、衰减[1] → `N9=[6,6,6,1,6,6,6,6,6,6]`、衰减[3]；
   `N=[18,3,18,3,36]`、衰减[1,3] → 14 段、衰减[3,7]。
   **衰减段的 N 和 p 固定**：步骤①不缩放衰减段 N，步骤④只优化正常段 p，
   步骤⑤末端 N 微调和步骤⑥手动 N 都不改衰减段；旧的“总段数=9”模式已删除。

## 1. 目录结构

```
TWT_GUIDED_OPT_REPO/
├─ README.md                                  ← 本文件（新仓库说明）
├─ docs/                                      ← 新界面截图
├─ VFSOLVER/
│  ├─ PYQT_NOLine__GUIDED_OPT_VCBEAM_GUI.py   ← 入口（本次引导优化器）
│  ├─ GUIDED_OPT_UI.py                        ← 新 PyQt5 界面（导航树 + 属性页 + 工具栏）
│  ├─ GUIDED_OPT_CORE.py                      ← 算法核心（导入可选单峰优化器）
│  ├─ GUIDED_OPT_README.md                    ← 原引导程序说明 + 本仓库注记
│  ├─ RUN_GUIDED_OPT.bat                      ← 双击启动
│  ├─ Noline_GAIN_MAINCALL_VCBEAMCORE_SUPER_MIXPVT_SUPER.py
│  ├─ _TWT_CORE_NOLINE_COMPLEX_VSUPER_MIX_VFTSS_T.py
│  ├─ TWT_CORE_SIMP.py                         ← 本仓库引导程序使用的物理核心
│  ├─ PYQT_NOLine__MAINGUI_MIXD_WITH_PVT-VCEAM_SUPER.py   ← 原主 GUI（参考/可运行）
│  ├─ config/TWT_Config_20261224_001520.json   ← 最新主 GUI 配置（当前新设计；旧配置仍在同目录）
│  ├─ configUDF/, twt_config_autoload.json, 其他原始 .py
│  └─ ...
└─ VFSOLVER-MUTLFREQ/
   ├─ RVEA_CORE_UNIMODAL.py                    ★ 新增：可选单峰约束 RVEA 计算核心
   ├─ PYQT_NOLine__PVTOPT_MUTILFREQ_MORVEA_AL_VCBEAMS_CORE.py  ← 原版 CORE（参考）
   ├─ PYQT_NOLine__PVTOPT_MUTILFREQ_MORVEA_AL_VCBEAMS_GUI.py   ← 原版 RVEA GUI（参考）
   ├─ 其他原 optimizer variants / bulid 脚本
   ├─ TWT_CORE_SIMP.py, Noline_GAIN...py, _TWT_CORE...py  ← 原 MUTLFREQ 自带的物理核心
   ├─ config/, configUDF/
   └─ ...
```

复制范围：

- 两个原始目录顶层的全部 `.py` 文件；
- `VFSOLVER` 里的 `twt_config_autoload.json`、`configUDF/`，以及最新一份
  `config/TWT_Config_20261224_001520.json`；
- `VFSOLVER-MUTLFREQ` 里的 `config/`、`configUDF/`。
- 没有复制 `__pycache__/`、`desktop.ini`、`Results/`、`GUIDED_Results/`（输出数据）。
  你原来的 `VFSOLVER/GUIDED_Results/...` 结果仍留在原工作区，没有被覆盖或移动。

## 2. 运行

```powershell
cd E:\Documents\deepseek-harness\default-workspace\NolineTheroy_VCBEAM_DISSCUS\CicularBEAM_THEROY\TWT_GUIDED_OPT_REPO\VFSOLVER
python PYQT_NOLine__GUIDED_OPT_VCBEAM_GUI.py
```

或双击 `VFSOLVER\RUN_GUIDED_OPT.bat`。依赖与原程序相同：PyQt5、numpy、scipy、matplotlib。

新界面布局（参考常见工程软件的项目树 + 属性页 + 结果视图）：

- **顶部菜单/工具栏**：导入色散表、加载主GUI配置、一键执行、停止、保存结果、
  保存配置、使用说明；快捷键：`Ctrl+R` 运行、`Esc` 停止、`Ctrl+O` 导入、
  `Ctrl+L` 加载主配置、`Ctrl+S` 保存结果、`F1` 帮助。
- **左侧“项目导航”树**：“设计输入”下是 ① 色散耦合表 / ② 固定物理参数 /
  ③ 设计目标 / ④ 优化设置 / ⑥ 调整与重算；“结果”下是 结果摘要 / 运行日志 /
  最终报告 / 候选方案 / Pareto 方案 / 使用说明。一次只显示一个参数页，下方是
  “当前设计”摘要卡。
- **中间属性页**：只显示当前选中的那一页；色散表页可直接编辑表格，改完点
  “应用表格”（直接点“一键执行”也会自动应用）；数值参数用带单位的 SpinBox，
  避免手工输错。
- **右侧**：上方是增益/饱和 Pout 曲线，下方是运行日志、最终报告、候选方案、
  Pareto 方案、使用说明标签页。
- **底部状态栏**：当前阶段、RVEA 进度、进度条。
- **高级设置**：N 搜索范围、p 上下限倍率、α 步长、带宽校核/优化 Pin 选择、
  随机性/复现设置，默认折叠，点“显示高级设置”展开。

第一次启动会自动载入本仓库 `VFSOLVER\config\` 中最新的一份 `TWT_Config_*.json`
（当前为 20261224_001520，频段 84.5~117 GHz；旧配置仍保留在同目录）。

- 若在**原工作区**的主 GUI 里生成了更新的 `TWT_Config_*.json`，有两种用法：
  1. 把新配置复制到本仓库 `VFSOLVER\config\`，再点界面“从主GUI最新配置载入”；
  2. 或在“① 色散耦合表”页“导入 CSV / 从剪贴板粘贴 / 直接编辑”。
- 本仓库的结果保存到 `VFSOLVER\GUIDED_Results\`；主 GUI 的结果保存到
  `VFSOLVER\Results\`。
- 本仓库的 `VFSOLVER\PYQT_NOLine__MAINGUI...py` 是原主 GUI 副本，可从本仓库的
  `VFSOLVER` 运行以生成新的色散表配置（它会用同目录的 VFSOLVER 物理核心）。

### 界面预览

![新界面：色散表页](docs/ui_table.png)

![新界面：优化设置页（高级设置展开）](docs/ui_optimize.png)

（截图使用仓库示例配置；左侧“当前设计”摘要和右侧日志为实际运行界面。）

## 3. 优化器微调：`RVEA_CORE_UNIMODAL.py`

新文件在 `VFSOLVER-MUTLFREQ/RVEA_CORE_UNIMODAL.py`，由原
`PYQT_NOLine__PVTOPT_MUTILFREQ_MORVEA_AL_VCBEAMS_CORE.py` 复制后修改。原版 CORE 保留在
同一目录作参考；本仓库的 `GUIDED_OPT_CORE.py` 改为导入新文件。

### 3.1 改动内容

1. **物理核心显式固定为 `../VFSOLVER` 的物理核心**（与主扫描器/主 GUI 一致），
   避免优化器使用 MUTLFREQ 目录里不同公式的 `TWT_CORE_SIMP.py`。
2. **新增可选单峰周期约束**（PAVA 保序回归投影）：
   - 新增 `_pava_nondecreasing` / `_pava_nonincreasing` / `repair_unimodal` /
     `is_unimodal` / `unimodality_peak` / `unimodality_peak_range`。
   - `repair_unimodal(p, fixed_indices=...)` 对可调段逐个候选峰位 k：左侧做非减保序回归、
     右侧做非增保序回归，取两侧峰值较大者为峰，选出与原始 p 平方误差最小的单峰序列；
     固定段 p 原样保留。
   - 默认**峰位在内部**（`1 <= k <= n-2`），因此 p 的形状是“先单调不减、后单调不增”；
     已平坦的序列（如初始均匀 p）保持平坦。若传 `allow_endpoint_peak=True` 也允许
     纯单调递增/递减（峰在端点）。
   - 在不把 p 改坏的前提下，修复后的值始终落在原 p 的 `[min,max]` 内，所有值仍在
     优化边界内；已经是单峰的 p 是修复的不动点。
   - **固定段**：衰减/漂移段的 p 通过 `RVEAOptimizer` 里“上下界相等”的边界固定，
     `repair_unimodal(..., fixed_indices=...)` 只对可调段做 PAVA 投影，固定段原样保留；
     `is_unimodal` 等判定也只看可调段。
   - **开关**：`RVEAConfig.unimodal`（默认 `True`）。界面“④ 优化设置 → 周期约束”里的
     “单峰约束”复选框控制它；取消后 `unimodal=False`，优化器按原版 RVEA 搜索，不修复 p。
3. **评估前投影（仅当 `unimodal=True`）**：`RVEAOptimizer._evaluate_population(X)` 在
   构造评估任务前对每个个体调用 `repair_unimodal`，并原地写回 X；`evaluate_initial` 也先修复。
   这样：
   - 随机初始种群、SBX/PM 产生的后代都会被修复为单峰后再评估（只修可调段）；
   - 衰减/固定段 p 始终不变；Pareto 的 `pareto_pop`、`best_p_SWS` 中固定段保持原值；
   - 目标函数值对应的是修复后实际评估的 p，不是被丢弃的原始 p。
   - `unimodal=False` 时上述修复全部跳过（原版行为）。
4. **不带其它算法改动**：RVEA 的参考向量/APD/环境选择/SBX/PM/边界/目标数/接口都与
   原版一致；只是评估前按开关决定是否修复候选。
5. 运行日志会打印：
   - 启用：`单峰约束: 启用 (repair_unimodal 仅作用于可调段; ...; 衰减/固定段 p 保持...)`
   - 关闭：`单峰约束: 关闭 (按原版 RVEA 搜索, 不修复 p)`。

### 3.2 引导程序如何使用

`VFSOLVER/GUIDED_OPT_CORE.py` 现在：

- 导入 `RVEA_CORE_UNIMODAL` 的 `FreqParam/FixedParams/Coeffs/RVEAConfig/RVEAOptimizer/
  evaluate_single_point` 以及 `repair_unimodal/is_unimodal/unimodality_peak_range`；
- `GuideParams.unimodal` 传给 `RVEAConfig.unimodal`；
- 启用时：步骤④初始核对使用 `repair_unimodal(p9, fixed_indices=fixed9)` 的结果，与
  优化器的 `evaluate_initial` 一致；步骤⑤对 `p_opted`、α 阻尼候选和“仅重新扫频”的
  最终 p 都只修复可调段（衰减段 p 固定不动）；
- 关闭时：上述修复全部跳过，p 按原版 RVEA 搜索；
- 报告和日志给出：
  - `单峰约束: 启用/关闭`
  - `p 单峰性 (先单调增后单调减): 是/否`
  - `峰值段 #k` 或 `#k1~#k2`（平台峰）
  - CSV/JSON 也写入 `unimodal_constraint`、`p_unimodal`、`peak_segments`。

**注意（弱单调口径）**：`repair_unimodal` 保证的是**可调段**的
“先非减、后非增”弱单峰序列（允许相等/平台）；衰减段 p 固定，可能把全序列
打断成不单峰，这是固定衰减段的物理约束优先。全量测试（无衰减段）的最优 p 是一个边界单峰解：
`[0.511207, 0.511207, 0.503015, 0.503015, 0.503015, 0.503015, 0.499093, 0.473422, 0.435868]`
（峰值平台在第 1~2 段，之后单调下降）；它不存在“下降后反弹”。如果你要求
`p[0] < p[1] < ... < p_peak > ...` 的**严格**先增后减（不允许开头平台），需要再增加
严格模式；当前默认按弱单调处理。

### 3.3 与原版的关系

- 原 `VFSOLVER-MUTLFREQ\PYQT_NOLine__PVTOPT_MUTILFREQ_MORVEA_AL_VCBEAMS_CORE.py` 未被修改；
  本仓库的 `VFSOLVER-MUTLFREQ\PYQT_NOLine__PVTOPT_MUTILFREQ_MORVEA_AL_VCBEAMS_GUI.py`
  仍导入原版 CORE、使用 MUTLFREQ 自带的物理核心（保留原行为作参考）。
- 原工作区的引导程序 `VFSOLVER\GUIDED_OPT_CORE.py` 仍导入原版 CORE；只有本仓库副本
  导入单峰版。若要在原工作区也启用单峰版，把原 `GUIDED_OPT_CORE.py` 的导入改为
  `RVEA_CORE_UNIMODAL`（并确保该文件在优化器目录）即可；建议直接用本仓库。

### 3.4 为什么会有随机数 / 随机种子？

- **RVEA 本身是随机进化算法**：它从一个由参考向量决定的初始种群出发，每一代通过
  **SBX 模拟二进制交叉**、**PM 多项式变异**产生新候选，再用参考向量引导选择。
  这些算子都需要随机数来探索设计空间；没有随机数就不是 RVEA 了（会变成局部/确定性
  方法，容易停在局部解）。
- **随机种子不是物理设计参数**：它只决定伪随机数的序列。相同输入 + 相同种子
  → 相同结果；换种子 → 换一条随机搜索路径，Pareto 前沿/推荐 p 可能略有不同。
- **本界面的处理**：默认“固定随机种子”勾选（种子 2024），所以日常使用不需要关心
  随机数，相同输入会得到相同结果；数值种子输入框已从主界面移除。
- 高级设置里取消“固定随机种子”后，每次运行会生成新的随机种子并记录在日志中；
  这适合想看看不同随机起点的情况。关闭单峰约束只影响 p 的形状约束，不影响随机性机制。

## 4. 物理核心说明（仍适用）

原工作区两套物理核心有差异：

| 位置 | VFSOLVER（本仓库引导程序使用） | VFSOLVER-MUTLFREQ（原 RVEA GUI 使用） |
|---|---|---|
| `Wp` 分母 | `S*erb*sqrt(2*yita*V)` | `S*erb*Ue` |
| `beta_Space` | `beta_e` | `beta_e*(1+C*b)` |

- 本仓库引导程序以及 `RVEA_CORE_UNIMODAL.py` 固定使用 **VFSOLVER** 的物理核心；
  测试中优化器初始 A/B/C 输出与扫频器相对差为 0（见下）。
- 本仓库 `VFSOLVER-MUTLFREQ` 里保留了原 MUTLFREQ 物理核心，因此单独运行原 RVEA GUI
  仍会得到与原工作区一致（但与本仓库引导程序不同）的结果。做引导优化请用
  `VFSOLVER\PYQT_NOLine__GUIDED_OPT_VCBEAM_GUI.py`。
- 如果后续想统一两套物理核心，改动 `TWT_CORE_SIMP.py` 的两行后重新验证即可；本仓库
  没有修改这两套核心文件的内容。

## 5. 口径/假设（与原始引导程序相同）

完整说明见 `VFSOLVER\GUIDED_OPT_README.md`；这里只列关键点：

1. `Pin_lin=1e-4 W` 用于步骤①②的线性设计；`Pin_op`（来自主 GUI 的 `p_in`，当前 0.1 W）
   用于步骤④⑤的优化与最终“饱和”指标。
2. 步骤①的带内最大线性增益/3 dB 只在 A~C 内寻找，忽略色散表带外低频高 Kc 尖峰。
3. 步骤②要求 A、B、C 三点增益都 ≥ 带内最大增益 - 3 dB；C 不满足时按
   `Kc(C)=Kc(A)/2` 推荐更窄的 C，并提示原频带可能无法满足。
4. 步骤③把正常段按 **6 周期一块** 离散（块长可在高级设置改），衰减/漂移段原样保留，
   总段数可变；衰减段索引按前缀重映射。p 复制到子段。比较原结构与离散结构的响应一致性；
   对离散结构的所有评估必须使用映射后的 `section9`。例：`N=[18,1,36]`、衰减[1] →
   `N9=[6,6,6,1,6,6,6,6,6,6]`、衰减[3]；两个衰减段 → 14 段、衰减[3,7]。
   衰减段的 N/p 固定：步骤①只缩放正常段，步骤④只优化正常段 p，步骤⑤/⑥不改衰减段 N。
   旧的“总段数=9”模式已删除。
5. 步骤④默认 `n_partitions=12 → 91 个参考向量/种群`、`max_iter=50`；如果“向量数取 12”
   指 12 个参考向量，请把分区数改为 3（10 个）或 4（15 个）。
6. 步骤⑤最终验收按工作 Pin 的饱和列：带内最小增益 ≥ Gneed、带内起伏 ≤ 3 dB、
   最大相邻跳变 ≤ 2 dB；不满足时自动做 α 阻尼和末端 N/V 微调。
7. 最终 p 的小信号线性曲线可能出现凹陷（按饱和优化）；验收以饱和列为准。
8. 3 dB 带宽在整张色散表范围（以当前 config 的频段为准）内找 `Pout=Pout_max/2` 的左右交点；
   找不到会明确提示。

## 6. 验证结果（本仓库中的新优化器）

> 下面 6.2 / 6.3 的完整数字来自**旧设计**（196~255 GHz 色散表）和已删除的旧“总段数=9”模式，
> 仅作为 RVEA/单峰/报告功能的历史验证；当前规则是“正常段按 6 周期分块、衰减段保留且 N/p 固定”，
> 新设计（84.5~117 GHz）需要重新跑一遍才能得到最终工程数字。本轮已单独验证：
> 两个衰减段例子 `[18,1,36]`/`[18,3,18,3,36]` 的离散结果分别为 10/14 段、衰减索引
> `[3]`/`[3,7]`，原结构→离散结构响应一致（split_pass=True）。
>
> 当前引导配置缩减参数验证（A=93/C=99/Gneed=30、`N_init=[18,1,36]`、衰减索引1、
> 无单峰约束、4 分区/2 代）：步骤①在保持衰减段 N=1 不变的情况下把正常段缩放到
> `N0=[17,1,34]`；步骤③得到 `N9=[6,6,5,1,6,6,6,6,6,4]`、`fixed9=[3]`，
> 原结构 vs 离散结构一致；步骤④/⑤中 `p[3]` 始终保持 `1.62`，步骤⑤/⑥中
> 衰减段 `N[3]` 始终保持 `1`，优化器初始 A/B/C 核对差为 0。该缩减测试的最终
> 带内校核因当前 A/C 目标和迭代数未通过（步骤②提示 C=99 未达 -3dB 门限）；
> 这是带宽目标口径问题，不是衰减段索引/固定逻辑问题。

### 6.1 单峰修复函数

- 原非单峰 p（原引导程序典型结果）
  `[0.509016, 0.500164, 0.504063, 0.494492, 0.499909, 0.500384, 0.458589, 0.491218, 0.483948]`
  → `is_unimodal=False`；
  修复为 `[0.504414, 0.504414, 0.504414, 0.498262, 0.498262, 0.498262, 0.477918, 0.477918, 0.477918]`
  → `is_unimodal=True`，值都在原 `[min,max]` 内。
- 2000 组随机长度 1~9 的向量测试：修复后全部单峰、值不越原范围、再次修复不变
  （不动点）。
- 启用单峰约束时，只修复**可调段 p**（衰减段 p 固定），修复后的 p 在 α 阻尼/步骤⑥
  重扫中仍会再次修复；关闭约束时不做修复。报告里的“p 单峰性”指可调段。

### 6.2 缩减参数流程（4 分区、2 代、8 进程，默认单峰开启）

- `n_partitions=4, max_iter=2, workers=8, final_step=1.0, seed=2024`
- 步骤④初始核对：A/B/C 优化器 vs 扫频器相对差 0，通过。
- 优化器推荐 p（单峰，峰值段 #2）：
  `[0.436395, 0.526723, 0.438446, 0.437849, 0.437849, 0.419446, 0.419446, 0.419446, 0.414947]`
- 该 p 未通过最终平坦度/光滑度校核；α 阻尼选 α=0.15，最终 p（单峰，峰值段 #2）：
  `[0.490459, 0.504008, 0.490767, 0.490677, 0.490677, 0.487917, 0.487917, 0.487917, 0.487242]`
- 最终 `final_pass=True`；带内饱和增益 34.828~35.772 dB，起伏 0.943 dB，最大跳变 0.126 dB。
- **新界面（离屏）跑通**：单峰开启、seed=2024；最终 p 单峰（峰值段 #2），α=0.55，
  带内 35.414~36.398 dB、起伏 0.984 dB、最大跳变 0.287 dB；完成后自动切到
  “结果摘要 + 最终报告”，树/属性页/候选表（21 行）/Pareto 表（2 行）/绘图/步骤⑥
  面板均正常；结果页显示“单峰约束: 启用；p 单峰性: 是；峰值段 #2”。
- **新界面关闭单峰约束（同一缩减参数）**：`final_pass=True`，最终 p 为非单峰
  `[0.507555, 0.5, 0.5, 0.496492, 0.5, 0.5, 0.506756, 0.496252, 0.5]`；
  结果徽章显示“单峰约束: 关闭”，报告写 `单峰约束: 关闭`、`p 单峰性: 否`；
  证明该约束确实是可选项，取消后恢复原版 RVEA 行为。

### 6.3 全量参数流程（12 分区、50 代、31 进程、0.5 GHz，默认单峰开启）

- `n_partitions=12, max_iter=50, workers=31, final_step=0.5, seed=2024`，用时 **204.6 s**。
- 步骤④初始核对相对差 0，通过。
- 推荐 p（= 最终 p，因原始推荐直接通过）：
  `[0.511207, 0.511207, 0.503015, 0.503015, 0.503015, 0.503015, 0.499093, 0.473422, 0.435868]`
- `is_unimodal=True`；峰值平台在第 1~2 段；无下降后反弹；与旧版非单峰 p 相比，
  不再出现 0.483→0.426→0.572 这类末端下降后突然反弹。
- 带内饱和功率 625.833（@231.346 GHz）~ 1210.843 W（@212 GHz）；
  饱和增益 37.965 ~ 40.831 dB（Gmax-3=37.831 dB，带内最小 ≥ 该值，通过）；
  `Gneed=30 dB` 余量 7.965 dB；带内起伏 2.866 dB，最大跳变 0.246 dB；`final_pass=True`。
- 饱和功率 3 dB 带宽：右侧交点 233.519 GHz；**左侧交点在 196~255 GHz 表内未找到**
  （低端可能还有未覆盖的 3 dB 点，需要向下扩展色散表）；A~C 频带本身仍满足
  “带内最小功率 ≥ Pout_max/2”（625.833 > 605.421 W）。
- 注意：全量最优 p 是弱单峰边界解（峰值平台 #1~#2，之后单调下降）。它满足
  “不允许下降后反弹”，但没有严格 `p0 < p1 < ... < p_peak` 的上升段；若需要严格
  先增后减，请告知，我可以再加严格模式的投影/约束。

## 7. 与原始工作区的关系

- 原工作区 `VFSOLVER`、`VFSOLVER-MUTLFREQ` 下的文件**未修改**；原引导程序仍使用原版 RVEA。
- 原工作区你已经生成的 `VFSOLVER\GUIDED_Results\...` 结果**未复制、未覆盖**。
- 本仓库是新的自包含副本，所有路径都指向仓库内部：
  `GUIDED_OPT_CORE.py` → 本仓库 `../VFSOLVER-MUTLFREQ/RVEA_CORE_UNIMODAL.py` →
  本仓库 `../VFSOLVER` 的物理核心。
- 本仓库入口仍为 `VFSOLVER\PYQT_NOLine__GUIDED_OPT_VCBEAM_GUI.py`，与原版同名。

## 8. 维护提示

- 如果移动本仓库，保持 `VFSOLVER/` 与 `VFSOLVER-MUTLFREQ/` 同级（`RVEA_CORE_UNIMODAL.py`
  用 `../VFSOLVER` 找物理核心，`GUIDED_OPT_CORE.py` 用 `../VFSOLVER-MUTLFREQ` 找优化器）。
- 主 GUI 的 `config` 里有多份配置时，引导界面会按修改时间取最新一份；把新配置复制到
  本仓库 `VFSOLVER\config` 即可。
- 若要把单峰优化器也用于原工作区，请把 `RVEA_CORE_UNIMODAL.py` 复制到原
  `VFSOLVER-MUTLFREQ`，并把原 `GUIDED_OPT_CORE.py` 的导入改为它；同时确认物理核心
  路径与 `sys.path` 顺序（详见本仓库 `GUIDED_OPT_CORE.py` 顶部）。建议直接使用本仓库。
