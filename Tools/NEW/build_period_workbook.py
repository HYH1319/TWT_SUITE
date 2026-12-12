# -*- coding: utf-8 -*-
"""
按周期长度 p_WHOLEFW 汇总折叠波导/正弦波导的色散参数，输出为一个 Excel 工作簿。

输入（同一个 BASE 目录）：
    Eigen Modes1_Mode2 Table 2_MUTLI.csv   -> 频率 re(Mode(2))
    ZkTable_MUTLI.csv                      -> 耦合阻抗 zk_AVEG
    Vpc_Mo1Mo2Mo3_MUTLI.csv                -> 归一化相速度 vpc_mode2

输出：
    SWS_Eigen_Parameters_by_Period.xlsx
    每个周期长度一个工作表，列为：
        re(Mode(2)) 频率 [Hz] | 0 (损耗) | Zk 耦合阻抗 [Ω] | Vpc 归一化相速度

依赖：pandas, openpyxl
"""
from pathlib import Path

import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

# ----------------------------------------------------------------------------
# 配置区：只改这里即可
# ----------------------------------------------------------------------------
BASE = Path(r"E:\Documents\Coding\Python_WORK_UDF\CicularBeam\BASE")
OUT = BASE / "SWS_Eigen_Parameters_by_Period.xlsx"

F_FREQ = BASE / "Eigen Modes1_Mode2 Table 2_MUTLI.csv"   # p, phi, re(Mode(2))
F_ZK = BASE / "ZkTable_MUTLI.csv"                        # p, Phase, phi, zk_AVEG
F_VPC = BASE / "Vpc_Mo1Mo2Mo3_MUTLI.csv"                 # p, phi, vpc_mode2

# 若有单独的损耗/衰减导出文件（列：p, phi, loss），填路径即可替换全 0 的损耗列
F_LOSS = None            # 例如 BASE / "Loss_MUTLI.csv"
LOSS_VALUE = 0.0         # F_LOSS 为 None 时，损耗列统一填这个值

# 列位置（从 0 开始），表结构固定时按位置取，避免表头空格/大小写差异
COL_EIG = (0, 1, 2)      # p, phi, freq
COL_ZK = (0, 2, 3)       # p, phi, zk
COL_VPC = (0, 1, 2)      # p, phi, vpc

HEADERS = ["re(Mode(2)) 频率 [Hz]", "0 (损耗)", "Zk 耦合阻抗 [Ω]", "Vpc 归一化相速度"]
WIDTHS = [24, 12, 20, 22]
NUM_FMT = ["0.000E+00", "0.0", "0.0000", "0.000000"]


# ----------------------------------------------------------------------------
# 工具函数
# ----------------------------------------------------------------------------
def load_csv(path: Path) -> pd.DataFrame:
    """读 CSV，去掉 BOM 和表头里可能带的引号。"""
    df = pd.read_csv(path, encoding="utf-8-sig")
    df.columns = [str(c).strip().strip('"') for c in df.columns]
    return df


def pick(df: pd.DataFrame, cols: tuple, names: list) -> pd.DataFrame:
    """按列位置取三列并改成统一列名，周期和 phi 统一取 6 位小数便于合并。"""
    out = df.iloc[:, list(cols)].copy()
    out.columns = names
    out["p"] = out["p"].astype(float).round(6)
    out["phi"] = out["phi"].astype(float).round(6)
    return out


# ----------------------------------------------------------------------------
# 读入并按 (周期, phi) 合并
# ----------------------------------------------------------------------------
eig = pick(load_csv(F_FREQ), COL_EIG, ["p", "phi", "freq"])
zk = pick(load_csv(F_ZK), COL_ZK, ["p", "phi", "zk"])
vpc = pick(load_csv(F_VPC), COL_VPC, ["p", "phi", "vpc"])

df = eig.merge(zk, on=["p", "phi"], how="outer", validate="one_to_one")
df = df.merge(vpc, on=["p", "phi"], how="outer", validate="one_to_one")
df = df.sort_values(["p", "phi"]).reset_index(drop=True)

# 损耗列：没有独立文件时填常数 0
if F_LOSS is not None:
    loss = pick(load_csv(F_LOSS), (0, 1, 2), ["p", "phi", "loss"])
    df = df.merge(loss, on=["p", "phi"], how="left", validate="one_to_one")
else:
    df["loss"] = float(LOSS_VALUE)

periods = sorted(df["p"].unique())
print("周期:", periods)
print("每个周期的行数:", {p: int((df["p"] == p).sum()) for p in periods})
print("总行数:", len(df), "| 缺失值:", int(df.isna().sum().sum()))

# ----------------------------------------------------------------------------
# 写 Excel
# ----------------------------------------------------------------------------
thin = Side(style="thin", color="BFBFBF")
border = Border(left=thin, right=thin, top=thin, bottom=thin)
head_fill = PatternFill("solid", fgColor="DDEBF7")

wb = Workbook()
wb.remove(wb.active)   # 去掉默认空表

for p in periods:
    sub = df[df["p"] == p]
    ws = wb.create_sheet(title=f"p={p:g} mm")

    ws.append(HEADERS)
    for _, r in sub.iterrows():
        ws.append([float(r["freq"]), float(r["loss"]), float(r["zk"]), float(r["vpc"])])

    # 列宽与表头样式
    for col, w in enumerate(WIDTHS, start=1):
        ws.column_dimensions[get_column_letter(col)].width = w
    for c in range(1, 5):
        cell = ws.cell(row=1, column=c)
        cell.font = Font(bold=True, size=11)
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        cell.fill = head_fill
        cell.border = border
    ws.row_dimensions[1].height = 30

    # 数据区：边框、居中、数字格式
    for row in ws.iter_rows(min_row=2, max_row=ws.max_row, min_col=1, max_col=4):
        for cell in row:
            cell.border = border
            cell.alignment = Alignment(horizontal="center")
    for col, fmt in enumerate(NUM_FMT, start=1):
        for (cell,) in ws.iter_rows(min_row=2, max_row=ws.max_row, min_col=col, max_col=col):
            cell.number_format = fmt

    ws.freeze_panes = "A2"                       # 冻结表头
    ws.auto_filter.ref = f"A1:D{ws.max_row}"     # 表头加筛选

    print(f"工作表 {ws.title}: {ws.max_row - 1} 行 | "
          f"f={sub['freq'].min() / 1e12:.4f}-{sub['freq'].max() / 1e12:.4f} THz | "
          f"Zk={sub['zk'].min():.3f}-{sub['zk'].max():.3f} Ω | "
          f"Vpc={sub['vpc'].min():.4f}-{sub['vpc'].max():.4f}")

wb.save(OUT)
print("已保存:", OUT, OUT.stat().st_size, "bytes")
