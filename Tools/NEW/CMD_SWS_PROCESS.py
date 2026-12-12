import pandas as pd
import os

# -----------------------------
# 1. 文件路径
# -----------------------------
freq_file = "E:\Documents\Coding\Python_WORK_UDF\CicularBeam\BASE\Eigen Modes1_Mode2 Table 2_MUTLI.csv"
vpc_file  = "E:\Documents\Coding\Python_WORK_UDF\CicularBeam\BASE\Vpc_Mo1Mo2Mo3_MUTLI.csv"
zk_file   = "E:\Documents\Coding\Python_WORK_UDF\CicularBeam\BASE\ZkTable_MUTLI.csv"

# =========================================================
# 2. 读取数据
# =========================================================
freq = pd.read_csv(freq_file)
vpc  = pd.read_csv(vpc_file)
zk   = pd.read_csv(zk_file)

key_cols = ["$p_WHOLEFW [mm]", "CONST_W [mm]", "H_FW [mm]"]
phi_col  = "$phi [rad]"

freq_col = "re(Mode(2))/5 []"   # 列值是 re(Mode2)*10
vpc_col  = "vpc_mode2 []"
zk_col   = "zk_AVEG []"

# =========================================================
# 3. 转成 {单元键: {phi: 值}}，key 统一 float
# =========================================================
def to_nested_dict(df, value_col):
    d = {}
    for _, row in df.iterrows():
        key = (float(row[key_cols[0]]),
               float(row[key_cols[1]]),
               float(row[key_cols[2]]))
        phi = round(float(row[phi_col]), 6)
        d.setdefault(key, {})[phi] = row[value_col]
    return d

freq_d = to_nested_dict(freq, freq_col)
vpc_d  = to_nested_dict(vpc,  vpc_col)
zk_d   = to_nested_dict(zk,   zk_col)

all_keys = set(freq_d) | set(vpc_d) | set(zk_d)

# =========================================================
# 4. 按 H_FW 递增排序，从 0 开始编号
# =========================================================
def sort_key(k):
    return (k[2], k[0], k[1])   # 先 H_FW，再 p_WHOLEFW，再 CONST_W

sorted_keys = sorted(all_keys, key=sort_key)

print(f"共发现 {len(sorted_keys)} 个不同单元（按 H_FW 递增编号 0 ~ {len(sorted_keys)-1}）")

os.makedirs("unit_tables", exist_ok=True)
index_rows = []

# =========================================================
# 5. 逐单元生成表格
# =========================================================
for unit_id, key in enumerate(sorted_keys, start=0):
    p, w, h = key
    file_stem = f"MER_with_interpolation_BACKWAVE_SESAN{unit_id}"

    has_freq = key in freq_d
    has_vpc  = key in vpc_d
    has_zk   = key in zk_d

    phis = set()
    for d in (freq_d, vpc_d, zk_d):
        if key in d:
            phis.update(d[key].keys())

    rows = []
    for phi in sorted(phis):
        f_val = freq_d.get(key, {}).get(phi, None)
        v_val = vpc_d.get(key, {}).get(phi, None)
        z_val = zk_d.get(key, {}).get(phi, None)

        # 频率纠正：列值 = re(Mode2)*10  →  /10 还原  →  /1e9 转 GHz
        f_ghz = f_val *5 / 1e9 if f_val is not None else None

        rows.append({
            "re(Mode(1))": f_ghz,   # 单位 GHz
            "#Zk_Abs":     z_val,
            "0":           0,
            "vpc":         v_val,
        })

    out = pd.DataFrame(rows, columns=["re(Mode(1))", "#Zk_Abs", "0", "vpc"])

    # 标准 CSV：逗号分隔
    fname = f"unit_tables/{file_stem}.csv"
    out.to_csv(fname, index=False)

    status = []
    status.append("频率✓" if has_freq else "频率✗")
    status.append("Zk✓" if has_zk else "Zk✗(源数据缺失)")
    status.append("vpc✓" if has_vpc else "vpc✗")

    index_rows.append({
        "表名": file_stem,
        "p_WHOLEFW [mm]": p,
        "CONST_W [mm]": w,
        "H_FW [mm]": h,
        "数据状态": " | ".join(status),
        "文件": fname,
    })

    print("\n" + "=" * 80)
    print(f"{file_stem}   (p_WHOLEFW={p} mm, CONST_W={w} mm, H_FW={h} mm)")
    print(f"数据状态: {' | '.join(status)}")
    print("=" * 80)
    print(out.fillna("").to_string(index=False))
    print(f"已保存: {fname}")

# =========================================================
# 6. 编号索引表
# =========================================================
index_df = pd.DataFrame(index_rows)
index_df.to_csv("unit_tables/单元索引.csv", index=False)

print("\n" + "=" * 80)
print("单元编号索引：")
print(index_df.to_string(index=False))
print("已保存: unit_tables/单元索引.csv")
print("全部单元表格生成完毕。")