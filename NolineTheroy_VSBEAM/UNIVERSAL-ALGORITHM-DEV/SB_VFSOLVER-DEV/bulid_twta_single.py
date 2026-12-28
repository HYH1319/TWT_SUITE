#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
TWT 单频高级版（VU 2026）Nuitka 打包脚本

打包对象：PYQT_MAINGUI_SINGLE_FREQUNCY_Advanced_VU_2026.py
产物：    dist/PYQT_MAINGUI_SINGLE_FREQUNCY_Advanced_VU_2026.exe（单文件，双击即用）

与 bulid_twta.py 的差别
-----------------------
1. 只服务这一个 GUI：清理、日志、产物都落到它自己的目录，不会误删别的程序的构建结果；
   产物落在 dist/（和提示信息一致），打包完会校验 exe 是否真的生成。
2. 依赖链自动跟随：本 GUI 经 AdvancedCALC_VU_2026 -> TWT_CORE_SIMP_SEB
   -> _TWT_CORE_NOLINE_COMPLEX_VSHEETBEAM_VFTSSM，Nuitka 默认会跟进去，无需额外参数。
3. 数据目录的处理按运行期实际行为来：程序用的是相对“当前工作目录”的 config/Results 路径，
   所以预设不塞进 onefile（塞进去也读不到），而是打包后拷到 dist/ 里跟 exe 放在一起。
4. 打印耗时与体积，失败返回非 0，可直接用在批处理里。

用法
----
    python bulid_twta_single.py              # 正常打包
    python bulid_twta_single.py --debug      # 保留中间构建文件，便于查错
    python bulid_twta_single.py --dry-run    # 只打印命令，不执行
"""

import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
APP = "PYQT_MAINGUI_SINGLE_FREQUNCY_Advanced_VU_2026.py"
STEM = Path(APP).stem
DIST = ROOT / "dist"
EXE = DIST / f"{STEM}.exe"

# 打包后一起复制到 dist/ 的预设（存在才复制）
PRESET_DIRS = ["config"]
PRESET_FILES = ["twt_config_autoload.json"]


def clean_previous(debug: bool):
    """只清理本程序的构建残留，不动别的程序。"""
    targets = [
        DIST,
        ROOT / f"{STEM}.build",
        ROOT / f"{STEM}.dist",
        ROOT / f"{STEM}.onefile-build",
    ]
    for p in targets:
        if p.exists():
            print(f"  清理 {p.name}")
            shutil.rmtree(p, ignore_errors=True)
    if not debug:
        pass  # 中间文件交给 --remove-output 自己收尾


def build_command(debug: bool):
    cmd = [
        sys.executable,
        "-m",
        "nuitka",
        "--onefile",
        "--follow-imports",
        "--enable-plugin=pyqt5",
        "--include-package-data=matplotlib",
        "--windows-console-mode=disable",
        "--mingw64",
        "--assume-yes-for-downloads",
        "--show-progress",
        f"--output-dir={DIST}",
    ]
    if not debug:
        cmd.append("--remove-output")  # 成功后删掉 .build 中间目录
    cmd.append(APP)
    return cmd


def main():
    debug = "--debug" in sys.argv
    dry = "--dry-run" in sys.argv

    print("=" * 62)
    print(" TWT 单频高级版（VU 2026） Nuitka 打包")
    print(f" 源文件 : {APP}")
    print(f" 输出   : dist/{STEM}.exe")
    print("=" * 62)

    if not (ROOT / APP).is_file():
        print(f"[错误] 找不到源文件: {ROOT / APP}")
        return 1

    print("\n步骤 1/3: 清理旧构建 ...")
    clean_previous(debug)

    print("\n步骤 2/3: 调用 Nuitka ...")
    cmd = build_command(debug)
    print("命令:")
    print("  " + " ".join(f'"{c}"' if " " in str(c) else str(c) for c in cmd))
    if dry:
        print("\n[dry-run] 未执行。")
        return 0

    t0 = time.perf_counter()
    result = subprocess.run(cmd, cwd=str(ROOT))
    elapsed = time.perf_counter() - t0

    print("\n步骤 3/3: 校验产物 ...")
    print(f"  耗时: {elapsed / 60:.1f} 分钟，Nuitka 返回码 {result.returncode}")

    if result.returncode != 0:
        print("\n[失败] 打包未完成，检查上面的报错。")
        print("       排错时可用: python bulid_twta_single.py --debug")
        return result.returncode

    if not EXE.is_file():
        print(f"\n[失败] Nuitka 返回 0，但没有找到 {EXE}")
        for p in sorted(DIST.glob("*")):
            print(f"        dist/ 里实际有: {p.name}")
        return 2

    size_mb = EXE.stat().st_size / 1024 / 1024
    print(f"\n[成功] {EXE}")
    print(f"       体积 {size_mb:.1f} MB")

    # 预设跟着 exe 走（程序按当前目录找 config/）
    copied = []
    for d in PRESET_DIRS:
        src = ROOT / d
        if src.is_dir():
            shutil.copytree(src, DIST / d, dirs_exist_ok=True)
            copied.append(f"{d}/")
    for f in PRESET_FILES:
        src = ROOT / f
        if src.is_file():
            shutil.copy2(src, DIST / f)
            copied.append(f)
    if copied:
        print(f"       已复制预设: {'、'.join(copied)}")

    print("\n发布目录内容:")
    for p in sorted(DIST.iterdir()):
        if p.is_file():
            print(f"   {p.name:<52} {p.stat().st_size / 1024 / 1024:6.1f} MB")
        else:
            print(f"   {p.name}/")
    print("\n把整个 dist 目录拷给用户即可运行。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
