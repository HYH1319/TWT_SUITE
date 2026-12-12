"""通用工具：自然排序、图标/描述推断、路径处理与进程启动。"""
from __future__ import annotations

import datetime
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Iterable, Optional

from .constants import DEFAULT_ICON, DESC_RULES, ICON_RULES

_NUM_RE = re.compile(r"(\d+)")
_VERSION_RE = re.compile(r"^(version[_\-\s]*\d{4}|v\d{4}|\d{4}[-_]?\d{2})$", re.IGNORECASE)


def natural_key(text: str):
    """自然排序：让 2-、10- 这样的编号按数值比较。"""
    return [int(part) if part.isdigit() else part.lower() for part in _NUM_RE.split(text or "")]


def icon_for(text: str) -> str:
    lowered = (text or "").lower()
    for keywords, icon in ICON_RULES:
        for keyword in keywords:
            if keyword in lowered:
                return icon
    return DEFAULT_ICON


def describe_program(display_name: str, category: str = "") -> str:
    """用规则推断程序的功能描述；规则未命中时回退到目录名。"""
    lowered = (display_name or "").lower()
    for rule in DESC_RULES:
        keywords = rule[0]
        if any(keyword in lowered for keyword in keywords):
            if len(rule) >= 3:
                return f"{rule[1]} · {rule[2]}"
            return rule[1]

    tail = (category.split(" / ")[-1] if category else "").strip()
    if tail:
        return f"{tail} · 计算与分析"
    return "行波管计算程序"


def clean_group_parts(group: str) -> list:
    """拆分分组路径，并忽略 Version_2026 之类的版本目录。"""
    parts = [part.strip() for part in (group or "").split(" / ") if part.strip()]
    filtered = [part for part in parts if not _VERSION_RE.match(part)]
    return filtered or parts


def display_group(program, limit: int = 2) -> str:
    """卡片与列表上的分类标签：优先显示子目录，根目录则显示所属大标签页。"""
    group = (getattr(program, "group", "") or "").strip()
    if not group or group == "基础工具":
        return getattr(program, "tab_title", "") or "程序"
    return short_group(group, limit)


def short_group(group: str, limit: int = 3) -> str:
    """分组路径取末尾若干段（忽略 Version_2026 之类的版本目录）。"""
    parts = clean_group_parts(group)
    if not parts:
        return "程序"
    if len(parts) <= limit:
        return " / ".join(parts)
    return " / ".join(parts[-limit:])


def is_stage_dir(name: str) -> bool:
    from .constants import STAGE_DIR_RE

    return bool(STAGE_DIR_RE.match(name or ""))


def elide(text: str, limit: int = 60) -> str:
    text = text or ""
    if len(text) <= limit:
        return text
    return text[: max(0, limit - 1)] + "…"


def format_timestamp(value: str) -> str:
    try:
        moment = datetime.datetime.fromisoformat(value)
        return moment.strftime("%Y-%m-%d %H:%M")
    except Exception:
        return value or ""


def relative_time(value: str) -> str:
    try:
        moment = datetime.datetime.fromisoformat(value)
    except Exception:
        return ""
    delta = datetime.datetime.now() - moment
    seconds = int(delta.total_seconds())
    if seconds < 60:
        return "刚刚"
    if seconds < 3600:
        return f"{seconds // 60} 分钟前"
    if seconds < 86400:
        return f"{seconds // 3600} 小时前"
    if seconds < 86400 * 7:
        return f"{seconds // 86400} 天前"
    return moment.strftime("%Y-%m-%d")


def human_size(num_bytes: int) -> str:
    size = float(num_bytes)
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024 or unit == "GB":
            return f"{size:.1f} {unit}" if unit != "B" else f"{int(size)} B"
        size /= 1024
    return f"{size:.1f} GB"


def shorten_path(path: str, base_path: str = "", limit: int = 64) -> str:
    path = path or ""
    if base_path:
        try:
            relative = os.path.relpath(path, base_path)
            if not relative.startswith(".."):
                path = relative
        except ValueError:
            pass
    return elide(path, limit)


def resolve_program_path(path: str, base_path: str = "") -> str:
    """解析程序路径：原路径不存在时，尝试用当前根目录替换旧前缀。"""
    if not path:
        return path
    if os.path.exists(path):
        return path
    marker = "TWT可执行程序"
    normalized = path.replace("/", "\\")
    if marker in normalized and base_path:
        tail = normalized.split(marker, 1)[1].lstrip("\\")
        candidate = os.path.join(base_path, tail)
        if os.path.exists(candidate):
            return candidate
    return path


def open_folder(path: str) -> None:
    folder = os.path.dirname(path) if os.path.isfile(path) else path
    if sys.platform == "win32":
        os.startfile(folder)  # noqa: S606
    elif sys.platform == "darwin":
        subprocess.Popen(["open", folder])
    else:
        subprocess.Popen(["xdg-open", folder])


def launch_executable(
    path: str,
    work_dir: Optional[str] = None,
    args: Optional[Iterable[str]] = None,
    env_vars: Optional[dict] = None,
    as_admin: bool = False,
) -> None:
    """启动一个可执行文件；失败时抛出异常。"""
    if not os.path.exists(path):
        raise FileNotFoundError(f"程序不存在：{path}")

    arg_list = list(args or [])
    cwd = work_dir or os.path.dirname(path) or None
    env = os.environ.copy()
    if env_vars:
        env.update({str(k): str(v) for k, v in env_vars.items()})

    if as_admin and sys.platform == "win32":
        import ctypes

        result = ctypes.windll.shell32.ShellExecuteW(
            None, "runas", path, subprocess.list2cmdline(arg_list), cwd, 1
        )
        if int(result) <= 32:
            raise OSError(f"以管理员身份启动失败（ShellExecuteW 返回 {result}）")
        return

    startupinfo = None
    creationflags = 0
    if sys.platform == "win32":
        startupinfo = subprocess.STARTUPINFO()
        startupinfo.dwFlags |= subprocess.STARTF_USESHOWWINDOW
        creationflags = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)

    subprocess.Popen(
        [path, *arg_list],
        cwd=cwd,
        env=env,
        startupinfo=startupinfo,
        creationflags=creationflags,
        close_fds=True,
    )


def now_iso() -> str:
    return datetime.datetime.now().isoformat(timespec="seconds")


def app_root() -> Path:
    """程序目录：打包后取 exe 所在目录，源码运行取项目根目录。"""
    if getattr(sys, "frozen", False) or "__compiled__" in globals():
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parents[1]


def data_dir() -> Path:
    target = app_root() / "data"
    target.mkdir(parents=True, exist_ok=True)
    return target
