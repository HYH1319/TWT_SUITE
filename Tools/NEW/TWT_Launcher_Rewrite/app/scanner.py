"""程序库扫描：按目录结构生成“大标签页 → 分组 → 程序”的总分结构。"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Dict, List

from .constants import (
    DEFAULT_TAB_ICON,
    SKIP_EXE_NAMES,
    STAGE_DIR_RE,
    TAB_META,
    TAB_ORDER_HINT,
)
from .models import LibraryTab, Program
from .utils import describe_program, icon_for, is_stage_dir, natural_key

ROOT_GROUP = "基础工具"


@dataclass
class Library:
    tabs: List[LibraryTab] = field(default_factory=list)
    programs: List[Program] = field(default_factory=list)
    by_path: Dict[str, Program] = field(default_factory=dict)
    by_norm: Dict[str, Program] = field(default_factory=dict)
    base_path: str = ""

    @property
    def total(self) -> int:
        return len(self.programs)

    @property
    def group_count(self) -> int:
        return sum(len(tab.groups) for tab in self.tabs)

    def lookup(self, path: str):
        key = os.path.normcase(os.path.normpath(path))
        return self.by_norm.get(key)

    def tab_by_key(self, key: str):
        for tab in self.tabs:
            if tab.key == key:
                return tab
        return None


def _tab_sort_key(key: str):
    parts = key.split("/")
    top = parts[0]
    order = TAB_ORDER_HINT.index(top) if top in TAB_ORDER_HINT else len(TAB_ORDER_HINT)
    return (order, natural_key(top), [natural_key(p) for p in parts[1:]])


def _split_identity(relative_parts: List[str]):
    """把相对路径拆成（大标签页路径, 分组路径）。"""
    if not relative_parts:
        return ["程序"], []

    first = relative_parts[0]
    if is_stage_dir(first):
        return [first], relative_parts[1:]

    if len(relative_parts) >= 2 and is_stage_dir(relative_parts[1]):
        return relative_parts[:2], relative_parts[2:]

    return [first], relative_parts[1:]


def scan_library(base_path: str) -> Library:
    library = Library(base_path=base_path)
    if not base_path or not os.path.isdir(base_path):
        return library

    tabs: Dict[str, LibraryTab] = {}
    for root, dirs, files in os.walk(base_path):
        dirs.sort(key=natural_key)
        relative = os.path.relpath(root, base_path)
        relative_parts = [] if relative == "." else relative.replace("\\", "/").split("/")

        for filename in sorted(files, key=natural_key):
            if not filename.lower().endswith(".exe"):
                continue
            if filename.lower() in SKIP_EXE_NAMES:
                continue

            full_path = os.path.join(root, filename)
            tab_parts, group_parts = _split_identity(relative_parts)
            tab_key = "/".join(tab_parts)
            category = " / ".join(relative_parts)
            group = " / ".join(group_parts) or ROOT_GROUP

            meta_icon, subtitle = TAB_META.get(tab_key, (DEFAULT_TAB_ICON, ""))
            tab = tabs.get(tab_key)
            if tab is None:
                title = tab_parts[-1]
                clean_title = STAGE_DIR_RE.match(title)
                tab_title = clean_title.group(1) if clean_title else title
                if len(tab_parts) > 1:
                    tab_title = f"{tab_parts[-1]}"
                tab = LibraryTab(
                    key=tab_key,
                    title=tab_title,
                    subtitle=subtitle or f"{title} · 计算程序集合",
                    icon=meta_icon or icon_for(title),
                    rel_path=tab_key.replace("/", os.sep),
                )
                tabs[tab_key] = tab

            display_name = os.path.splitext(filename)[0]
            program = Program(
                name=filename,
                path=os.path.normpath(full_path),
                display_name=display_name,
                category=category,
                tab_key=tab_key,
                tab_title=tab.title,
                group=group,
                icon=icon_for(display_name),
                description=describe_program(display_name, category),
            )
            tab.programs.append(program)
            tab.groups.setdefault(group, []).append(program)
            library.programs.append(program)
            library.by_path[os.path.normpath(full_path)] = program
            library.by_norm[os.path.normcase(os.path.normpath(full_path))] = program

    ordered_tabs = []
    for key in sorted(tabs, key=_tab_sort_key):
        tab = tabs[key]
        tab.programs.sort(key=lambda p: natural_key(p.display_name))
        for group in tab.groups:
            tab.groups[group].sort(key=lambda p: natural_key(p.display_name))
        tab.groups = dict(
            sorted(
                tab.groups.items(),
                key=lambda item: (item[0] == ROOT_GROUP, natural_key(item[0])),
            )
        )
        ordered_tabs.append(tab)

    library.tabs = ordered_tabs
    library.programs.sort(key=lambda p: (natural_key(p.tab_title), natural_key(p.display_name)))
    return library
