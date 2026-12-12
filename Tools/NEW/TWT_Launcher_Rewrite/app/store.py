"""本地持久化：设置、收藏、最近使用、启动历史、程序参数与工作流。"""
from __future__ import annotations

import json
import os
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

from .constants import DEFAULT_BASE_PATH
from .defaults import default_workflows
from .models import Workflow
from .utils import data_dir, now_iso

CONFIG_VERSION = 2
MAX_HISTORY = 500
MAX_RECENT = 24


def default_settings() -> Dict[str, Any]:
    return {
        "base_path": DEFAULT_BASE_PATH,
        "minimize_on_launch": True,
        "show_notifications": True,
        "auto_scan": True,
        "workflow_hint_expanded": True,
        "log_launch": True,
        "last_page": "home",
        "font_scale": 1.0,
        "show_tooltips": False,
    }


def _norm_path(path: str) -> str:
    return os.path.normcase(os.path.normpath(str(path)))


class Store:
    """轻量 JSON 存储，写入使用临时文件替换以保证安全。"""

    def __init__(self, file_path: Optional[Path] = None) -> None:
        self.file_path = Path(file_path) if file_path else data_dir() / "launcher.json"
        self.settings: Dict[str, Any] = default_settings()
        self.favorites: List[str] = []
        self.recent: List[str] = []
        self.history: List[Dict[str, Any]] = []
        self.program_params: Dict[str, Dict[str, Any]] = {}
        self.workflows: List[Workflow] = []
        self.load()

    # ------------------------------------------------------------------ 读写
    def load(self) -> None:
        if not self.file_path.exists():
            self.workflows = default_workflows()
            self.save()
            return

        try:
            with open(self.file_path, "r", encoding="utf-8") as handle:
                data = json.load(handle)
        except Exception:
            # 配置损坏时备份并重建，避免启动失败
            try:
                self.file_path.replace(self.file_path.with_suffix(".broken.json"))
            except OSError:
                pass
            self.workflows = default_workflows()
            return

        migrated = False
        if isinstance(data, dict):
            merged = default_settings()
            stored_settings = data.get("settings", {})
            if isinstance(stored_settings, dict):
                merged.update({k: v for k, v in stored_settings.items()})
            self.settings = merged
            if int(data.get("version", 1) or 1) < 2:
                # 旧版启动器默认在启动程序后最小化；v2 起恢复该默认行为
                self.settings["minimize_on_launch"] = True
                migrated = True
            self.favorites = [_norm_path(p) for p in data.get("favorites", [])]
            self.recent = [_norm_path(p) for p in data.get("recent", [])]
            self.history = []
            for entry in data.get("history", []):
                if not isinstance(entry, dict):
                    continue
                item = dict(entry)
                if item.get("path"):
                    item["path"] = _norm_path(item["path"])
                self.history.append(item)
            self.program_params = {
                _norm_path(key): dict(value)
                for key, value in data.get("program_params", {}).items()
                if isinstance(value, dict)
            }
            raw_workflows = data.get("workflows", [])
            self.workflows = [Workflow.from_dict(item) for item in raw_workflows if isinstance(item, dict)]

        if not self.workflows:
            self.workflows = default_workflows()

        if migrated:
            self.save()

    def save(self) -> None:
        payload = {
            "version": CONFIG_VERSION,
            "settings": self.settings,
            "favorites": list(dict.fromkeys(self.favorites)),
            "recent": list(dict.fromkeys(self.recent)),
            "history": self.history[-MAX_HISTORY:],
            "program_params": self.program_params,
            "workflows": [workflow.as_dict() for workflow in self.workflows],
        }
        self.file_path.parent.mkdir(parents=True, exist_ok=True)
        temp_path = self.file_path.with_suffix(".tmp")
        try:
            with open(temp_path, "w", encoding="utf-8") as handle:
                json.dump(payload, handle, ensure_ascii=False, indent=2)
            os.replace(temp_path, self.file_path)
        except OSError:
            # 保存失败不应打断使用
            pass

    # ------------------------------------------------------------------ 设置
    @property
    def base_path(self) -> str:
        return str(self.settings.get("base_path") or DEFAULT_BASE_PATH)

    @property
    def data_dir(self) -> Path:
        return self.file_path.parent

    def get_setting(self, key: str, default: Any = None) -> Any:
        return self.settings.get(key, default)

    def set_setting(self, key: str, value: Any) -> None:
        self.settings[key] = value
        self.save()

    # ------------------------------------------------------------------ 收藏
    def is_favorite(self, path: str) -> bool:
        return _norm_path(path) in self.favorites

    def toggle_favorite(self, path: str) -> bool:
        key = _norm_path(path)
        if key in self.favorites:
            self.favorites.remove(key)
            state = False
        else:
            self.favorites.append(key)
            state = True
        self.save()
        return state

    # ------------------------------------------------------------- 最近与历史
    def add_recent(self, path: str) -> None:
        key = _norm_path(path)
        if key in self.recent:
            self.recent.remove(key)
        self.recent.insert(0, key)
        self.recent = self.recent[:MAX_RECENT]
        self.save()

    def add_history(self, program_name: str, path: str, success: bool = True) -> None:
        self.history.append(
            {
                "name": program_name,
                "path": _norm_path(path),
                "time": now_iso(),
                "success": bool(success),
            }
        )
        self.history = self.history[-MAX_HISTORY:]
        self.save()

    def history_for(self, path: str) -> List[Dict[str, Any]]:
        key = _norm_path(path)
        return [entry for entry in self.history if entry.get("path") == key]

    # ------------------------------------------------------------- 程序参数
    def params_for(self, path: str) -> Dict[str, Any]:
        return dict(self.program_params.get(_norm_path(path), {}))

    def set_params(self, path: str, params: Dict[str, Any]) -> None:
        self.program_params[_norm_path(path)] = params
        self.save()

    # --------------------------------------------------------------- 工作流
    def workflow_by_id(self, workflow_id: str) -> Optional[Workflow]:
        for workflow in self.workflows:
            if workflow.id == workflow_id:
                return workflow
        return None

    def upsert_workflow(self, workflow: Workflow) -> None:
        for index, existing in enumerate(self.workflows):
            if existing.id == workflow.id:
                self.workflows[index] = workflow
                break
        else:
            self.workflows.append(workflow)
        self.save()

    def add_workflow(self, workflow: Workflow) -> None:
        self.workflows.append(workflow)
        self.save()

    def remove_workflow(self, workflow_id: str) -> None:
        self.workflows = [w for w in self.workflows if w.id != workflow_id]
        self.save()

    def duplicate_workflow(self, workflow: Workflow) -> Workflow:
        clone = Workflow.from_dict(workflow.as_dict())
        clone.id = uuid.uuid4().hex[:12]
        clone.name = f"{workflow.name}（副本）"
        clone.builtin = False
        clone.reset()
        self.add_workflow(clone)
        return clone

    def ensure_default_workflow(self) -> None:
        """用户误删全部工作流后，可一键恢复内置标准流。"""
        if any(workflow.builtin for workflow in self.workflows):
            return
        self.workflows.extend(default_workflows())
        self.save()
