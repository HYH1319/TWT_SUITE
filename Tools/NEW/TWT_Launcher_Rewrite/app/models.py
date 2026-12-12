"""数据模型：程序、工作流、工作流步骤。"""
from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, List

STATUS_PENDING = "pending"
STATUS_RUNNING = "running"
STATUS_DONE = "done"
STATUS_SKIPPED = "skipped"

STATUS_LABELS = {
    STATUS_PENDING: "待执行",
    STATUS_RUNNING: "进行中",
    STATUS_DONE: "已完成",
    STATUS_SKIPPED: "已跳过",
}

STATUS_OBJECT_NAMES = {
    STATUS_PENDING: "PillPending",
    STATUS_RUNNING: "PillRunning",
    STATUS_DONE: "PillSuccess",
    STATUS_SKIPPED: "PillSkipped",
}


@dataclass
class Program:
    """一个可执行程序。"""

    name: str
    path: str
    display_name: str
    category: str = ""          # 相对根目录的目录路径（“ / ”分隔）
    tab_key: str = ""           # 所属大标签页 key
    tab_title: str = ""         # 大标签页标题
    group: str = ""             # 大标签页内的分组（子目录）
    icon: str = "🔬"
    description: str = ""

    def as_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "path": self.path,
            "display_name": self.display_name,
            "category": self.category,
            "tab_key": self.tab_key,
            "tab_title": self.tab_title,
            "group": self.group,
            "icon": self.icon,
            "description": self.description,
        }


@dataclass
class LibraryTab:
    """一个大标签页：对应一个功能阶段的目录。"""

    key: str
    title: str
    subtitle: str = ""
    icon: str = "📁"
    rel_path: str = ""
    groups: Dict[str, List[Program]] = field(default_factory=dict)
    programs: List[Program] = field(default_factory=list)

    @property
    def count(self) -> int:
        return len(self.programs)

    def search(self, text: str) -> List[Program]:
        text = (text or "").strip().lower()
        if not text:
            return list(self.programs)
        words = [w for w in text.split() if w]
        result = []
        for program in self.programs:
            haystack = " ".join(
                [program.display_name, program.category, program.description, program.group]
            ).lower()
            if all(word in haystack for word in words):
                result.append(program)
        return result


@dataclass
class WorkflowStep:
    """工作流中的一个步骤：启动某个程序并提示用户完成操作。"""

    title: str
    path: str
    hint: str = ""
    note: str = ""  # 产出物说明，例如“得到数据表 A”

    @property
    def program_name(self) -> str:
        from pathlib import Path

        return Path(self.path).stem

    def as_dict(self) -> Dict[str, Any]:
        return {
            "title": self.title,
            "path": self.path,
            "hint": self.hint,
            "note": self.note,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "WorkflowStep":
        return cls(
            title=str(data.get("title", "")).strip() or "未命名步骤",
            path=str(data.get("path", "")).strip(),
            hint=str(data.get("hint", "")),
            note=str(data.get("note", "")),
        )


@dataclass
class Workflow:
    """可编辑、可新增的工作流。"""

    name: str
    description: str = ""
    steps: List[WorkflowStep] = field(default_factory=list)
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    builtin: bool = False
    statuses: List[str] = field(default_factory=list)

    # ---------- 进度 ----------
    def __post_init__(self) -> None:
        self.normalize()

    def normalize(self) -> None:
        while len(self.statuses) < len(self.steps):
            self.statuses.append(STATUS_PENDING)
        if len(self.statuses) > len(self.steps):
            self.statuses = self.statuses[: len(self.steps)]
        valid = set(STATUS_LABELS)
        self.statuses = [s if s in valid else STATUS_PENDING for s in self.statuses]

    @property
    def done_count(self) -> int:
        return sum(1 for s in self.statuses if s in (STATUS_DONE, STATUS_SKIPPED))

    @property
    def progress(self) -> int:
        if not self.steps:
            return 0
        return int(round(self.done_count * 100 / len(self.steps)))

    @property
    def current_index(self) -> int:
        for index, status in enumerate(self.statuses):
            if status in (STATUS_PENDING, STATUS_RUNNING):
                return index
        return -1

    @property
    def is_completed(self) -> bool:
        return bool(self.steps) and self.current_index == -1

    def status_of(self, index: int) -> str:
        self.normalize()
        if 0 <= index < len(self.statuses):
            return self.statuses[index]
        return STATUS_PENDING

    def set_status(self, index: int, status: str) -> None:
        self.normalize()
        if 0 <= index < len(self.statuses):
            self.statuses[index] = status

    def mark_running(self, index: int) -> None:
        self.set_status(index, STATUS_RUNNING)

    def mark_done(self, index: int) -> None:
        self.set_status(index, STATUS_DONE)

    def reset(self) -> None:
        self.statuses = [STATUS_PENDING for _ in self.steps]

    def as_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "description": self.description,
            "builtin": self.builtin,
            "steps": [step.as_dict() for step in self.steps],
            "statuses": list(self.statuses),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Workflow":
        steps = [WorkflowStep.from_dict(item) for item in data.get("steps", [])]
        statuses = [str(s) for s in data.get("statuses", [])]
        workflow = cls(
            name=str(data.get("name", "未命名工作流")),
            description=str(data.get("description", "")),
            steps=steps,
            id=str(data.get("id") or uuid.uuid4().hex[:12]),
            builtin=bool(data.get("builtin", False)),
            statuses=statuses,
        )
        workflow.normalize()
        return workflow
