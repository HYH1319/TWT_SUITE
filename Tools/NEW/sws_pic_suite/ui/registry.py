# -*- coding: utf-8 -*-
"""功能模块注册表。

新增模块时只需在这里追加一条 ``TabSpec``；主窗口 app.py 不需要修改。
"""

from __future__ import annotations

from .framework import TabSpec
from .pic_tab import PicTab
from .stability_tab import StabilityTab
from .sws_tab import SwsTab

TAB_SPECS: tuple[TabSpec, ...] = (
    TabSpec(key=SwsTab.tab_key, title=SwsTab.tab_title, factory=SwsTab, order=10),
    TabSpec(key=PicTab.tab_key, title=PicTab.tab_title, factory=PicTab, order=20),
    TabSpec(key=StabilityTab.tab_key, title=StabilityTab.tab_title,
            factory=StabilityTab, order=30),
)
