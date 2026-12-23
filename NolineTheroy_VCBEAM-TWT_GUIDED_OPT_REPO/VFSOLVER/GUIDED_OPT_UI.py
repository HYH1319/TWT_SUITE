# -*- coding: utf-8 -*-
"""
行波管引导优化器 PyQt5 界面 (TWT_GUIDED_OPT_REPO, 单峰约束可选 + 衰减段离散且 N/p 固定 + 工程化布局)

布局参考常见工程软件:
  · 顶部菜单/工具栏: 导入、加载配置、一键执行、停止、保存
  · 左侧项目导航树: 按"设计输入 / 结果"分组, 一次只显示一个参数页
  · 中间属性页: 色散表、固定参数、设计目标、优化设置、步骤⑥、结果摘要
  · 右侧结果视图: 增益/功率图 + 运行日志 / 最终报告 / 候选 / Pareto / 使用说明

优化器:
  · RVEA_CORE_UNIMODAL.py 支持 RVEAConfig.unimodal 开关
  · 界面"优化设置"里可勾选/取消单峰约束 (默认勾选)
  · 默认固定随机种子 2024 (结果可复现); 高级设置里可关闭复现模式
"""

import os
import sys
import json
import math
import time
import random
import traceback
from datetime import datetime

from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QFormLayout,
    QGridLayout, QGroupBox, QLabel, QLineEdit, QTextEdit, QPushButton,
    QComboBox, QSpinBox, QDoubleSpinBox, QCheckBox, QTableWidget,
    QTableWidgetItem, QHeaderView, QSplitter, QTabWidget, QFileDialog,
    QMessageBox, QProgressBar, QScrollArea, QAbstractItemView, QSizePolicy,
    QTreeWidget, QTreeWidgetItem, QStackedWidget, QToolBar, QAction, QFrame,
)
from PyQt5.QtCore import Qt, QThread, pyqtSignal, QByteArray
from PyQt5.QtGui import QFont, QColor, QBrush

import matplotlib
matplotlib.use("Qt5Agg")
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure

import numpy as np

import GUIDED_OPT_CORE as core
from GUIDED_OPT_CORE import (
    DispersionTable, GuidedEngine, GuidedError, GuideParams, is_unimodal,
)

matplotlib.rcParams["font.sans-serif"] = [
    "SimHei", "Microsoft YaHei", "KaiTi", "SimSun", "FangSong"]
matplotlib.rcParams["axes.unicode_minus"] = False

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(HERE, "GUIDED_Results")
UI_CONFIG_PATH = os.path.join(RESULTS_DIR, "guided_ui_config.json")
FIXED_SEED = 2024
TABLE_HEADERS = ["频率 (GHz)", "Kc (Ω)", "Loss_perunit", "Vpc (c)"]

NUM_KEYS = ["I", "V_init", "w", "t", "Fn_K", "loss_attu",
            "vpc_coeff", "kc_coeff", "A", "C", "Gneed", "lin_margin",
            "Pin_lin", "Pin_op"]
LINE_KEYS = ["p_init", "N_init", "section_seg_idx"]
OPT_KEYS = ["n_partitions", "max_iter", "workers", "final_step",
            "flatness", "jump", "n_min", "n_max", "lo", "hi", "alpha_step"]


# --------------------------------------------------------------------------
# 小工具
# --------------------------------------------------------------------------
def _float_list(text):
    s = str(text).replace("，", ",")
    return [float(x) for x in s.split(",") if x.strip()]


def _int_list(text):
    s = str(text).replace("，", ",")
    return [int(float(x)) for x in s.split(",") if x.strip()]


def _fmt(x, nd=3):
    try:
        v = float(x)
        if not math.isfinite(v):
            return "N/A"
        return ("%." + str(nd) + "f") % v
    except Exception:
        return "N/A"


def _fmt_freq(x):
    return "未在表内找到" if x is None else "%.3f GHz" % float(x)


# --------------------------------------------------------------------------
# 后台线程
# --------------------------------------------------------------------------
class PipelineThread(QThread):
    log_sig = pyqtSignal(str)
    progress_sig = pyqtSignal(int, float, str)
    state_sig = pyqtSignal(object)
    opt_progress_sig = pyqtSignal(int, object)
    done_sig = pyqtSignal(object)
    failed_sig = pyqtSignal(str)

    def __init__(self, engine, mode="all", N_adj=None, V_adj=None):
        super().__init__()
        self.engine = engine
        self.mode = mode
        self.N_adj = list(N_adj) if N_adj is not None else None
        self.V_adj = V_adj

    def run(self):
        eng = self.engine
        eng.log_cb = self.log_sig.emit
        eng.progress_cb = self.progress_sig.emit
        eng.state_cb = self.state_sig.emit
        eng.opt_progress_cb = self.opt_progress_sig.emit
        try:
            if self.mode == "all":
                eng.run_all()
            elif self.mode == "rerun":
                eng.rerun_from_nv(self.N_adj, self.V_adj)
            elif self.mode == "final":
                eng.rerun_final_only(self.N_adj, self.V_adj)
            else:
                raise GuidedError("未知运行模式: %s" % self.mode)
            self.done_sig.emit(eng.snapshot())
        except core.StopRequested:
            self.log_sig.emit("用户停止，保留当前已完成阶段的结果")
            self.done_sig.emit(eng.snapshot())
        except Exception as e:
            self.log_sig.emit("错误: %s" % e)
            self.log_sig.emit(traceback.format_exc())
            self.failed_sig.emit(str(e))

    def stop(self):
        self.engine.request_stop()


# --------------------------------------------------------------------------
# 主窗口
# --------------------------------------------------------------------------
class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("行波管引导优化器  |  色散表 → 线性 3 dB 设计 → RVEA 多频优化")
        self.setGeometry(70, 50, 1620, 1000)
        self.table = None
        self.engine = None
        self.thread = None
        self.last_snapshot = None
        self._table_dirty = False
        self._suppress_table_dirty = False
        self._current_seed = FIXED_SEED

        self.num_widgets = {}
        self.line_widgets = {}
        self.opt_widgets = {}
        self.pages = None
        self.tree = None
        self._tree_page_items = {}
        self._tree_summary_item = None
        self._tree_tab_items = {}
        self.n_spins = []
        self.n_labels = []

        self._build_ui()
        self._connect_signals()
        self._load_ui_state_or_main_config()
        self._update_ref_label()
        self._update_target_label()
        self._update_seed_label()
        self._update_summary_card()
        self._update_result_summary(None)
        self._update_plot(None)
        self._set_running(False)

    # ==================== 主布局 ====================
    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        main_layout = QVBoxLayout(central)
        main_layout.setContentsMargins(6, 6, 6, 6)

        splitter = QSplitter(Qt.Horizontal)
        main_layout.addWidget(splitter)

        left = self._build_left()
        center = self._build_center()
        right = self._build_right()
        splitter.addWidget(left)
        splitter.addWidget(center)
        splitter.addWidget(right)
        splitter.setSizes([275, 520, 800])
        splitter.setStretchFactor(1, 1)
        splitter.setStretchFactor(2, 2)

        self._build_actions()
        self._build_menus()
        self._build_toolbar()
        self._build_statusbar()

    def _build_left(self):
        w = QWidget()
        v = QVBoxLayout(w)
        v.setContentsMargins(2, 2, 2, 2)
        v.setSpacing(6)

        title = QLabel("项目导航")
        title.setStyleSheet("font-weight:bold;color:#1565C0;font-size:11pt;")
        v.addWidget(title)

        self.tree = QTreeWidget()
        self.tree.setHeaderHidden(True)
        self.tree.setIndentation(14)
        self.tree.setAnimated(True)
        self.tree.setExpandsOnDoubleClick(False)
        self.tree.setToolTip("单击条目切换参数页或结果页")
        v.addWidget(self.tree, 1)

        root_in = QTreeWidgetItem(["设计输入"])
        root_in.setFlags(root_in.flags() & ~Qt.ItemIsSelectable)
        root_res = QTreeWidgetItem(["结果"])
        root_res.setFlags(root_res.flags() & ~Qt.ItemIsSelectable)
        self.tree.addTopLevelItem(root_in)
        self.tree.addTopLevelItem(root_res)

        inputs = [
            ("① 色散耦合表", 0),
            ("② 固定物理参数", 1),
            ("③ 设计目标", 2),
            ("④ 优化设置", 3),
            ("⑥ 调整与重算", 4),
        ]
        for text, idx in inputs:
            item = QTreeWidgetItem([text])
            item.setData(0, Qt.UserRole, ("page", idx))
            root_in.addChild(item)
            self._tree_page_items[idx] = item

        self._tree_summary_item = QTreeWidgetItem(["结果摘要"])
        self._tree_summary_item.setData(0, Qt.UserRole, ("summary", 5))
        root_res.addChild(self._tree_summary_item)

        result_tabs = [
            ("运行日志", 0),
            ("最终报告", 1),
            ("候选方案", 2),
            ("Pareto 方案", 3),
            ("使用说明", 4),
        ]
        for text, idx in result_tabs:
            item = QTreeWidgetItem([text])
            item.setData(0, Qt.UserRole, ("tab", idx))
            root_res.addChild(item)
            self._tree_tab_items[idx] = item

        for group in (root_in, root_res):
            f = group.font(0)
            f.setBold(True)
            group.setFont(0, f)

        self.tree.expandAll()
        self.tree.setCurrentItem(self._tree_page_items[0])

        g = QGroupBox("当前设计")
        gv = QVBoxLayout(g)
        self.summary_card = QLabel("尚未配置")
        self.summary_card.setWordWrap(True)
        self.summary_card.setTextFormat(Qt.RichText)
        self.summary_card.setAlignment(Qt.AlignTop | Qt.AlignLeft)
        self.summary_card.setStyleSheet(
            "font-size:9pt;color:#37474F;background:#FFFFFF;"
            "border:1px solid #CFD8DC;border-radius:4px;padding:6px;")
        gv.addWidget(self.summary_card)
        g.setMinimumHeight(180)
        v.addWidget(g)
        return w

    def _build_center(self):
        w = QWidget()
        v = QVBoxLayout(w)
        v.setContentsMargins(2, 2, 2, 2)
        self.page_title = QLabel("① 色散耦合表")
        self.page_title.setStyleSheet(
            "font-weight:bold;color:#0D47A1;font-size:12pt;padding:2px;")
        v.addWidget(self.page_title)

        self.pages = QStackedWidget()
        self.pages.addWidget(self._build_page_table())
        self.pages.addWidget(self._build_page_fixed())
        self.pages.addWidget(self._build_page_design())
        self.pages.addWidget(self._build_page_optimize())
        self.pages.addWidget(self._build_page_adjust())
        self.pages.addWidget(self._build_page_result())
        v.addWidget(self.pages, 1)
        return w

    def _build_right(self):
        w = QSplitter(Qt.Vertical)

        plot_widget = QWidget()
        pv = QVBoxLayout(plot_widget)
        pv.setContentsMargins(2, 2, 2, 2)
        self.fig = Figure(figsize=(8, 6))
        self.canvas = FigureCanvas(self.fig)
        self.ax_gain = self.fig.add_subplot(211)
        self.ax_pout = self.fig.add_subplot(212)
        pv.addWidget(self.canvas)
        w.addWidget(plot_widget)

        self.tabs = QTabWidget()
        self.tabs.setDocumentMode(True)

        self.log_box = QTextEdit()
        self.log_box.setReadOnly(True)
        self.log_box.setStyleSheet(
            "font-family:Consolas,'Microsoft YaHei';font-size:9.5pt;")
        self.tabs.addTab(self.log_box, "运行日志")

        self.report_box = QTextEdit()
        self.report_box.setReadOnly(True)
        self.report_box.setStyleSheet(
            "font-family:Consolas,'Microsoft YaHei';font-size:9.5pt;")
        self.report_box.setPlaceholderText("完成步骤⑤后在此显示最终报告...")
        self.tabs.addTab(self.report_box, "最终报告")

        self.cand_table = QTableWidget(0, 8)
        self.cand_table.setHorizontalHeaderLabels(
            ["方案", "min G(dB)", "max G(dB)", "起伏(dB)", "最大跳变(dB)",
             "min Pout(W)", "max Pout(W)", "通过"])
        self.cand_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.cand_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.cand_table.horizontalHeader().setSectionResizeMode(
            QHeaderView.ResizeToContents)
        self.cand_table.horizontalHeader().setStretchLastSection(True)
        self.cand_table.verticalHeader().setDefaultSectionSize(22)
        self.tabs.addTab(self.cand_table, "候选方案")

        self.pareto_table = QTableWidget(0, 5 + 9)
        self.pareto_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.pareto_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.pareto_table.horizontalHeader().setSectionResizeMode(
            QHeaderView.ResizeToContents)
        self.pareto_table.verticalHeader().setDefaultSectionSize(22)
        self.tabs.addTab(self.pareto_table, "Pareto 方案")

        self.help_box = QTextEdit()
        self.help_box.setReadOnly(True)
        self.help_box.setStyleSheet(
            "font-family:'Microsoft YaHei';font-size:9.5pt;")
        self.help_box.setPlainText(self._help_text())
        self.tabs.addTab(self.help_box, "使用说明")

        w.addWidget(self.tabs)
        w.setSizes([560, 380])
        return w

    # ==================== 各参数页 ====================
    def _page_hint(self, text):
        lab = QLabel(text)
        lab.setWordWrap(True)
        lab.setStyleSheet(
            "background:#fffde7;border:1px solid #ffe082;padding:6px;"
            "border-radius:4px;color:#4E342E;font-size:9pt;")
        return lab

    def _build_page_table(self):
        page = QWidget()
        v = QVBoxLayout(page)
        v.setContentsMargins(4, 4, 4, 4)
        v.addWidget(self._page_hint(
            "色散耦合表: 频率 / Kc / Loss_perunit / Vpc。\n"
            "可从 CSV、剪贴板或主 GUI 最新配置载入，也可直接编辑后点“应用表格”。\n"
            "注意: 导入/粘贴文本若无表头，按主 GUI 的列顺序 Kc, Loss, Freq, Vpc 解析；\n"
            "有表头时自动识别列。表格显示顺序为频率在前。"))

        row = QHBoxLayout()
        self.btn_import = QPushButton("导入 CSV...")
        self.btn_paste = QPushButton("从剪贴板粘贴")
        self.btn_load_main = QPushButton("从主GUI最新配置载入")
        self.btn_apply_table = QPushButton("应用表格")
        self.btn_apply_table.setStyleSheet(
            "background:#1976D2;color:white;font-weight:bold;padding:6px;")
        for b in (self.btn_import, self.btn_paste, self.btn_load_main,
                  self.btn_apply_table):
            row.addWidget(b)
        v.addLayout(row)

        row2 = QHBoxLayout()
        self.btn_add_row = QPushButton("添加行")
        self.btn_del_row = QPushButton("删除选中行")
        row2.addWidget(self.btn_add_row)
        row2.addWidget(self.btn_del_row)
        row2.addStretch()
        v.addLayout(row2)

        self.table_widget = QTableWidget(0, 4)
        self.table_widget.setHorizontalHeaderLabels(TABLE_HEADERS)
        self.table_widget.horizontalHeader().setSectionResizeMode(
            QHeaderView.Stretch)
        self.table_widget.verticalHeader().setDefaultSectionSize(24)
        self.table_widget.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table_widget.setAlternatingRowColors(True)
        v.addWidget(self.table_widget, 1)

        self.table_status = QLabel("尚未加载色散表")
        self.table_status.setWordWrap(True)
        self.table_status.setStyleSheet("color:#455A64;")
        v.addWidget(self.table_status)

        self.btn_import.clicked.connect(self._import_csv)
        self.btn_paste.clicked.connect(self._paste_table)
        self.btn_load_main.clicked.connect(self._load_main_clicked)
        self.btn_apply_table.clicked.connect(
            lambda: self._apply_table_widget(show_errors=True, force=True))
        self.btn_add_row.clicked.connect(self._add_table_row)
        self.btn_del_row.clicked.connect(self._delete_table_rows)
        return page

    def _build_page_fixed(self):
        inner = QWidget()
        v = QVBoxLayout(inner)
        v.setContentsMargins(4, 4, 4, 4)
        v.setSpacing(8)

        g = QGroupBox("电子枪")
        form = QFormLayout(g)
        self._add_spin(form, self.num_widgets, "I", "电流 I (A)", 0.3, 0, 1e6,
                       decimals=4, step=0.01, suffix=" A",
                       tooltip="电子枪发射电流")
        self._add_spin(form, self.num_widgets, "V_init", "初始参考电压 V (V)", 23000,
                       0, 1e6, decimals=2, step=100, suffix=" V",
                       tooltip="仅作参考；步骤①会按 Vpc 表自动搜索最佳束压")
        v.addWidget(g)

        g = QGroupBox("束流")
        form = QFormLayout(g)
        self._add_spin(form, self.num_widgets, "w", "束流宽度 w (mm)", 0.2, 0, 1e3,
                       decimals=4, step=0.01, suffix=" mm")
        self._add_spin(form, self.num_widgets, "t", "束流厚度 t (mm)", 0.2, 0, 1e3,
                       decimals=4, step=0.01, suffix=" mm")
        self._add_spin(form, self.num_widgets, "Fn_K", "填充率倒数 Fn_K", 1.5,
                       0.01, 1e3, decimals=4, step=0.1)
        v.addWidget(g)

        g = QGroupBox("慢波结构")
        form = QFormLayout(g)
        self._add_edit(form, "p_init", "初始周期长度 p (mm)", "0.5",
                       "逗号分隔；段数需与 N 一致；若只有 1 个值会自动复制")
        self._add_edit(form, "N_init", "初始周期数 N", "50",
                       "逗号分隔，整数；每段周期数，与 p 等长")
        self._add_spin(form, self.num_widgets, "loss_attu", "衰减量 (dB)", 0.0,
                       0, 1e3, decimals=4, step=1, suffix=" dB")
        self._add_edit(form, "section_seg_idx", "衰减/漂移段索引", "0",
                       "逗号分隔；0 表示首段为初始段；非零索引视为漂移段")
        v.addWidget(g)

        g = QGroupBox("参数调整")
        form = QFormLayout(g)
        self._add_spin(form, self.num_widgets, "vpc_coeff", "Vpc 调整系数", 0.8,
                       0, 10, decimals=4, step=0.1)
        self._add_spin(form, self.num_widgets, "kc_coeff", "Kc 调整系数", 1.0,
                       0, 10, decimals=4, step=0.1)
        v.addWidget(g)

        g = QGroupBox("求解")
        form = QFormLayout(g)
        self.precision_combo = QComboBox()
        self.precision_combo.addItems(core.PRECISION_LIST)
        self.precision_combo.setCurrentText("标准精度")
        form.addRow("求解精度:", self.precision_combo)
        v.addWidget(g)

        v.addWidget(self._page_hint(
            "p_init / N_init / section_seg_idx 用逗号分隔；固定参数是物理设计输入，\n"
            "改变它们后建议重新执行 ①→⑤。"))
        v.addStretch(1)
        return self._scroll(inner)

    def _build_page_design(self):
        inner = QWidget()
        v = QVBoxLayout(inner)
        v.setContentsMargins(4, 4, 4, 4)
        v.setSpacing(8)

        g = QGroupBox("频率与增益")
        form = QFormLayout(g)
        self._add_spin(form, self.num_widgets, "A", "A 频点 (GHz)", 211.0,
                       0, 1e6, decimals=4, step=1, suffix=" GHz",
                       tooltip="设计频带下边界；步骤①要让 A 落在最大增益左侧 -3 dB 点")
        self._add_spin(form, self.num_widgets, "C", "C 频点 (GHz)", 240.0,
                       0, 1e6, decimals=4, step=1, suffix=" GHz",
                       tooltip="用户指定的设计频带上边界；步骤②可能按 Kc(A)/2 重新推荐")
        self._add_spin(form, self.num_widgets, "Gneed", "Gneed (dB)", 30.0,
                       -100, 200, decimals=3, step=1, suffix=" dB")
        self._add_spin(form, self.num_widgets, "lin_margin", "线性增益余量 (dB)", 20.0,
                       0, 200, decimals=3, step=1, suffix=" dB",
                       tooltip="线性最大增益目标 = Gneed + 本值")
        v.addWidget(g)

        g = QGroupBox("输入 / 工作 Pin")
        form = QFormLayout(g)
        self._add_spin(form, self.num_widgets, "Pin_lin", "小信号 Pin (W)", 1e-4,
                       1e-9, 1e6, decimals=8, step=0.0001, suffix=" W",
                       tooltip="步骤①②线性设计使用的小信号 Pin")
        self._add_spin(form, self.num_widgets, "Pin_op", "工作/饱和 Pin (W)", 0.1,
                       1e-9, 1e6, decimals=6, step=0.01, suffix=" W",
                       tooltip="步骤④⑤优化和最终饱和指标使用的工作 Pin")
        v.addWidget(g)

        self.target_label = QLabel("")
        self.target_label.setWordWrap(True)
        self.target_label.setStyleSheet(
            "color:#1565C0;font-weight:bold;background:#E3F2FD;"
            "border:1px solid #BBDEFB;padding:6px;border-radius:4px;")
        v.addWidget(self.target_label)

        v.addWidget(self._page_hint(
            "A 是设计频带下边界（最终要成为最大增益左侧 -3 dB 点），C 是上边界。\n"
            "步骤①用 Pin_lin 设计线性增益 = Gneed + 余量；步骤④⑤用 Pin_op 优化和\n"
            "报告饱和输出。两种 Pin 的用途可在“④ 优化设置 → 高级设置”里调整。"))
        v.addStretch(1)
        return self._scroll(inner)

    def _build_page_optimize(self):
        inner = QWidget()
        v = QVBoxLayout(inner)
        v.setContentsMargins(4, 4, 4, 4)
        v.setSpacing(8)

        g = QGroupBox("RVEA 搜索")
        form = QFormLayout(g)
        self._add_spin(form, self.opt_widgets, "n_partitions", "参考向量分区数 p", 12,
                       2, 100, integer=True, tooltip="3 目标时参考向量/种群 = C(p+2,2)")
        self.ref_label = QLabel("p=12 → 参考向量/种群 = 91")
        self.ref_label.setStyleSheet("color:#1565C0;font-weight:bold;")
        form.addRow("", self.ref_label)
        self._add_spin(form, self.opt_widgets, "max_iter", "最大迭代", 50,
                       5, 5000, integer=True)
        self._add_spin(form, self.opt_widgets, "workers", "并行进程数",
                       max(1, (os.cpu_count() or 1) - 1),
                       1, 128, integer=True,
                       tooltip="每个 worker 约 200~300 MB 内存；可调低以省内存")
        v.addWidget(g)

        g = QGroupBox("周期约束")
        gv = QVBoxLayout(g)
        self.unimodal_check = QCheckBox("单峰约束（可调段 p 先单调增后单调减）")
        self.unimodal_check.setChecked(True)
        self.unimodal_check.setToolTip(
            "勾选: 每次评估前把可调段 p 修复为“先增后减”的单峰序列；\n"
            "衰减/漂移段 p 固定，不参与修复。\n"
            "取消: 使用原版 RVEA 搜索（可调段 p 可出现任意形状）。")
        gv.addWidget(self.unimodal_check)
        note = QLabel(
            "勾选后，RVEA 每次评估前只用 PAVA 投影可调段 p；衰减段 p 固定不调。\n"
            "可调段的推荐 p 和最终 p 满足“先单调增、后单调减”（弱单调，允许平台）。\n"
            "取消勾选则恢复原版 RVEA 行为，可用于对比。")
        note.setWordWrap(True)
        note.setStyleSheet("color:#455A64;font-size:9pt;")
        gv.addWidget(note)
        v.addWidget(g)

        g = QGroupBox("最终扫频与校核")
        form = QFormLayout(g)
        self._add_spin(form, self.opt_widgets, "final_step", "最终扫频步长 (GHz)", 0.5,
                       0.05, 5.0, decimals=3, step=0.1, suffix=" GHz")
        self._add_spin(form, self.opt_widgets, "flatness", "带内平坦度要求 (dB)", 3.0,
                       0.2, 10.0, decimals=2, step=0.1, suffix=" dB",
                       tooltip="带内最小功率 ≥ 最大功率的一半；即起伏 ≤ 本值")
        self._add_spin(form, self.opt_widgets, "jump", "相邻频点跳变上限 (dB)", 2.0,
                       0.1, 20.0, decimals=2, step=0.1, suffix=" dB")
        self.auto_smooth_check = QCheckBox("p_opted 不满足时自动平滑/微调")
        self.auto_smooth_check.setChecked(True)
        form.addRow("", self.auto_smooth_check)
        v.addWidget(g)

        self.show_adv_check = QCheckBox("显示高级设置")
        self.show_adv_check.setChecked(False)
        v.addWidget(self.show_adv_check)

        self.advanced_panel = QWidget()
        av = QVBoxLayout(self.advanced_panel)
        av.setContentsMargins(0, 0, 0, 0)
        av.setSpacing(8)

        g = QGroupBox("高级：优化范围")
        form = QFormLayout(g)
        self._add_spin(form, self.opt_widgets, "n_min", "N 搜索下限", 2,
                       2, 1000, integer=True)
        self._add_spin(form, self.opt_widgets, "n_max", "N 搜索上限", 500,
                       10, 2000, integer=True)
        self._add_spin(form, self.opt_widgets, "lo", "p 下限倍率", 0.7,
                       0.05, 1.0, decimals=3, step=0.05)
        self._add_spin(form, self.opt_widgets, "hi", "p 上限倍率", 1.15,
                       1.0, 3.0, decimals=3, step=0.05)
        self._add_spin(form, self.opt_widgets, "alpha_step", "平滑 α 步长", 0.05,
                       0.01, 0.5, decimals=3, step=0.01)
        av.addWidget(g)

        g = QGroupBox("高级：周期离散化")
        form = QFormLayout(g)
        self.normal_chunk_spin = QSpinBox()
        self.normal_chunk_spin.setRange(1, 1000)
        self.normal_chunk_spin.setValue(6)
        self.normal_chunk_spin.setSuffix(" 周期")
        self.normal_chunk_spin.setToolTip(
            "正常段每个子段的周期数；衰减/漂移段不拆, 且其 N/p 固定不调。\n"
            "默认 6: N=[18,1,36] -> N9=[6,6,6,1,6,6,6,6,6,6], 衰减索引[1]->[3]。")
        form.addRow("正常段每块周期数:", self.normal_chunk_spin)
        note = QLabel(
            "正常段按块长拆分；衰减/漂移段 N、p 原样保留，不参与步骤①缩放、"
            "步骤④ p 优化和末端 N 微调。\n"
            "示例：N=[18,1,36], p=[1.62]*3, 衰减索引[1] → 正常段按6周期拆分后\n"
            "N9=[6,6,6,1,6,6,6,6,6,6]，衰减索引[3]；\n"
            "两个衰减段 [1,3] → N9=[6,6,6,3,6,6,6,3,6,6,6,6,6,6]，衰减索引[3,7]。")
        note.setWordWrap(True)
        note.setStyleSheet("color:#546E7A;font-size:9pt;")
        form.addRow("", note)
        av.addWidget(g)

        g = QGroupBox("高级：Pin 选择")
        form = QFormLayout(g)
        self.band_check_combo = QComboBox()
        self.band_check_combo.addItems(["小信号 Pin (设计带)", "工作 Pin (饱和)"])
        form.addRow("② 带宽校核 Pin:", self.band_check_combo)
        self.opt_pin_combo = QComboBox()
        self.opt_pin_combo.addItems(["工作 Pin (饱和)", "小信号 Pin"])
        form.addRow("④ 优化所用 Pin:", self.opt_pin_combo)
        av.addWidget(g)

        g = QGroupBox("高级：随机性与复现")
        gv = QVBoxLayout(g)
        self.reproducible_check = QCheckBox("固定随机种子（结果可复现，推荐）")
        self.reproducible_check.setChecked(True)
        self.reproducible_check.setToolTip(
            "RVEA 是随机搜索算法（初始种群、交叉、变异需要随机数）。\n"
            "固定种子只决定随机序列，使相同输入得到相同结果；不是物理设计参数。\n"
            "取消后每次运行会使用新的随机种子（会记录在日志里）。")
        gv.addWidget(self.reproducible_check)
        self.seed_label = QLabel("")
        self.seed_label.setWordWrap(True)
        self.seed_label.setStyleSheet("color:#455A64;font-size:9pt;")
        gv.addWidget(self.seed_label)
        note = QLabel(
            "说明: RVEA 属于随机进化算法，初始种群和交叉/变异依赖随机数；"
            "本界面默认固定种子 2024，所以你不需要关心随机数，相同输入会得到相同结果。\n"
            "如果取消“固定随机种子”，每次运行会换一组随机起点，结果可能略有不同。")
        note.setWordWrap(True)
        note.setStyleSheet("color:#546E7A;font-size:9pt;")
        gv.addWidget(note)
        av.addWidget(g)

        v.addWidget(self.advanced_panel)
        self.advanced_panel.setVisible(False)
        v.addStretch(1)
        return self._scroll(inner)

    def _build_page_adjust(self):
        inner = QWidget()
        v = QVBoxLayout(inner)
        v.setContentsMargins(4, 4, 4, 4)
        v.setSpacing(8)
        v.addWidget(self._page_hint(
            "完成一次引导优化后可用。可微调离散后的各段周期数 N 或电压 V，\n"
            "然后“重新优化”（以当前 N 作为 N9 重跑 RVEA，较慢）或\n"
            "“仅重新扫频”（保持当前 p_final，只换 N/V 重扫，几秒）。\n"
            "步骤①原始 Ve0/N0 始终保留；报告会注明步骤⑥的改动。"))

        self.adjust_body = QWidget()
        bv = QVBoxLayout(self.adjust_body)
        bv.setContentsMargins(0, 0, 0, 0)
        bv.setSpacing(8)

        g = QGroupBox("周期数 N（离散段，可逐段微调）")
        self.n_grid_layout = QGridLayout(g)
        self.n_spins = []
        self.n_labels = []
        bv.addWidget(g)

        g = QGroupBox("束压 V")
        form = QFormLayout(g)
        self.v_adjust_spin = QDoubleSpinBox()
        self.v_adjust_spin.setRange(100.0, 200000.0)
        self.v_adjust_spin.setDecimals(2)
        self.v_adjust_spin.setValue(23000.0)
        self.v_adjust_spin.setSuffix(" V")
        form.addRow("束压 V:", self.v_adjust_spin)
        bv.addWidget(g)

        row = QHBoxLayout()
        self.btn_rerun = QPushButton("重新优化 (用当前 N/V)")
        self.btn_rerun.setStyleSheet(
            "background:#1976D2;color:white;font-weight:bold;padding:7px;")
        self.btn_resweep = QPushButton("仅重新扫频 (保持当前 p)")
        self.btn_resweep.setStyleSheet(
            "background:#00897B;color:white;font-weight:bold;padding:7px;")
        self.btn_rerun.clicked.connect(self._rerun_optimize)
        self.btn_resweep.clicked.connect(self._rerun_final)
        row.addWidget(self.btn_rerun)
        row.addWidget(self.btn_resweep)
        bv.addLayout(row)

        self.adjust_info = QLabel("尚未完成一次引导优化。")
        self.adjust_info.setWordWrap(True)
        self.adjust_info.setStyleSheet("color:#455A64;")
        bv.addWidget(self.adjust_info)
        bv.addStretch(1)
        v.addWidget(self.adjust_body)
        self.adjust_body.setEnabled(False)
        return self._scroll(inner)

    def _build_page_result(self):
        inner = QWidget()
        v = QVBoxLayout(inner)
        v.setContentsMargins(4, 4, 4, 4)
        v.setSpacing(8)

        self.result_badge = QLabel("尚未运行")
        self.result_badge.setAlignment(Qt.AlignCenter)
        self.result_badge.setStyleSheet(
            "font-size:13pt;font-weight:bold;padding:10px;border-radius:6px;"
            "background:#ECEFF1;color:#455A64;border:1px solid #CFD8DC;")
        v.addWidget(self.result_badge)

        g = QGroupBox("设计摘要")
        form = QFormLayout(g)
        self.res_labels = {}
        fields = [
            ("band", "频带 A / C_final / B"),
            ("init", "初始 Ve0 / N0"),
            ("n9", "步骤③ 离散 N / 当前 N"),
            ("final", "最终 N / V"),
            ("p", "最终周期长度 p"),
            ("constraint", "单峰约束 / 可调段 p 单峰性"),
            ("pout", "饱和功率 min / max"),
            ("gain", "饱和增益 min / max"),
            ("flat", "Gmax-3dB / Pmax/2 / 起伏 / 跳变"),
            ("bw", "饱和功率 3 dB 带宽"),
            ("pass", "带内校核 (Gneed / 平坦度 / 光滑度)"),
        ]
        for key, label in fields:
            lab = QLabel("—")
            lab.setWordWrap(True)
            lab.setTextInteractionFlags(Qt.TextSelectableByMouse)
            lab.setStyleSheet("color:#263238;")
            form.addRow(label + ":", lab)
            self.res_labels[key] = lab
        v.addWidget(g)
        self.res_labels["p"].setStyleSheet(
            "color:#0D47A1;font-family:Consolas,'Microsoft YaHei';")

        row = QHBoxLayout()
        b1 = QPushButton("查看最终报告")
        b2 = QPushButton("查看候选方案")
        b3 = QPushButton("查看 Pareto")
        b1.clicked.connect(lambda: self.tabs.setCurrentWidget(self.report_box))
        b2.clicked.connect(lambda: self.tabs.setCurrentWidget(self.cand_table))
        b3.clicked.connect(lambda: self.tabs.setCurrentWidget(self.pareto_table))
        row.addWidget(b1)
        row.addWidget(b2)
        row.addWidget(b3)
        row.addStretch()
        v.addLayout(row)
        v.addStretch(1)
        return self._scroll(inner)

    # ==================== 控件辅助 ====================
    def _make_spin(self, default, minimum, maximum, decimals=0, step=1,
                   suffix="", integer=False):
        if integer:
            w = QSpinBox()
            w.setRange(int(minimum), int(maximum))
            w.setSingleStep(int(step) if step >= 1 else 1)
            w.setValue(int(default))
        else:
            w = QDoubleSpinBox()
            w.setDecimals(int(decimals))
            w.setRange(float(minimum), float(maximum))
            w.setSingleStep(float(step))
            w.setValue(float(default))
        if suffix:
            w.setSuffix(suffix)
        return w

    def _add_spin(self, form, bucket, key, label, default, minimum, maximum,
                  decimals=0, step=1, suffix="", tooltip=None, integer=False):
        w = self._make_spin(default, minimum, maximum, decimals, step, suffix,
                            integer=integer)
        if tooltip:
            w.setToolTip(tooltip)
            lab = QLabel(label)
            lab.setToolTip(tooltip)
            form.addRow(lab, w)
        else:
            form.addRow(label, w)
        bucket[key] = w
        return w

    def _add_edit(self, form, key, label, default, tooltip=None):
        e = QLineEdit(str(default))
        if tooltip:
            e.setToolTip(tooltip)
            lab = QLabel(label)
            lab.setToolTip(tooltip)
            form.addRow(lab, e)
        else:
            form.addRow(label, e)
        self.line_widgets[key] = e
        return e

    @staticmethod
    def _scroll(inner):
        sa = QScrollArea()
        sa.setWidgetResizable(True)
        sa.setFrameShape(QFrame.NoFrame)
        sa.setWidget(inner)
        return sa

    # ==================== 动作 / 菜单 / 工具栏 / 状态栏 ====================
    def _build_actions(self):
        def act(text, slot, shortcut=None):
            a = QAction(text, self)
            if shortcut:
                a.setShortcut(shortcut)
            a.triggered.connect(slot)
            return a

        self.act_run = act("一键执行 ①→⑤", self._start_all, "Ctrl+R")
        self.act_stop = act("停止", self._stop, "Esc")
        self.act_import = act("导入色散表 CSV...", self._import_csv, "Ctrl+O")
        self.act_paste = act("从剪贴板粘贴色散表", self._paste_table)
        self.act_load_main = act("从主GUI最新配置载入", self._load_main_clicked, "Ctrl+L")
        self.act_save_csv = act("保存结果 CSV...", self._save_csv, "Ctrl+S")
        self.act_save_json = act("保存设计配置 JSON...", self._save_json)
        self.act_help = act("使用说明", self._show_help, "F1")
        self.act_about = act("关于", self._show_about)
        self.act_quit = act("退出", self.close, "Ctrl+Q")

    def _build_menus(self):
        mb = self.menuBar()
        m_file = mb.addMenu("文件(&F)")
        m_file.addAction(self.act_import)
        m_file.addAction(self.act_paste)
        m_file.addAction(self.act_load_main)
        m_file.addSeparator()
        m_file.addAction(self.act_save_csv)
        m_file.addAction(self.act_save_json)
        m_file.addSeparator()
        m_file.addAction(self.act_quit)

        m_calc = mb.addMenu("计算(&C)")
        m_calc.addAction(self.act_run)
        m_calc.addAction(self.act_stop)

        m_help = mb.addMenu("帮助(&H)")
        m_help.addAction(self.act_help)
        m_help.addAction(self.act_about)

    def _build_toolbar(self):
        tb = QToolBar("主工具栏")
        tb.setMovable(False)
        tb.setFloatable(False)
        self.addToolBar(Qt.TopToolBarArea, tb)

        self.tb_run = QPushButton("▶ 一键执行 ①→⑤")
        self.tb_run.setStyleSheet(
            "QPushButton{background:#43A047;color:white;font-weight:bold;"
            "padding:8px 12px;border-radius:4px;}"
            "QPushButton:disabled{background:#C8E6C9;color:#788C7B;}")
        self.tb_run.clicked.connect(self._start_all)
        self.tb_stop = QPushButton("■ 停止")
        self.tb_stop.setStyleSheet(
            "QPushButton{background:#E53935;color:white;font-weight:bold;"
            "padding:8px 12px;border-radius:4px;}"
            "QPushButton:disabled{background:#FFCDD2;color:#A1887F;}")
        self.tb_stop.clicked.connect(self._stop)
        tb.addWidget(self.tb_run)
        tb.addWidget(self.tb_stop)
        tb.addSeparator()

        self.tb_import = QPushButton("导入色散表...")
        self.tb_import.clicked.connect(self._import_csv)
        self.tb_load_main = QPushButton("加载主GUI配置")
        self.tb_load_main.clicked.connect(self._load_main_clicked)
        tb.addWidget(self.tb_import)
        tb.addWidget(self.tb_load_main)
        tb.addSeparator()

        self.tb_save_csv = QPushButton("保存结果...")
        self.tb_save_csv.clicked.connect(self._save_csv)
        self.tb_save_json = QPushButton("保存配置...")
        self.tb_save_json.clicked.connect(self._save_json)
        tb.addWidget(self.tb_save_csv)
        tb.addWidget(self.tb_save_json)

        spacer = QWidget()
        spacer.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        tb.addWidget(spacer)
        self.tb_help = QPushButton("使用说明")
        self.tb_help.clicked.connect(self._show_help)
        tb.addWidget(self.tb_help)

    def _build_statusbar(self):
        sb = self.statusBar()
        self.status_label = QLabel("就绪")
        self.status_label.setStyleSheet("font-weight:bold;")
        sb.addWidget(self.status_label, 1)
        self.rvea_label = QLabel("RVEA: --")
        sb.addPermanentWidget(self.rvea_label)
        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        self.progress.setFixedWidth(240)
        sb.addPermanentWidget(self.progress)

    def _connect_signals(self):
        self.table_widget.cellChanged.connect(self._on_table_cell_changed)
        self.tree.currentItemChanged.connect(self._on_tree_item)
        self.show_adv_check.toggled.connect(self.advanced_panel.setVisible)
        self.reproducible_check.toggled.connect(self._update_seed_label)
        self.opt_widgets["n_partitions"].valueChanged.connect(self._update_ref_label)
        for key in ("A", "C", "Gneed", "lin_margin", "Pin_lin", "Pin_op"):
            self.num_widgets[key].valueChanged.connect(self._update_target_label)
            self.num_widgets[key].valueChanged.connect(self._update_summary_card)

    # ==================== 数据 / 配置 ====================
    def _load_ui_state_or_main_config(self):
        if os.path.exists(UI_CONFIG_PATH):
            try:
                with open(UI_CONFIG_PATH, "r", encoding="utf-8") as f:
                    data = json.load(f)
                self._apply_ui_state(data)
                self._log("已载入上次界面配置: %s" % UI_CONFIG_PATH)
                self._refresh_derived_labels()
                self._update_summary_card()
                return
            except Exception as e:
                self._log("载入界面配置失败: %s (尝试主GUI配置)" % e)
        self._load_main_config(silent=True)

    def _load_main_config(self, silent=False):
        path = DispersionTable.find_latest_main_config(HERE)
        if not path:
            if not silent:
                QMessageBox.information(self, "提示", "未找到主 GUI 配置 config/TWT_Config_*.json")
            return False
        try:
            table, fixed, precision = DispersionTable.from_main_config(path)
        except Exception as e:
            if not silent:
                QMessageBox.warning(self, "载入错误", str(e))
            return False
        self.table = table
        self._populate_table_widget(table)
        self._apply_fixed_fields(fixed, precision)
        self._refresh_derived_labels()
        self._update_summary_card()
        self._log("已从主GUI最新配置载入: %s" % path)
        self._log("  色散表 %d 点 (%.3f~%.3f GHz); 固定参数与 Pin_op 已同步"
                  % (len(table.rows), table.f_min, table.f_max))
        return True

    def _apply_fixed_fields(self, fixed, precision):
        spin_map = {
            "i": "I", "v": "V_init", "w": "w", "t": "t", "Fn_K": "Fn_K",
            "loss_attu": "loss_attu", "vpc_coeff": "vpc_coeff",
            "kc_coeff": "kc_coeff",
        }
        for src, dst in spin_map.items():
            if src in fixed and dst in self.num_widgets:
                try:
                    self.num_widgets[dst].setValue(float(fixed[src]))
                except Exception:
                    pass
        line_map = {"p_sws": "p_init", "n_unit": "N_init",
                    "section_seg_idx": "section_seg_idx"}
        for src, dst in line_map.items():
            if src in fixed and dst in self.line_widgets:
                v = fixed[src]
                if isinstance(v, (list, tuple)):
                    v = ",".join(str(x) for x in v)
                self.line_widgets[dst].setText(str(v))
        if "p_in" in fixed:
            try:
                pin = float(fixed["p_in"])
                if pin > 0:
                    self.num_widgets["Pin_op"].setValue(pin)
            except Exception:
                pass
        if precision in core.PRECISION_LIST:
            self.precision_combo.setCurrentText(precision)

    def _apply_ui_state(self, data):
        nums = data.get("numbers") or {}
        old_lines = data.get("line_edits") or {}
        for key in NUM_KEYS:
            val = nums.get(key, old_lines.get(key))
            if val is None:
                continue
            try:
                self.num_widgets[key].setValue(float(val))
            except Exception:
                pass
        lines = data.get("lines") or {}
        for key in LINE_KEYS:
            val = lines.get(key, old_lines.get(key))
            if val is not None:
                self.line_widgets[key].setText(str(val))
        prec = data.get("precision")
        if prec in core.PRECISION_LIST:
            self.precision_combo.setCurrentText(prec)
        for key, idx in (("band_check_index", self.band_check_combo),
                         ("opt_pin_index", self.opt_pin_combo)):
            try:
                idx.setCurrentIndex(int(data.get(key, 0)))
            except Exception:
                pass
        if "normal_chunk_len" in data:
            try:
                self.normal_chunk_spin.setValue(int(data["normal_chunk_len"]))
            except Exception:
                pass
        opts = data.get("opt") or {}
        for key in OPT_KEYS:
            val = opts.get(key, data.get(key))
            if val is None:
                continue
            try:
                self.opt_widgets[key].setValue(
                    int(val) if isinstance(self.opt_widgets[key], QSpinBox)
                    else float(val))
            except Exception:
                pass
        if "auto_smooth" in data:
            self.auto_smooth_check.setChecked(bool(data["auto_smooth"]))
        if "unimodal" in data:
            self.unimodal_check.setChecked(bool(data["unimodal"]))
        if "reproducible" in data:
            self.reproducible_check.setChecked(bool(data["reproducible"]))
        if "show_advanced" in data:
            self.show_adv_check.setChecked(bool(data["show_advanced"]))
        rows = data.get("table") or []
        if rows:
            try:
                self.table = DispersionTable(
                    [tuple(float(x) for x in r) for r in rows])
                self._populate_table_widget(self.table)
            except Exception:
                self.table = None
        geom = data.get("geometry")
        if geom:
            try:
                self.restoreGeometry(QByteArray.fromBase64(geom.encode("ascii")))
            except Exception:
                pass
        page = data.get("current_page")
        if isinstance(page, int) and 0 <= page < self.pages.count():
            self._set_page(page)
        self._update_seed_label()

    def _collect_ui_state(self):
        return {
            "version": 2,
            "numbers": {k: w.value() for k, w in self.num_widgets.items()},
            "lines": {k: w.text() for k, w in self.line_widgets.items()},
            "precision": self.precision_combo.currentText(),
            "band_check_index": self.band_check_combo.currentIndex(),
            "opt_pin_index": self.opt_pin_combo.currentIndex(),
            "opt": {k: w.value() for k, w in self.opt_widgets.items()},
            "unimodal": self.unimodal_check.isChecked(),
            "normal_chunk_len": self.normal_chunk_spin.value(),
            "auto_smooth": self.auto_smooth_check.isChecked(),
            "reproducible": self.reproducible_check.isChecked(),
            "show_advanced": self.show_adv_check.isChecked(),
            "table": [[r[0], r[1], r[2], r[3]] for r in self.table.rows]
            if self.table is not None else [],
            "geometry": bytes(self.saveGeometry().toBase64()).decode("ascii"),
            "current_page": self.pages.currentIndex(),
        }

    def _save_ui_state(self):
        try:
            if self._table_dirty:
                self._apply_table_widget(show_errors=False, force=True)
            os.makedirs(RESULTS_DIR, exist_ok=True)
            with open(UI_CONFIG_PATH, "w", encoding="utf-8") as f:
                json.dump(self._collect_ui_state(), f, indent=2,
                          ensure_ascii=False)
        except Exception:
            pass

    # ==================== 色散表 ====================
    def _populate_table_widget(self, table):
        self._suppress_table_dirty = True
        try:
            self.table_widget.setRowCount(0)
            for f, kc, loss, vpc in table.rows:
                row = self.table_widget.rowCount()
                self.table_widget.insertRow(row)
                for col, val in enumerate((f, kc, loss, vpc)):
                    item = QTableWidgetItem("%.8g" % float(val))
                    item.setTextAlignment(Qt.AlignCenter)
                    self.table_widget.setItem(row, col, item)
        finally:
            self._suppress_table_dirty = False
            self._table_dirty = False
        self._update_table_status()

    def _on_table_cell_changed(self, row, col):
        if self._suppress_table_dirty:
            return
        self._table_dirty = True
        self._update_table_status()
        self._update_summary_card()

    def _update_table_status(self):
        if self.table is None:
            if self.table_widget.rowCount() > 0:
                self.table_status.setText(
                    "表格已填写但尚未应用；请点“应用表格”（运行时也会自动应用）。")
                self.table_status.setStyleSheet("color:#E65100;")
            else:
                self.table_status.setText("尚未加载色散表")
                self.table_status.setStyleSheet("color:#455A64;")
            return
        base = ("已应用: %d 点, %.3f~%.3f GHz"
                % (len(self.table.rows), self.table.f_min, self.table.f_max))
        if self._table_dirty:
            self.table_status.setText(base + "；表格有未应用的修改（运行时会自动应用）。")
            self.table_status.setStyleSheet("color:#E65100;")
        else:
            self.table_status.setText(base)
            self.table_status.setStyleSheet("color:#2E7D32;")

    def _read_table_widget(self):
        records = []
        for row in range(self.table_widget.rowCount()):
            vals = []
            for col in range(4):
                item = self.table_widget.item(row, col)
                txt = item.text().strip() if item is not None else ""
                if txt == "":
                    vals = None
                    break
                try:
                    vals.append(float(txt))
                except ValueError:
                    raise GuidedError(
                        "第 %d 行第 %d 列不是数字: %r" % (row + 1, col + 1, txt))
            if vals is None:
                continue
            records.append(tuple(vals))
        if len(records) < 2:
            raise GuidedError("色散表至少需要 2 行有效数据")
        return DispersionTable(records)

    def _apply_table_widget(self, show_errors=False, force=False):
        if not force and not self._table_dirty:
            return True
        try:
            table = self._read_table_widget()
        except Exception as e:
            if show_errors:
                QMessageBox.warning(self, "表格错误", str(e))
            return False
        self.table = table
        self._populate_table_widget(table)
        self._refresh_derived_labels()
        self._update_summary_card()
        self._log("色散表已应用: %d 点, %.3f~%.3f GHz"
                  % (len(table.rows), table.f_min, table.f_max))
        return True

    def _set_table(self, table):
        self.table = table
        self._populate_table_widget(table)
        self._refresh_derived_labels()
        self._update_summary_card()

    def _import_csv(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "导入色散耦合表 CSV", "", "CSV 文件 (*.csv);;所有文件 (*)")
        if not path:
            return
        try:
            t = DispersionTable.from_csv(path)
            self._set_table(t)
            self._set_page(0)
            self._log("已导入色散表: %s (%d 点)" % (path, len(t.rows)))
        except Exception as e:
            QMessageBox.warning(self, "导入错误", str(e))

    def _paste_table(self):
        text = QApplication.clipboard().text()
        if not text.strip():
            QMessageBox.information(self, "粘贴", "剪贴板为空")
            return
        try:
            t = DispersionTable.from_text(text)
            self._set_table(t)
            self._set_page(0)
            self._log("已从剪贴板粘贴色散表: %d 点" % len(t.rows))
        except Exception as e:
            QMessageBox.warning(self, "粘贴错误", str(e))

    def _load_main_clicked(self):
        if self._load_main_config(silent=False):
            self._set_page(0)
            QMessageBox.information(
                self, "已载入",
                "已从本仓库主 GUI 最新配置载入色散表和固定参数。\n"
                "配置目录: %s" % os.path.join(HERE, "config"))

    def _add_table_row(self):
        row = self.table_widget.rowCount()
        self.table_widget.insertRow(row)
        for col, val in enumerate((0.0, 0.0, 0.0, 0.0)):
            item = QTableWidgetItem("%.8g" % val)
            item.setTextAlignment(Qt.AlignCenter)
            self.table_widget.setItem(row, col, item)
        self._table_dirty = True
        self._update_table_status()

    def _delete_table_rows(self):
        rows = sorted({i.row() for i in self.table_widget.selectedIndexes()},
                      reverse=True)
        if not rows:
            row = self.table_widget.currentRow()
            if row >= 0:
                rows = [row]
        for r in rows:
            self.table_widget.removeRow(r)
        self._table_dirty = True
        self._update_table_status()

    # ==================== 标签 / 摘要 ====================
    def _refresh_derived_labels(self):
        self._update_ref_label()
        self._update_target_label()
        self._update_summary_card()
        self._update_table_status()

    def _update_ref_label(self):
        try:
            p = self.opt_widgets["n_partitions"].value()
            nr = math.comb(p + 2, 2)
            self.ref_label.setText(
                "p=%d → 参考向量/种群 = %d (3 目标 Das-Dennis)" % (p, nr))
        except Exception:
            pass

    def _update_target_label(self):
        try:
            a = self.num_widgets["A"].value()
            c = self.num_widgets["C"].value()
            g = self.num_widgets["Gneed"].value()
            m = self.num_widgets["lin_margin"].value()
            rng = "；色散表: 未载入" if self.table is None else \
                "；色散表 %.1f~%.1f GHz" % (self.table.f_min, self.table.f_max)
            self.target_label.setText(
                "线性最大增益目标 = %.3f + %.3f = %.3f dB；"
                "A=%.3f GHz, C=%.3f GHz%s"
                % (g, m, g + m, a, c, rng))
        except Exception:
            self.target_label.setText("目标参数输入无效")

    def _update_seed_label(self):
        if self.reproducible_check.isChecked():
            self.seed_label.setText(
                "当前: 固定种子 %d（相同输入结果可复现）" % FIXED_SEED)
        else:
            self.seed_label.setText(
                "当前: 每次运行使用新的随机种子（会记录在日志中）")

    def _update_summary_card(self):
        if not hasattr(self, "summary_card"):
            return
        try:
            lines = []
            if self.table is not None:
                lines.append("<b>色散表</b>: %d 点，%.1f~%.1f GHz%s"
                             % (len(self.table.rows), self.table.f_min,
                                self.table.f_max,
                                "（有未应用修改）" if self._table_dirty else ""))
            else:
                lines.append("<b>色散表</b>: 未载入")
            a = self.num_widgets["A"].value()
            c = self.num_widgets["C"].value()
            gn = self.num_widgets["Gneed"].value()
            lm = self.num_widgets["lin_margin"].value()
            lines.append("<b>目标</b>: A %.1f / C %.1f GHz；Gneed %.1f dB；"
                         "线性目标 %.1f dB" % (a, c, gn, gn + lm))
            lines.append("<b>Pin</b>: lin %.4g W / op %.4g W"
                         % (self.num_widgets["Pin_lin"].value(),
                            self.num_widgets["Pin_op"].value()))
            lines.append("<b>单峰约束</b>: %s；<b>复现模式</b>: %s"
                         % ("开启" if self.unimodal_check.isChecked() else "关闭",
                            "固定种子" if self.reproducible_check.isChecked()
                            else "每次随机"))
            snap = self.last_snapshot
            if snap:
                stage = int(snap.get("stage") or 0)
                stage_text = {0: "未运行", 1: "① 初始设计", 2: "② 带宽校核",
                              3: "③ 周期离散化", 4: "④ RVEA 优化",
                              5: "⑤ 完成"}.get(stage, "?")
                lines.append("<b>状态</b>: %s" % stage_text)
                p = snap.get("params") or {}
                s1 = snap.get("step1") or {}
                s5 = snap.get("step5") or {}
                if s1.get("Ve0") is not None:
                    lines.append("Ve0 %.1f V，N0 %s"
                                 % (s1.get("Ve0"), s1.get("N0_total")))
                if p.get("C_final") is not None:
                    lines.append("C %.3f → 最终 %.3f GHz"
                                 % (p.get("C_user", 0), p.get("C_final")))
                if s5.get("final_N"):
                    lines.append("最终 N %s" % (s5.get("final_N"),))
                if s5.get("p_unimodal") is not None:
                    lines.append("结果: %s；可调段 p 单峰 %s"
                                 % ("通过" if s5.get("final_pass") else "未通过/未完成",
                                    "是" if s5.get("p_unimodal") else "否"))
            else:
                lines.append("<b>状态</b>: 尚未运行")
            self.summary_card.setText("<br>".join(lines))
        except Exception:
            pass

    def _update_result_summary(self, snapshot):
        if not hasattr(self, "result_badge"):
            return
        if not snapshot or not (snapshot.get("step5") or {}).get("final_N"):
            self.result_badge.setText("尚未运行")
            self.result_badge.setStyleSheet(
                "font-size:13pt;font-weight:bold;padding:10px;border-radius:6px;"
                "background:#ECEFF1;color:#455A64;border:1px solid #CFD8DC;")
            for lab in self.res_labels.values():
                lab.setText("—")
            return
        p = snapshot.get("params") or {}
        s1 = snapshot.get("step1") or {}
        s4 = snapshot.get("step4") or {}
        s5 = snapshot.get("step5") or {}
        m = s5.get("final_metrics") or {}
        passed = bool(s5.get("final_pass"))
        self.result_badge.setText(
            "结果: %s    |    单峰约束: %s    |    色散表 %s"
            % ("通过" if passed else "未通过/需调整",
               "开启" if s5.get("unimodal_constraint") else "关闭",
               self.table_label_text()))
        self.result_badge.setStyleSheet(
            "font-size:13pt;font-weight:bold;padding:10px;border-radius:6px;"
            "background:%s;color:%s;border:1px solid %s;"
            % (("#C8E6C9", "#1B5E20", "#81C784") if passed
               else ("#FFCDD2", "#B71C1C", "#E57373")))
        self.res_labels["band"].setText(
            "A=%.3f；C_final=%.3f；B=%.3f GHz（用户 C=%.3f）"
            % (p.get("A", 0), p.get("C_final", 0), p.get("B", 0),
               p.get("C_user", 0)))
        self.res_labels["init"].setText(
            "Ve0=%.3f V；N0=%s" % (s1.get("Ve0") or 0, s1.get("N0_total")))
        self.res_labels["n9"].setText(
            "步骤③ %s；当前 %s"
            % (snapshot.get("step3", {}).get("N9_step3", []),
               snapshot.get("step3", {}).get("N9", [])))
        self.res_labels["final"].setText(
            "N=%s；V=%.3f V" % (s5.get("final_N"), s5.get("final_V") or 0))
        self.res_labels["p"].setText(
            ", ".join("%.6f" % x for x in (s5.get("final_p") or [])))
        self.res_labels["constraint"].setText(
            "单峰约束: %s；可调段 p 单峰性: %s；峰值段: %s；衰减固定段: %s"
            % ("启用" if s5.get("unimodal_constraint") else "关闭",
               "是" if s5.get("p_unimodal") else "否",
               s5.get("peak_text", ""), s5.get("p_fixed_indices", [])))
        self.res_labels["pout"].setText(
            "min %.3f W @ %.3f GHz；max %.3f W @ %.3f GHz"
            % (m.get("p_min", float("nan")), m.get("f_min", float("nan")),
               m.get("p_max", float("nan")), m.get("f_max", float("nan"))))
        self.res_labels["gain"].setText(
            "min %.3f dB @ %.3f GHz；max %.3f dB @ %.3f GHz"
            % (m.get("g_min", float("nan")), m.get("f_min", float("nan")),
               m.get("g_max", float("nan")), m.get("f_max", float("nan"))))
        self.res_labels["flat"].setText(
            "Gmax-3=%.3f dB；Pmax/2=%.3f W；起伏=%.3f dB；跳变=%.3f dB"
            % (m.get("g_3db", float("nan")), m.get("p_3db", float("nan")),
               m.get("ripple_db", float("nan")),
               m.get("max_jump_db", float("nan"))))
        b = s5.get("band3db") or {}
        self.res_labels["bw"].setText(
            "左=%s；右=%s；宽度=%s"
            % (_fmt_freq(b.get("left")), _fmt_freq(b.get("right")),
               _fmt_freq(b.get("width"))))
        self.res_labels["pass"].setText(
            "Gneed=%.1f dB：%s；平坦度：%s；光滑度：%s；总校核：%s"
            % (p.get("Gneed", 0),
               "通过" if m.get("gain_ok") else "未通过",
               "通过" if m.get("flat_ok") else "未通过",
               "通过" if m.get("smooth_ok") else "未通过",
               "通过" if m.get("pass") else "未通过"))

    def table_label_text(self):
        if self.table is None:
            return "未载入"
        return "%d 点 / %.1f~%.1f GHz" % (
            len(self.table.rows), self.table.f_min, self.table.f_max)

    # ==================== 导航 ====================
    def _on_tree_item(self, item, old=None):
        if item is None:
            return
        data = item.data(0, Qt.UserRole)
        if not data:
            return
        kind, idx = data
        if kind == "page":
            self._set_page(int(idx))
        elif kind == "summary":
            self._set_page(5)
            self.tabs.setCurrentWidget(self.report_box)
        elif kind == "tab":
            self.tabs.setCurrentIndex(int(idx))

    def _set_page(self, idx):
        if self.pages is None:
            return
        self.pages.setCurrentIndex(int(idx))
        titles = {
            0: "① 色散耦合表", 1: "② 固定物理参数", 2: "③ 设计目标",
            3: "④ 优化设置", 4: "⑥ 调整与重算", 5: "结果摘要",
        }
        self.page_title.setText(titles.get(int(idx), "参数"))
        item = self._tree_page_items.get(int(idx))
        if idx == 5:
            item = self._tree_summary_item
        if item is not None and self.tree.currentItem() is not item:
            self.tree.blockSignals(True)
            self.tree.setCurrentItem(item)
            self.tree.blockSignals(False)

    def _select_tab(self, idx):
        self.tabs.setCurrentIndex(int(idx))

    # ==================== 参数收集 / 运行 ====================
    def _collect_params(self):
        if self._table_dirty:
            if not self._apply_table_widget(show_errors=True, force=True):
                return None
        if self.table is None:
            QMessageBox.warning(self, "缺少色散表", "请先在“① 色散耦合表”导入/填写并应用")
            return None
        try:
            p_init = _float_list(self.line_widgets["p_init"].text())
            N_init = _int_list(self.line_widgets["N_init"].text())
            sec = _int_list(self.line_widgets["section_seg_idx"].text())
            seed = (FIXED_SEED if self.reproducible_check.isChecked()
                    else random.randint(1, 2147483647))
            self._current_seed = seed
            params = GuideParams(
                I=self.num_widgets["I"].value(),
                V_init=self.num_widgets["V_init"].value(),
                p_init=p_init, N_init=N_init,
                w=self.num_widgets["w"].value(),
                t=self.num_widgets["t"].value(),
                Fn_K=self.num_widgets["Fn_K"].value(),
                loss_attu=self.num_widgets["loss_attu"].value(),
                section_seg_idx=sec,
                vpc_coeff=self.num_widgets["vpc_coeff"].value(),
                kc_coeff=self.num_widgets["kc_coeff"].value(),
                precision=self.precision_combo.currentText(),
                A=self.num_widgets["A"].value(),
                C=self.num_widgets["C"].value(),
                Gneed=self.num_widgets["Gneed"].value(),
                lin_margin=self.num_widgets["lin_margin"].value(),
                Pin_lin=self.num_widgets["Pin_lin"].value(),
                Pin_op=self.num_widgets["Pin_op"].value(),
                N_min=self.opt_widgets["n_min"].value(),
                N_max=self.opt_widgets["n_max"].value(),
                n_partitions=self.opt_widgets["n_partitions"].value(),
                max_iter=self.opt_widgets["max_iter"].value(),
                workers=self.opt_widgets["workers"].value(),
                bounds_lo=self.opt_widgets["lo"].value(),
                bounds_hi=self.opt_widgets["hi"].value(),
                seed=seed,
                final_step=self.opt_widgets["final_step"].value(),
                flatness_db=self.opt_widgets["flatness"].value(),
                smooth_jump_db=self.opt_widgets["jump"].value(),
                band_check_pin=("lin" if self.band_check_combo.currentIndex() == 0
                                else "op"),
                opt_pin_mode=("op" if self.opt_pin_combo.currentIndex() == 0
                              else "lin"),
                auto_smooth=self.auto_smooth_check.isChecked(),
                unimodal=self.unimodal_check.isChecked(),
                normal_chunk_len=self.normal_chunk_spin.value(),
                smooth_alpha_step=self.opt_widgets["alpha_step"].value(),
            ).normalize()
        except Exception as e:
            QMessageBox.warning(self, "参数错误", str(e))
            return None
        if params.A < self.table.f_min - 1e-9 or params.C > self.table.f_max + 1e-9:
            QMessageBox.warning(
                self, "参数错误",
                "A~C (%.3f~%.3f GHz) 必须位于色散表范围 %.3f~%.3f GHz 内"
                % (params.A, params.C, self.table.f_min, self.table.f_max))
            return None
        return params

    def _apply_runtime_params(self, eng):
        p = eng.params
        p.n_partitions = self.opt_widgets["n_partitions"].value()
        p.max_iter = self.opt_widgets["max_iter"].value()
        p.workers = self.opt_widgets["workers"].value()
        p.seed = (FIXED_SEED if self.reproducible_check.isChecked()
                  else random.randint(1, 2147483647))
        self._current_seed = p.seed
        p.bounds_lo = self.opt_widgets["lo"].value()
        p.bounds_hi = self.opt_widgets["hi"].value()
        p.final_step = self.opt_widgets["final_step"].value()
        p.flatness_db = self.opt_widgets["flatness"].value()
        p.smooth_jump_db = self.opt_widgets["jump"].value()
        p.auto_smooth = self.auto_smooth_check.isChecked()
        p.unimodal = self.unimodal_check.isChecked()
        p.normal_chunk_len = self.normal_chunk_spin.value()
        p.smooth_alpha_step = self.opt_widgets["alpha_step"].value()
        p.band_check_pin = ("lin" if self.band_check_combo.currentIndex() == 0
                            else "op")
        p.opt_pin_mode = ("op" if self.opt_pin_combo.currentIndex() == 0
                          else "lin")
        try:
            p.normalize()
        except Exception:
            pass

    def _start_all(self):
        if self.thread is not None:
            return
        params = self._collect_params()
        if params is None:
            return
        try:
            eng = GuidedEngine(self.table, params)
        except Exception as e:
            QMessageBox.warning(self, "无法创建引擎", str(e))
            return
        self._start_engine(eng, "all")

    def _start_engine(self, eng, mode, N_adj=None, V_adj=None):
        if self.thread is not None:
            return
        self.engine = eng
        self.last_snapshot = None
        self.report_box.setPlainText("运行中... 完成后显示最终报告。")
        self.cand_table.setRowCount(0)
        self.pareto_table.setRowCount(0)
        self._update_plot(None)
        self._update_result_summary(None)
        self._log("=" * 64)
        self._log("开始运行: %s" % {
            "all": "①→⑤ 完整引导优化", "rerun": "用当前 N/V 重新优化",
            "final": "用当前 N/V 仅重新扫频"}.get(mode, mode))
        self._log("单峰约束: %s；随机种子: %d (%s)"
                  % ("启用" if eng.params.unimodal else "关闭",
                     int(eng.params.seed),
                     "固定种子" if self.reproducible_check.isChecked() else "每次随机"))
        self._set_running(True)
        self.status_label.setText("运行中...")
        self.rvea_label.setText("RVEA: --")
        self.progress.setValue(0)
        self.tabs.setCurrentWidget(self.log_box)
        th = PipelineThread(eng, mode=mode, N_adj=N_adj, V_adj=V_adj)
        th.log_sig.connect(self._on_log)
        th.progress_sig.connect(self._on_progress)
        th.state_sig.connect(self._on_state)
        th.opt_progress_sig.connect(self._on_opt_progress)
        th.done_sig.connect(self._on_done)
        th.failed_sig.connect(self._on_failed)
        th.finished.connect(self._on_thread_finished)
        self.thread = th
        th.start()

    def _set_running(self, running):
        if not hasattr(self, "tb_run"):
            return
        self.tb_run.setEnabled((not running) and (self.thread is None))
        self.act_run.setEnabled((not running) and (self.thread is None))
        self.tb_stop.setEnabled(running)
        self.act_stop.setEnabled(running)
        self.tb_import.setEnabled(not running)
        self.act_import.setEnabled(not running)
        self.act_paste.setEnabled(not running)
        self.tb_load_main.setEnabled(not running)
        self.act_load_main.setEnabled(not running)
        has_final = bool(self.engine is not None and self.engine.state.final_full)
        has_design = bool(self.engine is not None and self.engine.state.N9)
        self.tb_save_csv.setEnabled((not running) and has_final)
        self.act_save_csv.setEnabled((not running) and has_final)
        self.tb_save_json.setEnabled((not running) and has_design)
        self.act_save_json.setEnabled((not running) and has_design)
        if self.pages is not None:
            self.pages.setEnabled(not running)
        if hasattr(self, "adjust_body"):
            self.adjust_body.setEnabled((not running) and has_design)

    def _stop(self):
        if self.thread is not None:
            self.tb_stop.setEnabled(False)
            self.act_stop.setEnabled(False)
            self.status_label.setText("正在停止...")
            self._log("请求停止...")
            self.thread.stop()

    # ==================== 信号 ====================
    def _log(self, msg):
        ts = datetime.now().strftime("%H:%M:%S")
        text = str(msg)
        if "\n" not in text:
            self.log_box.append("[%s] %s" % (ts, text))
        else:
            lines = text.splitlines()
            self.log_box.append("[%s] %s" % (ts, lines[0]))
            for line in lines[1:]:
                self.log_box.append("            " + line)
        self.log_box.verticalScrollBar().setValue(
            self.log_box.verticalScrollBar().maximum())

    def _on_log(self, msg):
        self._log(msg)

    def _on_progress(self, stage, pct, msg):
        bases = {0: 0.0, 1: 0.0, 2: 30.0, 3: 40.0, 4: 45.0, 5: 90.0}
        spans = {0: 0.0, 1: 30.0, 2: 10.0, 3: 5.0, 4: 45.0, 5: 10.0}
        overall = bases.get(stage, 0.0) + spans.get(stage, 0.0) * pct / 100.0
        self.progress.setValue(int(max(0, min(100, overall))))
        if msg:
            self.status_label.setText("阶段%d: %s" % (stage, msg))

    def _on_opt_progress(self, pct, pf):
        try:
            if pf is not None and len(pf) > 0:
                arr = np.asarray(pf, dtype=float)
                n = arr.shape[0]
                best = float(np.max(arr.sum(axis=1))) if arr.ndim == 2 else float("nan")
                self.rvea_label.setText(
                    "RVEA: %d%% | Pareto=%d | 最大总功率=%.1f W"
                    % (int(pct), n, best))
            else:
                self.rvea_label.setText("RVEA: %d%%" % int(pct))
        except Exception:
            self.rvea_label.setText("RVEA: %d%%" % int(pct))
        self.progress.setValue(int(max(0, min(100, 45 + 45 * pct / 100.0))))

    def _on_state(self, snapshot):
        self._apply_snapshot(snapshot)
        stage = int(snapshot.get("stage") or 0)
        end_pct = {1: 30, 2: 40, 3: 45, 4: 90, 5: 100}.get(stage)
        if end_pct is not None and not snapshot.get("done"):
            self.progress.setValue(end_pct)

    def _on_done(self, snapshot):
        self._apply_snapshot(snapshot)
        self._set_running(False)
        err = snapshot.get("error")
        if err:
            self.status_label.setText("未完成: %s" % err)
            self._log("运行未完成: %s" % err)
        else:
            self.status_label.setText("完成")
            self.progress.setValue(100)
            # 完成后直接看结果
            self._set_page(5)
            try:
                self.tree.blockSignals(True)
                self.tree.setCurrentItem(self._tree_summary_item)
                self.tree.blockSignals(False)
            except Exception:
                pass
            self.tabs.setCurrentWidget(self.report_box)
        warns = list(snapshot.get("warnings") or [])
        if warns:
            QMessageBox.warning(
                self, "完成 (有警告)",
                "\n".join("• " + str(w) for w in warns[:12]))
        if (not err and (snapshot.get("step5") or {}).get("final_pass") is False):
            QMessageBox.information(
                self, "频带校核未通过",
                "最终结果的带内平坦度/光滑度/增益校核未通过。\n"
                "请查看“最终报告/日志”，或按“⑥ 调整与重算”调整 N/V。")

    def _on_failed(self, msg):
        self._set_running(False)
        self.status_label.setText("失败")
        QMessageBox.critical(self, "计算失败", str(msg))
        self._log("计算失败: %s" % msg)

    def _on_thread_finished(self):
        self.thread = None
        self._set_running(False)

    # ==================== 快照 -> 界面 ====================
    def _apply_snapshot(self, snapshot):
        if snapshot is None:
            return
        self.last_snapshot = snapshot
        self._update_plot(snapshot)
        summary = snapshot.get("summary") or ""
        if summary:
            self.report_box.setPlainText(summary)
        self._fill_candidate_table(snapshot)
        self._fill_pareto_table(snapshot)
        self._update_summary_card()
        self._update_result_summary(snapshot)
        st5 = snapshot.get("step5") or {}
        if st5.get("final_N") and st5.get("final_p"):
            self._populate_adjust_controls(snapshot)

    def _rebuild_n_spins(self, count):
        for w in list(self.n_labels) + list(self.n_spins):
            try:
                self.n_grid_layout.removeWidget(w)
                w.deleteLater()
            except Exception:
                pass
        self.n_labels = []
        self.n_spins = []
        for i in range(int(count)):
            lab = QLabel("N%d" % (i + 1))
            sp = QSpinBox()
            sp.setRange(1, 9999)
            sp.setValue(1)
            sp.setMinimumWidth(58)
            r = i // 3
            c = (i % 3) * 2
            self.n_grid_layout.addWidget(lab, r, c)
            self.n_grid_layout.addWidget(sp, r, c + 1)
            self.n_labels.append(lab)
            self.n_spins.append(sp)

    def _populate_adjust_controls(self, snapshot):
        st5 = snapshot.get("step5") or {}
        N = list(st5.get("final_N") or [])
        V = st5.get("final_V")
        self._rebuild_n_spins(len(N))
        fixed = set(self.engine.state.fixed9) if self.engine is not None else set()
        for i, sp in enumerate(self.n_spins):
            sp.setValue(int(N[i]))
            if i in fixed:
                sp.setEnabled(False)
                sp.setToolTip("衰减段 N 固定, 不允许在步骤⑥调整")
            else:
                sp.setEnabled(True)
                sp.setToolTip("可调段 N")
        if V is not None:
            try:
                self.v_adjust_spin.setValue(float(V))
            except Exception:
                pass
        n_opt = len(self.engine.state.N9) if self.engine is not None else 0
        self.adjust_info.setText(
            "当前最终 N 共 %d 段；优化器 N9 段数 %d；衰减段固定索引 %s。\n"
            "“重新优化”以当前面板 N 作为新的 N9 重跑 RVEA；“仅重新扫频”保持当前 p。"
            % (len(N), n_opt, sorted(fixed)))
        self.adjust_body.setEnabled(bool(n_opt))

    def _fill_candidate_table(self, snapshot):
        cands = (snapshot.get("step5") or {}).get("candidates") or []
        self.cand_table.setRowCount(len(cands))
        final_method = (snapshot.get("step5") or {}).get("final_method")
        for i, c in enumerate(cands):
            m = c.get("metrics") or {}
            vals = [
                c.get("label", ""),
                _fmt(m.get("g_min"), 3), _fmt(m.get("g_max"), 3),
                _fmt(m.get("ripple_db"), 3), _fmt(m.get("max_jump_db"), 3),
                _fmt(m.get("p_min"), 2), _fmt(m.get("p_max"), 2),
                "是" if m.get("pass") else "否",
            ]
            for j, val in enumerate(vals):
                item = QTableWidgetItem(str(val))
                item.setTextAlignment(Qt.AlignCenter)
                if final_method and c.get("label") == final_method:
                    item.setBackground(QBrush(QColor("#C8E6C9")))
                self.cand_table.setItem(i, j, item)

    def _fill_pareto_table(self, snapshot):
        st4 = snapshot.get("step4") or {}
        F = st4.get("pareto_F") or []
        P = st4.get("pareto_pop") or []
        best = st4.get("best_idx", -1)
        if not F:
            self.pareto_table.setRowCount(0)
            return
        n_p = len(P[0]) if P else 0
        headers = ["序号", "A(W)", "B(W)", "C(W)", "总功率(W)"] + \
                  ["p[%d]" % i for i in range(n_p)]
        self.pareto_table.setColumnCount(len(headers))
        self.pareto_table.setHorizontalHeaderLabels(headers)
        self.pareto_table.setRowCount(len(F))
        for i, row in enumerate(F):
            vals = [str(i)] + [_fmt(x, 3) for x in row] + [_fmt(sum(row), 3)]
            if P and i < len(P):
                vals += [_fmt(x, 6) for x in P[i]]
            for j, val in enumerate(vals):
                item = QTableWidgetItem(str(val))
                item.setTextAlignment(Qt.AlignCenter)
                if i == best:
                    item.setBackground(QBrush(QColor("#C8E6C9")))
                self.pareto_table.setItem(i, j, item)

    def _update_plot(self, snapshot):
        ax1, ax2 = self.ax_gain, self.ax_pout
        ax1.clear()
        ax2.clear()
        ax1.set_title("增益 G(f)")
        ax2.set_title("输出功率 Pout(f)")
        ax1.set_xlabel("频率 (GHz)")
        ax1.set_ylabel("增益 (dB)")
        ax2.set_xlabel("频率 (GHz)")
        ax2.set_ylabel("输出功率 (W)")
        ax1.grid(True, alpha=0.3)
        ax2.grid(True, alpha=0.3)

        if snapshot is None:
            ax1.text(0.5, 0.5, "等待运行引导优化", ha="center", va="center",
                     transform=ax1.transAxes, color="#888")
            ax2.text(0.5, 0.5, "步骤⑤完成后显示最终饱和 Pout(freq)",
                     ha="center", va="center", transform=ax2.transAxes, color="#888")
            self.fig.tight_layout()
            self.canvas.draw_idle()
            return

        params = snapshot.get("params") or {}
        A = params.get("A")
        B = params.get("B")
        C = params.get("C_final")
        C_user = params.get("C_user")
        step1 = snapshot.get("step1") or {}
        step5 = snapshot.get("step5") or {}

        lin_f = step1.get("lin_freqs") or []
        lin_g = step1.get("lin_gain") or []
        if lin_f and lin_g:
            ax1.plot(lin_f, lin_g, color="#1565C0", lw=1.6, marker="o",
                     ms=2.8, label="步骤① 小信号线性设计")
            if step1.get("gmax") is not None:
                ax1.axhline(float(step1["gmax"]) - 3.0, color="#1565C0",
                            ls="--", lw=1, alpha=0.8, label="设计最大增益 - 3 dB")

        final_full = step5.get("final_full") or []
        fr, gs, ps = [], [], []
        if final_full:
            fr = [r["freq"] for r in final_full]
            gs = [r["gain_sat"] for r in final_full]
            ps = [r["pout_sat"] for r in final_full]
            ax1.plot(fr, gs, color="#2E7D32", lw=1.7, label="最终饱和增益 (Pin_op)")
            ax2.plot(fr, ps, color="#C62828", lw=1.7, label="最终饱和 Pout (Pin_op)")
            fm = step5.get("final_metrics") or {}
            if fm.get("g_3db") is not None:
                ax1.axhline(float(fm["g_3db"]), color="#2E7D32", ls="--",
                            lw=1, alpha=0.8, label="最终 Gmax - 3 dB")
            b = step5.get("band3db") or {}
            if b.get("left") is not None and b.get("right") is not None:
                ax2.axvspan(float(b["left"]), float(b["right"]),
                            color="#C8E6C9", alpha=0.45, label="饱和功率 3 dB 带宽")
            if fm.get("p_3db") is not None:
                ax2.axhline(float(fm["p_3db"]), color="#C62828", ls="--",
                            lw=1, alpha=0.8, label="Pout_max / 2")
        else:
            ax2.text(0.5, 0.5, "完成步骤⑤后显示最终饱和 Pout(freq)",
                     ha="center", va="center", transform=ax2.transAxes, color="#888")

        if A is not None and C is not None:
            for ax in (ax1, ax2):
                ax.axvspan(float(A), float(C), color="#E3F2FD", alpha=0.5)
                ax.axvline(float(A), color="k", ls=":", lw=1)
                if B is not None:
                    ax.axvline(float(B), color="k", ls=":", lw=1)
                ax.axvline(float(C), color="k", ls=":", lw=1)
                if C_user is not None and abs(float(C_user) - float(C)) > 1e-6:
                    ax.axvline(float(C_user), color="#9E9E9E", ls="-.", lw=1)
            ax1.text(float(A), ax1.get_ylim()[1], " A", color="k", fontsize=8, va="top")
            if B is not None:
                ax1.text(float(B), ax1.get_ylim()[1], " B", color="k", fontsize=8, va="top")
            ax1.text(float(C), ax1.get_ylim()[1], " C", color="k", fontsize=8, va="top")
            if C_user is not None and abs(float(C_user) - float(C)) > 1e-6:
                ax1.text(float(C_user), ax1.get_ylim()[1], " 用户C",
                         color="#757575", fontsize=8, va="top")

        if final_full and fr:
            ax1.set_xlim(min(fr), max(fr))
            ax2.set_xlim(min(fr), max(fr))
        elif A is not None and C is not None:
            pad = max((float(C) - float(A)) * 0.12, 1.0)
            ax1.set_xlim(float(A) - pad, float(C) + pad)
            ax2.set_xlim(float(A) - pad, float(C) + pad)

        if ax1.get_legend_handles_labels()[0]:
            ax1.legend(loc="best", fontsize=7.5)
        if ax2.get_legend_handles_labels()[0]:
            ax2.legend(loc="best", fontsize=7.5)
        self.fig.tight_layout()
        self.canvas.draw_idle()

    # ==================== 保存 ====================
    def _save_csv(self):
        if self.engine is None or not self.engine.state.final_full:
            QMessageBox.warning(self, "没有结果", "请先完成一次完整的步骤①→⑤")
            return
        os.makedirs(RESULTS_DIR, exist_ok=True)
        default = os.path.join(
            RESULTS_DIR, "TWT_Guided_%s.csv"
            % datetime.now().strftime("%Y%m%d_%H%M%S"))
        path, _ = QFileDialog.getSaveFileName(
            self, "保存引导优化结果", default, "CSV 文件 (*.csv)")
        if not path:
            return
        if not path.lower().endswith(".csv"):
            path += ".csv"
        try:
            self.engine.export_csv(path)
            self._log("结果已保存: %s" % path)
            QMessageBox.information(self, "保存成功", "结果已保存:\n%s" % path)
        except Exception as e:
            QMessageBox.critical(self, "保存失败", str(e))

    def _save_json(self):
        if self.engine is None or not self.engine.state.N9:
            QMessageBox.warning(self, "没有配置", "请先完成至少步骤①→③")
            return
        os.makedirs(RESULTS_DIR, exist_ok=True)
        default = os.path.join(
            RESULTS_DIR, "TWT_Guided_Config_%s.json"
            % datetime.now().strftime("%Y%m%d_%H%M%S"))
        path, _ = QFileDialog.getSaveFileName(
            self, "保存引导设计配置", default, "JSON 文件 (*.json)")
        if not path:
            return
        if not path.lower().endswith(".json"):
            path += ".json"
        try:
            self.engine.export_config(path)
            self._log("配置已保存: %s" % path)
            QMessageBox.information(self, "保存成功", "配置已保存:\n%s" % path)
        except Exception as e:
            QMessageBox.critical(self, "保存失败", str(e))

    # ==================== 步骤⑥ ====================
    def _collect_nv(self):
        if self.engine is None:
            return None, None
        n_len = len(self.engine.state.N9)
        if n_len <= 0:
            QMessageBox.warning(self, "无法调整", "尚未完成步骤③ (N9 为空)")
            return None, None
        if n_len > len(self.n_spins):
            QMessageBox.warning(self, "无法调整", "N9 段数超过面板输入框数量")
            return None, None
        N = [self.n_spins[i].value() for i in range(n_len)]
        V = self.v_adjust_spin.value()
        if any(n <= 0 for n in N):
            QMessageBox.warning(self, "N 无效", "N 必须为正整数")
            return None, None
        if V <= 0:
            QMessageBox.warning(self, "V 无效", "V 必须大于 0")
            return None, None
        return N, V

    def _rerun_optimize(self):
        if self.thread is not None:
            return
        if self.engine is None or not self.engine.state.N9:
            QMessageBox.warning(self, "无法重新优化", "尚未完成步骤①→③")
            return
        N, V = self._collect_nv()
        if N is None:
            return
        self._apply_runtime_params(self.engine)
        ret = QMessageBox.question(
            self, "重新优化",
            "将使用当前 N=%s、V=%.2f V 重新执行 RVEA (%d 代)。\n"
            "单峰约束: %s；继续吗?"
            % (N, V, self.engine.params.max_iter,
               "启用" if self.engine.params.unimodal else "关闭"),
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
        if ret != QMessageBox.Yes:
            return
        self._start_engine(self.engine, "rerun", N, V)

    def _rerun_final(self):
        if self.thread is not None:
            return
        if self.engine is None or not self.engine.state.final_p:
            QMessageBox.warning(self, "无法重扫", "尚无最终 p 结果")
            return
        N, V = self._collect_nv()
        if N is None:
            return
        self._apply_runtime_params(self.engine)
        self._start_engine(self.engine, "final", N, V)

    # ==================== 帮助 / 关闭 ====================
    def _show_help(self):
        self.tabs.setCurrentWidget(self.help_box)

    def _show_about(self):
        QMessageBox.about(
            self, "关于",
            "行波管引导优化器 (TWT_GUIDED_OPT_REPO)\n\n"
            "色散表 → 线性 3 dB 设计 → 周期离散 → RVEA 多频优化 → 饱和结果报告\n"
            "单峰周期约束可在“④ 优化设置”中开启/关闭。\n"
            "物理核心: VFSOLVER/TWT_CORE_SIMP.py\n"
            "优化器: VFSOLVER-MUTLFREQ/RVEA_CORE_UNIMODAL.py")

    def closeEvent(self, event):
        if self.thread is not None and self.thread.isRunning():
            ret = QMessageBox.question(
                self, "正在计算", "计算仍在进行，是否停止并退出?",
                QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
            if ret != QMessageBox.Yes:
                event.ignore()
                return
            try:
                self.thread.stop()
                self.thread.wait(15000)
            except Exception:
                pass
        self._save_ui_state()
        try:
            if self.thread is not None and self.thread.isRunning():
                self.thread.wait(2000)
        except Exception:
            pass
        super().closeEvent(event)

    # ==================== 说明文本 ====================
    @staticmethod
    def _help_text():
        return (
            "使用说明 / 算法口径\n"
            "============================================================\n"
            "界面\n"
            "  · 左侧“项目导航”一次只显示一个参数页；顶部工具栏提供导入/加载/运行/停止/保存。\n"
            "  · 运行完成后自动切到“结果摘要”，右侧可看最终报告、日志、候选方案和 Pareto。\n"
            "  · 色散表页编辑后请点“应用表格”；直接点“一键执行”也会自动应用。\n"
            "\n"
            "① 初始设计\n"
            "  · 小信号 Pin = Pin_lin (默认 1e-4 W)，线性最大增益目标 = Gneed + 余量 (默认 50 dB)。\n"
            "  · 只在指定频带 A~C 内求最大线性增益与 3 dB 点，忽略色散表带外低频高 Kc 尖峰。\n"
            "  · 自动调节总周期数 N（整数），再自动搜索束压 V，使 A 落在最大增益左侧 -3 dB 点。\n"
            "  · 只有正常段 N 按比例缩放；衰减/漂移段 N、p 固定不变。\n"
            "\n"
            "② 带宽校核 / C 推荐\n"
            "  · 在所选“带宽校核 Pin”下计算 A、B=(A+C)/2、C 三点及带内最大增益；\n"
            "    要求三点增益都 ≥ 带内最大增益 - 平坦度要求(默认 3 dB)。\n"
            "  · C 不满足时，按 Kc(C)=Kc(A)/2 推荐更窄的 C，并提示原频带可能无法满足；\n"
            "    若新 C 下步骤①的峰值/A 3 dB 条件不再成立，会用新 C 重做步骤①。\n"
            "  · 默认用 Pin_lin 校核；可在高级设置切换为工作 Pin。\n"
            "\n"
            "③ 周期数离散化（正常段按块长拆分，衰减段保留）\n"
            "  · 正常段每 6 周期一块（高级设置可改块长），衰减/漂移段原样保留；\n"
            "    总段数可变。例: N=[18,1,36], 衰减索引[1] ->\n"
            "    N9=[6,6,6,1,6,6,6,6,6,6], 衰减索引[3]；\n"
            "    N=[18,3,18,3,36], 衰减[1,3] -> 14 段, 衰减[3,7]。\n"
            "  · 衰减段新索引 = 它前面所有原始段展开后的子段数（从0开始的前缀计数）；\n"
            "    对离散结构的扫频/优化一律使用映射后的 section9，不能用原始索引。\n"
            "  · 衰减段的 N 和 p 固定：步骤①只缩放正常段 N；步骤④只优化正常段 p；\n"
            "    步骤⑤末端 N 微调、步骤⑥面板也不改衰减段。\n"
            "  · p 按子段复制；比较原结构与离散结构的带内/A,B,C 输出，一致才算离散化正确。\n"
            "\n"
            "④ RVEA 多频点优化\n"
            "  · 固定 N9、V、I、Pin、Fn_K、调整系数；只优化可调段 p（衰减段 p 固定，\n"
            "    段数可变）。\n"
            "  · 可选“单峰约束”：只对可调段 p（非衰减段）投影为“先单调增、后单调减”\n"
            "    的单峰序列（弱单调，允许平台）；衰减段 p 固定，不参与修复。\n"
            "    取消勾选则使用原版 RVEA 搜索。\n"
            "  · 默认分区数 p=12 → 3 目标参考向量/种群 = C(14,2)=91；最大迭代 50；\n"
            "    其他 SBX/PM/α 用参考优化器默认值。\n"
            "  · 优化前会抽取 A,B,C 初始输出与扫频器逐点核对。\n"
            "  · 推荐方案 = Pareto 中 A+B+C 总功率最大的解；Pareto 表可查看全部。\n"
            "\n"
            "⑤ 最终扫频 / 平滑 / 报告\n"
            "  · 用 p_opted 在 A~C 内加密扫频，校核：最小饱和增益 ≥ Gneed、\n"
            "    带内起伏 ≤ 平坦度要求、最大相邻跳变 ≤ 跳变上限(默认 2 dB)。\n"
            "  · 不通过时自动 α 阻尼和末端可调段 N/V 微调；衰减段 N 固定不动；\n"
            "    仍不通过则报告最接近的候选。\n"
            "  · 报告给出饱和最大/最小功率与增益、Gmax-3dB、Pmax/2、饱和功率\n"
            "    3 dB 带宽、带内 Pout(freq) 表，以及可调段 p 单峰性和峰值段。\n"
            "  · 注意：最终验收按工作 Pin 的饱和列；最终 p 的小信号曲线可能有凹陷。\n"
            "\n"
            "⑥ 不满意时调整\n"
            "  · 在“⑥ 调整与重算”微调末端可调段 N 或 V；衰减段 N 输入框禁用；\n"
            "    可“重新优化”(RVEA，较慢) 或“仅重新扫频”(保持当前 p，只换 N/V 重扫，较快)。\n"
            "  · 步骤①原始 Ve0/N0 始终保留；报告会注明步骤⑥的改动。\n"
            "\n"
            "关于随机数 / 随机种子\n"
            "  · RVEA 是随机进化算法：初始种群、SBX 交叉、PM 变异都需要随机数来探索设计空间，\n"
            "    这是算法本身的性质，不是物理设计参数。\n"
            "  · 界面默认固定种子 2024（“高级设置 → 随机性与复现”保持勾选），所以相同输入\n"
            "    会得到相同结果，日常使用不需要关心随机数。\n"
            "  · 取消“固定随机种子”后，每次运行会用新的随机种子（日志会记录），结果可能\n"
            "    略有不同；这适合想看不同随机起点的情况。\n"
            "\n"
            "物理核心一致性\n"
            "  · 引导程序与单峰优化器固定使用 VFSOLVER/TWT_CORE_SIMP.py；\n"
            "    VFSOLVER-MUTLFREQ 的原 RVEA GUI 仍使用其本地物理核心，两者两行公式不同，\n"
            "    单独运行原 RVEA GUI 的结果会与主 GUI 不同；请以本程序/主 GUI 为准。\n"
        )


# --------------------------------------------------------------------------
# 入口
# --------------------------------------------------------------------------
def _app_stylesheet():
    return (
        "QMainWindow { background:#F3F5F7; }"
        "QWidget { font-size:9.5pt; }"
        "QGroupBox { font-weight:bold; border:1px solid #CFD8DC;"
        "border-radius:6px; margin-top:10px; padding-top:8px; background:#FFFFFF; }"
        "QGroupBox::title { subcontrol-origin:margin; left:10px; padding:0 4px;"
        "color:#1565C0; }"
        "QTreeWidget { background:#FFFFFF; border:1px solid #CFD8DC;"
        "border-radius:6px; font-size:9.5pt; }"
        "QTreeWidget::item { padding:5px 2px; }"
        "QTreeWidget::item:selected { background:#E3F2FD; color:#0D47A1; }"
        "QTabWidget::pane { border:1px solid #CFD8DC; background:#FFFFFF; }"
        "QTabBar::tab { padding:6px 12px; background:#ECEFF1;"
        "border:1px solid #CFD8DC; border-bottom:none; margin-right:2px; }"
        "QTabBar::tab:selected { background:#FFFFFF; color:#0D47A1;"
        "font-weight:bold; }"
        "QPushButton { padding:5px 9px; border:1px solid #B0BEC5;"
        "border-radius:4px; background:#FFFFFF; }"
        "QPushButton:hover { background:#E3F2FD; }"
        "QPushButton:disabled { color:#9E9E9E; background:#EEEEEE; }"
        "QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox { padding:4px;"
        "border:1px solid #B0BEC5; border-radius:3px; background:#FFFFFF; }"
        "QTableWidget { gridline-color:#E0E0E0; background:#FFFFFF; }"
        "QHeaderView::section { background:#ECEFF1; font-weight:bold;"
        "padding:4px; border:1px solid #CFD8DC; }"
        "QProgressBar { border:1px solid #B0BEC5; border-radius:3px;"
        "text-align:center; background:#FFFFFF; }"
        "QProgressBar::chunk { background:#43A047; }"
        "QStatusBar { background:#ECEFF1; }"
        "QToolBar { background:#FFFFFF; border-bottom:1px solid #CFD8DC;"
        "spacing:4px; padding:4px; }"
    )


def run():
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    app.setFont(QFont("Microsoft YaHei", 9))
    app.setStyleSheet(_app_stylesheet())
    win = MainWindow()
    win.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    run()
