# -*- coding: utf-8 -*-
"""核心层的可预期错误类型。"""


class SwsError(Exception):
    """SWS 数据处理 / 参数校验失败。GUI 会把它显示在日志和弹窗中。"""
