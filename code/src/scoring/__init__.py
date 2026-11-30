# -*- coding: utf-8 -*-
"""头级评分：负组对比（negroups）与 TextSpan 背景方向（background）。"""
from .negroups import DIRECTIONS, accumulate_scores  # noqa: F401
from .background import accumulate_bg_scores, unit_mean  # noqa: F401
