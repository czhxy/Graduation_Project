# -*- coding: utf-8 -*-
"""数据层：Dataset、四组统计、数据校验。"""
from .masking import ForegroundRemovedDataset  # noqa: F401
from .waterbirds import (  # noqa: F401
    DEFAULT_DATA_ROOT,
    GROUP_CN,
    GROUP_NAMES,
    GROUP_OF,
    PROJECT_ROOT,
    SPLIT_IDS,
    WaterbirdsDataset,
    read_metadata,
    split_dataset,
)
