# -*- coding: utf-8 -*-
"""评测层：零样本推理与指标计算。"""
from .zeroshot import (  # noqa: F401
    DEFAULT_CLASS_NAMES,
    DEFAULT_PROMPT_TEMPLATE,
    build_text_embeddings,
    compute_background_metrics,
    compute_metrics,
    format_background_metrics,
    format_metrics,
    predict_background,
    predict_dataset,
    score_image_paths,
)
