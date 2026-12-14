"""ViT-B/16 在 Waterbirds 上的 LTC 对照头，编号从零开始。"""
# LAION 用官方 pred_biased_cls_heads，OpenAI 用训练集动态定位结果。
LTC_LAION = [(10, 10), (11, 3), (11, 6)]
LTC_OPENAI = [(11, 3), (11, 9), (9, 6)]
LTC_HEADS_BY_WEIGHT = {"laion": LTC_LAION, "openai": LTC_OPENAI}
WEIGHT_LABEL = {"laion": "LAION（主线）", "openai": "OpenAI（参照）"}


def resolve_weight(tag, weight="auto"):
    """保留历史约定，显式权重优先，否则从标签判断。"""
    if weight != "auto":
        return weight
    return "laion" if "laion" in (tag or "").lower() else "openai"
