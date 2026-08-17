# -*- coding: utf-8 -*-
"""ann_02 运行时特征配置与校验。"""

# 前端允许选手勾选的 30 个候选变量。
# 当前开发交付只保留“候选池 + 默认特征 + 校验规则”，
# 不再保留算法组内部实验阶段使用的推荐 15/18/20 等预设方案。
FRONTEND_CANDIDATE_FEATURES = [
    "FIC10101.PV", "FIC10301.PV", "RA10301.PV", "QIC10312.PV", "FI10302.PV",
    "TT10201.PV", "PI10101.PV", "TI10313.PV", "FI10502.PV", "TI10707.PV",
    "PI10701.PV", "FT10201.PV", "TI10307.PV", "TI10301.PV", "PI10302.PV",
    "LIC10301.PV", "TI10303.PV", "TIC10309.PV", "TI10304.PV", "TI10305.PV",
    "PDI10302.PV", "PIC10301.PV", "PI10502.PV", "TI10308.PV", "PDIC10402.PV",
    "TI10401.PV", "TI10302.PV", "TIC10314.PV", "PI10401.PV", "LIC10401.PV",
]

# 系统内部默认使用的官方 12 特征。
DEFAULT_FEATURE_NAMES = [
    "FIC10101.PV", "FIC10301.PV", "RA10301.PV", "FI10302.PV", "FI10502.PV",
    "FT10201.PV", "TI10307.PV", "TI10301.PV", "PI10302.PV", "LIC10301.PV",
    "TI10303.PV", "PDI10302.PV",
]

# 兼容旧代码/旧文档中的命名。
DEFAULT_FEATURE_SET_NAME = "base_12"
BASE_12_FEATURES = DEFAULT_FEATURE_NAMES
FRONTEND_30_FEATURES = FRONTEND_CANDIDATE_FEATURES

# 仅保留兼容开发过渡所需的别名；不再支持推荐 15/18/20 等实验预设。
COMPATIBLE_DEFAULT_SET_NAMES = {"base_12", "default", "official_default"}


def get_default_feature_names() -> list[str]:
    """返回系统内部默认特征列表。"""
    return list(DEFAULT_FEATURE_NAMES)


def get_frontend_candidate_features() -> list[str]:
    """返回前端允许选手勾选的候选变量。"""
    return list(FRONTEND_CANDIDATE_FEATURES)


def normalize_feature_list(feature_names: list[str]) -> list[str]:
    """规范化前端传入的特征列表，去掉空白项。"""
    normalized = []
    for name in feature_names:
        stripped = str(name).strip()
        if stripped:
            normalized.append(stripped)
    return normalized


def validate_frontend_feature_selection(feature_names: list[str]) -> list[str]:
    """
    校验前端勾选的自定义特征列表。

    规则：
    - 至少选择 1 个特征
    - 不允许重复
    - 必须全部来自前端 30 个候选变量
    """
    if not feature_names:
        raise ValueError("前端自定义特征列表不能为空。")

    normalized = normalize_feature_list(feature_names)
    if not normalized:
        raise ValueError("前端自定义特征列表不能为空。")
    if len(normalized) != len(set(normalized)):
        raise ValueError("前端自定义特征列表中存在重复特征。")

    allowed = set(FRONTEND_CANDIDATE_FEATURES)
    unknown = [name for name in normalized if name not in allowed]
    if unknown:
        raise ValueError(
            "前端自定义特征必须来自 frontend_30 候选池，非法特征："
            + ", ".join(unknown)
        )
    return normalized


def resolve_compatible_feature_set_name(name: str | None) -> str:
    """
    兼容旧的 --feature-set 参数。

    当前开发交付不再鼓励前端/后端传递命名特征集；
    该函数只保留对默认特征集别名的兼容解析。
    """
    normalized = str(name or "").strip().lower()
    if not normalized:
        return DEFAULT_FEATURE_SET_NAME
    if normalized in COMPATIBLE_DEFAULT_SET_NAMES:
        return DEFAULT_FEATURE_SET_NAME
    raise ValueError(
        "当前开发交付已不再支持推荐型命名特征集，请直接传入 feature_list；"
        f"若希望使用系统默认特征，请传空 feature_list 或使用默认别名 {sorted(COMPATIBLE_DEFAULT_SET_NAMES)}。"
    )
