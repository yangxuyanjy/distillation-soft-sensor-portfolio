# -*- coding: utf-8 -*-
"""
ann_02/scoring_rules.py

正式评分规则的稳定共享模块。

用途：
- 给 `score.py` 提供正式 phase 配置、聚合逻辑、评分权重与底层计算函数；
- 给内部实验脚本复用，避免正式交付逻辑依赖实验脚本本身。

说明：
- 本文件同时保留：
  1) 内部实验用的“相对比较函数”（relative scoring helpers）
  2) 正式交付用的“绝对评分函数”（absolute scoring helpers）
- 正式比赛应采用“绝对分数 + 相对排名”：
  - 每个模型先独立算出绝对测试分
  - 排名再由后端按总分排序
"""

import csv
import math
import os

import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, r2_score

PHASE_FILE_SPLITS = {
    "practice": {
        "display_name": "练习阶段",
        "files": [
            "实验数据-20260720183415.csv",
            "实验数据-20260720193402.csv",
            "实验数据-20260720163927.csv",
        ],
        "note": "更接近训练分布，难度渐进，适合选手上手与调参反馈。",
    },
    "competition": {
        "display_name": "比赛阶段",
        "files": [
            "实验数据-20260720180034.csv",
            "实验数据-20260720190748.csv",
            "实验数据-20260720173105.csv",
        ],
        "note": "更难、更 OOD、更能拉开模型差距，适合正式比赛评分。",
    },
}

AGGREGATION_MODES = [
    {
        "name": "pooled",
        "display_name": "三文件拼接统一计算",
        "description": "把该阶段 3 个文件的全部样本拼接后统一计算 RMSE / NRMSE / R²。",
    },
    {
        "name": "per_file_mean",
        "display_name": "逐文件分别计算后平均",
        "description": "先对 3 个文件分别计算指标，再对文件级指标做简单平均。当前 3 个文件样本数相同，此方式更强调每个工况等权。",
    },
]

# 内部实验使用：比较不同 NRMSE / R² 权重对排名的影响
SCORING_VARIANTS = [
    {
        "name": "balanced_50_50",
        "display_name": "平衡型 50/50",
        "nrmse_weight": 0.50,
        "r2_weight": 0.50,
        "note": "推荐作为第一版实验基线：两个指标先转成分项分数，再做等权平均。",
    },
    {
        "name": "nrmse_70_r2_30",
        "display_name": "NRMSE 主导 70/30",
        "nrmse_weight": 0.70,
        "r2_weight": 0.30,
        "note": "更强调误差控制，同时保留 R² 作为辅助区分。",
    },
    {
        "name": "nrmse_80_r2_20",
        "display_name": "NRMSE 主导 80/20",
        "nrmse_weight": 0.80,
        "r2_weight": 0.20,
        "note": "更接近正式比赛思路，弱化 R² 的影响。",
    },
]

# 内部实验中的推荐方案（用于 phase_scoring_experiment.py 生成建议）
DEFAULT_RECOMMENDATIONS = {
    "practice": {
        "aggregation": "per_file_mean",
        "scoring_variant": "balanced_50_50",
        "reason": "练习阶段更适合强调文件等权与可解释反馈，让选手同时关注误差与拟合趋势。",
    },
    "competition": {
        "aggregation": "per_file_mean",
        "scoring_variant": "nrmse_70_r2_30",
        "reason": "比赛阶段仍建议保留三个文件等权，但总分更偏向 NRMSE，以突出正式预测误差控制能力。",
    },
}

# 正式交付使用：绝对评分规则（与当前参与选手数量无关）
# 字段含义：
# - nrmse_excellent：达到该值及以下时，NRMSE 分项按满分处理
# - nrmse_floor：达到该值及以上时，NRMSE 分项按 0 分处理
# - r2_floor：达到该值及以下时，R² 分项按 0 分处理
# - r2_excellent：达到该值及以上时，R² 分项按满分处理
ABSOLUTE_PHASE_SCORING_RULES = {
    "practice": {
        "display_name": "练习阶段",
        "aggregation": "per_file_mean",
        "weights": {"nrmse": 0.50, "r2": 0.50},
        "nrmse_excellent": 0.258,
        "nrmse_floor": 0.270,
        "r2_floor": 0.860,
        "r2_excellent": 0.873,
        "note": "基于当前内部基线实验范围设定，练习阶段强调可解释反馈与上手体验。",
    },
    "competition": {
        "display_name": "比赛阶段",
        "aggregation": "per_file_mean",
        "weights": {"nrmse": 0.70, "r2": 0.30},
        "nrmse_excellent": 0.286,
        "nrmse_floor": 0.310,
        "r2_floor": 0.840,
        "r2_excellent": 0.861,
        "note": "基于当前内部基线实验范围设定，比赛阶段更强调误差控制能力。",
    },
}


def get_scoring_variant(name: str) -> dict:
    for variant in SCORING_VARIANTS:
        if variant["name"] == name:
            return variant
    raise KeyError(f"未知 scoring variant: {name}")



def get_absolute_phase_rule(phase_key: str) -> dict:
    if phase_key not in ABSOLUTE_PHASE_SCORING_RULES:
        raise KeyError(f"未知 phase: {phase_key}")
    return ABSOLUTE_PHASE_SCORING_RULES[phase_key]



def metrics(y_true, y_pred):
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    target_mean = float(np.mean(y_true))
    nrmse = rmse / abs(target_mean) if not np.isclose(target_mean, 0.0) else float("nan")
    r2 = float(r2_score(y_true, y_pred))
    return rmse, nrmse, r2



def safe_float(value):
    if value is None:
        return float("nan")
    try:
        return float(value)
    except Exception:
        return float("nan")



def read_metrics_by_file(result_dir: str) -> list[dict]:
    metrics_path = os.path.join(result_dir, "metrics_by_file.csv")
    rows = []
    with open(metrics_path, "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append({
                "file_name": row["file_name"],
                "rows_total": int(row["rows_total"]),
                "rows_evaluated": int(row["rows_evaluated"]),
                "rmse": safe_float(row.get("rmse")),
                "nrmse": safe_float(row.get("nrmse")),
                "r2": safe_float(row.get("r2")),
            })
    return rows



def read_prediction_file(prediction_csv: str) -> tuple[np.ndarray, np.ndarray]:
    df = pd.read_csv(prediction_csv, encoding="utf-8-sig")
    valid = df.dropna(subset=["AI10001B.PV_true", "AI10001B.PV_pred"]).reset_index(drop=True)
    y_true = valid["AI10001B.PV_true"].astype(np.float64).values
    y_pred = valid["AI10001B.PV_pred"].astype(np.float64).values
    return y_true, y_pred



def compute_phase_metrics(source: dict, phase_key: str, aggregation_mode: str) -> dict:
    phase = PHASE_FILE_SPLITS[phase_key]
    prediction_dir = os.path.join(source["result_dir"], "predictions")
    per_file_rows = []
    pooled_true = []
    pooled_pred = []

    for file_name in phase["files"]:
        prediction_csv = os.path.join(prediction_dir, file_name)
        y_true, y_pred = read_prediction_file(prediction_csv)
        rmse, nrmse, r2 = metrics(y_true, y_pred)
        per_file_rows.append({
            "file_name": file_name,
            "rows_evaluated": int(len(y_true)),
            "rmse": rmse,
            "nrmse": nrmse,
            "r2": r2,
        })
        pooled_true.append(y_true)
        pooled_pred.append(y_pred)

    total_rows = sum(row["rows_evaluated"] for row in per_file_rows)
    if aggregation_mode == "pooled":
        y_true = np.concatenate(pooled_true)
        y_pred = np.concatenate(pooled_pred)
        rmse, nrmse, r2 = metrics(y_true, y_pred)
    elif aggregation_mode == "per_file_mean":
        rmse = float(np.mean([row["rmse"] for row in per_file_rows]))
        nrmse = float(np.mean([row["nrmse"] for row in per_file_rows]))
        r2 = float(np.mean([row["r2"] for row in per_file_rows]))
    else:
        raise ValueError(f"Unknown aggregation_mode: {aggregation_mode}")

    return {
        "model_label": source["model_label"],
        "display_name": source["display_name"],
        "phase": phase_key,
        "phase_display_name": phase["display_name"],
        "aggregation": aggregation_mode,
        "file_count": len(phase["files"]),
        "rows_evaluated": total_rows,
        "rmse": rmse,
        "nrmse": nrmse,
        "r2": r2,
        "files": phase["files"],
    }


# ----------------------------- 相对评分辅助（仅内部实验用） -----------------------------
def normalize_desc(values: list[float], current: float) -> float:
    min_v = min(values)
    max_v = max(values)
    if math.isclose(max_v, min_v):
        return 1.0
    return (max_v - current) / (max_v - min_v)



def normalize_asc(values: list[float], current: float) -> float:
    min_v = min(values)
    max_v = max(values)
    if math.isclose(max_v, min_v):
        return 1.0
    return (current - min_v) / (max_v - min_v)



def score_phase_rows(phase_rows: list[dict], scoring_variant: dict) -> list[dict]:
    nrmse_values = [row["nrmse"] for row in phase_rows]
    r2_values = [row["r2"] for row in phase_rows]
    total_weight = scoring_variant["nrmse_weight"] + scoring_variant["r2_weight"]
    scored_rows = []
    for row in phase_rows:
        nrmse_component = normalize_desc(nrmse_values, row["nrmse"])
        r2_component = normalize_asc(r2_values, row["r2"])
        score_ratio = (
            scoring_variant["nrmse_weight"] * nrmse_component
            + scoring_variant["r2_weight"] * r2_component
        ) / total_weight
        scored_rows.append({
            **row,
            "scoring_variant": scoring_variant["name"],
            "scoring_display_name": scoring_variant["display_name"],
            "nrmse_weight": scoring_variant["nrmse_weight"],
            "r2_weight": scoring_variant["r2_weight"],
            "nrmse_component": nrmse_component,
            "r2_component": r2_component,
            "model_test_score": 80.0 * score_ratio,
        })

    scored_rows.sort(key=lambda item: (-item["model_test_score"], item["nrmse"], -item["r2"], item["model_label"]))
    for rank, row in enumerate(scored_rows, start=1):
        row["rank"] = rank
    return scored_rows


# ----------------------------- 绝对评分辅助（正式交付用） -----------------------------
def clamp01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))



def absolute_component_low_better(current: float, excellent: float, floor: float) -> float:
    if math.isclose(floor, excellent):
        return 1.0 if current <= excellent else 0.0
    return clamp01((floor - current) / (floor - excellent))



def absolute_component_high_better(current: float, floor: float, excellent: float) -> float:
    if math.isclose(excellent, floor):
        return 1.0 if current >= excellent else 0.0
    return clamp01((current - floor) / (excellent - floor))



def compute_absolute_phase_score(phase_key: str, phase_metrics: dict) -> dict:
    rule = get_absolute_phase_rule(phase_key)
    nrmse_component = absolute_component_low_better(
        phase_metrics["nrmse"],
        rule["nrmse_excellent"],
        rule["nrmse_floor"],
    )
    r2_component = absolute_component_high_better(
        phase_metrics["r2"],
        rule["r2_floor"],
        rule["r2_excellent"],
    )
    total_weight = rule["weights"]["nrmse"] + rule["weights"]["r2"]
    score_ratio = (
        rule["weights"]["nrmse"] * nrmse_component
        + rule["weights"]["r2"] * r2_component
    ) / total_weight
    return {
        **phase_metrics,
        "scoring_mode": "absolute",
        "nrmse_weight": rule["weights"]["nrmse"],
        "r2_weight": rule["weights"]["r2"],
        "nrmse_excellent": rule["nrmse_excellent"],
        "nrmse_floor": rule["nrmse_floor"],
        "r2_floor": rule["r2_floor"],
        "r2_excellent": rule["r2_excellent"],
        "nrmse_component": nrmse_component,
        "r2_component": r2_component,
        "model_test_score": 80.0 * score_ratio,
        "phase_rule_note": rule["note"],
    }
