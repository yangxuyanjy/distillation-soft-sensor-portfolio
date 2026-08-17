# -*- coding: utf-8 -*-
"""
ann_02/score.py

正式评分入口（面向后端接入的稳定版本）。

职责：
1. 固定练习阶段 / 比赛阶段测试文件分组；
2. 基于已有模型产物和带标签测试集结果，计算 phase 级别的 RMSE / NRMSE / R²；
3. 使用拍板后的绝对评分规则，把阶段测试结果折算为模型测试分（/80）；
4. 叠加数据准备分（/20），得到总分（/100）。

说明：
- 这是给开发交付的稳定评分入口，不包含多方案对比逻辑；
- 内部实验仍保留在 ann_02/phase_scoring_experiment.py；
- 正式比赛采用“绝对分数 + 相对排名”：
  - score.py 只负责给单个提交独立算出绝对测试分与总分
  - 排名由后端读取多个提交结果后再统一排序
"""

import argparse
import json
import os
import sys

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from scoring_rules import (  # 正式交付依赖稳定规则模块，而不是实验脚本
    PHASE_FILE_SPLITS,
    compute_absolute_phase_score,
    compute_phase_metrics,
    get_absolute_phase_rule,
)

DISPLAY_NAMES = {
    "practice": "练习阶段",
    "competition": "比赛阶段",
}



def parse_args():
    parser = argparse.ArgumentParser(description="ANN 阶段正式评分入口（绝对分数版）")
    parser.add_argument("--phase", choices=sorted(PHASE_FILE_SPLITS.keys()), required=True, help="评分阶段：practice 或 competition")
    parser.add_argument("--model-label", required=True, help="模型标签，用于结果输出标识")
    parser.add_argument("--display-name", default=None, help="模型展示名称，可选")
    parser.add_argument("--result-dir", required=True, help="该模型对应的预测输出目录，应包含 predictions/*.csv")
    parser.add_argument("--data-score", type=float, required=True, help="数据准备分（0-20）")
    parser.add_argument("--output-json", default=None, help="可选：把正式评分摘要写到 JSON 文件")
    return parser.parse_args()



def score_one_submission(args) -> dict:
    if not (0.0 <= args.data_score <= 20.0):
        raise ValueError("data-score 必须位于 0 到 20 之间。")

    source = {
        "model_label": args.model_label,
        "display_name": args.display_name or args.model_label,
        "result_dir": os.path.abspath(args.result_dir),
    }
    phase_rule = get_absolute_phase_rule(args.phase)
    phase_metrics = compute_phase_metrics(source, args.phase, phase_rule["aggregation"])
    absolute_result = compute_absolute_phase_score(args.phase, phase_metrics)

    total_score = float(args.data_score) + float(absolute_result["model_test_score"])
    return {
        "phase": args.phase,
        "phase_display_name": DISPLAY_NAMES[args.phase],
        "phase_files": list(PHASE_FILE_SPLITS[args.phase]["files"]),
        "aggregation": absolute_result["aggregation"],
        "scoring_mode": absolute_result["scoring_mode"],
        "model_label": absolute_result["model_label"],
        "display_name": absolute_result["display_name"],
        "phase_rmse": absolute_result["rmse"],
        "phase_nrmse": absolute_result["nrmse"],
        "phase_r2": absolute_result["r2"],
        "nrmse_weight": absolute_result["nrmse_weight"],
        "r2_weight": absolute_result["r2_weight"],
        "nrmse_excellent": absolute_result["nrmse_excellent"],
        "nrmse_floor": absolute_result["nrmse_floor"],
        "r2_floor": absolute_result["r2_floor"],
        "r2_excellent": absolute_result["r2_excellent"],
        "nrmse_component": absolute_result["nrmse_component"],
        "r2_component": absolute_result["r2_component"],
        "model_test_score": absolute_result["model_test_score"],
        "data_score": float(args.data_score),
        "total_score": total_score,
        "absolute_data_score": float(args.data_score),
        "absolute_model_score": absolute_result["model_test_score"],
        "absolute_total_score": total_score,
        "phase_rule_note": absolute_result["phase_rule_note"],
        "ranking_note": "本结果只包含绝对分数；正式排名应由后端汇总多个提交的 total_score 后再排序。",
    }



def main():
    args = parse_args()
    result = score_one_submission(args)
    print(json.dumps(result, ensure_ascii=False, indent=2))

    if args.output_json:
        output_path = os.path.abspath(args.output_json)
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)
        print(output_path)


if __name__ == "__main__":
    main()
