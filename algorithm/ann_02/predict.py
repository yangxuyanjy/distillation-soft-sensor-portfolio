# -*- coding: utf-8 -*-
"""
ann_02/predict.py
加载 ANN 模型目录或单个 checkpoint，对测试目录下的 CSV 逐文件预测或评测。
默认使用官方 baseline 模型，并评估 data/data_test/new_test/ 下的测试文件。
- 若输入文件带标签 AI10001B.PV，则输出每文件与整体的 RMSE、NRMSE、R^2。
- 若输入文件不带标签，则仅输出预测结果，可用于隐藏测试或纯推理场景。

依赖：pip install pandas numpy scikit-learn torch
"""

import argparse
import csv
import os
import sys
from pathlib import Path

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import mean_squared_error, r2_score

from common.data import TARGET_COL, align_features, list_csv_files, read_one_csv
from common.plot import plot_pred_vs_true
from paths import (
    NEW_TEST_DATA_DIR,
    OFFICIAL_BASELINE_DIR,
    build_predict_output_dir,
    ensure_dir,
)

# ----------------------------- 全局配置 -----------------------------
USE_GPU = True
DEFAULT_TEST_SET_NAME = "new_test"


class ANNRegressor(nn.Module):
    def __init__(self, input_dim: int, hidden_dims=(256, 128, 64), dropout: float = 0.10):
        super().__init__()
        layers = []
        in_dim = input_dim
        for h in hidden_dims:
            layers.append(nn.Linear(in_dim, h))
            layers.append(nn.ReLU())
            layers.append(nn.BatchNorm1d(h))
            layers.append(nn.Dropout(dropout))
            in_dim = h
        layers.append(nn.Linear(in_dim, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)



def parse_args():
    parser = argparse.ArgumentParser(description="ANN 测试集预测/评测入口")
    parser.add_argument(
        "--model-dir",
        default=OFFICIAL_BASELINE_DIR,
        help="完整模型目录，包含 best_model.pth / feature_scaler.pkl / target_scaler.pkl / feature_names.pkl",
    )
    parser.add_argument(
        "--checkpoint-path",
        default=None,
        help="直接指定单个 .pth checkpoint；若提供，则会优先使用该 checkpoint，并从同目录加载 scaler / feature_names",
    )
    parser.add_argument(
        "--test-dir",
        default=NEW_TEST_DATA_DIR,
        help="待评测/预测测试集目录（默认 data/data_test/new_test）",
    )
    parser.add_argument(
        "--test-set-name",
        default=DEFAULT_TEST_SET_NAME,
        help="输出目录中的测试集名称标签",
    )
    parser.add_argument(
        "--require-target",
        action="store_true",
        help="要求测试文件必须包含目标列 AI10001B.PV；若不传，则允许无标签纯推理。",
    )
    return parser.parse_args()



def metrics(y_true, y_pred):
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    target_mean = float(np.mean(y_true))
    nrmse = rmse / abs(target_mean) if not np.isclose(target_mean, 0.0) else float("nan")
    r2 = float(r2_score(y_true, y_pred))
    return rmse, nrmse, r2



def sanitize_label(text: str) -> str:
    keep = []
    for ch in text:
        if ch.isalnum() or ch in {"-", "_", "."}:
            keep.append(ch)
        else:
            keep.append("_")
    return "".join(keep).strip("_") or "model"



def infer_artifact_paths(args):
    if args.checkpoint_path:
        checkpoint_path = os.path.abspath(args.checkpoint_path)
        artifact_dir = os.path.dirname(checkpoint_path)
        checkpoint_stem = Path(checkpoint_path).stem
        parent_label = sanitize_label(Path(artifact_dir).name)
        model_label = f"{parent_label}__{sanitize_label(checkpoint_stem)}"
    else:
        artifact_dir = os.path.abspath(args.model_dir)
        checkpoint_path = os.path.join(artifact_dir, "best_model.pth")
        model_label = sanitize_label(Path(artifact_dir).name)

    feature_scaler_path = os.path.join(artifact_dir, "feature_scaler.pkl")
    target_scaler_path = os.path.join(artifact_dir, "target_scaler.pkl")
    feature_names_path = os.path.join(artifact_dir, "feature_names.pkl")
    output_dir = ensure_dir(build_predict_output_dir(model_label, args.test_set_name))
    predictions_dir = ensure_dir(os.path.join(output_dir, "predictions"))
    return {
        "artifact_dir": artifact_dir,
        "checkpoint_path": checkpoint_path,
        "feature_scaler_path": feature_scaler_path,
        "target_scaler_path": target_scaler_path,
        "feature_names_path": feature_names_path,
        "model_label": model_label,
        "output_dir": output_dir,
        "predictions_dir": predictions_dir,
        "metrics_by_file_path": os.path.join(output_dir, "metrics_by_file.csv"),
        "metrics_overall_path": os.path.join(output_dir, "metrics_overall.csv"),
        "all_predictions_path": os.path.join(output_dir, "all_predictions.csv"),
        "overall_plot_path": os.path.join(output_dir, "pred_vs_true_overall.png"),
    }



def load_model_bundle(device: torch.device, bundle: dict):
    if not os.path.exists(bundle["checkpoint_path"]):
        raise FileNotFoundError(f"未找到模型 {bundle['checkpoint_path']}")
    if not os.path.exists(bundle["feature_scaler_path"]):
        raise FileNotFoundError(f"未找到特征缩放器 {bundle['feature_scaler_path']}")
    if not os.path.exists(bundle["target_scaler_path"]):
        raise FileNotFoundError(f"未找到目标缩放器 {bundle['target_scaler_path']}")

    feature_scaler = joblib.load(bundle["feature_scaler_path"])
    target_scaler = joblib.load(bundle["target_scaler_path"])
    feature_names = joblib.load(bundle["feature_names_path"]) if os.path.exists(bundle["feature_names_path"]) else None

    ckpt = torch.load(bundle["checkpoint_path"], map_location=device)
    input_dim = ckpt.get("input_dim", None)
    hidden_dims = tuple(ckpt.get("hidden_dims", (256, 128, 64)))
    dropout = float(ckpt.get("dropout", 0.10))
    feature_set_name = ckpt.get("feature_set_name", "unknown")
    run_id = ckpt.get("run_id", "unknown")
    if feature_names is None:
        feature_names = ckpt.get("feature_names", None)
    if input_dim is None and feature_names is not None:
        input_dim = len(feature_names)
    if input_dim is None:
        raise RuntimeError("无法从 checkpoint 推断 input_dim。")

    model = ANNRegressor(input_dim=input_dim, hidden_dims=hidden_dims, dropout=dropout).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    return {
        "model": model,
        "feature_scaler": feature_scaler,
        "target_scaler": target_scaler,
        "feature_names": feature_names,
        "input_dim": input_dim,
        "hidden_dims": hidden_dims,
        "dropout": dropout,
        "feature_set_name": feature_set_name,
        "run_id": run_id,
    }



def evaluate_one_file(file_path: str, model_bundle: dict, device: torch.device, require_target: bool) -> tuple[dict, pd.DataFrame, np.ndarray, np.ndarray]:
    df = read_one_csv(file_path, require_target=require_target)
    rows_total = len(df)
    file_name = os.path.basename(file_path)
    has_target = TARGET_COL in df.columns

    if has_target:
        valid_df = df.dropna(subset=[TARGET_COL]).reset_index(drop=True)
        y_true = valid_df[TARGET_COL].astype(np.float32).values
        X_raw = valid_df.drop(columns=[TARGET_COL])
    else:
        valid_df = df.reset_index(drop=True)
        y_true = None
        X_raw = valid_df.copy()

    feature_names = model_bundle["feature_names"] or list(X_raw.columns)
    X_aligned = align_features(X_raw, feature_names, model_bundle["feature_scaler"])
    X_scaled = model_bundle["feature_scaler"].transform(X_aligned.values.astype(np.float32))
    X_tensor = torch.from_numpy(X_scaled).float().to(device)
    with torch.no_grad():
        preds_scaled = model_bundle["model"](X_tensor).cpu().numpy().squeeze(-1)
    preds = model_bundle["target_scaler"].inverse_transform(preds_scaled.reshape(-1, 1)).ravel()

    pred_df = pd.DataFrame({
        "source_file": file_name,
        "row_index": np.arange(len(X_aligned), dtype=np.int32),
        "AI10001B.PV_true": y_true if y_true is not None else np.nan,
        "AI10001B.PV_pred": preds,
    })

    metric_row = {
        "file_name": file_name,
        "rows_total": rows_total,
        "rows_evaluated": len(pred_df),
        "has_target": bool(has_target),
        "model_label": model_bundle["model_label"],
        "test_set": model_bundle["test_set_name"],
        "run_id": model_bundle["run_id"],
    }
    if y_true is not None and len(y_true) == len(preds):
        mask = ~np.isnan(y_true)
        if mask.sum() > 0:
            rmse, nrmse, r2 = metrics(y_true[mask], preds[mask])
            metric_row.update({"rmse": rmse, "nrmse": nrmse, "r2": r2})
            return metric_row, pred_df, y_true[mask], preds[mask]

    metric_row.update({"rmse": np.nan, "nrmse": np.nan, "r2": np.nan})
    return metric_row, pred_df, np.array([], dtype=np.float32), np.array([], dtype=np.float32)



def write_csv_rows(path: str, rows: list[dict], fieldnames: list[str]) -> None:
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)



def print_metric_row(prefix: str, row: dict) -> None:
    if np.isnan(row["rmse"]):
        mode_note = "无标签纯推理" if not row.get("has_target", False) else "无有效标签"
        print(
            f"{prefix}{row['file_name']}  rows_total={row['rows_total']}  "
            f"rows_evaluated={row['rows_evaluated']}  {mode_note}"
        )
        return
    print(
        f"{prefix}{row['file_name']}  rows_total={row['rows_total']}  "
        f"rows_evaluated={row['rows_evaluated']}  rmse={row['rmse']:.4f}  "
        f"nrmse={row['nrmse']:.4f}  r2={row['r2']:.4f}"
    )



def main():
    args = parse_args()
    if USE_GPU and not torch.cuda.is_available():
        print("USE_GPU=True, but CUDA is unavailable; falling back to CPU.")
    device = torch.device("cuda" if USE_GPU and torch.cuda.is_available() else "cpu")
    bundle = infer_artifact_paths(args)
    model_assets = load_model_bundle(device, bundle)
    model_assets["model_label"] = bundle["model_label"]
    model_assets["test_set_name"] = args.test_set_name

    print(f"使用设备：{device}")
    print(f"测试数据目录：{args.test_dir}")
    print(f"模型目录：{bundle['artifact_dir']}")
    print(f"Checkpoint：{bundle['checkpoint_path']}")
    print(f"预测输出目录：{bundle['output_dir']}")
    print(
        f"已加载模型：input_dim={model_assets['input_dim']}，hidden={model_assets['hidden_dims']}，"
        f"dropout={model_assets['dropout']:.2f}，feature_set={model_assets['feature_set_name']}，run_id={model_assets['run_id']}"
    )
    print(f"目标列要求：{'必须存在' if args.require_target else '允许缺失（纯推理模式）'}")

    csv_files = list_csv_files(args.test_dir)
    print(f"发现 {len(csv_files)} 个测试 CSV 文件。")

    metric_rows = []
    all_prediction_frames = []
    pooled_true = []
    pooled_pred = []

    for file_path in csv_files:
        metric_row, pred_df, file_true, file_pred = evaluate_one_file(
            file_path,
            model_assets,
            device,
            require_target=args.require_target,
        )
        metric_rows.append(metric_row)
        all_prediction_frames.append(pred_df)
        if len(file_true) > 0:
            pooled_true.append(file_true)
            pooled_pred.append(file_pred)
        file_out_path = os.path.join(bundle["predictions_dir"], os.path.basename(file_path))
        pred_df.to_csv(file_out_path, index=False, encoding="utf-8-sig")
        print_metric_row("  完成：", metric_row)

    fieldnames = [
        "file_name",
        "rows_total",
        "rows_evaluated",
        "has_target",
        "rmse",
        "nrmse",
        "r2",
        "model_label",
        "test_set",
        "run_id",
    ]
    write_csv_rows(bundle["metrics_by_file_path"], metric_rows, fieldnames)

    all_predictions_df = pd.concat(all_prediction_frames, axis=0, ignore_index=True)
    all_predictions_df.to_csv(bundle["all_predictions_path"], index=False, encoding="utf-8-sig")

    overall_row = {
        "file_count": len(metric_rows),
        "rows_total": int(sum(row["rows_total"] for row in metric_rows)),
        "rows_evaluated": int(sum(row["rows_evaluated"] for row in metric_rows)),
        "labeled_file_count": int(sum(1 for row in metric_rows if row.get("has_target", False))),
        "model_label": bundle["model_label"],
        "test_set": args.test_set_name,
        "run_id": model_assets["run_id"],
    }
    if pooled_true:
        overall_true = np.concatenate(pooled_true)
        overall_pred = np.concatenate(pooled_pred)
        rmse, nrmse, r2 = metrics(overall_true, overall_pred)
        overall_row.update({"rmse": rmse, "nrmse": nrmse, "r2": r2})
        plot_pred_vs_true(
            overall_true,
            overall_pred,
            title="ANN 测试集总体 真实 vs 预测",
            save_path=bundle["overall_plot_path"],
        )
        print(f"[总体评估]  RMSE = {rmse:.4f}  NRMSE = {nrmse:.4f}  R^2 = {r2:.4f}")
    else:
        overall_row.update({"rmse": np.nan, "nrmse": np.nan, "r2": np.nan})
        print("测试集中没有可用于总体评估的有效标签，已仅输出预测结果。")

    write_csv_rows(
        bundle["metrics_overall_path"],
        [overall_row],
        ["file_count", "rows_total", "rows_evaluated", "labeled_file_count", "rmse", "nrmse", "r2", "model_label", "test_set", "run_id"],
    )
    print(f"逐文件指标已保存至：{bundle['metrics_by_file_path']}")
    print(f"总体指标已保存至：{bundle['metrics_overall_path']}")
    print(f"全部预测结果已保存至：{bundle['all_predictions_path']}")


if __name__ == "__main__":
    main()
