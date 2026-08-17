# -*- coding: utf-8 -*-
"""
ann_02/train.py
基于 PyTorch 构建 ANN（人工神经网络）回归模型，完成训练并保存最优模型。
当前官方 baseline 默认配置：
- 数据集：Closed_loop/filter_30_80
- 特征：默认官方 12 特征（当前作为内部兜底）
- 验证方式：split_by_file
- 超参数：hidden=256-128-64, lr=0.001, dropout=0.10, batch=256
- 每次训练都会写入唯一 run 目录，避免覆盖历史产物

依赖：pip install pandas numpy scikit-learn torch
"""

import argparse
import json
import os
import shutil
import sys
import time
from datetime import datetime

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import joblib
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

from common.data import (
    TARGET_COL,
    fill_features_from_train,
    prepare_features,
    read_all_csv,
    split_by_file,
    split_by_time,
)
from common.plot import plot_loss_curve, plot_pred_vs_true
from dataset_registry import get_dataset
from feature_sets import (
    DEFAULT_FEATURE_SET_NAME,
    get_default_feature_names,
    resolve_compatible_feature_set_name,
    validate_frontend_feature_selection,
)
from paths import (
    LEGACY_TRAIN_OUTPUT_DIR,
    OFFICIAL_BASELINE_DIR,
    TRAIN_DATA_DIR,
    build_train_run_dir,
    ensure_dir,
)

# ----------------------------- 全局默认配置 -----------------------------
DEFAULT_TRAIN_DIR = TRAIN_DATA_DIR
DEFAULT_RANDOM_SEED = 42
DEFAULT_BATCH_SIZE = 256
DEFAULT_NUM_EPOCHS = 100
DEFAULT_LEARNING_RATE = 1e-3
DEFAULT_TEST_SIZE = 0.2
DEFAULT_SPLIT_MODE = "file"
USE_GPU = False
DEFAULT_HIDDEN_DIMS = (256, 128, 64)
DEFAULT_DROPOUT = 0.10
DEFAULT_RUN_ID_PREFIX = "ann02"
VALID_SPLIT_MODES = {"file", "time"}


class ANNRegressor(nn.Module):
    """一个标准的 ANN（MLP）回归网络。"""

    def __init__(self, input_dim: int, hidden_dims=DEFAULT_HIDDEN_DIMS, dropout: float = DEFAULT_DROPOUT):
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



def parse_hidden_dims(raw: str) -> tuple[int, ...]:
    values = []
    normalized = raw.replace("_", "-").replace(",", "-")
    for token in normalized.split("-"):
        token = token.strip()
        if not token:
            continue
        try:
            value = int(token)
        except ValueError as exc:
            raise ValueError(f"hidden-dims 中存在无法解析的整数：{token}") from exc
        if value <= 0:
            raise ValueError("hidden-dims 中的每一层神经元数量都必须大于 0。")
        values.append(value)
    if not values:
        raise ValueError("hidden-dims 不能为空。")
    return tuple(values)



def build_run_id_prefix(model_name: str, feature_set_name: str, split_mode: str, seed: int) -> str:
    model_tag = "-".join(str(v) for v in model_name)
    return f"{DEFAULT_RUN_ID_PREFIX}_{feature_set_name}_{split_mode}_s{seed}_{model_tag}"



def resolve_train_dataset_ref(train_dir: str) -> str:
    """尽量把训练目录映射回稳定的 train_dataset_ref，便于前后端展示。"""
    normalized = os.path.abspath(train_dir)
    for dataset in [get_dataset("train_ready_80")]:
        if os.path.abspath(dataset["path"]) == normalized:
            return dataset["train_dataset_ref"]
    return "external_train_dir"



def parse_args():
    parser = argparse.ArgumentParser(description="ANN 训练入口（支持前端/后端手动传参）")
    parser.add_argument("--train-dir", default=DEFAULT_TRAIN_DIR, help="训练数据目录")
    parser.add_argument(
        "--feature-set",
        default=DEFAULT_FEATURE_SET_NAME,
        help="兼容旧参数：当前开发交付只保留默认特征兜底，推荐直接使用 --feature-list 传入前端勾选结果",
    )
    parser.add_argument(
        "--feature-list",
        default=None,
        help="前端勾选的自定义特征列表，使用逗号分隔，例如 FIC10101.PV,RA10301.PV,TI10301.PV；当前开发交付推荐优先传该字段",
    )
    parser.add_argument(
        "--hidden-dims",
        default="-".join(str(v) for v in DEFAULT_HIDDEN_DIMS),
        help="隐藏层结构，例如 256-128-64",
    )
    parser.add_argument("--lr", type=float, default=DEFAULT_LEARNING_RATE, help="学习率")
    parser.add_argument("--dropout", type=float, default=DEFAULT_DROPOUT, help="dropout 比例")
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE, help="batch size")
    parser.add_argument("--epochs", type=int, default=DEFAULT_NUM_EPOCHS, help="训练 epoch 数")
    parser.add_argument("--seed", type=int, default=DEFAULT_RANDOM_SEED, help="随机种子")
    parser.add_argument(
        "--split-mode",
        default=DEFAULT_SPLIT_MODE,
        choices=sorted(VALID_SPLIT_MODES),
        help="验证集划分方式：file 或 time",
    )
    parser.add_argument("--test-size", type=float, default=DEFAULT_TEST_SIZE, help="验证集比例")
    parser.add_argument("--run-tag", default=None, help="可选 run 标签，便于标记前端任务或实验名")
    return parser.parse_args()



def set_seed(seed: int = DEFAULT_RANDOM_SEED) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if USE_GPU and torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)



def build_run_context(run_id_prefix: str) -> dict:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_id = f"{run_id_prefix}_{timestamp}"
    run_dir = ensure_dir(build_train_run_dir(run_id))
    return {
        "run_id": run_id,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "artifact_dir": run_dir,
        "model_path": os.path.join(run_dir, "best_model.pth"),
        "feature_scaler_path": os.path.join(run_dir, "feature_scaler.pkl"),
        "target_scaler_path": os.path.join(run_dir, "target_scaler.pkl"),
        "feature_names_path": os.path.join(run_dir, "feature_names.pkl"),
        "loss_curve_path": os.path.join(run_dir, "loss_curve.png"),
        "pred_vs_true_path": os.path.join(run_dir, "pred_vs_true_val.png"),
        "training_time_path": os.path.join(run_dir, "training_time.txt"),
        "metadata_path": os.path.join(run_dir, "metadata.json"),
    }



def save_metadata(run_ctx: dict, metadata: dict) -> None:
    with open(run_ctx["metadata_path"], "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)
    print(f"训练元信息已保存至：{run_ctx['metadata_path']}")



def freeze_current_baseline_if_needed() -> None:
    """将当前旧 baseline_80 目录冻结为官方 baseline_80_v1（若尚未冻结）。"""
    if os.path.exists(OFFICIAL_BASELINE_DIR):
        return
    if not os.path.exists(LEGACY_TRAIN_OUTPUT_DIR):
        return
    shutil.copytree(LEGACY_TRAIN_OUTPUT_DIR, OFFICIAL_BASELINE_DIR)
    print(f"已冻结当前官方 baseline 至：{OFFICIAL_BASELINE_DIR}")



def build_train_config(args) -> dict:
    hidden_dims = parse_hidden_dims(args.hidden_dims)
    if args.lr <= 0:
        raise ValueError("学习率必须大于 0。")
    if not (0 <= args.dropout < 1):
        raise ValueError("dropout 必须位于 [0, 1) 区间。")
    if args.batch_size <= 0:
        raise ValueError("batch-size 必须大于 0。")
    if args.epochs <= 0:
        raise ValueError("epochs 必须大于 0。")
    if not (0 < args.test_size < 1):
        raise ValueError("test-size 必须位于 (0, 1) 区间。")
    if args.split_mode not in VALID_SPLIT_MODES:
        raise ValueError(f"未知 split mode: {args.split_mode}")

    custom_feature_names = None
    feature_source = "default_fallback"
    feature_set_name = DEFAULT_FEATURE_SET_NAME
    if args.feature_list:
        raw_list = [item for item in args.feature_list.split(",")]
        custom_feature_names = validate_frontend_feature_selection(raw_list)
        feature_source = "frontend_selected"
        feature_set_name = f"frontend_selected_{len(custom_feature_names)}"
        feature_names = custom_feature_names
    else:
        feature_set_name = resolve_compatible_feature_set_name(args.feature_set)
        feature_names = get_default_feature_names()

    run_id_prefix = build_run_id_prefix(hidden_dims, feature_set_name, args.split_mode, args.seed)
    train_dataset_ref = resolve_train_dataset_ref(args.train_dir)
    if args.run_tag:
        safe_tag = str(args.run_tag).strip().replace(" ", "_")
        if safe_tag:
            run_id_prefix = f"{run_id_prefix}_{safe_tag}"

    return {
        "train_dir": args.train_dir,
        "train_dataset_ref": train_dataset_ref,
        "feature_set_name": feature_set_name,
        "feature_source": feature_source,
        "feature_names": feature_names,
        "feature_count": len(feature_names),
        "hidden_dims": hidden_dims,
        "learning_rate": float(args.lr),
        "dropout": float(args.dropout),
        "batch_size": int(args.batch_size),
        "num_epochs": int(args.epochs),
        "random_seed": int(args.seed),
        "split_mode": args.split_mode,
        "test_size": float(args.test_size),
        "run_id_prefix": run_id_prefix,
        "run_tag": args.run_tag,
    }



def train(config: dict):
    freeze_current_baseline_if_needed()
    run_ctx = build_run_context(config["run_id_prefix"])
    set_seed(config["random_seed"])
    if USE_GPU and not torch.cuda.is_available():
        print("USE_GPU=True, but CUDA is unavailable; falling back to CPU.")
    device = torch.device("cuda" if USE_GPU and torch.cuda.is_available() else "cpu")
    print(f"使用设备：{device}")
    print(f"训练数据目录：{config['train_dir']}")
    print(f"训练输出目录：{run_ctx['artifact_dir']}")
    print(f"本次训练 run_id：{run_ctx['run_id']}")
    print(
        f"训练特征来源：{config['feature_source']} | 特征集标识：{config['feature_set_name']} "
        f"({len(config['feature_names'])} 个)"
    )
    print(f"验证划分方式：split_by_{config['split_mode']}")
    print(
        "训练超参数："
        f"hidden={config['hidden_dims']}, lr={config['learning_rate']}, dropout={config['dropout']}, "
        f"batch={config['batch_size']}, epochs={config['num_epochs']}"
    )

    df, file_ids = read_all_csv(config["train_dir"])
    X_df, y = prepare_features(df, TARGET_COL, fillna=False)
    valid_mask = df[TARGET_COL].notna().values
    file_ids = file_ids[valid_mask]
    missing = [col for col in config["feature_names"] if col not in X_df.columns]
    if missing:
        raise ValueError(f"{config['feature_set_name']} 缺少特征列: {missing}")
    X_df = X_df.loc[:, config["feature_names"]].copy()
    feature_names = list(X_df.columns)
    input_dim = X_df.shape[1]

    if config["split_mode"] == "file":
        train_idx, val_idx = split_by_file(file_ids, config["test_size"], config["random_seed"])
    elif config["split_mode"] == "time":
        train_idx, val_idx = split_by_time(file_ids, config["test_size"])
    else:
        raise ValueError(f"Unknown SPLIT_MODE: {config['split_mode']}")

    X_train_df = X_df.iloc[train_idx].copy()
    X_val_df = X_df.iloc[val_idx].copy()
    X_train_df, X_val_df = fill_features_from_train(X_train_df, X_val_df)
    y_train_raw, y_val_raw = y[train_idx], y[val_idx]

    feature_scaler = StandardScaler()
    target_scaler = StandardScaler()
    X_train = feature_scaler.fit_transform(X_train_df.values.astype(np.float32)).astype(np.float32)
    X_val = feature_scaler.transform(X_val_df.values.astype(np.float32)).astype(np.float32)
    y_train = target_scaler.fit_transform(y_train_raw.reshape(-1, 1)).astype(np.float32).ravel()
    y_val = target_scaler.transform(y_val_raw.reshape(-1, 1)).astype(np.float32).ravel()

    joblib.dump(feature_scaler, run_ctx["feature_scaler_path"])
    joblib.dump(target_scaler, run_ctx["target_scaler_path"])
    joblib.dump(feature_names, run_ctx["feature_names_path"])
    print(f"已保存特征缩放器：{run_ctx['feature_scaler_path']}")
    print(f"已保存目标缩放器：{run_ctx['target_scaler_path']}")
    print(f"已保存特征列名：{run_ctx['feature_names_path']}")

    metadata = {
        "run_id": run_ctx["run_id"],
        "created_at": run_ctx["created_at"],
        "model_family": "ann_02",
        "model_label": run_ctx["run_id"],
        "is_official": False,
        "train_dataset_ref": config["train_dataset_ref"],
        "train_data_dir": config["train_dir"],
        "feature_set_name": config["feature_set_name"],
        "feature_source": config["feature_source"],
        "feature_names": feature_names,
        "custom_feature_names": config["custom_feature_names"],
        "feature_count": len(feature_names),
        "split_mode": config["split_mode"],
        "random_seed": config["random_seed"],
        "test_size": config["test_size"],
        "hidden_dims": list(config["hidden_dims"]),
        "dropout": config["dropout"],
        "learning_rate": config["learning_rate"],
        "batch_size": config["batch_size"],
        "num_epochs": config["num_epochs"],
        "run_tag": config["run_tag"],
    }
    save_metadata(run_ctx, metadata)

    print(f"训练集样本数：{len(X_train)}，验证集样本数：{len(X_val)}")

    train_ds = TensorDataset(
        torch.from_numpy(X_train).float(),
        torch.from_numpy(y_train).float().view(-1, 1),
    )
    val_ds = TensorDataset(
        torch.from_numpy(X_val).float(),
        torch.from_numpy(y_val).float().view(-1, 1),
    )
    train_loader = DataLoader(train_ds, batch_size=config["batch_size"], shuffle=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=config["batch_size"], shuffle=False)

    model = ANNRegressor(
        input_dim=input_dim,
        hidden_dims=config["hidden_dims"],
        dropout=config["dropout"],
    ).to(device)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=config["learning_rate"])
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=5
    )

    if device.type == "cuda":
        torch.cuda.synchronize()
    training_start = time.perf_counter()
    best_val_loss = float("inf")
    history = {"train_loss": [], "val_loss": []}
    for epoch in range(1, config["num_epochs"] + 1):
        model.train()
        tr_losses = []
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            pred = model(xb)
            loss = criterion(pred, yb)
            loss.backward()
            optimizer.step()
            tr_losses.append(loss.item())

        model.eval()
        va_losses = []
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                va_losses.append(criterion(model(xb), yb).item())

        tr_loss = float(np.mean(tr_losses))
        va_loss = float(np.mean(va_losses))
        prev_lr = optimizer.param_groups[0]["lr"]
        scheduler.step(va_loss)
        cur_lr = optimizer.param_groups[0]["lr"]
        lr_note = f"  lr↓({prev_lr:.2e}->{cur_lr:.2e})" if cur_lr < prev_lr else ""

        history["train_loss"].append(tr_loss)
        history["val_loss"].append(va_loss)

        if va_loss < best_val_loss:
            best_val_loss = va_loss
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "input_dim": input_dim,
                    "feature_names": feature_names,
                    "hidden_dims": tuple(config["hidden_dims"]),
                    "dropout": config["dropout"],
                    "learning_rate": config["learning_rate"],
                    "batch_size": config["batch_size"],
                    "split_mode": config["split_mode"],
                    "feature_set_name": config["feature_set_name"],
                    "feature_source": config["feature_source"],
                    "custom_feature_names": config["custom_feature_names"],
                    "run_id": run_ctx["run_id"],
                    "created_at": run_ctx["created_at"],
                    "train_data_dir": config["train_dir"],
                    "num_epochs": config["num_epochs"],
                    "random_seed": config["random_seed"],
                },
                run_ctx["model_path"],
            )

        print(
            f"Epoch [{epoch:03d}/{config['num_epochs']}]  train_loss={tr_loss:.6f}  "
            f"val_loss={va_loss:.6f}  best_val_loss={best_val_loss:.6f}{lr_note}"
        )

    if device.type == "cuda":
        torch.cuda.synchronize()
    training_elapsed = time.perf_counter() - training_start
    elapsed_hours, remainder = divmod(training_elapsed, 3600)
    elapsed_minutes, elapsed_seconds = divmod(remainder, 60)
    training_time_text = (
        f"训练耗时：{int(elapsed_hours):02d}:{int(elapsed_minutes):02d}:"
        f"{elapsed_seconds:06.3f}（{training_elapsed:.3f} 秒）"
    )
    print(training_time_text)
    with open(run_ctx["training_time_path"], "w", encoding="utf-8") as f:
        f.write(training_time_text + "\n")
    print(f"训练耗时已保存至：{run_ctx['training_time_path']}")

    print(f"训练完成，最优验证损失：{best_val_loss:.6f}，模型已保存至 {run_ctx['model_path']}")
    plot_loss_curve(history, title="ANN 训练损失曲线", save_path=run_ctx["loss_curve_path"])

    if os.path.exists(run_ctx["model_path"]):
        ckpt = torch.load(run_ctx["model_path"], map_location=device)
        model.load_state_dict(ckpt["model_state_dict"])
        print(f"已从 {run_ctx['model_path']} 重新加载最优权重用于评估。")
    eval_metrics = evaluate(model, val_loader, target_scaler, device, run_ctx["pred_vs_true_path"])

    metadata.update({
        "best_val_loss": float(best_val_loss),
        "training_seconds": float(training_elapsed),
        **eval_metrics,
    })
    save_metadata(run_ctx, metadata)

    return run_ctx



def evaluate(
    model: nn.Module,
    val_loader: DataLoader,
    target_scaler: StandardScaler,
    device: torch.device,
    plot_path: str,
) -> dict:
    model.eval()
    preds, trues = [], []
    with torch.no_grad():
        for xb, yb in val_loader:
            xb = xb.to(device)
            pred = model(xb).cpu().numpy().squeeze(-1)
            preds.append(pred)
            trues.append(yb.numpy().squeeze(-1))
    preds = np.concatenate(preds)
    trues = np.concatenate(trues)
    preds_inv = target_scaler.inverse_transform(preds.reshape(-1, 1)).ravel()
    trues_inv = target_scaler.inverse_transform(trues.reshape(-1, 1)).ravel()

    rmse = float(np.sqrt(mean_squared_error(trues_inv, preds_inv)))
    target_mean = float(np.mean(trues_inv))
    nrmse = rmse / abs(target_mean) if not np.isclose(target_mean, 0.0) else float("nan")
    r2 = float(r2_score(trues_inv, preds_inv))
    print(f"[验证集评估]  RMSE = {rmse:.4f}  NRMSE = {nrmse:.4f}  R^2 = {r2:.4f}")
    plot_pred_vs_true(
        trues_inv,
        preds_inv,
        title="ANN 验证集 真实 vs 预测",
        save_path=plot_path,
    )
    return {
        "val_rmse": rmse,
        "val_nrmse": nrmse,
        "val_r2": r2,
    }


if __name__ == "__main__":
    args = parse_args()
    config = build_train_config(args)
    train(config)
