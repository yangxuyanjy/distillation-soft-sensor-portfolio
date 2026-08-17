# -*- coding: utf-8 -*-
"""给后端接入方使用的参数映射辅助函数。"""

from __future__ import annotations

from typing import Any

from dataset_registry import get_test_dataset, get_train_dataset, list_phases
from feature_sets import (
    get_default_feature_names,
    get_frontend_candidate_features,
    validate_frontend_feature_selection,
)


def _stringify_feature_list(feature_list: list[str] | None) -> str | None:
    if not feature_list:
        return None
    normalized = validate_frontend_feature_selection(feature_list)
    return ",".join(normalized)



def build_feature_options_payload() -> dict[str, Any]:
    """返回前端初始化训练页时可直接读取的特征选项信息。"""
    return {
        "default_feature_names": get_default_feature_names(),
        "candidate_feature_names": get_frontend_candidate_features(),
        "feature_selection_mode": "frontend_feature_list_primary",
    }



def build_train_request_payload(
    train_dataset_ref: str,
    feature_list: list[str] | None,
    hidden_dims: str,
    learning_rate: float,
    dropout: float,
    batch_size: int,
    epochs: int,
    split_mode: str,
    test_size: float,
    seed: int,
    run_tag: str | None = None,
) -> dict[str, Any]:
    """构造推荐给后端内部保存/转发的训练请求载荷。"""
    return {
        "train_dataset_ref": train_dataset_ref,
        "feature_list": validate_frontend_feature_selection(feature_list) if feature_list else [],
        "hidden_dims": hidden_dims,
        "learning_rate": float(learning_rate),
        "dropout": float(dropout),
        "batch_size": int(batch_size),
        "epochs": int(epochs),
        "split_mode": str(split_mode),
        "test_size": float(test_size),
        "seed": int(seed),
        "run_tag": run_tag,
    }



def build_train_cli_args(request: dict[str, Any]) -> list[str]:
    """把后端训练请求映射为 train.py CLI 参数。"""
    dataset = get_train_dataset(request["train_dataset_ref"])
    args = [
        "--train-dir", dataset["path"],
        "--hidden-dims", str(request["hidden_dims"]),
        "--lr", str(request["learning_rate"]),
        "--dropout", str(request["dropout"]),
        "--batch-size", str(request["batch_size"]),
        "--epochs", str(request["epochs"]),
        "--split-mode", str(request["split_mode"]),
        "--test-size", str(request["test_size"]),
        "--seed", str(request["seed"]),
    ]
    feature_arg = _stringify_feature_list(request.get("feature_list"))
    if feature_arg:
        args.extend(["--feature-list", feature_arg])
    if request.get("run_tag"):
        args.extend(["--run-tag", str(request["run_tag"])])
    return args



def build_predict_cli_args(
    model_dir: str,
    test_dataset_ref: str,
    test_set_name: str,
    require_target: bool = True,
) -> list[str]:
    """把后端预测请求映射为 predict.py CLI 参数。"""
    dataset = get_test_dataset(test_dataset_ref)
    args = [
        "--model-dir", model_dir,
        "--test-dir", dataset["path"],
        "--test-set-name", test_set_name,
    ]
    if require_target:
        args.append("--require-target")
    return args



def build_score_cli_args(
    phase: str,
    model_label: str,
    result_dir: str,
    data_score: float,
    display_name: str | None = None,
) -> list[str]:
    """把后端评分请求映射为 score.py CLI 参数。"""
    phase_key = str(phase).strip()
    allowed = {item["phase"] for item in list_phases()}
    if phase_key not in allowed:
        raise ValueError(f"未知 phase: {phase}")

    args = [
        "--phase", phase_key,
        "--model-label", model_label,
        "--result-dir", result_dir,
        "--data-score", str(float(data_score)),
    ]
    if display_name:
        args.extend(["--display-name", display_name])
    return args
