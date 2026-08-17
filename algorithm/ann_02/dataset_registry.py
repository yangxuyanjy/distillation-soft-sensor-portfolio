# -*- coding: utf-8 -*-
"""ann_02 数据集注册表。"""

from feature_sets import DEFAULT_FEATURE_SET_NAME
from paths import NEW_TEST_DATA_DIR, TRAIN_DATA_DIR

DATASET_REGISTRY = {
    "train_ready_80": {
        "train_dataset_ref": "train_ready_80",
        "display_name": "训练数据集（72基础+8补齐后版本）",
        "path": TRAIN_DATA_DIR,
        "usage": "train",
        "requires_target": True,
        "default_feature_set_name": DEFAULT_FEATURE_SET_NAME,
        "description": "当前 bundle 内训练目录 data/data_train/Closed_loop/filter_30_80。真实系统中应对应主办方提供 72 组基础数据与选手补齐 8 组合并后的训练版本。",
    },
    "new_test": {
        "test_dataset_ref": "new_test",
        "display_name": "公开测试集 new_test",
        "path": NEW_TEST_DATA_DIR,
        "usage": "predict",
        "requires_target": True,
        "description": "bundle 内公开测试目录 data/data_test/new_test。",
    },
}

PHASE_REGISTRY = {
    "practice": {
        "phase": "practice",
        "display_name": "练习阶段",
        "description": "练习阶段隐藏测试/正式评分。",
    },
    "competition": {
        "phase": "competition",
        "display_name": "比赛阶段",
        "description": "比赛阶段隐藏测试/正式评分。",
    },
}

TRAIN_DATASET_REFS = ["train_ready_80"]
TEST_DATASET_REFS = ["new_test"]


def list_datasets() -> list[dict]:
    return [dict(item) for item in DATASET_REGISTRY.values()]


def get_dataset(dataset_ref: str) -> dict:
    key = str(dataset_ref).strip()
    if key not in DATASET_REGISTRY:
        raise KeyError(f"未知 dataset_ref: {dataset_ref}")
    return dict(DATASET_REGISTRY[key])


def get_train_dataset(train_dataset_ref: str) -> dict:
    key = str(train_dataset_ref).strip()
    if key not in TRAIN_DATASET_REFS:
        raise KeyError(f"未知 train_dataset_ref: {train_dataset_ref}")
    return dict(DATASET_REGISTRY[key])


def get_test_dataset(test_dataset_ref: str) -> dict:
    key = str(test_dataset_ref).strip()
    if key not in TEST_DATASET_REFS:
        raise KeyError(f"未知 test_dataset_ref: {test_dataset_ref}")
    return dict(DATASET_REGISTRY[key])


def list_phases() -> list[dict]:
    return [dict(item) for item in PHASE_REGISTRY.values()]
