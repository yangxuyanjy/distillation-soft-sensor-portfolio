# -*- coding: utf-8 -*-
"""ann_02 公共路径配置。"""

import os

BUNDLE_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
PROJECT_ROOT = BUNDLE_ROOT
ANN_DIR = os.path.dirname(__file__)
CONFIG_DIR = os.path.join(ANN_DIR, "configs")
OUTPUT_DIR = os.path.join(ANN_DIR, "outputs")
ARCHIVE_DIR = os.path.join(ANN_DIR, "archive")

TRAIN_DATA_DIR = os.path.join(
    PROJECT_ROOT,
    "data",
    "data_train",
    "Closed_loop",
    "filter_30_80",
)
TEST_DATA_DIR = os.path.join(PROJECT_ROOT, "data", "data_test")
NEW_TEST_DATA_DIR = os.path.join(TEST_DATA_DIR, "new_test")

DEFAULT_RUN_NAME = "baseline_80"
OFFICIAL_BASELINE_NAME = "baseline_80_v1"

TRAIN_OUTPUT_ROOT = os.path.join(OUTPUT_DIR, "train")
PREDICT_OUTPUT_ROOT = os.path.join(OUTPUT_DIR, "predict")
OFFICIAL_TRAIN_DIR = os.path.join(TRAIN_OUTPUT_ROOT, "official")
TRAIN_RUNS_DIR = os.path.join(TRAIN_OUTPUT_ROOT, "runs")
OFFICIAL_BASELINE_DIR = os.path.join(OFFICIAL_TRAIN_DIR, OFFICIAL_BASELINE_NAME)
LEGACY_TRAIN_OUTPUT_DIR = os.path.join(TRAIN_OUTPUT_ROOT, DEFAULT_RUN_NAME)
LEGACY_PREDICT_OUTPUT_DIR = os.path.join(PREDICT_OUTPUT_ROOT, DEFAULT_RUN_NAME)
TRAIN_OUTPUT_DIR = LEGACY_TRAIN_OUTPUT_DIR
PREDICT_OUTPUT_DIR = LEGACY_PREDICT_OUTPUT_DIR

TUNING_STAGE1_DIR = os.path.join(OUTPUT_DIR, "tuning", "stage1")
TUNING_STAGE2_DIR = os.path.join(OUTPUT_DIR, "tuning", "stage2")
TUNING_BASE12_ROOT = os.path.join(OUTPUT_DIR, "tuning_base12")
TUNING_BASE12_STAGE1_DIR = os.path.join(TUNING_BASE12_ROOT, "stage1")
TUNING_BASE12_STAGE2_DIR = os.path.join(TUNING_BASE12_ROOT, "stage2")
SPLIT_COMPARE_DIR = os.path.join(OUTPUT_DIR, "split_compare")
FEATURE_ANALYSIS_DIR = os.path.join(OUTPUT_DIR, "feature_analysis")
FEATURE_SUBSET_COMPARE_DIR = os.path.join(OUTPUT_DIR, "feature_subset_compare")
FEATURE_ABLATION_DIR = os.path.join(OUTPUT_DIR, "feature_ablation")
FEATURE_RECOMMENDATION_DIR = os.path.join(OUTPUT_DIR, "feature_recommendation")
REPORTS_DIR = os.path.join(OUTPUT_DIR, "reports")


def ensure_dir(path: str) -> str:
    os.makedirs(path, exist_ok=True)
    return path



def build_train_run_dir(run_id: str) -> str:
    return os.path.join(TRAIN_RUNS_DIR, run_id)



def build_official_model_dir(model_name: str = OFFICIAL_BASELINE_NAME) -> str:
    return os.path.join(OFFICIAL_TRAIN_DIR, model_name)



def build_predict_output_dir(model_label: str, test_set_name: str) -> str:
    return os.path.join(PREDICT_OUTPUT_ROOT, model_label, test_set_name)
