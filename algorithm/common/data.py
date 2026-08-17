# -*- coding: utf-8 -*-
"""
common/data.py
通用数据读取与划分函数，被 ann/、ann_02/、lstm/、transformer/ 多处复用。
约定路径相对项目根目录：
    - 训练数据在 <项目根>/data/data_train/
    - 测试数据在 <项目根>/data/data_test/
子目录中的脚本通过本模块的 read_all_csv(train_dir) 调用即可。
"""

import os
from pathlib import Path

import numpy as np
import pandas as pd

# 目标列名（三个模型统一）
TARGET_COL = "AI10001B.PV"
CSV_ENCODINGS = ["utf-8", "gbk", "gb2312", "utf-8-sig"]



def list_csv_files(data_dir: str):
    """列出目录下所有 CSV 文件（不递归），按文件名排序。"""
    csv_files = sorted(str(path) for path in Path(data_dir).glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"在目录 {data_dir} 中未找到任何 CSV 文件。")
    return csv_files



def _read_csv_candidate(file_path: str, encoding: str, skiprows: int = 0) -> pd.DataFrame:
    """读取单个 CSV 候选结果；skiprows=1 用于兼容首行不是表头的旧文件。"""
    if skiprows > 0:
        return pd.read_csv(file_path, encoding=encoding, skiprows=skiprows)
    return pd.read_csv(file_path, encoding=encoding)



def read_one_csv(file_path: str, require_target: bool = True) -> pd.DataFrame:
    """
    读取单个 CSV，自动尝试常见编码，并在必要时跳过首行。

    参数：
    - require_target=True：要求文件中必须存在目标列 `AI10001B.PV`，适用于训练/评测。
    - require_target=False：允许文件不带目标列，适用于纯推理/隐藏测试输入。
    """
    last_err = None
    fallback_df = None

    for enc in CSV_ENCODINGS:
        primary_df = None
        shifted_df = None

        try:
            primary_df = _read_csv_candidate(file_path, enc, skiprows=0)
        except Exception as e:
            last_err = e

        if primary_df is not None and TARGET_COL in primary_df.columns:
            return primary_df

        try:
            shifted_df = _read_csv_candidate(file_path, enc, skiprows=1)
        except Exception as e:
            last_err = e

        if shifted_df is not None and TARGET_COL in shifted_df.columns:
            return shifted_df

        if not require_target:
            if fallback_df is None and primary_df is not None and len(primary_df.columns) > 0:
                fallback_df = primary_df
            if fallback_df is None and shifted_df is not None and len(shifted_df.columns) > 0:
                fallback_df = shifted_df

    if not require_target and fallback_df is not None:
        return fallback_df

    if last_err is not None and require_target is False:
        raise RuntimeError(f"无法读取文件 {file_path}，最后一次错误：{last_err}")

    raise ValueError(
        f"文件 {file_path} 中未找到目标列 {TARGET_COL}，当前模式要求标签存在。"
    )



def read_all_csv(train_dir: str):
    """
    读取目录下所有 CSV，给每行打 file_id，返回 (all_df, file_ids)。
    - train_dir: 相对项目根目录的路径，例如 "data/data_train"
    - 自动尝试 utf-8 / gbk / gb2312 / utf-8-sig 编码
    - 若首行不是表头则自动 skiprows=1
    """
    csv_files = list_csv_files(train_dir)

    print(f"发现 {len(csv_files)} 个 CSV 文件：")
    frames, file_id_list = [], []
    for fid, file in enumerate(csv_files):
        df = read_one_csv(file, require_target=True)
        print(f"  读取成功：{file}  样本数={len(df)}")
        frames.append(df)
        file_id_list.append(np.full(len(df), fid, dtype=np.int32))

    all_df = pd.concat(frames, axis=0, ignore_index=True, sort=False)
    all_df = all_df.dropna(axis=1, how="all")
    file_ids = (
        np.concatenate(file_id_list)
        if file_id_list
        else np.zeros(len(all_df), dtype=np.int32)
    )
    print(
        f"合并后总样本数：{len(all_df)}，总列数：{all_df.shape[1]}，"
        f"工况文件数：{len(csv_files)}"
    )
    return all_df, file_ids



def prepare_features(df: pd.DataFrame, target_col: str = TARGET_COL, fillna: bool = True):
    """
    拆分特征/目标，仅保留数值列。
    - fillna=True：NaN 用当前 DataFrame 列均值填充（兼容旧流程）
    - fillna=False：保留 NaN，供调用方在划分 train/val 后仅基于训练集统计量填充
    返回 (X_df, y)。df 会在内部 dropna(subset=[target_col]) 并 reset_index。
    """
    df = df.dropna(subset=[target_col]).reset_index(drop=True)
    feature_df = df.drop(columns=[target_col]).copy()
    for col in list(feature_df.columns):
        if not np.issubdtype(feature_df[col].dtype, np.number):
            feature_df = feature_df.drop(columns=[col])
    if fillna:
        feature_df = feature_df.fillna(feature_df.mean(numeric_only=True))
    target = df[target_col].astype(np.float32).values
    print(f"特征维度：{feature_df.shape[1]}，目标样本数：{len(target)}")
    return feature_df, target



def fill_features_from_train(
    X_train_df: pd.DataFrame,
    *other_feature_dfs: pd.DataFrame,
):
    """
    仅基于训练集统计量填充特征缺失值。
    返回 [train_filled, *others_filled]。
    """
    train_means = X_train_df.mean(numeric_only=True)
    outputs = [X_train_df.fillna(train_means)]
    for feature_df in other_feature_dfs:
        outputs.append(feature_df.fillna(train_means))
    return outputs



def split_by_file(file_ids: np.ndarray, test_size: float, seed: int):
    """
    方案 A：按文件/工况随机划分（推荐，工业界标准）。
    把 file_ids 中所有出现过的文件 id 当作一个"组"，随机抽 test_size 比例的文件作为验证集，
    其余文件作为训练集。
    返回 (train_idx, val_idx)。
    """
    unique_ids = np.unique(file_ids)
    rng = np.random.RandomState(seed)
    rng.shuffle(unique_ids)
    n_val = max(1, int(round(len(unique_ids) * test_size)))
    val_ids = set(unique_ids[:n_val].tolist())
    train_ids = set(unique_ids[n_val:].tolist())
    train_mask = np.array([fid in train_ids for fid in file_ids], dtype=bool)
    train_idx = np.where(train_mask)[0]
    val_idx = np.where(~train_mask)[0]
    print(
        f"[split_by_file] 工况总数：{len(unique_ids)}，"
        f"验证工况：{sorted(val_ids)}，训练工况：{sorted(train_ids)}"
    )
    return train_idx, val_idx



def split_by_time(file_ids: np.ndarray, test_size: float):
    """
    方案 B：每个工况内部按时间顺序切分（前 80% 训练，后 20% 验证）。
    适用于工况极少（<5 个）的场景。
    返回 (train_idx, val_idx)。
    """
    train_idx_list, val_idx_list = [], []
    for fid in np.unique(file_ids):
        idx_all = np.where(file_ids == fid)[0]
        n = len(idx_all)
        n_val = max(1, int(round(n * test_size)))
        train_idx_list.append(idx_all[: n - n_val])
        val_idx_list.append(idx_all[n - n_val:])
    train_idx = np.concatenate(train_idx_list)
    val_idx = np.concatenate(val_idx_list)
    print(
        f"[split_by_time] 按时间顺序切分，"
        f"每个工况前{int((1 - test_size) * 100)}% 训练，后{int(test_size * 100)}% 验证。"
    )
    return train_idx, val_idx



def align_features(X_df: pd.DataFrame, feature_names: list, feature_scaler) -> pd.DataFrame:
    """
    按训练列对齐：缺失列用训练均值填充（标准化后 = 0），非数值列 / inf 也安全处理。
    """
    scaler_mean = getattr(feature_scaler, "mean_", np.zeros(len(feature_names)))
    aligned_columns = {}
    for i, col in enumerate(feature_names):
        if col in X_df.columns:
            series = pd.to_numeric(X_df[col], errors="coerce")
            series = series.replace([np.inf, -np.inf], np.nan).fillna(scaler_mean[i])
            aligned_columns[col] = series.astype(np.float32)
        else:
            aligned_columns[col] = np.full(len(X_df), scaler_mean[i], dtype=np.float32)
    return pd.DataFrame(aligned_columns, index=X_df.index, columns=feature_names)



def build_sequences(
    X_scaled: np.ndarray,
    y_scaled: np.ndarray,
    file_ids: np.ndarray,
    indices: np.ndarray,
    look_back: int,
    look_forward: int,
):
    """
    在 indices 上构造滑动窗口，窗口不能跨 file_id。
    返回 (Xs, ys)：Xs (N, look_back, F), ys (N, look_forward)。
    """
    Xs, ys = [], []
    for i in indices:
        fid = file_ids[i]
        same_fid = np.where(file_ids == fid)[0]
        pos = np.where(same_fid == i)[0][0]
        start = pos - look_back + 1
        # 目标区间是 [pos+1, pos+look_forward]，end 取开区间
        end = pos + look_forward + 1
        if start < 0 or end > len(same_fid):
            continue
        win_idx = same_fid[start : pos + 1]
        tgt_idx = same_fid[pos + 1 : end]
        if len(win_idx) != look_back or len(tgt_idx) != look_forward:
            continue
        Xs.append(X_scaled[win_idx])
        ys.append(y_scaled[tgt_idx])
    if not Xs:
        return (
            np.empty((0, look_back, X_scaled.shape[1]), dtype=np.float32),
            np.empty((0, look_forward), dtype=np.float32),
        )
    return np.stack(Xs).astype(np.float32), np.stack(ys).astype(np.float32)


class LazySequenceDataset:
    """按需构造时序窗口，避免一次性复制全部三维序列导致内存不足。"""

    def __init__(
        self,
        X_scaled: np.ndarray,
        y_scaled: np.ndarray,
        file_ids: np.ndarray,
        indices: np.ndarray,
        look_back: int,
        look_forward: int,
    ):
        self.X_scaled = np.asarray(X_scaled, dtype=np.float32)
        self.y_scaled = np.asarray(y_scaled, dtype=np.float32)
        self.look_back = look_back
        self.look_forward = look_forward

        allowed = np.zeros(len(file_ids), dtype=bool)
        allowed[np.asarray(indices, dtype=np.int64)] = True
        anchors = []
        for fid in np.unique(file_ids):
            group_idx = np.flatnonzero(file_ids == fid)
            if len(group_idx) < look_back + look_forward:
                continue
            candidates = group_idx[look_back - 1 : len(group_idx) - look_forward]
            anchors.extend(candidates[allowed[candidates]].tolist())
        self.anchors = np.asarray(anchors, dtype=np.int64)

    def __len__(self):
        return len(self.anchors)

    def __getitem__(self, index: int):
        anchor = int(self.anchors[index])
        x = self.X_scaled[anchor - self.look_back + 1 : anchor + 1]
        y = self.y_scaled[anchor + 1 : anchor + 1 + self.look_forward]
        return x, y


def build_sequences_within_group(
    X_scaled: np.ndarray,
    y_true: np.ndarray | None,
    look_back: int,
    look_forward: int,
):
    """
    在单个文件分组内构造滑动窗口（用于推理时按文件循环）。
    返回 (Xs, ys, anchor)，其中 anchor 是每个窗口的"预测目标最后一步"在分组内的索引。
    """
    n = len(X_scaled)
    Xs, ys, anchor = [], [], []
    for i in range(n):
        start = i - look_back + 1
        end = i + look_forward + 1
        if start < 0 or end > n:
            continue
        win_idx = np.arange(start, i + 1)
        tgt_idx = np.arange(i + 1, end)
        Xs.append(X_scaled[win_idx])
        if y_true is not None:
            # tgt_idx 是 1D 数组，但 y_true 也可能是 1D，索引出来会退化成 0-D 标量。
            # 这里强制升维到 (look_forward,)，方便后续 concatenate 得到 (N, look_forward)。
            ys.append(np.asarray(y_true[tgt_idx]).reshape(look_forward).astype(np.float32))
        else:
            ys.append(np.full(look_forward, np.nan, dtype=np.float32))
        anchor.append(i + 1)
    if not Xs:
        return (
            np.empty((0, look_back, X_scaled.shape[1]), dtype=np.float32),
            np.empty((0, look_forward), dtype=np.float32),
            np.array([], dtype=np.int64),
        )
    return np.stack(Xs).astype(np.float32), np.stack(ys).astype(np.float32), np.array(anchor)
