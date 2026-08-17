# 前后端接口接入示例（开发版）

本文件给后端开发一个“怎么把前端请求映射成算法主链调用”的最小示例。

## 1. 训练接口

### 前端请求体示例
```json
{
  "train_dataset_ref": "train_ready_80",
  "feature_list": [
    "FIC10101.PV",
    "FIC10301.PV",
    "RA10301.PV",
    "FI10302.PV",
    "TI10301.PV"
  ],
  "hidden_dims": "256-128-64",
  "learning_rate": 0.0012,
  "dropout": 0.10,
  "batch_size": 256,
  "epochs": 100,
  "split_mode": "file",
  "test_size": 0.2,
  "seed": 42,
  "run_tag": "frontend_job_001"
}
```

### 后端调用建议
可直接参考：
- `ann_02/backend_adapter.py`

其中：
- `build_train_request_payload(...)`
  - 负责规范化/校验前端请求结构
- `build_train_cli_args(request)`
  - 负责把后端请求映射成 `train.py` CLI 参数

例如：
```python
from ann_02.backend_adapter import build_train_cli_args

request = {
    "train_dataset_ref": "train_ready_80",
    "feature_list": ["FIC10101.PV", "FIC10301.PV", "RA10301.PV", "FI10302.PV", "TI10301.PV"],
    "hidden_dims": "256-128-64",
    "learning_rate": 0.0012,
    "dropout": 0.10,
    "batch_size": 256,
    "epochs": 100,
    "split_mode": "file",
    "test_size": 0.2,
    "seed": 42,
    "run_tag": "frontend_job_001",
}
args = build_train_cli_args(request)
# 然后再把 args 拼到 python ann_02/train.py 后执行
```

---

## 2. 预测接口

### 后端核心输入
- `model_dir`
- `test_dataset_ref`
- `test_set_name`
- `require_target`

### 映射函数
- `build_predict_cli_args(...)`

---

## 3. 提交评分接口

### 前端请求体示例
```json
{
  "phase": "practice",
  "model_label": "ann02_frontend_selected_5_file_s42_256-128-64_xxx",
  "run_id": "ann02_frontend_selected_5_file_s42_256-128-64_xxx",
  "data_score": 18.0,
  "display_name": "选手当前提交模型"
}
```

### 后端建议动作
1. 根据 `run_id` / `model_label` 找到模型目录
2. 先调用 `predict.py` 生成 `result_dir`
3. 再调用 `score.py`
4. 将 `score.py` 输出映射为前端提交结果对象

### 映射函数
- `build_score_cli_args(...)`

---

## 4. 特征选项接口

前端训练页初始化时，可通过后端返回：
- 默认特征列表
- 候选特征池
- 当前特征选择模式说明

可直接参考：
- `build_feature_options_payload()`

返回结果结构与：
- `ann_02/contracts/feature_options.schema.json`

保持一致。

---

## 5. 注意事项

- `feature_list` 必须来自前端 30 候选变量池
- 如果前端不传 `feature_list`，算法可回退到系统默认 12 特征
- `train_dataset_ref` 表示当前可训练的数据版本，业务上应对应“72 基础数据 + 8 补齐并合并后”的训练版本
- `score.py` 返回的公共交付口径已统一增加：
  - `absolute_data_score`
  - `absolute_model_score`
  - `absolute_total_score`
- 比赛阶段排行榜排序逻辑仍由后端自己实现，算法主链只负责单次提交的绝对分数
