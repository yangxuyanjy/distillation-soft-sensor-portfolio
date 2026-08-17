# train / predict / score 输入输出契约

## 0. 当前交付口径

当前开发交付已从“命名特征集实验模式”收敛为“前端特征列表驱动模式”：

- 前端训练请求的主特征输入为 `feature_list`
- `feature_list` 应由前端勾选后传给后端
- 后端再映射为 `train.py` 的 `--feature-list`
- 若未传 `feature_list`，算法侧会回退到系统内部默认 12 特征
- `--feature-set` 仅保留对默认特征兜底的兼容，不再作为推荐的前后端交互方式
- 前端/后端之间训练数据的业务标识为 `train_dataset_ref`
  - 它表示“当前可训练的数据版本”
  - 在真实业务中应对应“72 组基础数据 + 选手补齐 8 组合并后”的训练版本
  - 它不是特征，也不是磁盘路径

推荐前端请求体示例：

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

---

## 1. train.py

### 输入参数
- `--train-dir`：训练数据目录
- `--feature-list`：前端勾选后的自定义特征列表（逗号分隔），当前推荐主输入
- `--feature-set`：兼容旧参数，仅保留默认特征兜底用法，不建议前端继续使用
- `--hidden-dims`：隐藏层结构，如 `256-128-64`
- `--lr`：学习率
- `--dropout`：dropout 比例
- `--batch-size`：batch 大小
- `--epochs`：训练轮数
- `--seed`：随机种子
- `--split-mode`：`file` 或 `time`
- `--test-size`：验证集比例
- `--run-tag`：可选训练标签

### 特征选择规则
- 若传 `--feature-list`，按前端自定义勾选结果训练
- `--feature-list` 中的特征必须全部来自前端 30 个候选变量（`frontend_30` 候选池）
- 不允许空列表，不允许重复特征
- 若未传 `--feature-list`，则回退到系统内部默认 12 特征
- `--feature-set` 仅兼容默认兜底别名，不再支持 `recommended_15 / 18 / 20` 这类实验预设

### 输出产物
训练完成后会在新的 run 目录下生成：
- `best_model.pth`
- `feature_scaler.pkl`
- `target_scaler.pkl`
- `feature_names.pkl`
- `metadata.json`
- `loss_curve.png`
- `pred_vs_true_val.png`
- `training_time.txt`

### metadata 核心字段
- `run_id`
- `created_at`
- `model_label`
- `train_dataset_ref`
- `feature_set_name`
- `feature_source`
- `feature_names`
- `custom_feature_names`
- `feature_count`
- `split_mode`
- `random_seed`
- `test_size`
- `hidden_dims`
- `dropout`
- `learning_rate`
- `batch_size`
- `num_epochs`
- `run_tag`
- `best_val_loss`
- `training_seconds`
- `val_rmse`
- `val_nrmse`
- `val_r2`

### 训练接口建议
建议后端对前端暴露：
- `POST /train`

请求体参考：
- `train_dataset_ref`
- `feature_list`
- `hidden_dims`
- `learning_rate`
- `dropout`
- `batch_size`
- `epochs`
- `split_mode`
- `test_size`
- `seed`
- `run_tag`

返回字段至少应包含：
- `run_id`
- `model_label`
- `artifact_dir`
- `train_dataset_ref`
- `feature_source`
- `feature_names`
- `feature_count`
- `val_rmse`
- `val_nrmse`
- `val_r2`
- `best_val_loss`
- `training_seconds`

Schema 参考：
- `ann_02/contracts/train_request.schema.json`
- `ann_02/contracts/train_response.schema.json`

---

## 2. predict.py

### 输入参数
- `--model-dir`：完整模型目录
- `--checkpoint-path`：直接指定 checkpoint（可选）
- `--test-dir`：待预测/评测目录
- `--test-set-name`：输出目录标签
- `--require-target`：若传入，则要求测试文件必须带 `AI10001B.PV`

### 输出产物
- `predictions/*.csv`
- `all_predictions.csv`
- `metrics_by_file.csv`
- `metrics_overall.csv`
- `pred_vs_true_overall.png`（仅有标签时）

### 预测文件输出字段
- `source_file`
- `row_index`
- `AI10001B.PV_true`
- `AI10001B.PV_pred`

说明：
- 若输入文件无标签，则 `AI10001B.PV_true` 为空
- 这时仍可正常输出 `AI10001B.PV_pred`

### 预测调用建议
- 前端通常不直接调用 `predict.py`
- 更常见方式是：
  - 后端在提交评分前先调用 `predict.py`
  - 生成 `result_dir`
  - 再调用 `score.py`
- 预测数据可通过 `test_dataset_ref`（例如 `new_test`）在后端映射到真实目录

---

## 3. score.py

### 输入参数
- `--phase`：评分阶段，当前支持 `practice` / `competition`
- `--model-label`：模型标签
- `--display-name`：模型展示名称（可选）
- `--result-dir`：该模型对应的预测输出目录，应包含 `predictions/*.csv`
- `--data-score`：数据准备分（0-20）
- `--output-json`：可选，输出正式评分摘要 JSON

### 输出内容
正式评分结果至少包含：
- `phase`
- `phase_display_name`
- `phase_files`
- `aggregation`
- `scoring_mode`
- `phase_rmse`
- `phase_nrmse`
- `phase_r2`
- `nrmse_weight`
- `r2_weight`
- `nrmse_excellent`
- `nrmse_floor`
- `r2_floor`
- `r2_excellent`
- `nrmse_component`
- `r2_component`
- `model_test_score`
- `data_score`
- `total_score`
- `absolute_data_score`
- `absolute_model_score`
- `absolute_total_score`
- `phase_rule_note`
- `ranking_note`

### 当前固定规则
- 练习阶段：
  - 测试文件：`83415 / 93402 / 63927`
  - 聚合方式：`per_file_mean`
  - 评分权重：`NRMSE/R² = 50/50`
- 比赛阶段：
  - 测试文件：`80034 / 90748 / 73105`
  - 聚合方式：`per_file_mean`
  - 评分权重：`NRMSE/R² = 70/30`

说明：
- 这是当前拍板后的稳定规则。
- 正式比赛采用“绝对分数 + 相对排名”：
  - `score.py` 只负责为单个模型独立算出绝对测试分与总分
  - 排名由后端汇总所有选手提交后的 `total_score` 再统一排序
- 其它聚合方式与权重实验仍保留在 `ann_02/phase_scoring_experiment.py`，不进入开发交付主链。

### 提交接口建议
建议后端对前端暴露：
- `POST /submit`

输入：
- `phase`
- `model_label`
- `run_id` / `result_dir`
- `data_score`
- 可选 `display_name`

输出：
- `submission_id`
- `submit_time`
- `phase_rmse`
- `phase_nrmse`
- `phase_r2`
- `absolute_data_score`
- `absolute_model_score`
- `absolute_total_score`

Schema 参考：
- `ann_02/contracts/submit_request.schema.json`
- `ann_02/contracts/submit_response.schema.json`

---

## 4. 前后端调用建议

### 数据准备阶段
业务上建议由后端维护：
- 当前 72 组基础数据状态
- 选手补齐的 8 组数据状态
- 当前可训练数据版本 `train_dataset_ref`

### 训练调用模式
前端发送训练表单 -> 后端组装参数 -> 根据 `train_dataset_ref` 定位训练数据目录 -> 调用 `train.py`

### 预测调用模式
前端选择模型 -> 后端定位模型目录 -> 根据 `test_dataset_ref` 定位测试目录 -> 调用 `predict.py`

### 隐藏测试/正式评分调用模式
后端先基于模型目录产出或读取预测结果 -> 调用 `score.py` -> 拿到该模型的阶段测试分与总分 -> 后端再汇总多个提交做排行榜排序

### 推荐的接口辅助文件
建议开发同时阅读：
- `ann_02/docs/backend_api_contract.md`
- `ann_02/docs/backend_integration_examples.md`
- `ann_02/contracts/*.schema.json`
- `ann_02/dataset_registry.py`
- `ann_02/backend_adapter.py`
