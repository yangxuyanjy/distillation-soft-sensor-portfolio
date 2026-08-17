# ann_02_train_predict_bundle

这是面向开发的精简算法交付目录，只保留 **训练 + 预测 + 正式评分** 主链及其必要依赖，并且已经补齐为**可本地直接运行的自包含 bundle**。

## 包含内容
- `ann_02/train.py`
- `ann_02/predict.py`
- `ann_02/score.py`
- `ann_02/scoring_rules.py`
- `ann_02/feature_sets.py`
- `ann_02/dataset_registry.py`
- `ann_02/backend_adapter.py`
- `ann_02/paths.py`
- `ann_02/contracts/*.schema.json`
- `ann_02/README.md`
- `ann_02/docs/`
- `common/data.py`
- `common/plot.py`
- `data/data_train/Closed_loop/filter_30_80/`
- `data/data_test/new_test/`
- `ann_02/outputs/train/official/baseline_80_v1/`
- `ann_02/outputs/predict/baseline_80_v1/`

## 不包含内容
- 调参脚本
- 特征分析脚本
- 阶段评分实验对比脚本
- 报告生成脚本
- 历史实验产物
- 各种推荐 15/18/20 特征实验配置

## 使用说明
请先阅读：
- `ann_02/README.md`
- `ann_02/docs/handoff.md`
- `ann_02/docs/train_predict_contract.md`
- `ann_02/docs/frontend_backend_integration_checklist.md`
- `ann_02/docs/backend_api_contract.md`
- `ann_02/docs/backend_integration_examples.md`
- `ann_02/contracts/*.schema.json`

## 当前前后端口径
当前 bundle 的推荐接入方式是：
- 前端训练请求主输入：`train_dataset_ref + feature_list + 超参数`
- 其中 `train_dataset_ref` 表示“72 基础数据 + 8 补齐并合并后”的当前可训练版本
- 后端把这些参数映射成 `train.py` 调用
- 提交评分时，后端先调用 `predict.py`，再调用 `score.py`
- 默认 12 特征仅作为算法内部兜底，不再建议前端围绕命名推荐特征预设做接口

## 说明
这个 bundle 的目标是让开发侧拿到“稳定运行主链 + 清晰接口契约”，而不是算法组内部的研究脚本全集。当前正式评分规则已固定为：
- 练习阶段：`per_file_mean` + `NRMSE/R² = 50/50`
- 比赛阶段：`per_file_mean` + `NRMSE/R² = 70/30`

当前 bundle 已验证：
- 可直接使用 bundle 内的数据和 baseline 模型运行 `predict.py`
- 可直接使用 bundle 内的预测结果运行 `score.py`
