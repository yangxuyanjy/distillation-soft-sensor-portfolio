# ann_02 训练/预测主链说明

## 1. 目录定位

`ann_02/` 是当前项目里用于 **ANN 软测量训练与预测** 的主算法目录。

本目录里的文件需要分成两类理解：

### 1.1 交付给开发的主链文件
开发侧真正需要接入的，只有训练、预测、正式评分主链及其必要依赖：

- `train.py`：训练入口
- `predict.py`：预测/评测入口
- `score.py`：正式评分入口（按拍板后的阶段测试集与评分公式输出模型测试分和总分）
- `feature_sets.py`：运行时特征候选池、默认特征与校验规则
- `dataset_registry.py`：数据集/阶段注册表
- `backend_adapter.py`：前后端请求到算法脚本参数的映射辅助层
- `paths.py`：路径配置
- `../common/data.py`：数据读取、划分、特征对齐
- `../common/plot.py`：训练/预测图表输出

### 1.2 算法组内部实验文件
这些文件**不交付给开发**，只保留给算法组内部做分析和方案选择：

- `tune.py`
- `tune_stage2.py`
- `feature_recommendation_experiment.py`
- `compare_feature_sets.py`
- `compare_split_modes.py`
- `feature_analysis.py`
- 报告生成脚本（如 `build_*.js`、`generate_tuning_report.py`）

原因：
- 这些脚本的职责是帮助算法组决定“前端开放哪些特征/超参数更合适”。
- 真正比赛时，选手的特征和超参数应由前端手动选择或填写，然后写入训练请求，由 `train.py` 驱动训练。
- 开发侧需要的是稳定的训练/预测能力，不需要拿到实验脚本体系。
- 旧的 22 特征版本与各种推荐预设已不再作为前后端交互主口径保留。

---

## 2. 当前正式口径

### 2.1 训练数据与测试数据
由 `paths.py` 和 `dataset_registry.py` 统一维护：

- 当前训练数据版本：`train_ready_80` -> `data/data_train/Closed_loop/filter_30_80`
- 公开测试集：`new_test` -> `data/data_test/new_test`

其中：
- `train_ready_80` 在业务上表示“72 组基础数据 + 8 组补齐并合并后的当前可训练版本”
- 前后端之间传递的是 `train_dataset_ref`，不是路径

### 2.2 默认 baseline
当前训练主链默认基线为：

- 模型：ANN
- 默认特征：官方 12 特征（内部兜底）
- 验证方式：`split_by_file`
- 隐藏层：`256-128-64`
- 学习率：`0.001`
- dropout：`0.10`
- batch size：`256`
- epoch：`100`

### 2.3 特征集来源
正式运行时特征口径以 `feature_sets.py` 为唯一事实源。

当前最重要的概念只有：

- 默认官方 12 特征：当未传 `feature_list` 时作为后端/算法内部兜底
- 前端 30 候选变量：前端允许勾选并传给后端的候选池

当前交付**不再推荐前端使用 `recommended_15 / 18 / 20` 这类命名预设**。

---

## 3. 训练主链

## 3.1 作用
`train.py` 用于：

- 读取当前训练数据版本目录下全部 CSV
- 接收前端传来的 `feature_list` 与超参数
- 按 `split_by_file` 或 `split_by_time` 划分训练/验证集
- 训练 ANN 回归模型
- 保存模型、scaler、feature_names、metadata
- 输出 loss 曲线和验证集预测对比图

## 3.2 当前支持的核心入参
`train.py` 已支持前端/后端手动传参，关键参数包括：

- `--train-dir`
- `--feature-list`
- `--feature-set`（仅兼容默认兜底，不建议继续作为前端主输入）
- `--hidden-dims`
- `--lr`
- `--dropout`
- `--batch-size`
- `--epochs`
- `--seed`
- `--split-mode`
- `--test-size`
- `--run-tag`

说明：
- 当前推荐由前端传 `feature_list`
- 自定义特征必须来自前端开放的 30 个候选变量
- 若未传 `feature_list`，算法侧回退到系统内部默认 12 特征
- 后端侧推荐使用 `train_dataset_ref` 映射到实际训练目录，再传给 `train.py`

## 3.3 示例
默认训练（走内部默认特征兜底）：

```bash
/e/annaconda3/envs/huagong/python.exe ann_02/train.py
```

使用前端勾选的特征列表训练：

```bash
/e/annaconda3/envs/huagong/python.exe ann_02/train.py \
  --feature-list FIC10101.PV,FIC10301.PV,RA10301.PV,FI10302.PV,TI10301.PV \
  --hidden-dims 256-128-64 \
  --lr 0.0012 \
  --dropout 0.10 \
  --batch-size 256 \
  --epochs 100 \
  --split-mode file \
  --run-tag frontend_custom_features
```

## 3.4 训练输出
每次训练会生成独立 run 目录，典型产物包括：

- `best_model.pth`
- `feature_scaler.pkl`
- `target_scaler.pkl`
- `feature_names.pkl`
- `metadata.json`
- `loss_curve.png`
- `pred_vs_true_val.png`
- `training_time.txt`

`metadata.json` 中会记录：
- `run_id`
- `model_label`
- `train_dataset_ref`
- `feature_names`
- `feature_count`
- `feature_source`
- `best_val_loss`
- `training_seconds`
- `val_rmse`
- `val_nrmse`
- `val_r2`
- 超参数摘要

---

## 4. 预测主链

## 4.1 作用
`predict.py` 用于：

- 加载模型目录或单个 checkpoint
- 对测试目录下 CSV 逐文件预测
- 若输入带标签，则额外输出评测指标
- 若输入不带标签，则执行纯推理并导出预测结果

## 4.2 当前支持的核心入参

- `--model-dir`
- `--checkpoint-path`
- `--test-dir`
- `--test-set-name`
- `--require-target`

其中：
- 传 `--require-target`：要求测试文件必须包含 `AI10001B.PV`，适用于评测
- 不传 `--require-target`：允许无标签输入，适用于隐藏测试或纯推理

## 4.3 示例
对有标签测试集做评测：

```bash
/e/annaconda3/envs/huagong/python.exe ann_02/predict.py \
  --model-dir ann_02/outputs/train/official/baseline_80_v1 \
  --test-dir data/data_test/new_test \
  --test-set-name new_test \
  --require-target
```

## 4.4 预测输出
典型输出包括：

- `predictions/*.csv`：逐文件预测结果
- `all_predictions.csv`：全部预测汇总
- `metrics_by_file.csv`：逐文件评测指标（无标签时对应指标为空）
- `metrics_overall.csv`：总体评测指标（无标签时对应指标为空）
- `pred_vs_true_overall.png`：总体预测对比图（仅有标签时生成）

---

## 5. 前后端协作建议

### 5.1 前端应该做什么
前端负责：

- 获取候选特征池与默认特征说明
- 让选手勾选 `feature_list`
- 让选手填写或选择超参数
- 将任务一完成后的训练数据版本 `train_dataset_ref` 带入训练请求
- 把这些参数作为训练请求发给后端
- 展示训练状态、训练指标、模型列表、预测结果等

### 5.2 后端应该做什么
后端负责：

- 在任务一阶段维护当前训练数据版本 `train_dataset_ref`
- 接收前端训练请求
- 以 `train_dataset_ref + feature_list + 超参数` 形式调用 `train.py`
- 保存模型与训练记录
- 接收预测/提交请求
- 调用 `predict.py`
- 在提交评分时先预测、再调用 `score.py`
- 维护提交记录、排行榜、次数限制等业务逻辑

### 5.3 算法侧应该做什么
算法侧负责：

- 提供稳定可复用的训练/预测/评分能力
- 提供清晰的参数口径、输入输出协议
- 保留必要默认特征和候选池校验规则
- 不把内部实验脚本直接交给开发当运行主链

---

## 6. 推荐开发同时阅读的文件

- `ann_02/docs/train_predict_contract.md`
- `ann_02/docs/frontend_backend_integration_checklist.md`
- `ann_02/docs/backend_api_contract.md`
- `ann_02/docs/backend_integration_examples.md`
- `ann_02/contracts/*.schema.json`
- `ann_02/dataset_registry.py`
- `ann_02/backend_adapter.py`

---

## 7. 给开发的交付原则

后续同步给开发时，只交付：

- 训练主链
- 预测主链
- 正式评分主链
- 必要公共依赖
- 数据集注册与接口 schema
- 文档与参数说明

**不交付调参脚本，不交付实验分析脚本，不交付报告生成脚本。**

这样能保证开发拿到的是“稳定运行入口 + 清晰接口契约”，而不是“算法内部研究现场”。
