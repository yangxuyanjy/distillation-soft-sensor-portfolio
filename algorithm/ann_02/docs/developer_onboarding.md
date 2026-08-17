# 开发接手顺序说明

本说明面向第一次接手本项目的开发同学，目标是：
- 快速理解 bundle 里哪些文件最重要
- 按最短路径验证包可运行
- 明确训练、预测、正式评分三条主链的调用顺序
- 明确前端会传什么、后端应该如何和算法主链接起来

---

## 1. 先看哪些文件

建议按下面顺序阅读：

1. `README.md`
   - 先知道这个 bundle 的范围和目标
2. `ann_02/README.md`
   - 理解 train / predict / score / rules 各自职责
3. `ann_02/docs/handoff.md`
   - 理解哪些文件交付、哪些不交付，以及前后端边界
4. `ann_02/docs/train_predict_contract.md`
   - 理解输入输出字段和正式评分返回结构
5. `ann_02/docs/frontend_backend_integration_checklist.md`
   - 理解页面联调时该显示什么、不该显示什么
6. `ann_02/docs/backend_api_contract.md`
   - 理解前后端接口口径与字段映射
7. `ann_02/docs/backend_integration_examples.md`
   - 看后端如何把前端请求映射成算法调用
8. `ann_02/contracts/*.schema.json`
   - 理解请求/响应结构
9. `ann_02/docs/deployment_notes.md`
   - 理解运行环境与目录结构

---

## 2. bundle 目录里最关键的文件

### 代码主链
- `ann_02/train.py`：训练入口
- `ann_02/predict.py`：预测入口
- `ann_02/score.py`：正式评分入口
- `ann_02/scoring_rules.py`：练习/比赛阶段规则与评分阈值

### 配置与约束
- `ann_02/feature_sets.py`：默认特征兜底 + 前端候选变量池 + 特征校验规则
- `ann_02/dataset_registry.py`：训练数据版本 / 测试数据集 / phase 注册表
- `ann_02/backend_adapter.py`：后端请求到算法 CLI 参数映射辅助层
- `ann_02/paths.py`：bundle 内统一路径配置

### 接口契约
- `ann_02/contracts/train_request.schema.json`
- `ann_02/contracts/train_response.schema.json`
- `ann_02/contracts/feature_options.schema.json`
- `ann_02/contracts/submit_request.schema.json`
- `ann_02/contracts/submit_response.schema.json`
- `ann_02/contracts/leaderboard_entry.schema.json`

### 公共底层
- `common/data.py`
- `common/plot.py`

### 已内置的运行资源
- `data/data_train/Closed_loop/filter_30_80/`
- `data/data_test/new_test/`
- `ann_02/outputs/train/official/baseline_80_v1/`
- `ann_02/outputs/predict/baseline_80_v1/new_test/`

---

## 3. 第一次接手时最小验证顺序

以下顺序建议严格按步骤执行。

### Step 1：确认 Python 环境
使用：
- `/e/annaconda3/envs/huagong/python.exe`

先运行：
```bash
/e/annaconda3/envs/huagong/python.exe ann_02/train.py --help
/e/annaconda3/envs/huagong/python.exe ann_02/predict.py --help
/e/annaconda3/envs/huagong/python.exe ann_02/score.py --help
```

如果三个 `--help` 都正常输出，说明基本环境没问题。

---

### Step 2：先验证预测链路
因为 bundle 里已经带了 baseline 模型和测试数据，最容易先验证 `predict.py`。

建议命令：
```bash
/e/annaconda3/envs/huagong/python.exe ann_02/predict.py \
  --model-dir ann_02/outputs/train/official/baseline_80_v1 \
  --test-dir data/data_test/new_test \
  --test-set-name new_test \
  --require-target
```

预期结果：
- 能生成 `metrics_by_file.csv`
- 能生成 `metrics_overall.csv`
- 能生成 `all_predictions.csv`
- 能生成 `pred_vs_true_overall.png`

如果这一步成功，说明：
- 模型可加载
- 数据路径正确
- 预测与指标链路正常

---

### Step 3：再验证正式评分链路
建议命令：
```bash
/e/annaconda3/envs/huagong/python.exe ann_02/score.py \
  --phase practice \
  --model-label baseline_80_v1 \
  --display-name 官方冻结baseline \
  --result-dir ann_02/outputs/predict/baseline_80_v1/new_test \
  --data-score 18
```

预期结果：
- 终端输出 JSON 评分摘要
- 包含：
  - `phase_nrmse`
  - `phase_r2`
  - `absolute_model_score`
  - `absolute_total_score`

如果这一步成功，说明：
- 阶段测试集配置有效
- 正式评分规则可执行
- 绝对分数计算链路正常

---

### Step 4：最后验证训练链路
训练链路最重，建议前 3 步通过后再跑。

建议命令（前端风格）：
```bash
/e/annaconda3/envs/huagong/python.exe ann_02/train.py \
  --feature-list FIC10101.PV,FIC10301.PV,RA10301.PV,FI10302.PV,TI10301.PV \
  --hidden-dims 256-128-64 \
  --lr 0.0012 \
  --dropout 0.10 \
  --batch-size 256 \
  --epochs 100 \
  --split-mode file \
  --run-tag dev_smoke
```

预期结果：
- 生成新的 run 目录
- 生成 `best_model.pth`
- 生成 `metadata.json`
- `metadata.json` 里带：
  - `train_dataset_ref`
  - `feature_names`
  - `val_rmse`
  - `val_nrmse`
  - `val_r2`

如果这一步成功，说明训练链路正常。

---

## 4. 开发对接时最重要的理解

### 4.1 训练接口主输入是什么
推荐后端接前端时，以这些字段为主：
- `train_dataset_ref`
- `feature_list`
- 超参数

其中：
- `train_dataset_ref` 表示当前可训练的数据版本
- 业务上应对应“72 基础数据 + 8 补齐并合并后”的训练版本
- 它不是特征，也不是磁盘路径

### 4.2 训练页展示什么
- 只展示验证 `NRMSE / R²`
- 不展示正式总分

### 4.3 提交页选中模型但未提交时展示什么
- 只展示验证 `NRMSE / R²`
- 不展示正式总分

### 4.4 点击“确认提交”后展示什么
- 才显示：
  - 数据准备分
  - 模型测试分
  - 总分

### 4.5 排行榜怎么排
- 练习阶段：按绝对总分排
- 比赛阶段：可按比赛排名分排
- 但提交结果页仍显示绝对分数

---

## 5. 当前 phase 规则（已固定）

### 练习阶段
- 文件：`83415 / 93402 / 63927`
- 聚合方式：`per_file_mean`
- 权重：`NRMSE/R² = 50/50`

### 比赛阶段
- 文件：`80034 / 90748 / 73105`
- 聚合方式：`per_file_mean`
- 权重：`NRMSE/R² = 70/30`

具体定义在：
- `ann_02/scoring_rules.py`

---

## 6. 如果开发只想快速知道怎么接

可以记住这三句话：

1. 前端调训练：后端传 `train_dataset_ref + feature_list + 超参数`，再调用 `train.py`
2. 提交前展示模型效果：读训练产物中的验证指标
3. 点击提交后：后端先调用 `predict.py`，再调用 `score.py`

---

## 7. 常见误区

### 误区 1：把验证指标当正式得分
错误。
- 验证指标只用于调参
- 正式得分来自 `score.py`

### 误区 2：比赛排行榜直接用提交页总分排序
不一定。
- 提交页显示绝对分数
- 比赛排行榜后续可单独使用排名分

### 误区 3：前端继续围绕推荐特征预设做接口
不建议。
- 当前开发交付已经切换为 `feature_list` 驱动
- 默认 12 特征只作为算法内部兜底

### 误区 4：把 `train_dataset_ref` 当成特征或路径
错误。
- 它表示训练数据版本
- 用来标识“72+8 合并后的当前可训练版本”
- 后端再把它映射成实际训练目录

### 误区 5：直接依赖原始工程目录
错误。
- 当前 bundle 已经按自身目录结构补齐资源
- 应使用 bundle 内的 `paths.py`、`dataset_registry.py`、`backend_adapter.py` 和 contracts 文档

---

## 8. 接手完成的最低标准

开发完成接手后，至少应能独立做到：

- 跑通 `predict.py`
- 跑通 `score.py`
- 理解 `feature_list` 如何从前端传到训练链路
- 理解 `train_dataset_ref` 如何表示当前训练数据版本
- 理解哪些字段给任务二、哪些字段给任务三、哪些字段给排行榜
- 不把“提交前显示正式分数”的错误逻辑带进真实系统
