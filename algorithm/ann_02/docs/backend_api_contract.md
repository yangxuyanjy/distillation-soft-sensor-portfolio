# 后端接口契约（开发交付版）

本文件用于把当前 `ann_02` bundle 的算法主链，整理成开发可直接接入的前后端接口口径。

## 1. 总体原则

- 前端不再以 `recommended_15 / 18 / 20` 这类命名特征集作为主要交互方式。
- 前端训练请求的主输入是：
  - `train_dataset_ref`
  - `feature_list`
  - 超参数
- 后端负责：
  - 把接口请求映射成 `train.py / predict.py / score.py` 的调用
  - 保存模型与提交记录
  - 维护排行榜
- 算法主链仍保持：
  - `train.py`：训练
  - `predict.py`：推理/评测
  - `score.py`：单次提交正式评分

## 2. 训练数据与阶段

### 2.1 训练数据版本
当前 bundle 内默认训练数据版本：
- `train_dataset_ref = train_ready_80`
- 对应路径：`data/data_train/Closed_loop/filter_30_80`

业务含义：
- 当前训练目录代表正式可训练版本
- 在真实系统里，应对应“主办方提供 72 组基础数据 + 选手补齐 8 组合并后”的训练版本
- 前端/后端之间传递的是 `train_dataset_ref`，不是磁盘路径

### 2.2 公开测试集
当前 bundle 内公开测试集：
- `test_dataset_ref = new_test`
- 对应路径：`data/data_test/new_test`

### 2.3 评分阶段
- `practice`
- `competition`

评分阶段文件分组与权重由：
- `ann_02/scoring_rules.py`

统一管理。

## 3. 特征选择接口口径

### 3.1 前端传参方式
推荐前端直接传：

```json
{
  "feature_list": [
    "FIC10101.PV",
    "FIC10301.PV",
    "RA10301.PV",
    "FI10302.PV",
    "TI10301.PV"
  ]
}
```

### 3.2 默认特征兜底
如果前端未传 `feature_list`，后端/算法可回退到系统内部默认特征列表（当前官方 12 特征）。

### 3.3 候选池规则
- 前端可勾选的候选池见：
  - `ann_02/feature_sets.py`
- 当前规则：
  - 不能为空
  - 不允许重复
  - 必须来自前端 30 候选变量

## 4. 建议接口

### 4.1 获取特征选项
`GET /feature-options`

返回：
- 默认特征列表
- 候选特征池
- 当前特征选择模式说明

Schema：
- `ann_02/contracts/feature_options.schema.json`

---

### 4.2 发起训练
`POST /train`

请求体：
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

Schema：
- `ann_02/contracts/train_request.schema.json`

后端动作：
1. 根据 `train_dataset_ref` 找到当前训练数据版本目录
2. 组装 `train.py` 参数
3. 运行训练
4. 读取 `metadata.json` 和图表路径
5. 返回训练结果

响应 Schema：
- `ann_02/contracts/train_response.schema.json`

---

### 4.3 获取模型列表
`GET /models`

返回每个模型的：
- `run_id`
- `model_label`
- `train_dataset_ref`
- `feature_names`
- `feature_count`
- `feature_source`
- 验证指标
- 超参数摘要
- 训练耗时

该接口的字段结构应与 `train_response` 保持兼容，便于前端直接复用显示。

---

### 4.4 提交评分
`POST /submit`

请求体：
- `phase`
- `model_label`
- `run_id`（可选）
- `result_dir`（若后端已先生成预测结果）
- `data_score`
- `display_name`（可选）

Schema：
- `ann_02/contracts/submit_request.schema.json`

后端动作建议：
1. 若没有现成 `result_dir`，先调用 `predict.py` 对该模型做预测
2. 再调用 `score.py`
3. 将算法返回字段映射为前端可直接显示的“绝对分数”字段
4. 保存提交记录
5. 刷新排行榜

响应 Schema：
- `ann_02/contracts/submit_response.schema.json`

---

### 4.5 获取排行榜
`GET /leaderboard?phase=practice`
`GET /leaderboard?phase=competition`

返回字段：
- `rank`
- `team_name`
- `phase`
- `absolute_total_score`
- `absolute_data_score`
- `absolute_model_score`
- 比赛阶段可选：
  - `ranking_total_score`
  - `ranking_model_score`
- `phase_nrmse`
- `phase_r2`
- `submit_time`

Schema：
- `ann_02/contracts/leaderboard_entry.schema.json`

## 5. score.py 输出字段映射建议

当前 `score.py` 运行时字段：
- `data_score`
- `model_test_score`
- `total_score`

建议后端对前端统一映射为：
- `absolute_data_score = data_score`
- `absolute_model_score = model_test_score`
- `absolute_total_score = total_score`

这样前端页面、提交记录、排行榜文档口径统一。

## 6. 开发联调最重要的理解

1. 训练页只看验证指标，不看正式分数。
2. 前端训练请求主输入是 `train_dataset_ref + feature_list + 超参数`。
3. `train_dataset_ref` 表示“72 基础数据 + 8 补齐并合并后”的训练版本，不是特征，也不是路径。
4. 提交页选中模型但未提交时，只显示验证指标。
5. 点击“确认提交”后，后端才进入预测 + 评分链路。
6. `score.py` 只算单次提交的绝对分数，排行榜排序由后端汇总完成。
