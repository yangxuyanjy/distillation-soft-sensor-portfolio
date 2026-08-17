# 前后端联调清单（按页面）

本清单用于把当前前端原型与已落地的算法主链对齐，重点说明：
- 哪个页面需要什么字段
- 哪个时点可以显示什么数据
- 哪些分数不能提前显示
- 练习阶段与比赛阶段的排行榜分别按什么字段排序
- 前端应向后端传什么，后端再如何调用 `train.py / predict.py / score.py`

---

## 1. 总体原则

### 1.1 三类数据必须分开

#### A. 训练验证指标
来源：`ann_02/train.py`
作用：调参参考
典型字段：
- `val_rmse`
- `val_nrmse`
- `val_r2`

#### B. 提交后的绝对分数
来源：`ann_02/score.py`
作用：提交成功后给选手看的正式得分
典型字段：
- `absolute_data_score`
- `absolute_model_score`
- `absolute_total_score`

#### C. 比赛阶段排行榜分
来源：后端排行榜逻辑
作用：仅用于比赛阶段榜单排序与展示
典型字段：
- `ranking_model_score`
- `ranking_total_score`

### 1.2 显示原则
- 训练结束后：只显示验证指标，不显示正式得分。
- 选中模型但未提交：仍只显示验证指标，不显示正式得分。
- 点击“确认提交”并评分完成后：才显示绝对分数。
- 练习阶段排行榜：按绝对分数排序。
- 比赛阶段排行榜：可按比赛排名分排序，但前面的提交结果展示仍显示绝对分数。

---

## 2. 页面一：任务一「数据准备」

### 2.1 业务背景
训练数据不是静态固定不变的一套：
- 主办方先提供 72 组基础数据
- 选手还需补齐 8 组数据
- 后端应把“72 基础数据 + 8 补齐数据”合并成当前可训练版本

### 2.2 当前推荐后端概念
建议后端维护：
- `train_dataset_ref`
  - 表示当前可训练的数据版本
  - 它不是路径，也不是特征
  - 应对应“72+8 合并后”的训练数据版本

当前 bundle 内默认用：
- `train_dataset_ref = train_ready_80`

### 2.3 前端需要知道什么
- 当前已完成多少组数据准备
- 当前可用于训练的数据版本标识 `train_dataset_ref`
- 当前数据准备分（后续提交评分时使用）

---

## 3. 页面二：任务二「模型训练」

对应原型区域：
- 训练完成卡片
- 验证图表
- 训练历史表

### 3.1 前端提交给后端的核心字段
建议 `POST /train` 请求体至少包含：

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

说明：
- 当前推荐前端直接传 `feature_list`
- 若前端未传 `feature_list`，后端/算法可回退到系统内部默认 12 特征
- `feature_list` 必须来自前端允许勾选的 30 候选变量池
- `train_dataset_ref` 表示“当前可训练的数据版本”

### 3.2 前端需要的训练结果字段
来源：训练产物 `metadata.json` + 图表产物

#### 基础信息
- `run_id`
- `model_label`
- `train_dataset_ref`
- `feature_set_name`
- `feature_source`
- `feature_names`
- `feature_count`
- `hidden_dims`
- `learning_rate`
- `dropout`
- `batch_size`
- `num_epochs`
- `split_mode`
- `training_seconds`

#### 验证指标
- `val_rmse`
- `val_nrmse`
- `val_r2`
- `best_val_loss`

#### 图表路径
- `loss_curve_path`
- `pred_vs_true_val_path`

### 3.3 页面允许显示的内容
- 当前训练模型名
- 当前超参数摘要
- 验证集 `NRMSE`
- 验证集 `R²`
- 训练耗时
- 训练/验证图表

### 3.4 页面禁止显示的内容
- `absolute_model_score`
- `absolute_total_score`
- `ranking_model_score`
- `ranking_total_score`

### 3.5 前端文案建议
- “验证集指标仅用于调参参考，不代表最终提交得分。”

---

## 4. 页面三：任务三「成果提交」- 选中模型但未提交

对应原型区域：
- 模型列表
- 当前选择模型信息区域

### 4.1 模型列表接口建议
`GET /models`

返回每个模型：
- `model_label`
- `run_id`
- `train_dataset_ref`
- `feature_names`
- `feature_count`
- `hidden_dims`
- `learning_rate`
- `dropout`
- `batch_size`
- `val_nrmse`
- `val_r2`
- `training_seconds`

### 4.2 当前应显示的字段
来源：训练产物

- `model_label`
- `run_id`
- `hidden_dims`
- `learning_rate`
- `dropout`
- `batch_size`
- `feature_count`
- `val_nrmse`
- `val_r2`
- `training_seconds`

### 4.3 当前不应显示的字段
- `absolute_data_score`
- `absolute_model_score`
- `absolute_total_score`
- `ranking_model_score`
- `ranking_total_score`

### 4.4 页面展示建议
#### 模型列表行
显示：
- 模型名称
- 参数摘要
- 验证 `NRMSE`
- 验证 `R²`

#### 当前选择模型卡片
显示：
- 当前模型名称
- 验证 `NRMSE`
- 验证 `R²`
- 一行说明：
  - “正式得分需点击确认提交后计算。”

---

## 5. 页面四：任务三「点击确认提交之后」

对应动作：
- 用户点击“确认提交”
- 后端开始正式评分

### 5.1 后端调用链建议
1. 后端拿到：
   - `phase`
   - `model_label`
   - `run_id` / `model_dir`
   - `data_score`
2. 后端先调用 `predict.py` 生成或确认 `result_dir`
3. 后端调用 `score.py`
4. 算法返回：绝对分数结果
5. 后端写入提交记录
6. 后端刷新排行榜
7. 前端展示提交成功结果

### 5.2 提交接口建议
`POST /submit`

输入：
- `phase`
- `model_label`
- `run_id` / `result_dir`
- `data_score`
- 可选 `display_name`

### 5.3 提交成功后前端需要的字段
来源：`ann_02/score.py`

#### 基础字段
- `submission_id`
- `submit_time`
- `phase`
- `phase_display_name`
- `model_label`
- `display_name`
- `phase_files`

#### 原始阶段指标
- `phase_rmse`
- `phase_nrmse`
- `phase_r2`

#### 正式绝对分数
- `absolute_data_score`
- `absolute_model_score`
- `absolute_total_score`

#### 规则说明字段
- `aggregation`
- `scoring_mode`
- `nrmse_weight`
- `r2_weight`
- `phase_rule_note`

### 5.4 页面允许显示的内容
- 数据准备分 `/20`
- 模型测试分 `/80`
- 总分 `/100`
- 阶段 `NRMSE`
- 阶段 `R²`
- 当前阶段名称（练习/比赛）

---

## 6. 页面五：提交记录与排行榜

### 6.1 提交记录字段
- `submission_id`
- `submit_time`
- `model_label`
- `phase`
- `absolute_total_score`
- `absolute_data_score`
- `absolute_model_score`
- `phase_nrmse`
- `phase_r2`

### 6.2 练习阶段排行榜
排序字段：
- `absolute_total_score` 降序

展示字段：
- `rank`
- `team_name`
- `absolute_total_score`
- `absolute_data_score`
- `absolute_model_score`

### 6.3 比赛阶段排行榜
可额外展示：
- `ranking_total_score`
- `ranking_model_score`

说明：
- 提交结果页显示绝对分数
- 排行榜可按比赛排名分排序

---

## 7. 后端接口建议（开发口径）

### 7.1 数据准备状态接口
建议后端维护并对前端暴露：
- 当前基础 72 组状态
- 当前补齐 8 组状态
- 当前可训练数据版本 `train_dataset_ref`

### 7.2 训练接口
`POST /train`

输入：
- `train_dataset_ref`
- `feature_list`
- 超参数

输出：
- `run_id`
- `model_label`
- 训练产物路径
- 验证指标

### 7.3 特征选项接口
`GET /feature-options`

输出：
- 默认特征列表
- 候选特征池
- 特征选择模式说明

### 7.4 模型列表接口
`GET /models`

输出：
- 模型列表
- 每个模型的训练参数
- 每个模型的验证 `NRMSE / R²`

### 7.5 提交接口
`POST /submit`

输入：
- `phase`
- `model_label`
- `run_id` / `result_dir`
- `data_score`

输出：
- `submission_id`
- `absolute_data_score`
- `absolute_model_score`
- `absolute_total_score`
- `phase_nrmse`
- `phase_r2`

### 7.6 排行榜接口
`GET /leaderboard?phase=practice`
`GET /leaderboard?phase=competition`

输出：
- 排名列表
- 练习阶段按绝对分返回
- 比赛阶段按比赛排名分返回

### 7.7 推荐开发同时参考
- `ann_02/docs/backend_api_contract.md`
- `ann_02/docs/backend_integration_examples.md`
- `ann_02/contracts/*.schema.json`
- `ann_02/dataset_registry.py`
- `ann_02/backend_adapter.py`

---

## 8. 当前原型最需要改的点（开发注意）

### 8.1 任务三模型选择区
当前原型在选中模型时就显示正式分数：
- 要删除
- 改为只显示验证 `NRMSE / R²`

### 8.2 提交成功结果区
当前原型是 mock：
- 要改成后端真实返回的绝对分数

### 8.3 提交记录
当前原型是静态样例：
- 要改成真实提交记录

### 8.4 排行榜
当前原型是静态数据：
- 练习阶段改成按 `absolute_total_score` 返回
- 比赛阶段预留 `ranking_total_score` 字段

---

## 9. 给开发的一句话总结

- 训练的主输入是：`train_dataset_ref + feature_list + 超参数`；
- 其中 `train_dataset_ref` 表示“72 基础数据 + 8 补齐并合并后”的训练版本；
- 任务二只看验证指标；
- 点击确认提交后，后端先预测再评分，才显示绝对分数；
- 练习排行榜按绝对分数排；
- 比赛排行榜可以按比赛排名分排，但提交结果页仍显示绝对分数。
