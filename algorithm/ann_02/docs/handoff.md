# ann_02 交接说明（面向开发）

## 本次交付范围
本次给开发的算法交付范围只包含：

- 训练主链
- 预测主链
- 正式评分主链
- 必要依赖模块
- 数据集注册与接口契约说明
- 训练数据与阶段测试数据
- 官方 baseline 模型与基础预测结果样例
- 运行说明与参数说明

具体文件范围建议为：

- `ann_02/train.py`
- `ann_02/predict.py`
- `ann_02/score.py`
- `ann_02/scoring_rules.py`
- `ann_02/feature_sets.py`
- `ann_02/dataset_registry.py`
- `ann_02/backend_adapter.py`
- `ann_02/paths.py`
- `common/data.py`
- `common/plot.py`
- `ann_02/contracts/*.schema.json`
- `ann_02/README.md`
- `ann_02/docs/train_predict_contract.md`
- `ann_02/docs/frontend_backend_integration_checklist.md`
- `ann_02/docs/backend_api_contract.md`
- `ann_02/docs/backend_integration_examples.md`
- `ann_02/docs/deployment_notes.md`

## 不交付范围
以下文件不建议交付给开发：

- `ann_02/tune.py`
- `ann_02/tune_stage2.py`
- `ann_02/feature_recommendation_experiment.py`
- `ann_02/compare_feature_sets.py`
- `ann_02/compare_split_modes.py`
- `ann_02/feature_analysis.py`
- `ann_02/phase_scoring_experiment.py`
- `ann_02/outputs/phase_scoring/` 下的实验对比结果
- docx 报告生成脚本
- 历史实验与临时分析产物
- 各种推荐 15/18/20 特征实验逻辑与派生分析脚本

## 原因说明
这些文件属于算法组内部实验工具，用于回答：
- 前端应该开放哪些特征选项
- 前端应该开放哪些超参数选项
- 默认 baseline 应该选什么
- 练习阶段与比赛阶段评分如何设计

它们不属于线上训练/预测/正式评分运行主链。

## 当前新的前后端口径
当前开发交付建议按下面方式理解：

- 前端训练请求主输入是：
  - `train_dataset_ref`
  - `feature_list`
  - 超参数
- 前端不再以 `recommended_15 / 18 / 20` 这类命名特征集作为主要交互方式
- 若前端未传 `feature_list`，算法侧会回退到系统内部默认 12 特征
- `feature_sets.py` 现在承担的是：
  - 默认特征兜底
  - 候选池校验
  - 前端特征列表合法性校验
- `train_dataset_ref` 现在承担的是：
  - 标识当前可训练的数据版本
  - 业务上应对应“主办方提供 72 组基础数据 + 选手补齐 8 组合并后”的训练版本
  - 它不是特征，也不是路径

## 真实竞赛流程中
- 选手在任务一生成/补齐数据
- 后端生成当前可训练版本 `train_dataset_ref`
- 选手在前端选择特征/超参数
- 前端将参数发送给后端
- 后端调用训练主链完成训练
- 后端调用预测主链完成测试或隐藏集推理
- 后端调用正式评分主链完成阶段测试分与总分计算
- 后端再基于多个提交结果完成排行榜排序

因此开发侧拿到的是“稳定能力层 + 接口契约层”，不是“算法实验室”。

## 前后端边界建议
- 前端：负责参数填写、状态展示、结果展示
- 后端：负责用户、任务、模型记录、提交次数、排行榜、存储，并把前端请求映射成算法脚本调用
- 算法：负责训练、预测与正式评分能力

## 当前最重要的联调点
1. 任务一如何产出当前训练数据版本 `train_dataset_ref`
2. 前端勾选的 `feature_list` 如何传给后端
3. 后端如何将 `train_dataset_ref + feature_list + 超参数` 映射为 `train.py` 调用
4. 训练结果如何返回给前端页面（尤其验证集 NRMSE / R²）
5. 预测时如何选择模型目录
6. 提交后如何先调用 `predict.py` 再调用 `score.py` 得到阶段测试分与总分
7. 后端如何基于多个提交结果独立完成排名

## 建议开发优先阅读
- `ann_02/docs/train_predict_contract.md`
- `ann_02/docs/frontend_backend_integration_checklist.md`
- `ann_02/docs/backend_api_contract.md`
- `ann_02/docs/backend_integration_examples.md`
- `ann_02/contracts/*.schema.json`
- `ann_02/dataset_registry.py`
- `ann_02/backend_adapter.py`

## 建议的交付目录
建议不要直接把整个 `ann_02/` 打给开发，而是额外整理精简目录，例如：

- `交付给开发/ann_02_train_predict_bundle/`

在该目录中仅保留主链文件、接口契约文件和必要文档。
