# 部署与运行说明

## 1. Python 环境
当前项目实际使用的解释器为：

- `/e/annaconda3/envs/huagong/python.exe`

不要直接依赖系统 PATH 中的 `python`，因为当前机器上的默认 `python` 可能是 Windows Store 占位程序。

## 2. 基本依赖
训练 / 预测 / 正式评分主链至少依赖：

- pandas
- numpy
- scikit-learn
- torch
- joblib
- matplotlib

## 3. 运行方式

### 训练
```bash
/e/annaconda3/envs/huagong/python.exe ann_02/train.py --help
```

### 预测
```bash
/e/annaconda3/envs/huagong/python.exe ann_02/predict.py --help
```

### 正式评分
```bash
/e/annaconda3/envs/huagong/python.exe ann_02/score.py --help
```

## 4. 数据要求
### 训练数据
- 目录下应为多个 CSV 文件
- 必须包含目标列 `AI10001B.PV`
- 用于 `split_by_file` 时，不同 CSV 代表不同工况文件

### 预测数据
- 可以带标签，也可以不带标签
- 若带标签，可输出评测指标
- 若不带标签，可执行纯推理

### 正式评分数据
- `score.py` 依赖某个模型在阶段测试文件上的预测结果目录（`predictions/*.csv`）
- 当前固定 phase 配置：
  - 练习阶段：`83415 / 93402 / 63927`
  - 比赛阶段：`80034 / 90748 / 73105`
- `score.py` 输出绝对分数；排行榜应由后端在汇总多个提交后单独排序

## 5. 输出目录
训练与预测输出目录由 `ann_02/paths.py` 统一管理。
正式评分样例与实验结果当前输出在：
- `ann_02/outputs/phase_scoring/`

## 6. 开发 bundle 当前已内置的运行资源
当前 `交付给开发/ann_02_train_predict_bundle/` 已补充：
- `data/data_train/Closed_loop/filter_30_80/`：训练数据
- `data/data_test/new_test/`：测试数据
- `ann_02/outputs/train/official/baseline_80_v1/`：官方 baseline 模型产物
- `ann_02/outputs/predict/baseline_80_v1/`：baseline 预测结果样例

这意味着开发拿到 bundle 后，已经可以在 bundle 根目录内直接跑：
- `train.py`
- `predict.py`
- `score.py`

而不需要再额外依赖原始工程目录中的 `data/` 或 `outputs/`。

## 7. 不属于主部署链的内容
以下内容不建议视为线上部署依赖：
- 调参脚本
- 特征实验脚本
- 阶段评分多方案比较脚本
- 旧的 22 特征版本相关分析脚本或历史结果
- docx 报告脚本
- 历史 outputs 大目录

## 7. 交付建议
部署时建议抽出独立 bundle，只保留：
- train.py
- predict.py
- score.py
- scoring_rules.py
- feature_sets.py
- paths.py
- common/data.py
- common/plot.py
- 必要文档

而不要直接把整个算法研究目录原样复制到开发环境。