# 精馏塔软测量竞赛平台

这是一个面向化工过程智能化的项目作品集，展示精馏塔软测量竞赛平台的完整前端原型，以及 ANN 软测量模型的训练、预测、评分和交付主链。

项目以脱丙烷塔为应用背景：利用温度、压力、流量、液位等在线过程变量，预测难以实时直接测量的关键质量指标。仓库保留了可浏览的产品原型、算法实现、训练与测试数据、基线模型、预测结果和接口契约，便于完整说明“产品设计—算法建模—工程接入”的工作过程。

> 作品集说明：这是团队项目中经确认可以公开的前端原型与算法交付包。团队正式前端工程、后端服务、部署配置及其他成员的非公开代码没有收入本仓库。

## 前端原型

下载仓库后，直接用浏览器打开：

```text
frontend/精馏塔软测量竞赛平台.html
```

原型不需要启动后端，覆盖平台首页、项目背景、软测量技术介绍、精馏塔结构、实验配置、数据准备、模型训练、测试评分和结果展示。HTML、31 张图片和页面引用的 4 份 PDF 已按原相对路径保存。

![平台运行界面](frontend/图片库/运行界面图片.png)

## ANN 软测量算法包

`algorithm/ann_02` 是算法主目录：

| 文件 | 作用 |
| --- | --- |
| `train.py` | 读取多工况 CSV、处理特征、划分数据并训练 ANN |
| `predict.py` | 加载模型与标准化器，完成逐文件预测和指标计算 |
| `score.py` | 按阶段规则计算 NRMSE/R² 加权得分 |
| `feature_sets.py` | 维护默认特征与前端候选特征池 |
| `dataset_registry.py` | 维护训练集、测试集和阶段注册信息 |
| `backend_adapter.py` | 将前端请求映射到算法调用参数 |
| `paths.py` | 集中维护数据、模型和输出路径 |
| `scoring_rules.py` | 评分规则、阈值和聚合方式 |
| `contracts/*.schema.json` | 训练、预测、评分请求与响应契约 |

`algorithm/common` 提供公共数据处理：自动尝试常见 CSV 编码、检查目标列、按工况或时间切分、仅用训练集统计量处理缺失值，以及固化训练/预测阶段的特征顺序。

算法包还包含：

- `algorithm/data/data_train/Closed_loop/filter_30_80/`：多工况训练数据；
- `algorithm/data/data_test/new_test/`：固定测试数据；
- `algorithm/ann_02/outputs/train/official/baseline_80_v1/`：基线模型与训练产物；
- `algorithm/ann_02/outputs/predict/baseline_80_v1/`：预测结果与评估指标。

## 技术路线

```text
多工况过程 CSV
      ↓
数据读取与目标列检查
      ↓
特征选择、缺失值处理、标准化
      ↓
按工况分组划分训练集 / 验证集
      ↓
多层全连接 ANN 回归模型
      ↓
保存权重、Scaler、特征顺序和元数据
      ↓
固定测试集逐文件预测
      ↓
RMSE / NRMSE / R² 评估与阶段评分
```

按工况分组切分可以避免同一工况样本同时进入训练集和验证集，降低同工况信息泄漏导致指标虚高的风险。

## 仓库结构

```text
distillation-soft-sensor-portfolio/
├── frontend/
│   ├── 精馏塔软测量竞赛平台.html
│   ├── 图片库/
│   ├── 大作业实验配置流程.pdf
│   └── 工艺资料/工艺资料/
├── algorithm/
│   ├── ann_02/
│   │   ├── contracts/
│   │   ├── docs/
│   │   ├── outputs/
│   │   ├── train.py
│   │   ├── predict.py
│   │   └── score.py
│   ├── common/
│   ├── data/
│   └── README.md
├── requirements.txt
└── PUBLICATION_CHECKLIST.md
```

详细资料：

- [算法包总览](algorithm/README.md)
- [训练/预测主链说明](algorithm/ann_02/README.md)
- [算法交付说明](algorithm/ann_02/docs/handoff.md)
- [训练与预测契约](algorithm/ann_02/docs/train_predict_contract.md)
- [后端 API 契约](algorithm/ann_02/docs/backend_api_contract.md)
- [前后端联调清单](algorithm/ann_02/docs/frontend_backend_integration_checklist.md)

## 本地运行

推荐 Python 3.10+：

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

运行已有基线模型预测：

```bash
python algorithm/ann_02/predict.py \
  --model-dir algorithm/ann_02/outputs/train/official/baseline_80_v1 \
  --test-dir algorithm/data/data_test/new_test \
  --test-set-name new_test \
  --require-target
```

重新训练：

```bash
python algorithm/ann_02/train.py \
  --train-dir algorithm/data/data_train/Closed_loop/filter_30_80 \
  --hidden-dims 256-128-64 --lr 0.001 --dropout 0.10 \
  --batch-size 256 --epochs 100 --split-mode file
```

完整参数以 `python algorithm/ann_02/train.py --help` 和算法目录文档为准。

## 评估指标

- **RMSE**：预测误差的原始量纲表达；
- **NRMSE**：RMSE 按真实值均值归一化，便于跨文件比较；
- **R²**：模型对目标变量波动的解释能力；
- **阶段评分**：聚合指定测试文件指标，再按阶段权重与阈值换算模型测试分。

## 项目能力展示

- 将工业实验流程整理为完整、可交互的产品原型；
- 建立多工况数据读取、特征处理和数据集注册机制；
- 完成 ANN 训练、预测、评估与模型产物管理主链；
- 设计评分口径以及前后端可复用的 JSON Schema 契约；
- 将算法状态、指标、曲线和实验步骤映射到平台界面；
- 整理可供开发接入的文档与检查清单。

公开介绍时，应根据本人在团队中的实际职责调整本节，避免把团队共同成果表述为个人独立完成。

## 公开说明

本仓库用于个人作品集和技术交流。团队正式前后端工程未收入仓库。上传前请核对 [PUBLICATION_CHECKLIST.md](PUBLICATION_CHECKLIST.md)，确认数据、图片、PDF、企业标识及外部链接均允许公开。仓库暂不附开源许可证，默认保留全部权利。

