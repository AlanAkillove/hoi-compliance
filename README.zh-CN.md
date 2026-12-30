# HOI-Compliance

**视觉验证何时值得其计算成本？个人防护装备合规识别的实证研究**

[English](README.md) · [论文 PDF](paper/HOI-Compliance.pdf) · [文档](docs/) · [许可证](LICENSE)

面向施工环境的人–装备合规关系高效识别研究框架，包含 PPE 合规检测、跨域适配、关系级评测，以及
成本感知的选择性视觉验证。

| 4 | 72.8% | 41.8% |
|---|---|---|
| 四类合规关系 | 相比全量 LSF 减少的 CLIP 候选编码比例（129/474） | 区间选择相对全量 LSF 的平均端到端延迟降幅 |

![Learned State Fusion 与选择性视觉验证](assets/figures/lsf_pipeline.png)

本仓库是研究型开源项目，不分发数据集、图片、预训练权重或第三方源码；数据准备脚本和适配器需要用户
按原始来源获取公开资源。

## 三个核心发现

1. **跨域 PPE 合规检测的瓶颈在状态/框错误和目标域违规类别。** 五类 YOLOv8n 源域模型在目标 PPE
   数据上 mAP50 为 0.778，但 `no_helmet` AP50 仅 0.301；用 10% 目标域数据冻结前 10 层微调后升至
   mAP50 0.808 / `no_helmet` AP50 0.634，全量目标域全量微调达到 0.887 / 0.886。
2. **冻结 CLIP 裁剪探针能提供额外的状态信息，但相对检测器阈值调整的增益有限。** 交叉拟合双探针
   Learned State Fusion（LSF）在 Francesco 验证集将关系 macro F1 从 0.8190 提升到 0.8549，测试集
   从 0.7358 提升到 0.7390（+0.32 个百分点，配对 bootstrap 95% CI [−0.0215, 0.0266]，统计不显著）；
   测试集直接检测阈值 0.20 可达 0.7384，接近完整 LSF。
3. **选择性视觉验证是最明确的降本收益。** 只对检测置信度位于 `[0.25, 0.6)` 的候选调用 CLIP，并对
   低于 0.25 的候选直接丢弃（融合分数满足 `s = c_det·max(p,1-p) ≤ c_det`，不可能达到 0.25 的关系
   评测阈值），可将 Francesco test 的 CLIP 候选调用从 474 降到 129（27.2%），同时保持全量 LSF 的
   0.7390 macro F1；在单张 RTX 3090 上平均端到端延迟从 36.13 ms 降至 21.03 ms（−41.8%）。

## 快速开始（CPU，无需数据与权重）

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e .
python -m unittest discover -s tests -v
python examples/demo.py
```

`examples/demo.py` 是明确标注的 **合成/模拟（synthetic/mock）** 示例，几秒内即可在 CPU 上运行，并在
`demo_output/` 下生成离线报告：

```text
demo_output/
├── report.html
├── predictions.json
├── metrics.json
└── figures/{pipeline.svg, metrics.svg}
```

核心测试与示例无需数据、权重或 GPU。运行 YOLO/CLIP 脚本时安装可选视觉依赖：

```bash
pip install -e ".[vision,analysis]"
```

论文实验环境：Python 3.10、PyTorch 2.6.0+cu124、torchvision 0.21.0、ultralytics 8.4.264、
transformers 4.57.1。Ultralytics 为 AGPL-3.0 可选外部依赖，不随本仓库分发，详见
`THIRD_PARTY_NOTICES.md`。

## 方法概览

### 合规关系基准

每个装备框优先关联中心落入其内部的人框，否则关联装备框重叠比例最大且不低于 0.3 的人框。四类合规
关系分为头部（`wear_helmet`、`not_wear_helmet`）与躯干（`wear_vest`、`not_wear_vest`）。源数据中
`no_helmet` / `no_vest` 标注的是可见的“未遮盖头部/上身区域”，**没有检测到装备不等同于违规**。关系
标签由已有区域标注与几何规则推导，不是人工逐条核实的高质量原生 HOI 注释。

预测与 GT 的人体框、装备框 IoU 均不小于 0.5 时匹配，按分数在各状态组内贪心匹配。去重测试子集移除
近重复测试图，置信区间采用图像级聚类 bootstrap。

### Learned State Fusion（LSF）

冻结五类 YOLOv8n 检测器产生候选；冻结 CLIP ViT-B/32 对 5% 填充的装备裁剪编码。每个候选构造 13 维
特征：直接检测的有符号置信度、检测置信度大小、GT 裁剪探针与检测框裁剪探针的正类概率及 margin、
7 维相对几何特征；头部与躯干分别训练分组逻辑回归融合器。两个探针按图像及近重复组做 5 折交叉拟合，
融合器在折外探针概率上训练，部署探针用全量训练折重拟合。缺失/无效裁剪回退到 0.5。模型以 JSON
序列化，不使用 pickle。

### 选择性与区间视觉验证

全量 LSF 对所有候选调用 CLIP；经验选择性策略只对检测置信度 `<0.6` 的候选调用，其余保留直接预测。
由于融合分数满足 `s = c_det·max(p,1-p) ≤ c_det`，`c_det < 0.25` 的候选无论 CLIP 结果如何都不可能
通过 0.25 关系阈值。因此**区间策略**直接丢弃 `c_det < 0.25`，验证 `0.25 ≤ c_det < 0.6`，`c_det ≥ 0.6`
保留直接预测。

需要明确：上界 `0.6` 是探索性工作点，并非仅由验证集选择——验证集上 0.4 即可保持精度（18.4% 调用），
但测试集上 0.4/0.5 会掉点、0.6 才保持；方法探索阶段查看过测试集，因此仍需独立数据验证。

## 主要结果

### 端到端性能（RTX 3090，fp32，batch=1，84 张测试图）

| 模式 | Macro F1 | 平均延迟 | P95 延迟 | FPS | 峰值分配显存 |
|---|---:|---:|---:|---:|---:|
| Detector only | 0.7358 | 8.65 ms | 9.24 ms | 115.6 | 33.7 MB |
| Full LSF | 0.7390 | 36.13 ms | 55.42 ms | 27.7 | 720.1 MB |
| Selective LSF（c < 0.6） | 0.7390 | 24.42 ms | 43.22 ms | 41.0 | 687.6 MB |
| Interval selective LSF（[0.25, 0.6)） | 0.7390 | 21.03 ms | 38.71 ms | 47.5 | 657.8 MB |

- 选择性 LSF 调用 202/474 候选（42.6%，相对全量 LSF 减少 57.4%），平均延迟下降 32.4%（P95 −22.0%）。
- 区间选择 LSF 调用 129/474 候选（27.2%，相对全量减少 72.8%，相对选择性减少 36.1%），丢弃 73 个
  低于阈值候选，保持 macro F1 0.7390，平均延迟下降 41.8%（P95 −30.1%，相对选择性再降 13.9%）。
- 所有延迟降幅均相对 **full LSF**，不是相对单检测器。相对 detector（8.65 ms），full/selective/interval
  的平均额外延迟分别为 +317.7% / +182.2% / +143.1%。
- 计时包含图像解码、YOLO 预处理/前向/NMS、解析与几何关联、裁剪、CLIP 预处理/H2D/前向/回传、
  探针/融合与后处理（`scripts/evaluate/benchmark_inference.py`）。

![精度与延迟对比](assets/figures/accuracy_latency.png)

### 跨域检测与关系识别

![跨域适配](assets/figures/cross_domain_adaptation.png)

| 设置（Vincent test） | mAP50 | `no_helmet` AP50 |
|---|---:|---:|
| 源模型零样本 | 0.778 | 0.301 |
| +10% 目标域，全量微调 | 0.786 | 0.528 |
| +10% 目标域，冻结前 10 层 | 0.808 | 0.634 |
| +25% 目标域，冻结前 10 层 | 0.800 | 0.556 |
| 全量目标域，全量微调 | 0.887 | 0.886 |
| 全量目标域，冻结前 10 层 | 0.879 | 0.856 |

关系评测（阈值 0.25）：Francesco test 直接检测 macro/micro/`not_wear_helmet` F1 = 0.736/0.802/0.615；
Vincent 全量微调直接检测 = 0.826/0.842/0.811。LSF test macro F1 0.7390（直接检测 0.7358），去重
clean test 0.7405（直接检测 0.7372）。在 Vincent test 上源域 LSF 的选择性/区间策略分别在 241/492、
163/492 次调用下保持 full LSF macro F1 0.7159；同调用预算随机验证在验证集明显更差、测试集略差
（见 `docs/experiments.md`）。

### 负结果/边界结果

- LSF 测试集精度增益小而统计不显著；仅类别纠错 test macro F1 0.7371、完整融合 0.7390，直接阈值
  0.20 为 0.7384。
- 跨域目标校准将 Vincent test macro F1 从 0.7156 提升到 0.7220，但 `not_wear_helmet` F1 未恢复。
- 低标注预算样本选择的高不确定性/关系异常/分歧前 10% 图像捕获 23.5%/13.3%/14.7% 源模型错误，但在
  10% 图像预算或等框成本预算下没有策略稳定超过随机抽样。
- 局部重检测、上下文细化、动态探针门控等探索见 `docs/research_notes.md`。

## 仓库结构

```text
src/hoi_compliance/       核心库（数据集、检测、关系、融合、评测、样本选择）
configs/                  数据集、检测、融合与评测配置示例
scripts/prepare/          数据转换、YOLO 导出、CLIP 特征、候选缓存、近重复清单、GT 导出
scripts/train/            YOLO 训练、LSF 拟合、关系探针训练
scripts/evaluate/         合规评测、延迟基准、关系探针、HICO-DET 适配器
scripts/analyze/          目标样本选择与 HICO-DET 汇总
examples/                 合成 CPU 示例（生成离线 HTML 报告）与格式示例
tests/                    单元与合成集成测试（32 项）
docs/                     安装、数据集、方法、实验、复现、局限、研究记录
results/                  清理后的机器可读结果摘要与结果表
paper/                    LaTeX 源码、图表与编译后的论文 PDF
assets/                   README/论文使用的生成图表
```

## 安装与数据准备

数据集、图片、标注与权重不随仓库分发，请从原始来源获取并遵循各自许可，来源与模式见
`docs/datasets.md`。典型命令：

```bash
# 1) 统一标注与关系对
python scripts/prepare/prepare_construction_data.py \
  --source francesco --raw-dir data/raw/construction/francesco \
  --output-dir data/processed/construction

# 2) YOLO 格式导出
python scripts/prepare/export_yolo_dataset.py \
  --processed-dir data/processed/construction/francesco \
  --variant five_class --out-dir data/processed/yolo/francesco_five_class

# 3) 近重复清单（分组交叉拟合必需）
python scripts/prepare/build_duplicate_pairs.py \
  --image-dirs data/raw/construction/francesco \
  --output data/audit/duplicate_pairs.json

# 4) 与评测图像顺序对齐的 GT JSON
python scripts/prepare/export_ground_truth.py \
  --processed-dir data/processed/construction/francesco --split test \
  --output data/processed/construction/francesco/gt_test.json

# 5) CLIP 裁剪特征
python scripts/prepare/extract_clip_features.py \
  --processed-dir data/processed/construction/francesco --splits train valid test \
  --output data/cache/francesco_clip_features.npz

# 6) 候选缓存（分批读取图像）
python scripts/prepare/build_candidate_cache.py \
  --processed-dir data/processed/construction/francesco --split train \
  --yolo-model results/detection_runs/francesco_five_class/weights/last.pt \
  --output data/cache/francesco_train_candidates.npz
python scripts/prepare/build_candidate_cache.py \
  --processed-dir data/processed/construction/francesco --split test \
  --yolo-model results/detection_runs/francesco_five_class/weights/last.pt \
  --output data/cache/francesco_test_candidates.npz

# 7) 交叉拟合 LSF 模型（--duplicate-pairs 必填）
python scripts/train/fit_fusion_model.py \
  --candidate-cache data/cache/francesco_train_candidates.npz \
  --gt-probe-cache data/cache/francesco_clip_features.npz \
  --duplicate-pairs data/audit/duplicate_pairs.json \
  --output results/fusion/francesco_lsf.json

# 8) 四种模式评测（detector / full-lsf / selective-lsf / interval-selective-lsf）
python scripts/evaluate/evaluate_compliance.py --mode interval-selective-lsf \
  --candidates data/cache/francesco_test_candidates.npz \
  --ground-truth data/processed/construction/francesco/gt_test.json \
  --fusion-model results/fusion/francesco_lsf.json
```

完整命令、输入格式与验证说明见 `docs/reproduction.md`。HICO-DET 的 UPT-R50/PViC-R50 适配器需要
本地克隆上游仓库与权重（见 `THIRD_PARTY_NOTICES.md`）。

## 论文与文档

- 论文：[paper/HOI-Compliance.pdf](paper/HOI-Compliance.pdf)，LaTeX 源码 `paper/main.tex`，
  参考文献 `paper/references.bib`。
- 文档：[安装](docs/installation.md)、[数据集](docs/datasets.md)、[方法](docs/methodology.md)、
  [实验](docs/experiments.md)、[复现](docs/reproduction.md)、[局限](docs/limitations.md)、
  [研究记录](docs/research_notes.md)。
- 机器可读结果：`results/benchmarks/`、`results/ablations/`、`results/efficiency/`、
  `results/tables/main_results.csv`。

## 局限

- 结果仅基于公开代理数据集，不能外推到真实施工现场部署或内部业务数据；关系标签由框标注与几何规则
  推导，并非人工逐对核实。
- LSF 精度提升幅度小且统计不显著；阈值 0.6 是探索性工作点且探索阶段查看过测试集，需要独立验证。
- 延迟基准仅覆盖单张 RTX 3090、fp32、batch=1、84 张图，未覆盖批量吞吐、其他硬件或推理后端；
  区间丢弃仅在固定评分规则与 0.25 阈值下成立。
- 跨域校准未恢复 `not_wear_helmet`；低标注预算选样未超过随机；开放词表实验只在裁剪区域上做分类。
- 完整局限见 `docs/limitations.md`。

## 引用

```bibtex
@techreport{zheng2026hoicompliance,
  title  = {When Is Visual Verification Worth Its Cost? An Empirical Study of PPE Compliance Recognition},
  author = {Zheng, Jianqiu},
  year   = {2026},
  note   = {Technical report / research preprint}
}
```

## 致谢与许可证

项目使用 HICO-DET、UPT、PViC、Pocket、DETR、CLIP、YOLO / Ultralytics 及公开 PPE 数据集等公开资源，
详见 `THIRD_PARTY_NOTICES.md` 与 `paper/references.bib`。本仓库原创代码采用 MIT License
（`LICENSE`）；第三方数据集、权重与外部库遵循其各自许可，未随仓库分发。
