<div align="center">

<img src="assets/figures/hero_banner.png" alt="HOI-Compliance 项目视觉总览" width="100%"/>

<br/><br/>

[![论文 PDF](https://img.shields.io/badge/论文-PDF-2C5978?style=flat-square&logo=adobeacrobatreader&logoColor=white)](paper/HOI-Compliance.pdf)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-457B9D?style=flat-square&logo=python&logoColor=white)](pyproject.toml)
[![Core Tests](https://github.com/AlanAkillove/hoi-compliance/actions/workflows/tests.yml/badge.svg)](https://github.com/AlanAkillove/hoi-compliance/actions/workflows/tests.yml)
[![MIT License](https://img.shields.io/badge/许可证-MIT-6C7AC9?style=flat-square)](LICENSE)
[![English README](https://img.shields.io/badge/Language-English-E07A5F?style=flat-square)](README.md)

<p align="center">
  <a href="#研究问题与核心发现">核心发现</a> ·
  <a href="#系统架构与方法">系统架构</a> ·
  <a href="#从通用-hoi-到施工合规关系">HICO-DET 诊断</a> ·
  <a href="#主要实验结果">实验结果</a> ·
  <a href="#部署建议">部署建议</a> ·
  <a href="#快速开始纯-cpu无需数据与权重">快速开始</a> ·
  <a href="#文档与完整复现">文档与复现</a> ·
  <a href="README.md">English</a>
</p>

</div>

---

**HOI-Compliance** 是一个面向**通用人–物交互（HOI）检测**与**工业个人防护装备（PPE）合规关系识别**的可复现实证研究框架。项目从 HICO-DET `test2015` 上两类代表性两阶段 HOI 基线（`UPT-R50` 与 `PViC-R50`）的官方权重评测复现与分层瓶颈诊断出发，构建了经过近重复审计的四类施工合规关系基准，系统评估跨域检测适配策略，并定量回答：**在轻量级检测器之上引入冻结 CLIP 视觉验证，何时才值得其计算开销？**

> **开源范围说明：** 本仓库不分发原始数据集图片、预训练模型权重或第三方上游源码；数据准备脚本与评测适配器均对接用户本地获取的公开资源，同时内置纯 CPU 离线合成演示（`examples/demo.py`），可在无外部数据与权重条件下验证核心流水线逻辑（不执行真实模型推理与真实数据集性能评测）。

---

## 研究问题与核心发现

| 研究问题 | 核心定量发现 | 实践与研究启示 |
| :--- | :--- | :--- |
| **RQ1 · 跨域场景下的主要瓶颈**<br/>*跨场景误差由什么主导？* | 源域 YOLOv8n 迁移至目标域时整体 mAP50 稳定（`0.790 → 0.778`），但违规类 `no_helmet` AP50 骤降 **−52.1%**（`0.629 → 0.301`）；10% 目标数据冻结前 10 层微调可恢复至 `0.808` mAP50 / `0.634` `no_helmet` AP50。 | 优先投入目标域检测适配，而非堆砌复杂配对模块；上游装备框覆盖率决定端到端召回上限。 |
| **RQ2 · 冻结 CLIP 验证的边际收益**<br/>*CLIP 能否显著超越调优检测器？* | 5 折去重交叉拟合双探针 LSF 在验证集将 macro F1 提升 **`+3.59 pt`**（`0.8190 → 0.8549`），但在测试集仅提升 **`+0.33 pt`**（`0.7358 → 0.7390`，95% 置信区间跨零）。 | 冻结 CLIP 探针具备强裁剪语义（GT Oracle F1 `0.932`），但无条件后检验证相对检测器的测试集精度增益有限。 |
| **RQ3 · 成本感知的选择性视觉验证**<br/>*如何削减无效 CLIP 候选编码？* | Pre-CLIP 区间路由（`[0.25, 0.60)`）将测试集 CLIP 编码候选数从 **`474 → 129`（−72.8%）**，相对 Full LSF 将 RTX 3090 平均延迟降 **−41.8%**、P99 长尾延迟降 **−54.2%**，且未观察到 macro F1 下降（`0.7390`）。 | 当业务需要保留视觉验证时，下界剪枝（`c_det < 0.25`）结合经验高置信旁路（`≥ 0.60`）可消除绝大部分验证开销。 |

---

## 系统架构与方法

<p align="center">
  <img src="assets/figures/framework.png" alt="HOI-Compliance 端到端研究架构" width="100%"/>
</p>

1. **几何关联与四类合规关系模式：** 五类 YOLOv8n 检测器输出 `person` 框与装备状态框（`helmet`、`no_helmet`、`vest`、`no_vest`），按词典序规则 `(中心落入人体框, 装备重叠比)`（满足中心落入或重叠 `≥ 0.3`）确定性关联为头部（`wear_helmet` / `not_wear_helmet`）与躯干（`wear_vest` / `not_wear_vest`）四类合规关系。源数据中负类标注**可见的未遮盖区域**，缺少装备检测不会自动认定为违规。
2. **去重分组交叉拟合 LSF：** 针对每个状态组构建双 CLIP ViT-B/32 二分类线性探针（GT 裁剪探针 + 检测框裁剪探针），按图像及 `64-bit dHash` 近重复簇划分为 5 折交叉拟合，融合逻辑回归仅在折外（OOF）概率上训练，消除同折探针乐观偏差（检测框探针 `99.3% → 97.1%` OOF），模型序列化为 JSON（不使用 pickle）。
3. **基于评分上界的 Pre-CLIP 区间路由：** 路由决策发生在裁剪与 CLIP 编码**之前**。在固定评分规则 $s = c_{\mathrm{det}}\cdot\max(h_g, 1 - h_g) \le c_{\mathrm{det}}$ 与关系阈值 $\delta = 0.25$ 下，对 $c_{\mathrm{det}} < 0.25$ 的低置信剪枝**具有理论安全性**；`[0.25, 0.60)` 执行双探针视觉验证，而高置信旁路（$c_{\mathrm{det}} \ge 0.60$）属于**经验路由策略**，不具备普遍无损保证。

<p align="center">
  <img src="assets/figures/lsf_pipeline.png" alt="Learned State Fusion、5 折交叉拟合矩阵与区间路由评分上界" width="100%"/>
</p>

---

## 从通用 HOI 到施工合规关系

在切入施工合规任务前，项目在 **HICO-DET `test2015`**（9,546 张有效图、33,405 组 GT 关系对、600 类交互、11-point AP）上使用官方检查点复现了两类代表性两阶段 HOI 基线 **UPT-R50** 与 **PViC-R50** 的评测流程（评测复现，非从零训练），并围绕目标尺度、人员遮挡、密集人群、高置信误检类型与检测置信度先验开展了分层诊断：

<p align="center">
  <img src="assets/figures/hicodet_diagnostics.png" alt="HICO-DET 基准复现与复杂场景分层诊断" width="100%"/>
</p>

| 模型 | Full mAP (%) | Rare mAP (%) | Non-Rare mAP (%) | 原论文参考值 (Full / Rare / Non-Rare) | 高置信 FP：交互类别混淆占比 | AP < 0.1 类别数 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **UPT-R50**（官方权重评测） | 31.78 | 26.24 | 33.44 | 31.66 / 25.94 / 33.36 | 56.7% | 98 / 600 |
| **PViC-R50**（官方权重评测） | **34.84** | **32.63** | **35.50** | 34.69 / 32.14 / 35.45 | 54.1% | 85 / 600 |

- **小目标、遮挡与人群场景显著退化：** GT-pair Recall@0.5 从大目标（`0.343 / 0.384`）骤降至小目标（`0.043 / 0.047`，衰减近 9 倍，对应远景安全帽尺度）；人员遮挡（UPT `0.316 → 0.220`）与 3 人以上密集人群（mAP50 `0.385 → 0.293`）均带来明显性能下降。
- **强依赖检测置信度先验：** 去除 UPT 检测打分先验（`p = 0`）后 mAP 从 `31.78` 跌至 `6.78`，促使后续施工合规研究聚焦于轻量级跨域适配检测器与选择性视觉验证。

---

## 主要实验结果

### 1. 跨域微调对比与误差分解（Francesco → Vincent）

<p align="center">
  <img src="assets/figures/cross_domain_adaptation.png" alt="跨域检测偏移、微调策略对比与误差分解" width="100%"/>
</p>

| 跨域实验设置（Vincent 测试集，YOLOv8n `640×640`） | mAP50 | mAP50–95 | `no_helmet` AP50 | 去重 Clean mAP50 |
| :--- | :---: | :---: | :---: | :---: |
| Francesco 源域基线（同域参考） | 0.790 | 0.426 | 0.629 | 0.789 |
| Vincent 零样本直接推理 | 0.778 | 0.471 | **0.301** | 0.814 |
| +10% 目标域，COCO 初始化微调 | 0.722 | 0.345 | **0.650** | 0.751 |
| +10% 目标域，全量微调 | 0.786 | 0.393 | 0.528 | 0.821 |
| **+10% 目标域，冻结前 10 层微调** | **0.808** | 0.413 | 0.634 | **0.842** |
| +25% 目标域，冻结前 10 层微调 | 0.800 | 0.413 | 0.556 | 0.819 |
| 全量目标域，冻结前 10 层微调 | 0.879 | **0.494** | 0.856 | 0.878 |
| **全量目标域，全量微调** | **0.887** | 0.490 | **0.886** | **0.880** |

- **10% 标注预算权衡：** 冻结前 10 层微调取得 10% 预算下最高的整体 `mAP50`（`0.808`，Clean `0.842`）并显著恢复 `no_helmet`（`0.634`）；COCO 初始化的 10% 微调在 `no_helmet AP50` 上略高（`0.650`），但整体 `mAP50` 明显更低（`0.722`）。
- **误差分解与标注协议说明：** 在 Francesco 测试集上，装备框漏检（`6.8%`）与状态混淆（`3.2%`）高于配对错误（`0.8%`）。需注意 PPE 数据集中的关系真值由检测框经同一几何关联规则派生，缺乏独立的人工人–装备配对标注，因此较低的配对错误率受到评测协议耦合影响，不能直接证明真实施工拥挤场景的人员关联问题已解决。

### 2. 选择性验证阈值扫描与阈值选择来源

<p align="center">
  <img src="assets/figures/selective_threshold_sweep.png" alt="选择性验证阈值扫描曲线与随机控制组对比" width="100%"/>
</p>

| 工作点配置 | 阈值选择来源 | 验证集 Macro F1 | 测试集 Macro F1 | 测试集 CLIP 编码候选数占比 |
| :--- | :--- | :---: | :---: | :---: |
| 仅检测器（`δ = 0.25`） | 默认评估阈值 | 0.8190 | 0.7358 | 0.0% (0/474) |
| 仅检测器（`δ = 0.30`） | 验证集选择 | 0.8280 | 0.7202 | 0.0% (0/474) |
| 仅检测器（`δ = 0.20`） | 测试集扫描对照（非独立部署基线） | 0.8161 | 0.7384 | 0.0% (0/474) |
| 选择性验证（`c_det < 0.40`） | 验证集最小无损 τ | 0.8549 | 0.7299 | 24.5% (116/474) |
| 选择性验证（`c_det < 0.60`） | 探索性工作点（受测试集扫描影响） | 0.8549 | 0.7390 | 42.6% (202/474) |
| **区间验证（`[0.25, 0.60)`）** | **理论下界 + 探索性上限 τ** | **0.8549** | **0.7390** | **27.2% (129/474)** |

- **阈值敏感性：** 验证集上 `τ = 0.40`（`18.4%` 编码候选）即保持 `0.8549` macro F1，但测试集在 `0.40/0.50` 略有下降、至 `τ = 0.60` 恢复持平。由于 `τ = 0.60` 属于受测试集观察影响的探索性工作点，新场景部署需在独立验证集上重新校准。
- **跨域指标保持（Vincent 测试集）：** 源域全量 LSF、选择性（`c < 0.60`）与区间策略（`[0.25, 0.60)`）在测试集上保持相同的汇总指标（`0.7159` macro / `0.8076` micro / `0.3810` NWH F1），同时将 CLIP 编码候选数从 `492 → 241 (49.0%) → 163 (33.1%)`（下界剪枝 `78` 个）。

### 3. 单卡 RTX 3090 端到端延迟、显存与统计不确定性

评测条件：单张 NVIDIA RTX 3090、FP32、batch=1、84 张 Francesco 测试图、1 轮预热 + 8 轮重复（672 次逐图 CUDA 同步计时，覆盖图像解码至关系后处理全链路；单张图像内所有选中有效裁剪合并为一个 batch 送入 CLIP 编码）：

| 推理模式 | Macro F1 | 平均延迟 (ms) | 中位延迟 (ms) | P95 延迟 (ms) | P99 长尾 (ms) | FPS | 峰值显存 | CLIP 编码候选数 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 仅检测器（YOLOv8n） | 0.7358 | 8.65 | 8.59 | 9.24 | 10.38 | 115.6 | 33.7 MB | 0 / 474 (0.0%) |
| Full LSF（全量验证） | 0.7390 | 36.13 | 32.30 | 55.42 | 122.37 | 27.7 | 720.1 MB | 474 / 474 (100.0%) |
| Selective LSF（`c < 0.60`） | 0.7390 | 24.42 | 24.76 | 43.22 | 87.66 | 41.0 | 687.6 MB | 202 / 474 (42.6%) |
| **Interval LSF（`[0.25, 0.60)`）** | **0.7390** | **21.03** | **24.05** | **38.71** | **56.07** | **47.5** | **657.8 MB** | **129 / 474 (27.2%)** |

> 相对 **Full LSF**，区间策略实现平均延迟 **−41.8%**、P95 **−30.1%**、第 99 百分位（P99）长尾延迟 **−54.2%**、CLIP 编码候选数 **−72.8%**（`1.72×` 吞吐），且未观察到 macro F1 下降（逐候选审计确认在 `δ = 0.25` 以上的 393 个有效测试预测中 **0 类别差异**）。相对**仅检测器**（`8.65 ms`），三种验证模式的平均额外延迟开销分别为 `+317.7% / +182.2% / +143.1%`。补充 FP16 实测（[`docs/gpu_supplement_results.md`](docs/gpu_supplement_results.md)）表明，半精度可在保持相同精度的同时将峰值显存减半（Interval LSF `657.8 → 354.9 MB`），batch=1 延迟基本持平。

<p align="center">
  <img src="assets/figures/accuracy_latency.png" alt="配对 Bootstrap 置信区间与端到端延迟分布" width="100%"/>
</p>

### 4. 机制示意图与边界结果

<p align="center">
  <img src="assets/figures/qualitative_cases.png" alt="检测器、全量 LSF 与区间 LSF 的三类典型机制合成示意图" width="100%"/>
</p>

*上图为用于解释三类汇总机制的合成示意图（Illustrative Examples），并非真实数据集图片或模型原始预测输出。*

- **测试集精度不确定性：** 测试集配对 bootstrap 95% 置信区间全部跨零（macro F1 `+0.33 pt [-2.15, +2.66]`；micro F1 `+0.05 pt [-1.14, +1.17]`；`not_wear_helmet` F1 `+1.88 pt [-6.41, +9.89]`）。未做交叉拟合的朴素双探针融合测试集 macro F1 降至 `0.7318`（验证集 `0.8547`）。
- **跨域目标校准局限：** 10% 目标域校准将 Vincent 测试集 macro F1 从 `0.7156` 微升至 `0.7220 ± 0.0022`，但未能恢复 `not_wear_helmet` F1（`0.398` vs. 直接检测 `0.407`）。
- **低标注主动选样：** 无标注不确定性、关系异常与 YOLO–CLIP 分歧前 10% 图像能显著富集源模型错误（`23.5% / 13.3% / 14.7%`），但在 10% 图像预算与等框标注预算下均未稳定超过 5-seed 随机抽样。
- **扩展消融实验：** 冻结 UPT-R50 上下文细化、局部人体裁剪重检测/平铺推理、质量感知动态探针门控及早期协议记录均归档于 [`docs/research_notes.md`](docs/research_notes.md)。

---

## 部署建议

当前实验数据**并未证明** LSF 在所有业务条件下都具有优于单检测器的部署优势，应结合具体瓶颈选型：

| 业务场景 / 主要约束 | 建议配置 | 实验依据 |
| :--- | :--- | :--- |
| **延迟敏感 / 高帧率边缘推理** | **仅检测器**（`YOLOv8n`） | 延迟最低（平均 `8.65 ms`、P99 `10.38 ms`、`115.6 FPS`、`33.7 MB` 显存），测试集 macro F1 与 LSF 处于统计误差范围内。 |
| **跨场景 / 域偏移导致违规漏检** | **优先目标域检测微调**（`Frozen-10` 或全量微调） | 直接修复坍塌的 `no_helmet` AP50（10% 标注下 `0.301 → 0.634`，全量 `0.886`），后检 CLIP 无法替代上游适配。 |
| **需要保留额外视觉验证（边界复核 / 审计）** | **Interval LSF**（`[0.25, 0.60)`） | 保持 Full LSF 的 `0.7390` 测试集 macro F1，同时相对 Full LSF 降低平均延迟 **−41.8%**（`21.03 ms`）、P99 **−54.2%** 与编码候选数 **−72.8%**。 |
| **遮挡或远景导致装备框漏检** | **提升上游检测器召回与覆盖** | 后检验证无法找回未进入候选集的漏检框（`6.8%` 漏检构成召回天花板）。 |
| **验证上限评估与对照研究** | **Full LSF**（`36.13 ms`，`100%` 候选） | 作为视觉验证质量与路由收益的参考基线配置。 |

---

## 快速开始（纯 CPU，无需数据与权重）

在纯 CPU 环境下安装核心库、运行自动化单元测试，并生成离线合成 HTML 演示报告（无需外部数据集、预训练权重或 GPU）：

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e .
python -m unittest discover -s tests -v
python examples/demo.py
```

`examples/demo.py` 基于内存合成数据执行离线演示，在 `demo_output/` 下生成报告（`report.html`、`metrics.json`、`predictions.json`、`figures/{pipeline.svg, metrics.svg}`）。该演示用于验证核心软件流程与序列化逻辑，**不执行**真实模型推理或真实数据集性能评测。

如需安装视觉/分析可选依赖或从 `results/*.json` 一键重绘全套论文与 README 图表：

```bash
pip install -e ".[vision,analysis]"
python scripts/figures/generate_all.py   # [纯 CPU] 可复现生成全套矢量 PDF 与高清 PNG
```

> **已测试环境：** 核心 CPU 套件兼容 Python 3.10–3.12；GPU 实验环境为 Python 3.10、PyTorch 2.6.0+cu124、torchvision 0.21.0、`ultralytics` 8.4.264、`transformers` 4.57.1。Ultralytics 为 AGPL-3.0 协议可选外部依赖，不随本仓库分发（见 [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)）。

---

## 文档与完整复现

| 资源链接 | 内容简介 |
| :--- | :--- |
| **[论文 PDF](paper/HOI-Compliance.pdf)**（[LaTeX 源码](paper/main.tex)） | 19 页完整学术论文：含 HICO-DET 诊断、跨域分析、阈值对照与附录 |
| **[方法论文档](docs/methodology.md)** | 几何配对规则、13 维 LSF 特征、5 折交叉拟合与区间上界推导 |
| **[实验记录](docs/experiments.md)** 与 **[结果汇总](results/)** | 全部基准与消融实验的机器可读 JSON/CSV 结果 |
| **[GPU 补充实验结果](docs/gpu_supplement_results.md)** | 逐候选等价审计、FP32 vs. FP16 延迟与显存、跨域阈值扫描及匿名真实案例几何图 |
| **[数据集说明](docs/datasets.md)** 与 **[复现指南](docs/reproduction.md)** | 公开数据模式、近重复审计协议与完整 CLI 命令 |
| **[局限性](docs/limitations.md)** 与 **[研究笔记](docs/research_notes.md)** | 研究边界说明与扩展消融记录 |

<details>
<summary><strong>展开查看：完整数据准备、模型训练与评测命令</strong></summary>

公开数据集需从原始来源自行获取并遵循各自协议（详见 [`docs/datasets.md`](docs/datasets.md)）。标注 `[GPU / Vision]` 的步骤需要 `pip install -e ".[vision,analysis]"`、本地数据集及预训练权重。

```bash
# 1) [CPU + 本地原始数据] 统一标注格式与派生四类合规关系对
python scripts/prepare/prepare_construction_data.py \
  --source francesco --raw-dir data/raw/construction/francesco \
  --output-dir data/processed/construction

# 2) [CPU + 处理后数据] 导出五类 YOLO 训练格式
python scripts/prepare/export_yolo_dataset.py \
  --processed-dir data/processed/construction/francesco \
  --variant five_class --out-dir data/processed/yolo/francesco_five_class

# 3) [CPU + 本地原始数据] 生成近重复图像对清单（5 折去重交叉拟合必需）
python scripts/prepare/build_duplicate_pairs.py \
  --image-dirs data/raw/construction/francesco \
  --output data/audit/duplicate_pairs.json

# 4) [GPU / Vision] 训练五类 YOLOv8n 检测器（产出 weights/last.pt）
python scripts/train/train_yolo.py \
  --data data/processed/yolo/francesco_five_class/data.yaml \
  --output-dir results/detection_runs --name francesco_five_class \
  --epochs 40 --imgsz 640 --batch 16 --seed 0 --eval-split test

# 5) [CPU + 处理后数据] 导出与评测顺序对齐的 GT JSON
python scripts/prepare/export_ground_truth.py \
  --processed-dir data/processed/construction/francesco --split test \
  --output data/processed/construction/francesco/gt_test.json

# 6) [GPU / Vision] 提取冻结 CLIP ViT-B/32 装备裁剪特征
python scripts/prepare/extract_clip_features.py \
  --processed-dir data/processed/construction/francesco --splits train valid test \
  --output data/cache/francesco_clip_features.npz

# 7) [GPU / Vision] 分块构建检测候选缓存（train / valid / test）
for SPLIT in train valid test; do
  python scripts/prepare/build_candidate_cache.py \
    --processed-dir data/processed/construction/francesco --split "$SPLIT" \
    --yolo-model results/detection_runs/francesco_five_class/weights/last.pt \
    --output "data/cache/francesco_${SPLIT}_candidates.npz"
done

# 8) [CPU + 缓存] 拟合 5 折交叉拟合 LSF 融合模型（JSON 格式）
python scripts/train/fit_fusion_model.py \
  --candidate-cache data/cache/francesco_train_candidates.npz \
  --gt-probe-cache data/cache/francesco_clip_features.npz \
  --duplicate-pairs data/audit/duplicate_pairs.json \
  --output results/fusion/francesco_lsf.json

# 9) [CPU + 缓存] 评测并可选导出逐图预测结果（--prediction-output）
python scripts/evaluate/evaluate_compliance.py --mode interval-selective-lsf \
  --candidates data/cache/francesco_test_candidates.npz \
  --ground-truth data/processed/construction/francesco/gt_test.json \
  --fusion-model results/fusion/francesco_lsf.json \
  --prediction-output results/eval/interval_predictions.json
```

RTX 3090 端到端延迟评测（`scripts/evaluate/benchmark_inference.py`）、目标域冻结微调（`--freeze 10`）以及 HICO-DET `UPT-R50` / `PViC-R50` 官方权重评测适配器（`scripts/evaluate/evaluate_upt.py`、`evaluate_pvic.py`）详见 [`docs/reproduction.md`](docs/reproduction.md)。

</details>

<details>
<summary><strong>展开查看：仓库目录结构</strong></summary>

```text
src/hoi_compliance/       核心算法库（数据集模式、检测封装、CLIP 探针、LSF 融合、评测、主动选样）
configs/                  数据集、YOLOv8n 检测、LSF 融合与评测配置示例
scripts/prepare/          数据清洗转换、YOLO 导出、近重复审计、CLIP 特征与候选缓存构建
scripts/train/            YOLOv8n 训练、5 折交叉拟合 LSF、线性关系探针训练
scripts/evaluate/         合规关系评测、RTX 3090 延迟基准测试、HICO-DET 适配器
scripts/analyze/          低标注目标选样与 HICO-DET 分层诊断汇总
scripts/figures/          可复现学术绘图脚本（一键生成全套 7 张论文矢量 PDF 与 README 高清 PNG）
examples/                 纯 CPU 合成演示（自动输出离线 HTML 报告）
tests/                    纯 CPU 单元测试、边界条件测试与合成集成测试
docs/                     安装、数据集、方法论、实验记录、复现步骤、局限性与研究笔记
results/                  机器可读 JSON / CSV 实验结果
paper/                    LaTeX 源码、矢量图表、参考文献与编译后的 19 页论文 PDF
assets/                   定制科研插画素材与文档配图
```

</details>

---

## 局限性说明

- 施工合规实验均基于公开代理数据集及几何派生关系标签，标签生成与推理配对共享同一几何规则，不代表真实施工现场或人工逐对核实原生 HOI 标注的表现。
- LSF 在测试集上的精度提升幅度较小且置信区间跨零；上界 `τ = 0.60` 属于受测试集扫描影响的探索性工作点，需在独立场景数据上重新验证。
- 端到端延迟基准覆盖单卡 RTX 3090 batch=1 推理（84 张图；主基准为 FP32，补充 FP16 实测可将峰值显存减半且 batch=1 延迟基本持平），未涵盖 TensorRT/ONNX 或多图批处理吞吐；低于 `0.25` 的理论安全剪枝依赖固定评分规则 `s ≤ c_det` 与 `0.25` 阈值，而高置信旁路（`≥ 0.60`）为经验策略。
- 完整讨论详见 [`docs/limitations.md`](docs/limitations.md)。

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

本项目构建于 HICO-DET、UPT、PViC、Pocket、DETR、CLIP、YOLOv8 / Ultralytics 及公开 PPE 数据集等开源生态之上，详见 [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) 与 [`paper/references.bib`](paper/references.bib)。仓库原创代码采用 **MIT License**（[`LICENSE`](LICENSE)）；第三方数据集、预训练权重及外部库均遵循各自原始许可，未随本仓库分发。
