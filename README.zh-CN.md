<div align="center">

<img src="assets/figures/hero_banner.png" alt="HOI-Compliance 项目视觉总览" width="100%"/>

<br/><br/>

[![论文 PDF](https://img.shields.io/badge/论文-PDF-2C5978?style=flat-square&logo=adobeacrobatreader&logoColor=white)](paper/HOI-Compliance.pdf)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-457B9D?style=flat-square&logo=python&logoColor=white)](pyproject.toml)
[![单元测试](https://img.shields.io/badge/自动化测试-35%20项通过-2A9D8F?style=flat-square&logo=pytest&logoColor=white)](tests/)
[![MIT License](https://img.shields.io/badge/许可证-MIT-6C7AC9?style=flat-square)](LICENSE)
[![English README](https://img.shields.io/badge/Language-English-E07A5F?style=flat-square)](README.md)

<p align="center">
  <a href="#研究问题与核心发现">核心发现</a> ·
  <a href="#系统架构与方法">系统架构</a> ·
  <a href="#从通用-hoi-到施工合规关系">HICO-DET 诊断</a> ·
  <a href="#主要实验结果">实验结果</a> ·
  <a href="#快速开始纯-cpu无需数据与权重">快速开始</a> ·
  <a href="#文档与完整复现">文档与复现</a> ·
  <a href="README.md">English</a>
</p>

</div>

---

**HOI-Compliance** 是一个面向**人–物交互（HOI）理解**与**施工场景个人防护装备（PPE）合规关系识别**的可复现实证研究框架。项目从通用 HOI 基准（HICO-DET 上 `UPT-R50` 与 `PViC-R50`）的复现与分层瓶颈诊断出发，构建了经过近重复审计的四类施工合规关系基准，系统评估了跨域微调策略在复杂场景下的有效性与优劣势，并定量回答：**在轻量级检测器之上引入冻结视觉–语言（CLIP）验证，何时才真正值得其计算成本？**

> **开源范围说明：** 本仓库为纯研究型开源框架，不分发原始数据集图片、预训练模型权重或第三方上游源码；数据准备脚本与模型适配器均对接用户本地获取的公开资源，同时内置纯 CPU 离线合成演示（`examples/demo.py`），数秒内即可验证完整代码链路并生成可视化报告。

---

## 研究问题与核心发现

围绕工业施工场景人物关系检测的实际落地约束，本研究展开三项系统性实证分析：

| 研究问题 | 核心定量发现 | 工程与科研结论 |
| :--- | :--- | :--- |
| **RQ1 · 跨域场景下的核心瓶颈**<br/>*定位/覆盖、状态混淆还是配对错误主导误差？* | 源域 YOLOv8n 迁移至目标域（Vincent）时，整体 mAP50 仅微降（`0.790 → 0.778`），但违规类 **`no_helmet` AP50 骤降 −52.1%（`0.629 → 0.301`）**。仅用 **10% 目标域数据冻结前 10 层微调**即可将 `no_helmet` AP50 恢复至 **`0.634`**（mAP50 `0.808`），优于 10% 全量微调（`0.528`）甚至 25% 冻结微调（`0.556`）。误差分解表明装备框漏检/定位偏差（`6.8%`）与状态混淆（`3.2%`）远大于配对错误（`0.8%`）。 | 优先投入目标域检测适配（浅层冻结策略在低标注下优势显著），而非堆砌复杂配对模块；上游候选覆盖决定了端到端召回上限。 |
| **RQ2 · 冻结视觉–语言验证的边际增益**<br/>*CLIP 裁剪探针能否显著超越调优检测器？* | 冻结 CLIP ViT-B/32 探针在 GT 裁剪上可达 **`0.932` Oracle macro F1**。采用 5 折近重复分组交叉拟合的双探针 **Learned State Fusion（LSF）**在验证集将关系 macro F1 提升 **`+3.59 pt`**（`0.8190 → 0.8549`），但测试集仅提升 **`+0.33 pt`**（`0.7358 → 0.7390`，配对 bootstrap 95% CI `[−2.15, +2.66] pt`，跨越零点），与测试集直接阈值调优（0.20 时 `0.7384`）接近。 | 通用冻结 VLM 探针在裁剪区域语义很强，但无条件全量后检验证相对检测器的端到端精度增益有限，必须正视其成本边界。 |
| **RQ3 · 成本感知的选择性视觉验证**<br/>*如何在不掉点前提下大幅压缩推理开销？* | 基于融合置信度严格满足数学上界 $s = c_{\mathrm{det}}\cdot\max(h_g, 1 - h_g) \le c_{\mathrm{det}}$，$c_{\mathrm{det}} < 0.25$ 的候选**在数学上绝不可能**通过 `0.25` 关系阈值。**区间验证策略**（`<0.25` 无损丢弃、`[0.25, 0.60)` 调用 CLIP、`≥0.60` 直接放行）将测试集 CLIP 调用从 **`474 → 129`（−72.8%）**，保持完全一致的 `0.7390` macro F1，RTX 3090 端到端平均延迟降 **−41.8%**（`36.13 → 21.03 ms`），P99 长尾延迟降 **−54.2%**（`122.4 → 56.1 ms`）。 | 当业务需要保留视觉验证以应对边界样本或审计时，前置区间路由能以极低延迟和长尾代价无损复现全量验证效果。 |

---

## 系统架构与方法

<p align="center">
  <img src="assets/figures/framework.png" alt="HOI-Compliance 端到端研究架构" width="100%"/>
</p>

1. **几何关联与四类合规关系建模：** 五类 YOLOv8n 检测器输出人体框与装备状态框（`helmet`、`no_helmet`、`vest`、`no_vest`），按词典序规则 `(中心落入人体框, 装备重叠比)`（满足中心落入或重叠 `≥ 0.3`）确定性关联为头部（`wear_helmet` / `not_wear_helmet`）与躯干（`wear_vest` / `not_wear_vest`）四类合规关系。源数据中负类标注**可见的未遮盖头部/上身区域**，未检测到装备不等同于违规。
2. **去重分组交叉拟合 LSF：** 针对每个状态组构建双 CLIP ViT-B/32 二分类线性探针（GT 裁剪探针 + 检测框裁剪探针），按图像及 `64-bit dHash` 近重复簇划分为 5 折交叉拟合，融合逻辑回归仅在折外（OOF）概率上训练，彻底消除同折探针乐观偏差（检测框探针 `99.3% → 97.1%` OOF），模型全量序列化为 JSON（不使用 pickle）。
3. **基于数学上界的 Pre-CLIP 区间路由：** 在图像裁剪和 CLIP 编码**之前**完成三路分流——`< 0.25` 依据 $s \le c_{\mathrm{det}}$ 无损剪枝、`[0.25, 0.60)` 执行双探针融合、`≥ 0.60` 直接保留高置信检测结果。

<p align="center">
  <img src="assets/figures/lsf_pipeline.png" alt="Learned State Fusion、5 折交叉拟合矩阵与区间路由数学证明" width="100%"/>
</p>

---

## 从通用 HOI 到施工合规关系

在切入施工合规任务前，项目在 **HICO-DET `test2015`**（9,546 张有效图、33,405 组 GT 关系对、600 类交互、11-point AP）上精确复现了两类主流两阶段 HOI 检测模型 **UPT-R50** 与 **PViC-R50**，并针对**小目标、人员遮挡、密集人群、高置信误检类型与检测置信度先验**开展分层诊断：

<p align="center">
  <img src="assets/figures/hicodet_diagnostics.png" alt="HICO-DET 复现与复杂场景分层瓶颈诊断" width="100%"/>
</p>

| 模型 | Full mAP (%) | Rare mAP (%) | Non-Rare mAP (%) | 原论文参考值 (Full / Rare / Non-Rare) | 高置信 FP：交互类别混淆占比 | AP < 0.1 类别数 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **UPT-R50**（本项目复现） | 31.78 | 26.24 | 33.44 | 31.66 / 25.94 / 33.36 | 56.7% | 98 / 600 |
| **PViC-R50**（本项目复现） | **34.84** | **32.63** | **35.50** | 34.69 / 32.14 / 35.45 | 54.1% | 85 / 600 |

- **小目标、遮挡与人群场景显著退化：** GT-pair Recall@0.5 从大目标（`0.343 / 0.384`）骤降至小目标（`0.043 / 0.047`，衰减近 9 倍，恰对应远景安全帽尺度）；人员遮挡（UPT `0.316 → 0.220`）与 3 人以上密集人群（mAP50 `0.385 → 0.293`）均造成大幅性能滑坡。
- **强依赖检测置信度先验：** 去除 UPT 检测打分先验（`p = 0`）后 mAP 从 `31.78` 跌至 `6.78`，印证了上游领域适配检测质量对下游人–物关系识别的决定性作用。

---

## 主要实验结果

### 1. 跨域微调对比与 RQ1 误差/Oracle 上界分析（Francesco → Vincent）

<p align="center">
  <img src="assets/figures/cross_domain_adaptation.png" alt="跨域检测偏移、微调策略对比与误差分解" width="100%"/>
</p>

| 跨域实验设置（Vincent 测试集，YOLOv8n `640×640`） | mAP50 | mAP50–95 | `no_helmet` AP50 | 去重 Clean mAP50 |
| :--- | :---: | :---: | :---: | :---: |
| Francesco 源域基线（同域参考） | 0.790 | 0.426 | 0.629 | 0.789 |
| Vincent 零样本直接推理 | 0.778 | 0.471 | **0.301** | 0.814 |
| +10% 目标域，COCO 初始化微调 | 0.722 | 0.345 | 0.650 | 0.751 |
| +10% 目标域，全量微调 | 0.786 | 0.393 | 0.528 | 0.821 |
| **+10% 目标域，冻结前 10 层微调** | **0.808** | 0.413 | **0.634** | **0.842** |
| +25% 目标域，冻结前 10 层微调 | 0.800 | 0.413 | 0.556 | 0.819 |
| 全量目标域，冻结前 10 层微调 | 0.879 | **0.494** | 0.856 | 0.878 |
| **全量目标域，全量微调** | **0.887** | 0.490 | **0.886** | **0.880** |

### 2. 选择性验证阈值扫描与 20-Seed 随机验证控制组

<p align="center">
  <img src="assets/figures/selective_threshold_sweep.png" alt="选择性验证阈值扫描曲线与随机控制组对比" width="100%"/>
</p>

- **阈值敏感性：** 验证集上 `τ = 0.40`（`18.4%` 调用）即已保持 `0.8549` macro F1，但测试集在 `0.40/0.50` 略有下降、到 `τ = 0.60` 恢复持平，因此新场景部署时建议在本地验证帧上校准上限阈值。
- **跨域一致性验证（Vincent 测试集）：** 源域全量 LSF、选择性（`c < 0.60`）与区间策略（`[0.25, 0.60)`）输出完全一致（`0.7159` macro / `0.8076` micro / `0.3810` NWH F1），CLIP 调用量从 `492 → 241 (49.0%) → 163 (33.1%)`（剪枝 `78` 个）。

### 3. 单卡 RTX 3090 端到端延迟、显存与统计显著性

评测条件：单张 NVIDIA RTX 3090、FP32、batch=1、84 张 Francesco 测试图、1 轮预热 + 8 轮重复（672 次逐图 CUDA 同步计时，覆盖图像解码至关系后处理全链路）：

| 推理模式 | Macro F1 | 平均延迟 (ms) | 中位延迟 (ms) | P95 延迟 (ms) | P99 延迟 (ms) | FPS | 峰值显存 | CLIP 调用数 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 仅检测器（YOLOv8n） | 0.7358 | 8.65 | 8.59 | 9.24 | 10.38 | 115.6 | 33.7 MB | 0 / 474 (0.0%) |
| Full LSF（全量验证） | 0.7390 | 36.13 | 32.30 | 55.42 | 122.37 | 27.7 | 720.1 MB | 474 / 474 (100.0%) |
| Selective LSF（`c < 0.60`） | 0.7390 | 24.42 | 24.76 | 43.22 | 87.66 | 41.0 | 687.6 MB | 202 / 474 (42.6%) |
| **Interval LSF（`[0.25, 0.60)`）** | **0.7390** | **21.03** | **24.05** | **38.71** | **56.07** | **47.5** | **657.8 MB** | **129 / 474 (27.2%)** |

> 相对 **Full LSF**，区间策略实现平均延迟 **−41.8%**、P95 **−30.1%**、P99 长尾 **−54.2%**、CLIP 调用 **−72.8%**（`1.72×` 吞吐）。相对**单检测器**（`8.65 ms`），三种验证模式的平均额外开销分别为 `+317.7% / +182.2% / +143.1%`。

<p align="center">
  <img src="assets/figures/accuracy_latency.png" alt="配对 Bootstrap 置信区间与端到端延迟分布" width="100%"/>
</p>

### 4. 典型机制行为与边界分析

<p align="center">
  <img src="assets/figures/qualitative_cases.png" alt="检测器、全量 LSF 与区间 LSF 的三类典型行为机制示意" width="100%"/>
</p>

- **LSF 精度增益边界：** 测试集配对 bootstrap 95% CI 全部跨零（macro F1 `+0.33 pt [-2.15, +2.66]`；micro F1 `+0.05 pt [-1.14, +1.17]`；`not_wear_helmet` F1 `+1.88 pt [-6.41, +9.89]`）。
- **跨域目标校准局限：** 10% 目标域校准将 Vincent 测试集 macro F1 从 `0.7156` 微升至 `0.7220 ± 0.0022`，但未能恢复 `not_wear_helmet` F1（`0.398` vs. 直接检测 `0.407`）。
- **低标注主动选样：** 无标注不确定性、关系异常与 YOLO–CLIP 分歧前 10% 图像能显著富集源模型错误（`23.5% / 13.3% / 14.7%`），但在 10% 图像预算与等框标注预算下均未稳定超过 5-seed 随机抽样。
- **扩展消融实验：** 冻结 UPT-R50 上下文细化、局部人体裁剪重检测/平铺推理及质量感知动态探针门控均记录于 [`docs/research_notes.md`](docs/research_notes.md)。

---

## 快速开始（纯 CPU，无需数据与权重）

10 秒内在纯 CPU 环境跑通核心库、全部 35 项测试并生成离线 HTML 可视化演示报告：

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e .
python -m unittest discover -s tests -v
python examples/demo.py
```

`examples/demo.py` 基于内存合成数据运行，会在 `demo_output/` 下生成离线报告（`report.html`、`metrics.json`、`predictions.json`、`figures/{pipeline.svg, metrics.svg}`）。

如需运行 YOLO/CLIP 训练评测脚本或一键重绘全套论文与 README 图表：

```bash
pip install -e ".[vision,analysis]"
python scripts/figures/generate_all.py   # 基于 results/*.json 可复现生成全套矢量 PDF 与高清 PNG
```

> **已测试环境：** Python 3.10、PyTorch 2.6.0+cu124、torchvision 0.21.0、`ultralytics` 8.4.264、`transformers` 4.57.1。Ultralytics 为 AGPL-3.0 协议可选外部依赖，不随本仓库分发（见 [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)）。

---

## 文档与完整复现

| 资源链接 | 内容简介 |
| :--- | :--- |
| **[论文 PDF](paper/HOI-Compliance.pdf)**（[LaTeX 源码](paper/main.tex)） | 17 页完整学术论文：含 HICO-DET 诊断、跨域分析、消融实验与附录 |
| **[方法论文档](docs/methodology.md)** | 几何配对规则、13 维 LSF 特征、5 折交叉拟合与区间上界推导 |
| **[实验记录](docs/experiments.md)** 与 **[结果汇总](results/)** | 全部基准与消融实验的机器可读 JSON/CSV 结果 |
| **[数据集说明](docs/datasets.md)** 与 **[复现指南](docs/reproduction.md)** | 公开数据模式、近重复审计协议与完整 CLI 命令 |
| **[局限性](docs/limitations.md)** 与 **[研究笔记](docs/research_notes.md)** | 研究边界说明与扩展消融记录 |

<details>
<summary><strong>展开查看：完整数据准备、模型训练与评测命令</strong></summary>

公开数据集需从原始来源自行获取并遵循各自协议（详见 [`docs/datasets.md`](docs/datasets.md)）。

```bash
# 1) 统一标注格式与派生四类合规关系对
python scripts/prepare/prepare_construction_data.py \
  --source francesco --raw-dir data/raw/construction/francesco \
  --output-dir data/processed/construction

# 2) 导出五类 YOLO 训练格式
python scripts/prepare/export_yolo_dataset.py \
  --processed-dir data/processed/construction/francesco \
  --variant five_class --out-dir data/processed/yolo/francesco_five_class

# 3) 生成近重复图像对清单（5 折去重交叉拟合必需）
python scripts/prepare/build_duplicate_pairs.py \
  --image-dirs data/raw/construction/francesco \
  --output data/audit/duplicate_pairs.json

# 4) 导出与评测顺序对齐的 GT JSON
python scripts/prepare/export_ground_truth.py \
  --processed-dir data/processed/construction/francesco --split test \
  --output data/processed/construction/francesco/gt_test.json

# 5) 提取冻结 CLIP ViT-B/32 装备裁剪特征
python scripts/prepare/extract_clip_features.py \
  --processed-dir data/processed/construction/francesco --splits train valid test \
  --output data/cache/francesco_clip_features.npz

# 6) 分块构建检测候选缓存（训练集与测试集）
python scripts/prepare/build_candidate_cache.py \
  --processed-dir data/processed/construction/francesco --split train \
  --yolo-model results/detection_runs/francesco_five_class/weights/last.pt \
  --output data/cache/francesco_train_candidates.npz
python scripts/prepare/build_candidate_cache.py \
  --processed-dir data/processed/construction/francesco --split test \
  --yolo-model results/detection_runs/francesco_five_class/weights/last.pt \
  --output data/cache/francesco_test_candidates.npz

# 7) 拟合 5 折交叉拟合 LSF 融合模型（JSON 格式）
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

HICO-DET 的 `UPT-R50` / `PViC-R50` 适配器（`scripts/evaluate/evaluate_upt.py`、`evaluate_pvic.py`）需配合本地上游代码仓与官方权重使用，详见 [`docs/reproduction.md`](docs/reproduction.md)。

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
tests/                    单元与合成集成测试（35 项自动化测试）
docs/                     安装、数据集、方法论、实验记录、复现步骤、局限性与研究笔记
results/                  机器可读 JSON / CSV 实验结果
paper/                    LaTeX 源码、矢量图表、参考文献与编译后的 17 页论文 PDF
assets/                   定制科研插画素材与文档配图
```

</details>

---

## 局限性说明

- 施工合规实验均基于公开代理数据集及几何派生关系标签，不代表真实施工现场或人工逐对核实原生 HOI 标注的表现。
- LSF 在测试集上的精度提升幅度较小且置信区间跨零；上界 `τ = 0.60` 属于探索性工作点，需在独立场景数据上重新验证。
- 端到端延迟基准仅覆盖单卡 RTX 3090、FP32、batch=1（84 张图），未涵盖 FP16 / TensorRT 或多路批处理吞吐；低于 `0.25` 的无损剪枝依赖固定评分规则 `s ≤ c_det` 与 `0.25` 阈值。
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
