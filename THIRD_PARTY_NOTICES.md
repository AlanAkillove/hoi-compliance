# Third-Party Notices

This repository contains original code written for the HOI-Compliance project. It does **not** redistribute
third-party source code, datasets, images, model checkpoints, CLIP weights, or prediction caches. The
following external projects and resources are used as runtime dependencies, upstream evaluation code, or
data sources; users must obtain them separately and comply with their original terms.

## Upstream HOI code used through repository adapters

| Project | Repository | Verified commit | License (upstream) | Use in this project |
|---|---|---|---|---|
| UPT | https://github.com/fredzzhang/upt | `192743045e4c5f6827299fdc15809f5b97ac1b8e` | BSD-3-Clause | HICO-DET UPT-R50 evaluation entry (`scripts/evaluate/evaluate_hicodet.py --model upt`) |
| PViC | https://github.com/fredzzhang/pvic | `35dd43aaf23247e631f9300b46df3bb7d163dc02` | BSD-3-Clause | HICO-DET PViC-R50 evaluation entry (`scripts/evaluate/evaluate_hicodet.py --model pvic`) |
| Pocket | https://github.com/fredzzhang/pocket | `bff287098bb73427fd8d5525b2ac9867fb56629d` | BSD-3-Clause | Association/AP utilities required by upstream repositories |

The upstream BSD-3-Clause license texts remain with the respective repositories. This repository only
provides adapters and diagnostics; it does not copy the upstream source trees.

## Runtime libraries

| Package / model | License / terms | Notes |
|---|---|---|
| PyTorch, torchvision | BSD-3-Clause | Optional vision dependency; install separately |
| Ultralytics (YOLOv8) | AGPL-3.0 (see upstream package) | Not vendored. Optional runtime dependency for training/inference scripts; users are responsible for compliance with its license in their use context |
| Hugging Face Transformers | Apache-2.0 | Optional dependency used to load CLIP |
| OpenAI CLIP ViT-B/32 | MIT (model card / repository terms; verify at source) | Weights are not distributed; downloaded separately by the user |
| NumPy, SciPy, scikit-learn, pandas, Pillow, PyYAML, Matplotlib | BSD / PSF / MIT-style licenses | Installed separately from PyPI |

## Public datasets (not redistributed)

This repository does not contain dataset images, annotations, or derived per-sample caches. Preparation
scripts expect users to download the following public resources from their original providers under the
providers' terms:

- **HICO-DET**: https://hico-det.umiacs.umd.edu/ (annotations and images subject to the dataset's terms;
  COCO images retain their original licensing).
- **Construction Safety (ODinW-RF100 / Roboflow)** — source `francesco`, local Hugging Face mirror
  `https://huggingface.co/datasets/Francesco/construction-safety-gsnvb`.
- **PPE Detection (Roboflow)** — source `vincent`, local Hugging Face mirror
  `https://huggingface.co/datasets/VincentGOURBIN/ppe-detection`.
- **PPE Detection (Roboflow)** — source `hiennguyen`, local Hugging Face mirror
  `https://huggingface.co/datasets/hiennguyen9874/ppe-detection`; used only for crop-level
  open-vocabulary experiments.

Immutable dataset commit revisions and checksums were not recorded in the original workspace;
users should record their own downloaded revisions and verify dataset licenses at the source.

The exact dataset versions and observed split statistics are documented in `docs/datasets.md`. Dataset
licenses should be checked at the source before any redistribution or commercial use.

## Citation of upstream work

If you use the upstream HICO-DET reproduction adapters, please cite the original UPT, PViC, DETR, and
Pocket papers/repositories as listed in `paper/references.bib` and the upstream README files.
