# Installation

## Supported environment

- Operating system: Linux (primary), macOS or Windows for the CPU-only core and synthetic demo.
- Python: 3.10 or newer.
- Verified experiment environment: Python 3.10, PyTorch 2.6.0+cu124, torchvision 0.21.0,
  ultralytics 8.4.264, transformers 4.57.1, numpy 2.2.6, scikit-learn 1.5.1, Pillow 11.3.0.

## CPU-only core

The core package, synthetic demo, and unit tests require only NumPy, scikit-learn, Pillow, and
PyYAML:

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e .
```

Verify the installation and core functionality:

```bash
python -m unittest discover -s tests -v
python examples/demo.py
```

No dataset, model weight, or GPU is required for these two commands. The demo is synthetic/mock
and does not represent real model predictions; it writes an offline HTML report to `demo_output/`
(`report.html`, `predictions.json`, `metrics.json`, and SVG figures).

## Optional vision and training dependencies

YOLO/CLIP scripts import their heavy dependencies lazily. Install the extras when running those
scripts:

```bash
pip install -e ".[vision,analysis]"
```

This installs PyTorch/torchvision, Ultralytics, Hugging Face Transformers, pandas, matplotlib, and
scipy. On a CUDA machine, install a PyTorch build matching the local CUDA driver first; the reported
experiments used CUDA 12.4 on an NVIDIA RTX 3090 (24 GB).

### Important dependency license note

- **Ultralytics** is an optional runtime dependency distributed under AGPL-3.0. It is not vendored
  in this repository. Review its license before using it in your own setting.
- **Transformers** and **PyTorch** are installed separately from their official distributions.
- CLIP model weights (`openai/clip-vit-base-patch32`) are downloaded separately from Hugging Face;
  they are not redistributed here.

## GPU vs CPU functionality

| Functionality | CPU | GPU |
|---|---|---|
| Core metrics, geometric association, LSF fitting/inference on cached features | Yes | Yes |
| Synthetic demo and unit tests | Yes | Yes |
| CLIP feature extraction / YOLO inference | Technically possible, slow | Recommended |
| HICO-DET UPT/PViC evaluation | Very slow | Required in practice |

## Third-party HICO-DET repositories

The HICO-DET evaluation adapters require local clones of upstream repositories and checkpoints:

- UPT: https://github.com/fredzzhang/upt (verified commit `192743045e4c5f6827299fdc15809f5b97ac1b8e`)
- PViC: https://github.com/fredzzhang/pvic (verified commit `35dd43aaf23247e631f9300b46df3bb7d163dc02`)
- Pocket: https://github.com/fredzzhang/pocket (verified commit `bff287098bb73427fd8d5525b2ac9867fb56629d`)

These repositories are not included. Follow their installation instructions and pass local paths via
`--upstream-repo`, `--pocket-repo`, and `--checkpoint` (see `docs/reproduction.md`).

## Common issues

- **`ModuleNotFoundError: torch / ultralytics / transformers`**: install the optional vision stack or
  only use the CPU core/demo.
- **CLIP download blocked**: download the model separately and cache it locally; pass
  `--clip-model` with a local model path and omit `--allow-download` to force local-only loading.
- **Ultralytics dataset path errors**: regenerate the YOLO data YAML with
  `scripts/prepare/export_yolo_dataset.py`; it writes a local absolute dataset `path`.
- **Large downloads**: datasets, weights, and per-sample prediction caches are intentionally not
  included; see `docs/datasets.md` and `docs/reproduction.md`.
