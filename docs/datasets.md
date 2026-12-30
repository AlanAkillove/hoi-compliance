# Datasets and Benchmark Schema

This repository does not redistribute dataset images, annotations, or derived caches. Download each
dataset from its original public provider and verify its license before use or redistribution.

## Sources used in the study

| Name in results | Source (public) | Format | Notes |
|---|---|---|---|
| Francesco / construction-safety | ODinW-RF100 / Roboflow construction-safety-gsnvb; dataset mirror used locally: `https://huggingface.co/datasets/Francesco/construction-safety-gsnvb` | COCO JSON | 5 classes: person, helmet, no-helmet, vest, no-vest |
| Vincent / ppe-detection | Roboflow `ppe-detection`; dataset mirror used locally: `https://huggingface.co/datasets/VincentGOURBIN/ppe-detection` | YOLO images + TXT | Same 5-class schema after mapping |
| Hiennguyen / PPE | Roboflow `ppe-detection`; dataset mirror used locally: `https://huggingface.co/datasets/hiennguyen9874/ppe-detection` | Parquet / YOLO-style | 6 PPE equipment classes; used for crop-level open vocabulary only |

**Version/provenance note:** the original workspace did not record immutable Hugging Face commit
revisions or file checksums for these downloads, and the datasets are not redistributed here. Record
your own downloaded revision/hash when preparing data for reproducible comparisons; the split counts
below correspond to the local snapshots used for the reported experiments. Individual dataset cards
and licenses must be checked at the source.

Dataset licenses and exact terms should be checked at the original source; they are not bundled with
the repository's MIT license.

## Unified five-class PPE schema

```
0: person
1: helmet
2: no_helmet
3: vest
4: no_vest
```

The three-region detection variant merges head and torso state classes:

```
0: person
1: head      (helmet or no_helmet)
2: torso     (vest or no_vest)
```

### Important annotation semantics

`no_helmet` and `no_vest` annotate the uncovered head / torso region in the source data. They are
not the same as "a helmet/vest was not detected": occlusion, crop boundaries, or annotation omission
can leave a person without a head/torso box. Consequently, absence of a detection is **not** treated
as a violation, and relation labels are derived from existing region annotations plus a geometric
association rule rather than manual pair-level HOI annotation.

## Relation pairs

Four compliance relations are defined:

| Relation | Group | Derived from |
|---|---|---|
| `wear_helmet` | head | `helmet` box associated to `person` |
| `not_wear_helmet` | head | `no_helmet` box associated to `person` |
| `wear_vest` | torso | `vest` box associated to `person` |
| `not_wear_vest` | torso | `no_vest` box associated to `person` |

Association rule (`scripts/prepare/prepare_construction_data.py`, implemented in
`hoi_compliance.datasets.construction`):

1. For each equipment box and each person box, compute whether the equipment box center lies inside
   the person box, and compute the fraction of equipment-box area intersecting the person box.
2. Choose the person maximizing the pair `(center_inside, overlap_fraction)`.
3. Keep the association if `center_inside` is true or `overlap_fraction >= 0.3`; otherwise the
   equipment box is left unattached.

The rule is deterministic and simple; its audit statistics (center-inside rate, conflict groups) are
reported in `results/benchmarks/construction_dataset.json`.

## Observed split statistics

### Francesco (construction-safety-gsnvb)

| Split | Raw images | Images with relation pairs | Persons | Relation pairs | `wear_helmet` | `not_wear_helmet` | `wear_vest` | `not_wear_vest` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| train | 997 | 958 | 2,362 | 3,896 | 2,012 | 88 | 1,061 | 735 |
| valid | 119 | 115 | 241 | 457 | 217 | 11 | 141 | 88 |
| test | 90 | 84 | 214 | 370 | 173 | 24 | 120 | 53 |

### Vincent (ppe-detection)

| Split | Raw images | Images with relation pairs | Persons | Relation pairs | `wear_helmet` | `not_wear_helmet` | `wear_vest` | `not_wear_vest` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| train | 3,447 | 3,310 | 7,731 | 12,939 | 5,904 | 1,130 | 3,290 | 2,615 |
| valid | 164 | 160 | 388 | 644 | 296 | 57 | 159 | 132 |
| test | 101 | 97 | 233 | 381 | 182 | 35 | 86 | 78 |

### Hiennguyen (crop-level open vocabulary)

- 9,004 train images / 2,217 test images; six equipment classes: helmet, vest, goggles, mask, glove,
  shoes; no person boxes and no "not wearing" classes.
- Used only for crop-level open-vocabulary/ few-shot linear-probe classification; not an end-to-end
  open-vocabulary HOI detector.

## Duplicate-aware evaluation

Strong near-duplicate pairs were detected using perceptual hashing plus image correlation:

- Combined Francesco + Vincent: 279 strong near-duplicate pairs; excluded test images: Francesco 5/90,
  Vincent 18/101.
- Hiennguyen: 1 exact duplicate test image, 422 strong near-duplicate pairs, 309/2,217 (13.9%) test
  images flagged as near-duplicate contaminated.

Clean-test subsets remove the flagged test images before evaluation. Main conclusions are reported on
both original and clean test subsets where available. The exact lists/counts are summarized in
`results/benchmarks/construction_dataset.json`.

For clean-test construction, run `build_duplicate_pairs.py` over both train and test image
directories (`--image-dirs train_dir test_dir`); test images appearing in any pair with a train image
are the near-duplicate-contaminated test images that define the clean subset (exact counts are in
`results/benchmarks/construction_dataset.json`).

## Exporting data

```bash
# Strong near-duplicate pairs (for grouped cross-fitting)
python scripts/prepare/build_duplicate_pairs.py \
  --image-dirs data/raw/construction/francesco \
  --output data/audit/duplicate_pairs.json

# GT JSON aligned with evaluation image order
python scripts/prepare/export_ground_truth.py \
  --processed-dir data/processed/construction/francesco --split test \
  --output data/processed/construction/francesco/gt_test.json

# Convert raw annotations to canonical instances_*.json, pairs_*.jsonl, stats.json
python scripts/prepare/prepare_construction_data.py \
  --source francesco --raw-dir data/raw/construction/francesco \
  --output-dir data/processed/construction

# Export YOLO five-class or three-region format
python scripts/prepare/export_yolo_dataset.py \
  --processed-dir data/processed/construction/francesco \
  --variant five_class --out-dir data/processed/yolo/francesco_five_class

# Or for a YOLO source with explicit class order
python scripts/prepare/prepare_construction_data.py \
  --source vincent --raw-dir data/raw/construction/vincent_ppe \
  --output-dir data/processed/construction \
  --class-names helmet no_helmet no_vest person vest
```
