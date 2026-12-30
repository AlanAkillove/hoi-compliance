# Results Directory

This directory contains cleaned, machine-readable summaries of the verified experiments. Raw
per-sample prediction caches, dataset images, and model checkpoints are not included.

## Files

| File | Contents |
|---|---|
| `benchmarks/hicodet_reproduction.json` | UPT-R50 / PViC-R50 HICO-DET mAP, high-confidence error breakdown, class AP statistics, stratified diagnostics, score-prior audit |
| `benchmarks/construction_dataset.json` | Dataset split/pair statistics, relation definitions, duplicate-audit counts |
| `benchmarks/construction_detection.json` | YOLOv8n detection results on original and clean subsets, cross-domain fine-tuning variants, approximate clean bootstrap |
| `benchmarks/compliance_relations.json` | End-to-end relation evaluation, CLIP crop probes and few-shot cross-domain transfer, open-vocabulary crop classification, Oracle analysis |
| `ablations/learned_state_fusion.json` | LSF main results, probe optimism diagnostic, feature/mechanism ablations, selective threshold sweep, bootstrap CIs, target calibration |
| `ablations/target_sample_selection.json` | Low-label target selection setup, error-enrichment diagnostics, 10% image-budget and equal-box-budget results |
| `efficiency/selective_inference.json` | End-to-end latency, FPS, memory, CLIP call counts, and accuracy for detector / full LSF / selective LSF |
| `tables/main_results.csv` | Flat table of key metrics for plotting/quick lookup |

## Verification

All public numbers were extracted from original experiment JSON outputs and cross-checked. The
internal `result_provenance.csv` (not part of the public repository) maps each public value to its
source file and key. Running the public LSF implementation on the original candidate caches
reproduces the reported probe accuracies and relation metrics exactly (see `docs/reproduction.md`).
