#!/usr/bin/env bash
# Supplementary GPU/server experiment runner for HOI-Compliance.
#
# Runs non-destructive supplementary analyses into runs/gpu_supplements/
# without modifying any frozen files under results/.
#
# Stages:
#   1. Export per-candidate predictions (.npz) across all 4 inference modes
#   2. Mine 6 real-case regimes + candidate-level equivalence + anonymized geometry figure
#   3. Run independent threshold calibration sweep (selective & interval LSF)
#   4. Run end-to-end FP32 vs FP16 latency benchmark on GPU (optional; toggle RUN_LATENCY=1)
#
# Override any path via environment variables before running, e.g.:
#   YOLO_MODEL=/path/to/last.pt LSF_MODEL=/path/to/francesco_lsf.json \
#     bash scripts/experiments/run_gpu_supplements.sh

set -euo pipefail

PYTHON="${PYTHON:-python3}"
OUT_DIR="${OUT_DIR:-runs/gpu_supplements}"
DEVICE="${DEVICE:-0}"

# Core Francesco paths (override if your server layout differs)
FRANCESCO_DIR="${FRANCESCO_DIR:-data/processed/construction/francesco}"
CANDIDATES_TEST="${CANDIDATES_TEST:-data/cache/francesco_test_candidates.npz}"
GT_TEST="${GT_TEST:-${FRANCESCO_DIR}/gt_test.json}"
LSF_MODEL="${LSF_MODEL:-results/fusion/francesco_lsf.json}"
YOLO_MODEL="${YOLO_MODEL:-results/detection_runs/francesco_five_class/weights/last.pt}"

# Optional cross-domain Vincent paths
CANDIDATES_VINCENT="${CANDIDATES_VINCENT:-data/cache/vincent_test_candidates.npz}"
GT_VINCENT="${GT_VINCENT:-data/processed/construction/vincent/gt_test.json}"

# Toggles
RUN_LATENCY="${RUN_LATENCY:-1}"
RUN_FP16="${RUN_FP16:-1}"
REPEATS="${REPEATS:-8}"
WARMUP="${WARMUP:-1}"

echo "=== HOI-Compliance GPU Supplementary Runner ==="
echo "Output directory: ${OUT_DIR}"
mkdir -p "${OUT_DIR}/predictions" "${OUT_DIR}/cases" "${OUT_DIR}/sweeps" "${OUT_DIR}/latency"

check_file() {
  if [[ ! -f "$1" ]]; then
    echo "[MISSING] Required file not found: $1" >&2
    return 1
  fi
}

echo "--- Pre-flight checks ---"
MISSING=0
check_file "${CANDIDATES_TEST}" || MISSING=1
check_file "${GT_TEST}" || MISSING=1
check_file "${LSF_MODEL}" || MISSING=1
if [[ "${MISSING}" -ne 0 ]]; then
  echo "" >&2
  echo "Please set CANDIDATES_TEST, GT_TEST, and LSF_MODEL (see docs/gpu_supplements.md)." >&2
  exit 1
fi

echo "--- Stage 1: Export per-candidate predictions (4 modes) ---"
for MODE in detector full-lsf selective-lsf interval-selective-lsf; do
  EXTRA=()
  if [[ "${MODE}" != "detector" ]]; then
    EXTRA=(--fusion-model "${LSF_MODEL}")
  fi
  "${PYTHON}" scripts/evaluate/evaluate_compliance.py \
    --mode "${MODE}" \
    --candidates "${CANDIDATES_TEST}" \
    --ground-truth "${GT_TEST}" \
    "${EXTRA[@]}" \
    --output "${OUT_DIR}/predictions/${MODE}_metrics.json" \
    --prediction-output "${OUT_DIR}/predictions/${MODE}.npz"
done

echo "--- Stage 2: Mine real cases & candidate-level equivalence ---"
"${PYTHON}" scripts/analyze/mine_real_cases.py \
  --candidates "${CANDIDATES_TEST}" \
  --ground-truth "${GT_TEST}" \
  --pred-detector "${OUT_DIR}/predictions/detector.npz" \
  --pred-full-lsf "${OUT_DIR}/predictions/full-lsf.npz" \
  --pred-selective-lsf "${OUT_DIR}/predictions/selective-lsf.npz" \
  --pred-interval-lsf "${OUT_DIR}/predictions/interval-selective-lsf.npz" \
  --threshold 0.25 --tau 0.60 --split test \
  --output-dir "${OUT_DIR}/cases"

echo "--- Stage 3: Independent threshold calibration sweep ---"
"${PYTHON}" scripts/analyze/sweep_thresholds.py \
  --candidates "${CANDIDATES_TEST}" \
  --ground-truth "${GT_TEST}" \
  --fusion-model "${LSF_MODEL}" \
  --threshold 0.25 --taus 0.30 0.40 0.50 0.60 0.70 0.80 \
  --output "${OUT_DIR}/sweeps/francesco_test_sweep.json"

if [[ -f "${CANDIDATES_VINCENT}" && -f "${GT_VINCENT}" ]]; then
  echo "--- Stage 3b: Cross-domain Vincent threshold sweep ---"
  "${PYTHON}" scripts/analyze/sweep_thresholds.py \
    --candidates "${CANDIDATES_VINCENT}" \
    --ground-truth "${GT_VINCENT}" \
    --fusion-model "${LSF_MODEL}" \
    --threshold 0.25 --taus 0.30 0.40 0.50 0.60 0.70 0.80 \
    --output "${OUT_DIR}/sweeps/vincent_test_sweep.json"
else
  echo "[SKIP] Vincent cross-domain sweep (set CANDIDATES_VINCENT and GT_VINCENT to enable)."
fi

if [[ "${RUN_LATENCY}" == "1" ]]; then
  if [[ -f "${YOLO_MODEL}" && -d "${FRANCESCO_DIR}" ]]; then
    echo "--- Stage 4a: GPU end-to-end latency benchmark (FP32) ---"
    "${PYTHON}" scripts/evaluate/benchmark_inference.py \
      --processed-dir "${FRANCESCO_DIR}" --split test \
      --yolo-model "${YOLO_MODEL}" --fusion-model "${LSF_MODEL}" \
      --repeats "${REPEATS}" --warmup "${WARMUP}" \
      --tau 0.6 --interval-lower 0.25 --imgsz 640 --conf-min 0.05 \
      --relation-threshold 0.25 --device "${DEVICE}" \
      --output "${OUT_DIR}/latency/francesco_fp32.json"

    if [[ "${RUN_FP16}" == "1" ]]; then
      echo "--- Stage 4b: GPU end-to-end latency benchmark (FP16) ---"
      "${PYTHON}" scripts/evaluate/benchmark_inference.py \
        --processed-dir "${FRANCESCO_DIR}" --split test \
        --yolo-model "${YOLO_MODEL}" --fusion-model "${LSF_MODEL}" \
        --repeats "${REPEATS}" --warmup "${WARMUP}" \
        --tau 0.6 --interval-lower 0.25 --imgsz 640 --conf-min 0.05 \
        --relation-threshold 0.25 --device "${DEVICE}" --half \
        --output "${OUT_DIR}/latency/francesco_fp16.json"
    fi
  else
    echo "[SKIP] Latency benchmark (missing YOLO_MODEL=${YOLO_MODEL} or FRANCESCO_DIR=${FRANCESCO_DIR})."
  fi
fi

echo "=== Done! Inspect outputs under ${OUT_DIR}/ ==="
