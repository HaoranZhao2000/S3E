#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PYTHON:-python}"
MODEL="${1:-}"
DATASET="${2:-}"
MODE="${3:-smoke}"

case "${MODEL}" in
  qwen3vl_4b|qwen3vl_8b|gemma3_4b|internvl3_8b) ;;
  *) echo "model: qwen3vl_4b | qwen3vl_8b | gemma3_4b | internvl3_8b" >&2; exit 2 ;;
esac
case "${DATASET}" in sugarcrepe|winoground) ;; *) echo "dataset: sugarcrepe | winoground" >&2; exit 2 ;; esac
case "${MODE}" in preflight|smoke|structure|heldout|readout|all) ;; *) echo "mode: preflight | smoke | structure | heldout | readout | all" >&2; exit 2 ;; esac

if [[ "${MODE}" == "smoke" ]]; then
  TAG="smoke"
else
  TAG="paper"
fi

case "${MODEL}" in
  qwen3vl_4b|qwen3vl_8b) LAYERS="$(seq -s, 18 35)"; EXPORT_LAYERS="18-35" ;;
  gemma3_4b) LAYERS="$(seq -s, 17 33)"; EXPORT_LAYERS="17-33" ;;
  internvl3_8b) LAYERS="$(seq -s, 14 27)"; EXPORT_LAYERS="14-27" ;;
esac

CONFIG_ROOT="$("${PYTHON}" "${ROOT}/release_tools/configure.py" \
  --root "${ROOT}" --model "${MODEL}" --dataset "${DATASET}" --tag "${TAG}")"
OUTPUT_ROOT="${ROOT}/outputs/${TAG}/${DATASET}/models/${MODEL}"
LOG_ROOT="${ROOT}/logs/${TAG}/${DATASET}/${MODEL}"
mkdir -p "${LOG_ROOT}" "${ROOT}/cache/huggingface" "${ROOT}/cache/tmp"

export PYTHONNOUSERSITE=1
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export TRANSFORMERS_VERBOSITY=error
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HOME="${HF_HOME:-${HOME}/.cache/huggingface}"
export HUGGINGFACE_HUB_CACHE="${HUGGINGFACE_HUB_CACHE:-${ROOT}/cache/huggingface/hub}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-${ROOT}/cache/huggingface/datasets}"
export TMPDIR="${TMPDIR:-${ROOT}/cache/tmp}"

cd "${ROOT}"
"${PYTHON}" release_tools/preflight.py --root "${ROOT}" --dataset "${DATASET}" --gpu

run_logged() {
  local name="$1"
  shift
  "$@" 2>&1 | tee "${LOG_ROOT}/${name}.log"
}

run_e1() {
  local -a debug=()
  [[ "${MODE}" == "smoke" ]] && debug=(--debug-max-samples 4)
  run_logged e1 "${PYTHON}" -u scripts/run_s3e_e1_behavior_baseline.py \
    --config "${CONFIG_ROOT}/e1.yaml" --model-alias "${MODEL}" \
    "${debug[@]}" --overwrite
}

run_e4() {
  local -a debug=()
  [[ "${MODE}" == "smoke" ]] && debug=(--debug-max-samples 4)
  run_logged e4 "${PYTHON}" -u scripts/run_s3e_e4_layer_direction_structure.py \
    --config "${CONFIG_ROOT}/e4.yaml" --model-alias "${MODEL}" \
    --layers "${LAYERS}" --skip-directional --skip-random-negative \
    "${debug[@]}" --overwrite
  run_logged fixed_band "${PYTHON}" release_tools/compute_public_preserve_anchor_delta_lex.py \
    --model-dir "${OUTPUT_ROOT}/e4_layer_direction_structure" \
    --output-dir "${OUTPUT_ROOT}/preserve_anchor_tophalf_${EXPORT_LAYERS//-/_}" \
    --layers "${EXPORT_LAYERS}" --behavior-groups strict_correct \
    --bootstrap-iterations 5000 --seed 42
}

run_e5() {
  [[ "${DATASET}" == "sugarcrepe" ]] || { echo "heldout mode is SugarCrepe-only" >&2; exit 2; }
  [[ "${MODEL}" == "qwen3vl_8b" || "${MODEL}" == "internvl3_8b" ]] || {
    echo "heldout mode is available for qwen3vl_8b and internvl3_8b" >&2
    exit 2
  }
  local -a debug=()
  [[ "${MODE}" == "smoke" ]] && debug=(--debug-max-samples 8)
  run_logged e5_paired_residual "${PYTHON}" -u scripts/run_s3e_e5_order_direction_audit.py \
    --config "${CONFIG_ROOT}/e5_heldout.yaml" \
    --direction-estimator paired_residual_mean_aware \
    --split-unit image_id --energy-matched-controls \
    --include-groups strict_correct \
    --direction-types stress_pc1,preserve_pc1,lexical_pc1,random \
    --n-random-directions 3 --alpha-values 0.0,0.5,1.0 \
    --conditions structured_stress_original,structured_stress_swapped \
    --batch-size 1 "${debug[@]}" --overwrite

  local paired="${OUTPUT_ROOT}/e5_heldout_order_direction_audit/${MODEL}/paired_residual_mean_aware_image_id_energy_matched"
  run_logged e5_full_audit "${PYTHON}" scripts/audit_paired_residual_e5_full.py \
    --input "${paired}/intervention_raw.jsonl" \
    --output-dir "${paired}/full_audit" \
    --bootstrap-iterations 5000 --seed 42
}

run_readout() {
  [[ "${DATASET}" == "sugarcrepe" ]] || { echo "readout mode is SugarCrepe-only" >&2; exit 2; }
  [[ "${MODEL}" == "qwen3vl_8b" || "${MODEL}" == "internvl3_8b" ]] || {
    echo "readout mode is available for qwen3vl_8b and internvl3_8b" >&2
    exit 2
  }
  local paired="${OUTPUT_ROOT}/e5_heldout_order_direction_audit/${MODEL}/paired_residual_mean_aware_image_id_energy_matched"
  local decision="${paired}/heldout_strict_decision.json"
  local e4="${OUTPUT_ROOT}/e4_layer_direction_structure"
  local scores="${OUTPUT_ROOT}/preserve_anchor_tophalf_${EXPORT_LAYERS//-/_}/preserve_anchor_layer_mean_item_scores.csv"
  for path in "${decision}" "${e4}/decision_state_metadata.jsonl" "${e4}/decision_state_vectors.npy" "${scores}"; do
    [[ -s "${path}" ]] || { echo "missing prerequisite: ${path}" >&2; exit 1; }
  done
  local layer
  layer="$("${PYTHON}" -c 'import json,sys; print(json.load(open(sys.argv[1]))["selected_layer"])' "${decision}")"
  local axes="${paired}/local_readout_axes"
  local orth="${paired}/local_readout_orthogonal"

  run_logged text_control_label_margin "${PYTHON}" scripts/audit_text_control_label_margin.py \
    --metadata "${e4}/decision_state_metadata.jsonl" \
    --item-scores "${scores}" \
    --output-dir "${OUTPUT_ROOT}/review_p0_text_control_label_margin" \
    --bootstrap-iterations 5000 --seed 42
  run_logged local_readout_axes "${PYTHON}" scripts/compute_e5_local_readout_axes.py \
    --config "${CONFIG_ROOT}/e5_heldout.yaml" --target-layer "${layer}" \
    --output-dir "${axes}" --max-discovery-items 512 --progress-every 25
  run_logged local_readout_orthogonal "${PYTHON}" -u scripts/run_s3e_e5_local_readout_orthogonal_audit.py \
    --config "${CONFIG_ROOT}/e5_heldout.yaml" --axes "${axes}/local_readout_axes.npz" \
    --target-layer "${layer}" --output-dir "${orth}" \
    --evaluation-items 500 --random-directions 3 \
    --bootstrap-iterations 5000 --batch-size 1
  run_logged review_followup_robustness "${PYTHON}" scripts/audit_review_followup_robustness.py \
    --structural-csv "${scores}" \
    --e4-metadata "${e4}/decision_state_metadata.jsonl" \
    --e4-vectors "${e4}/decision_state_vectors.npy" \
    --intervention-jsonl "${paired}/intervention_raw.jsonl" \
    --target-layer "${layer}" \
    --output-dir "${OUTPUT_ROOT}/review_followup_robustness" \
    --bootstrap-iterations 5000 --seed 42
}

case "${MODE}" in
  preflight) ;;
  smoke) run_e1; run_e4 ;;
  structure) run_e1; run_e4 ;;
  heldout) run_e5 ;;
  readout) run_readout ;;
  all) run_e1; run_e4; run_e5; run_readout ;;
esac
