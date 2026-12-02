#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PYTHON:-python}"
MODEL="${1:-}"

case "${MODEL}" in
  qwen3vl_8b) LAYERS="$(seq -s, 18 35)"; BAND="18-35"; MODES=(same_image_human blank_image shuffled_image) ;;
  internvl3_8b) LAYERS="$(seq -s, 14 27)"; BAND="14-27"; MODES=(blank_image shuffled_image) ;;
  *) echo "model: qwen3vl_8b | internvl3_8b" >&2; exit 2 ;;
esac

CONFIG_ROOT="$("${PYTHON}" "${ROOT}/release_tools/configure.py" \
  --root "${ROOT}" --model "${MODEL}" --dataset sugarcrepe --tag paper)"
MODEL_ROOT="${ROOT}/outputs/paper/sugarcrepe/models/${MODEL}"
BEHAVIOR="${MODEL_ROOT}/e1_behavior_baseline/${MODEL}/behavior_normalized.jsonl"
REAL="${MODEL_ROOT}/preserve_anchor_tophalf_${BAND//-/_}/preserve_anchor_layer_mean_item_scores.csv"
EXT_ROOT="${ROOT}/outputs/paper/extensions/sugarcrepe/${MODEL}"
LOG_ROOT="${ROOT}/logs/paper/extensions/sugarcrepe/${MODEL}"
MANIFEST="${ROOT}/data/s3e/aaai_public/frozen_by_dataset/sugarcrepe/s3e_aaai_sugarcrepe_seed42.jsonl"
BLANK="${ROOT}/data/derived_controls/neutral_gray_336.png"

for path in "${BEHAVIOR}" "${REAL}"; do
  [[ -s "${path}" ]] || { echo "missing prerequisite: ${path}" >&2; exit 1; }
done
mkdir -p "${LOG_ROOT}" "${ROOT}/data/derived_controls"
cd "${ROOT}"

for CONTROL in "${MODES[@]}"; do
  SUBSET="${ROOT}/data/derived_controls/${MODEL}_${CONTROL}.jsonl"
  AUDIT="${ROOT}/data/derived_controls/${MODEL}_${CONTROL}.audit.json"
  builder=(
    "${PYTHON}" release_tools/build_aaai_extension_subset.py
    --input "${MANIFEST}" --behavior-path "${BEHAVIOR}"
    --output "${SUBSET}" --audit-output "${AUDIT}"
    --mode "${CONTROL}" --seed 42
  )
  [[ "${CONTROL}" == "blank_image" ]] && builder+=(--blank-image-path "${BLANK}" --blank-size 336)
  "${builder[@]}"

  "${PYTHON}" release_tools/generate_aaai_extension_config.py \
    --repo-root "${ROOT}" --bundle-root "${ROOT}" \
    --mode "${CONTROL}" --subset-path "${SUBSET}" \
    --model-alias "${MODEL}" --fixed-layer-band "${BAND}" \
    --base-config "${CONFIG_ROOT}/e4.yaml" \
    --output-root "${EXT_ROOT}/${CONTROL}/e4_layer_direction_structure"

  "${PYTHON}" -u scripts/run_s3e_e4_layer_direction_structure.py \
    --config "${ROOT}/configs/aaai_extensions/sugarcrepe/${MODEL}/${CONTROL}/e4.yaml" \
    --model-alias "${MODEL}" --debug-max-samples 1000 \
    --layers "${LAYERS}" --skip-directional --skip-random-negative \
    --overwrite 2>&1 | tee "${LOG_ROOT}/${CONTROL}.log"

  "${PYTHON}" release_tools/compute_public_preserve_anchor_delta_lex.py \
    --model-dir "${EXT_ROOT}/${CONTROL}/e4_layer_direction_structure" \
    --output-dir "${EXT_ROOT}/${CONTROL}/preserve_anchor_tophalf_${BAND//-/_}" \
    --layers "${BAND}" --behavior-groups strict_correct \
    --bootstrap-iterations 5000 --seed 42
done

audit=(
  "${PYTHON}" release_tools/audit_aaai_extension_results.py
  --real "${REAL}"
  --blank "${EXT_ROOT}/blank_image/preserve_anchor_tophalf_${BAND//-/_}/preserve_anchor_layer_mean_item_scores.csv"
  --shuffled "${EXT_ROOT}/shuffled_image/preserve_anchor_tophalf_${BAND//-/_}/preserve_anchor_layer_mean_item_scores.csv"
  --output-dir "${EXT_ROOT}/matched_audit"
  --bootstrap-iterations 5000 --seed 42
)
if [[ "${MODEL}" == "qwen3vl_8b" ]]; then
  audit+=(--same-image-human "${EXT_ROOT}/same_image_human/preserve_anchor_tophalf_${BAND//-/_}/preserve_anchor_layer_mean_item_scores.csv")
fi
"${audit[@]}"

aligned_metadata="${MODEL_ROOT}/e4_layer_direction_structure/decision_state_metadata.jsonl"
blank_metadata="${EXT_ROOT}/blank_image/e4_layer_direction_structure/decision_state_metadata.jsonl"
shuffled_metadata="${EXT_ROOT}/shuffled_image/e4_layer_direction_structure/decision_state_metadata.jsonl"
blank_scores="${EXT_ROOT}/blank_image/preserve_anchor_tophalf_${BAND//-/_}/preserve_anchor_layer_mean_item_scores.csv"
shuffled_scores="${EXT_ROOT}/shuffled_image/preserve_anchor_tophalf_${BAND//-/_}/preserve_anchor_layer_mean_item_scores.csv"
for path in \
  "${aligned_metadata}" "${blank_metadata}" "${shuffled_metadata}" \
  "${REAL}" "${blank_scores}" "${shuffled_scores}"; do
  [[ -s "${path}" ]] || { echo "missing matched-behavior input: ${path}" >&2; exit 1; }
done

"${PYTHON}" release_tools/audit_image_control_matched_behavior.py \
  --aligned-metadata "${aligned_metadata}" \
  --blank-metadata "${blank_metadata}" \
  --shuffled-metadata "${shuffled_metadata}" \
  --aligned-scores "${REAL}" \
  --blank-scores "${blank_scores}" \
  --shuffled-scores "${shuffled_scores}" \
  --output-dir "${EXT_ROOT}/matched_behavior_audit" \
  --bootstrap-iterations 5000 --seed 42
