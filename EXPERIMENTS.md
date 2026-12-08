# Paper results and follow-up experiments

The reference tables contain measurements from the completed runs. Run the following command from the repository root to recompute the five headline structural means against the recorded layer-band summaries, the three new checkpoints' estimates and bootstrap intervals from item scores, the slot and margin correlations, the measured runtime means, and the sixteen-axis averages for each split.

```bash
python release_tools/verify_archived_results.py
```

The [validation guide](VALIDATION.md) lists the CPU checks and their scope. See [package contents](CONTENTS.md) for the directory layout.

## Paper and technical appendix

| Paper result | Implementation | Reference measurements |
| --- | --- | --- |
| Fig. 1, Fig. 2 and Table 1. Forced choice in both orders and control construction | [Prompt configuration](configs/aaai_public/sugarcrepe/e4.yaml) | [Skier example](expected_results/paper/prompt_example.json), [stop-sign prompt triplet](expected_results/followup/prompt_triplet.json) |
| Tables 2–3 and Fig. 3. Semantic subgroups, strict-correct counts, fixed-band means, layer and order intervals | [Paired score exporter](release_tools/compute_public_preserve_anchor_delta_lex.py), [order and size analysis](release_tools/audit_preserve_anchor_order_and_scaling.py) | [Five model–dataset cells and semantic subgroups](expected_results/paper/structural), [order and matched-size results](expected_results/paper/order_scaling) |
| Fig. 4. Same-image human caption, aligned vs. blank or shuffled images | [Control pipeline](release_tools/run_controls.sh) | [Pairwise matched contrasts and counts](expected_results/paper/image_control_matched_behavior), [human-positive results](expected_results/paper/human_positive) |
| Fig. 5. Image-disjoint paired residual, matched removal energy and local answer-readout projection | [Held-out and readout pipeline](release_tools/run_pipeline.sh) | [Paired estimates, control contrasts and gradient-axis alignment](expected_results/paper/heldout) |
| Technical appendix. Layer signs, within-model effect size, semantic subgroups | [Layerwise figure](release_tools/make_supplement_layerwise_figure.py), [calibration](release_tools/export_effect_size_calibration.py) | [Layer summaries](expected_results/paper/structural), [calibration intervals](expected_results/paper/effect_size_calibration) |
| Technical appendix. One-step logit correctness, all-six slot agreement, margin-gap quartiles and image clustering | [Slot and margin analysis](scripts/audit_text_control_label_margin.py), [robustness analysis](scripts/audit_review_followup_robustness.py) | [Per-model cohorts, correlations, quartiles and direction overlaps](expected_results/paper/sensitivity) |
| Technical appendix. Calibration, matched images, intervention safety and readout controls | [Paired-residual analysis](scripts/audit_paired_residual_e5_full.py), [readout-orthogonal analysis](scripts/run_s3e_e5_local_readout_orthogonal_audit.py) | [Held-out results](expected_results/paper/heldout), [matched image results](expected_results/paper/image_control_matched_behavior) |
| Additional PC1 removal and same-item activation patching | [Held-out PC1 intervention](scripts/run_s3e_e5_heldout_direction_intervention.py), [same-item patching](scripts/run_s3e_same_item_activation_patching.py) | [PC1 results including the failed strict decision on Winoground](expected_results/paper/intervention), [patching contrasts](expected_results/paper/patching) |

Use the [main reproduction guide](REPRODUCING.md) for image preparation and the primary GPU runs. To render Fig. 5 or the layerwise appendix figure from the archived tables:

```bash
mkdir -p outputs/figures
python release_tools/make_readout_orthogonal_figure.py --data-root expected_results/paper/heldout --output outputs/figures/readout.pdf
python release_tools/make_supplement_layerwise_figure.py
```

For the auxiliary runs, first run the corresponding model's `structure` stage. The Qwen patching reference has 16 prompt rows per condition (eight items in two orders), while the InternVL reference has 1,000. The Winoground PC1 run used a source-item split and a 300-item evaluation cap.

```bash
python scripts/run_s3e_same_item_activation_patching.py --config configs/patching/qwen3vl_8b.yaml --target-layer 32 --debug-max-samples 8
python scripts/run_s3e_same_item_activation_patching.py --config configs/patching/internvl3_8b.yaml --target-layer 27
python scripts/run_s3e_e5_heldout_direction_intervention.py --config configs/patching/winoground_heldout.yaml
```

## Follow-up results

| Experiment | Implementation | Reference measurements |
| --- | --- | --- |
| Cross-dataset replication, one-step logit sensitivity, correctness groups; E6–E8 confidence-only and stress-augmented prediction, conditional option preference and signed correct-answer margin | [Item scores](experiments/behavior/item_scores.py), [prediction and margin analysis](experiments/behavior/margins_and_prediction.py), [image cohorts](experiments/behavior/image_cohort.py) | [Winoground and SugarCrepe tables, including all 7,511 SugarCrepe items for each primary follow-up model](expected_results/followup/behavior) |
| All-direction projection and five intervention doses | [Projected interventions](experiments/projected_controls/run.py), [paired cluster summaries](experiments/projected_controls/summarize.py) | [Dose means, increments and stress-minus-control intervals](expected_results/followup/projected_controls) |
| E11–E12. Five fresh shuffles for Qwen and InternVL; Gemma-3 image controls and unprojected intervention | [Condition construction](experiments/image_controls/prepare.py), [evaluation](experiments/image_controls/run_pipeline.py), [seed and image inference](experiments/image_controls/summarize_images.py) | [Per-seed counts, paired scores and matched effects](expected_results/followup/image_controls) |
| E13. Discovery-only layer reselection on seeds 43, 44, 45; 16 random directions per split | [Layer selection](experiments/splits/prepare.py), [split interventions](experiments/splits/run.py), [additional random directions](experiments/random16/run.py), [joint bootstrap](experiments/random16/summarize.py) | [Split IDs, layers, dose tables, individual axes and joint intervals](expected_results/followup/splits) |
| E14–E15. A6000 overhead and identical-caption A/B slot preference | [Original worker](experiments/runtime_slot/worker.py), [same-environment Qwen-8B repeat](experiments/runtime_slot/worker_qwen8.py) | [Timed trials, allocated/reserved memory, offline fit, slot scores and correlations](expected_results/followup/runtime_slot) |
| New checkpoints. Same 800 Winoground and 1,000 stratified SugarCrepe inputs before correctness filtering | [Qwen3.8-27B](experiments/qwen38_27b/run.py), [Gemma4-12B](experiments/gemma4_12b/run.py), [InternVL3.5-8B](experiments/internvl35_8b/run.py) | [Item scores, model-specific counts, means and cluster intervals](expected_results/followup/checkpoints) |
| Gemma4 visual controls. Blank and five shuffled images on both datasets | [Condition construction](experiments/gemma4_controls/prepare.py), [paired bootstrap](experiments/gemma4_controls/summarize.py) | [Effects and retention by dataset, cohort, seed and order](expected_results/followup/image_controls/gemma4_12b/image_effects.json) |

The extended results qualify the interpretation of the paper. Among strict-correct SugarCrepe items, the balanced stress score correlates **positively** with the correct-answer margin (Spearman 0.591, 0.475 and 0.636 for Qwen-4B, Qwen-8B and InternVL-8B). Qwen's fully projected intervention exceeds both semantic controls in each order. InternVL's swapped-order lexical control causes greater margin damage than stress removal. Its matched five-shuffle cohorts contain only 15–20 items per seed. Gemma4 retains only 6 SugarCrepe and 10 Winoground items under the matched blank-image control. Each E13 split has a separate interval because the held-out image sets overlap.

## Running the follow-ups

**Behavior and confidence.** Use the main guide's `structure` stage for aligned caches, and `run_controls.sh` for the two image-control models. Winoground `structure` also supports Qwen-4B, InternVL3-8B and Gemma3-4B. The following example computes all-item Qwen-8B scores on SugarCrepe before fitting the predictors. For InternVL use layers 14–27. Use 800 as the expected count on Winoground.

```bash
model=qwen3vl_8b
python experiments/behavior/item_scores.py --cache "outputs/paper/sugarcrepe/models/$model/e4_layer_direction_structure" --layers 18-35 --expected-n 7511 --predict --output "outputs/followup/item_scores/$model"
python experiments/behavior/margins_and_prediction.py --model "$model"
```

The exploratory 32B comparison uses 512 SugarCrepe items shared with both smaller Qwen models. Run `python experiments/behavior/matched_scaling.py` to reproduce the [paired differences and image-cluster intervals](expected_results/followup/behavior/qwen32_matched_exploratory.csv) from the archived scores.

**Projected interventions.** Complete the main `heldout` and `readout` stages for the selected SugarCrepe model. The runner checks that the frozen evaluation IDs match before measuring the zero-to-full dose series.

```bash
model=qwen3vl_8b
paired="outputs/paper/sugarcrepe/models/$model/e5_heldout_order_direction_audit/$model/paired_residual_mean_aware_image_id_energy_matched"
out="outputs/followup/projected_controls/$model"
python experiments/projected_controls/run.py --repo-root "$PWD" --legacy-output "$paired/local_readout_orthogonal" --output "$out/full"
python experiments/projected_controls/validate_completed.py "$out/full" "$paired/local_readout_orthogonal"
python experiments/projected_controls/summarize.py "$out/full" "$out/summary"
```

**Repeated shuffles and Gemma-3.** Run the original image controls for Qwen and InternVL first. For Gemma-3, prepare its SugarCrepe structure run and the InternVL held-out configuration. Each preparation step creates a plan under `outputs/followup/image_controls`.

```bash
for model in qwen3vl_8b internvl3_8b gemma3_4b; do
  python experiments/image_controls/prepare.py "$model"
done
for plan in E11_qwen3vl_8b E11_internvl3_8b E12_gemma; do
  python experiments/image_controls/run_pipeline.py "outputs/followup/image_controls/${plan}_plan.json"
done
python experiments/image_controls/fresh_baseline.py
```

The final command reselects Gemma-3 items with a positive freshly computed baseline margin in both orders (463 of 500 in the reported run) and recomputes image-cluster intervals. Compare its CSV with [the reference table](expected_results/followup/image_controls/E12_gemma_full_and_fresh_correct.csv).

**Repeated splits.** Start with the Qwen3-VL-8B SugarCrepe readout run. The preparation step repeats seed 42 as a parity check and writes the new discovery/evaluation IDs. Compute the discovery readout axes before running either intervention. The 16-axis comparison reuses the first three axes from the full split run.

```bash
python experiments/splits/prepare.py
for seed in 43 44 45; do
  split="outputs/followup/splits/seed$seed"
  layer=$(python -c 'import json, sys; print(json.load(open(sys.argv[1]))["target_layer"])' "$split/split_manifest.json")
  python scripts/compute_e5_local_readout_axes.py --config "$split/config.yaml" --target-layer "$layer" --output-dir "$split/axes" --max-discovery-items 512
  python experiments/splits/run.py --repo-root "$PWD" --legacy-output "$split" --output "$split/full"
  python experiments/splits/validate.py "$split"
  python experiments/splits/summarize.py "$split/full" "$split/summary"
  python experiments/random16/run.py --repo-root "$PWD" --legacy-output "$split" --output "outputs/followup/random16/seed$seed/full"
  python experiments/random16/summarize.py "$seed"
done
```

**Runtime and slot preference.** Use an A6000 for a hardware-matched latency comparison. Each worker loads the pinned checkpoint and recorded sample IDs from its model plan. For Qwen-8B, the primary correlation uses six freshly recomputed diagnostic prompts on the same device and software stack as the identical-caption trials. The other two models use the archived aligned scores. InternVL's offline CPU memory estimate uses the clean-process peak in `offline_fit_memory_audited.json`.

```bash
python experiments/runtime_slot/worker.py qwen3vl_4b
python experiments/runtime_slot/worker.py internvl3_8b
python experiments/runtime_slot/worker_qwen8.py qwen3vl_8b
```

**New checkpoints and Gemma4 image controls.** Prepare both image datasets using the main guide. The recorded newer-model runs used Transformers 5.20.2, PyTorch 2.6.0 and bfloat16. Use a separate environment with those versions for this group. The three runners pin their checkpoint revisions. Qwen3.8-27B used an 80 GB A100. The cluster bootstrap groups Winoground rows by original pair and SugarCrepe rows by image.

```bash
for model in gemma4_12b qwen38_27b internvl35_8b; do
  python "experiments/$model/run.py" --prepare
  python "experiments/$model/run.py" --smoke
  python "experiments/$model/validate.py" --smoke
  python "experiments/$model/run.py"
  python "experiments/$model/validate.py"
done
python experiments/gemma4_controls/prepare.py
python experiments/gemma4_controls/pipeline.py --smoke
python experiments/gemma4_controls/pipeline.py
```
