# Code-to-paper map

For the camera-ready additions, see the [follow-up experiment index](EXPERIMENTS.md#follow-up-results).

The table maps each measurement and intervention to its implementation and run command.

| Paper component | Primary implementation | Reproduction entry point |
| --- | --- | --- |
| Strict-correct behavior filter | `scripts/run_s3e_e1_behavior_baseline.py` | `run_pipeline.sh ... structure` |
| Pre-answer state extraction | `src/models/open_model.py`, `scripts/run_s3e_e4_layer_direction_structure.py` | `run_pipeline.sh ... structure` |
| Preserve-anchored fixed-band score (Eqs. 1--3) | `release_tools/compute_public_preserve_anchor_delta_lex.py` | `run_pipeline.sh ... structure` |
| Order and matched-size analyses | `release_tools/audit_preserve_anchor_order_and_scaling.py` | analysis-only script |
| Human-positive, blank, and shuffled controls | `release_tools/build_aaai_extension_subset.py`, `release_tools/run_controls.sh` | `run_controls.sh <model>` |
| Behavior-matched image controls | `release_tools/audit_image_control_matched_behavior.py` | called by `run_controls.sh` |
| Image-disjoint paired residual (Eq. 4) | `scripts/e5_order_direction_estimators.py`, `scripts/run_s3e_e5_order_direction_audit.py` | `run_pipeline.sh ... heldout` |
| Direction removal (Eq. 5) | `scripts/run_s3e_e5_heldout_direction_intervention.py` | `run_pipeline.sh ... heldout` |
| Image-cluster and energy-matched E5 inference | `scripts/audit_paired_residual_e5_full.py` | called by heldout mode |
| Local A/B-readout axes and residual (Eq. 6) | `scripts/compute_e5_local_readout_axes.py`, `scripts/run_s3e_e5_local_readout_orthogonal_audit.py` | `run_pipeline.sh ... readout` |
| Output-slot, margin, cluster, and PC1 audits | `scripts/audit_text_control_label_margin.py`, `scripts/audit_review_followup_robustness.py` | called by readout mode |
| Figure-generation helper for the final intervention plot | `release_tools/make_readout_orthogonal_figure.py` | analysis-only script |

The E2/E2b/E2.5/E3 scripts are retained because they implement the diagnostic
stages and intermediate audits described in the supplement. They are not
required for the shortest headline reproduction path.

## Frozen protocol

- manifests: public SugarCrepe and Winoground JSONL files under `data/s3e/`;
- random seed: 42;
- decoding: greedy one-token A/B decision;
- state: final prompt-token decoder state immediately before the answer;
- fixed bands: Qwen 18--35, Gemma 17--33, InternVL 14--27;
- structural inference: 5,000 source-item bootstrap resamples;
- functional split: deterministic 80/20 split by image ID;
- held-out cap: 500 source items, selected without using evaluation outcomes;
- direction estimation: lexical-centered within-item, within-order paired
  residual on discovery data;
- functional inference: 5,000 image-cluster bootstrap resamples;
- controls: preserve, lexical PC1, three Gaussian random directions, exact
  no-op, and per-trial energy-matched controls;
- local-readout audit: two order-specific margin-gradient axes estimated from
  512 discovery items.

All scripts write new outputs under `outputs/`; none modifies the frozen input
manifests.
