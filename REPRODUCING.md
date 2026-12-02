# Reproducing the paper

Use the frozen SugarCrepe and Winoground manifests in this repository for the experiments below. The [code-to-paper map](CODE_TO_PAPER.md) identifies the implementation of each analysis.

## 1. Environment

Python 3.10 and one 48 GB NVIDIA GPU are recommended. From the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install --index-url https://download.pytorch.org/whl/cu124 \
  torch==2.6.0 torchvision==0.21.0
pip install -r requirements.txt
```

The two completed software environments are recorded in `ENVIRONMENTS.md`.
Set `HF_TOKEN` or run `hf auth login` if checkpoint or Winoground access
requires authentication. The launchers preserve an existing `HF_HOME`, so an
authenticated shared cache can be reused.

## 2. Prepare public images

The seed-42 SugarCrepe and Winoground manifests are already included. They
contain benchmark identifiers and prompts but not redistributed images.

```bash
python release_tools/prepare_images.py \
  --coco-val2017 /path/to/coco/val2017 \
  --hf-token "$HF_TOKEN"
```

For SugarCrepe only:

```bash
python release_tools/prepare_images.py \
  --coco-val2017 /path/to/coco/val2017 \
  --skip-winoground
```

Validate local image materialization without downloading:

```bash
python release_tools/prepare_images.py --check-only
```

Dataset sources and licenses are listed in `DATA.md`.

## 3. Validate the installation

The static and CPU-only checks do not load a model:

```bash
python -m pytest -q
bash -n release_tools/run_pipeline.sh
bash -n release_tools/run_controls.sh
python release_tools/collect_anonymous_runtime_manifest.py \
  --label anonymous_validation \
  --output runtime_manifest.json
```

Run a four-item GPU smoke test:

```bash
bash release_tools/run_pipeline.sh qwen3vl_8b sugarcrepe smoke
```

Run preflight only:

```bash
bash release_tools/run_pipeline.sh qwen3vl_8b sugarcrepe preflight
```

## 4. Structural results

Each `structure` job runs the behavior filter, extracts pre-answer states over
the paper's fixed upper-half layer band, and exports the preserve-anchored
stress-minus-lexical estimate with 5,000 item-bootstrap resamples.

```bash
bash release_tools/run_pipeline.sh qwen3vl_4b sugarcrepe structure
bash release_tools/run_pipeline.sh qwen3vl_8b sugarcrepe structure
bash release_tools/run_pipeline.sh gemma3_4b sugarcrepe structure
bash release_tools/run_pipeline.sh internvl3_8b sugarcrepe structure
bash release_tools/run_pipeline.sh qwen3vl_8b winoground structure
```

These jobs are independent. Outputs are written under:

```text
outputs/paper/<dataset>/models/<model>/
```

The primary item-level export and report are:

```text
preserve_anchor_tophalf_<first>_<last>/
  preserve_anchor_layer_mean_item_scores.csv
  preserve_anchor_report.md
```

## 5. Image and human-positive controls

After the corresponding SugarCrepe structural run:

```bash
bash release_tools/run_controls.sh qwen3vl_8b
bash release_tools/run_controls.sh internvl3_8b
```

Qwen includes same-image human-positive, blank-image, and shuffled-image
conditions. InternVL includes the two image manipulations. The launcher also
recomputes correctness from each control's A/B logits and produces the
pairwise behavior-matched estimates used in the main paper:

```text
outputs/paper/extensions/sugarcrepe/<model>/matched_behavior_audit/
  matched_behavior_report.md
```

The human-positive condition is a distinct public same-image caption, not a
lexical or paraphrase control.

## 6. Image-disjoint held-out intervention

The final paper uses a lexical-centered, within-item and within-order paired
residual. Discovery and evaluation partitions are deterministically split by
image ID. The discovery partition selects the target layer and estimates the
direction; 500 disjoint evaluation items provide the held-out test.

```bash
bash release_tools/run_pipeline.sh qwen3vl_8b sugarcrepe heldout
bash release_tools/run_pipeline.sh internvl3_8b sugarcrepe heldout
```

This entry point runs the paired-residual estimator, preserve/lexical/random
controls, exact no-op, per-trial energy-matched controls, and 5,000
image-cluster bootstrap resamples. Primary outputs are:

```text
outputs/paper/sugarcrepe/models/<model>/
  e5_heldout_order_direction_audit/<model>/
    paired_residual_mean_aware_image_id_energy_matched/
      heldout_strict_decision.json
      intervention_raw.jsonl
      full_audit/paired_residual_full_report.md
```

## 7. Local-readout and robustness analyses

After `structure` and `heldout`, run:

```bash
bash release_tools/run_pipeline.sh qwen3vl_8b sugarcrepe readout
bash release_tools/run_pipeline.sh internvl3_8b sugarcrepe readout
```

The command estimates the original- and swapped-order local A/B-margin
gradient axes on 512 discovery items, projects their joint span from the
paired stress residual, and evaluates the norm-preserving residual on the same
image-disjoint held-out cohort. It also runs the output-slot, baseline-margin,
image-cluster, and PC1-identity audits.

For a complete per-model path:

```bash
bash release_tools/run_pipeline.sh qwen3vl_8b sugarcrepe all
bash release_tools/run_pipeline.sh internvl3_8b sugarcrepe all
```

The image controls remain a separate command because they construct additional
public-data conditions.

## 8. Slurm

Edit only the scheduler resource directives if needed:

```bash
sbatch --export=ALL,ROOT="$PWD",MODEL=qwen3vl_8b,DATASET=sugarcrepe,MODE=all \
  slurm/run_one.sbatch
```

Independent model/dataset cells may be submitted concurrently.
The scheduler log is written as `s3e-repro_<jobid>.out` in the submission
directory, so the first job does not depend on a pre-existing log directory.

## 9. Check headline results

After any subset of runs:

```bash
python release_tools/check_results.py
```

After all five structural cells and the two paired-residual held-out runs:

```bash
python release_tools/check_results.py --require-all
```

The checker compares structural means against the reference values listed in
`expected_results/paper_metrics.csv` with a default absolute tolerance of
`0.00025` and verifies the paired-residual held-out decisions. This tolerance
allows small strict-correct cohort changes across supported CUDA and library
versions. Full confidence intervals and counts in the generated reports remain
authoritative.

## Frozen protocol summary

- public SugarCrepe and Winoground manifests at seed 42;
- greedy, one-token A/B decisions in original and swapped orders;
- strict-correct filtering before structural interpretation;
- final prompt-token decoder state immediately before answer emission;
- Qwen layers 18--35, Gemma layers 17--33, InternVL layers 14--27;
- 5,000 source-item bootstrap resamples for structural and image analyses;
- deterministic 80/20 image-ID discovery/evaluation split;
- 500 held-out evaluation items and three random directions;
- 5,000 image-cluster bootstrap resamples for intervention inference;
- bfloat16 model weights and float32 analysis.

No script modifies the frozen manifests. Generated configurations, caches,
logs, and outputs remain inside the repository directory.
