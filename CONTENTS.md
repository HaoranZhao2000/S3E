# Package contents

| Directory | Contents |
| --- | --- |
| `data/` | Frozen SugarCrepe and Winoground input manifests |
| `configs/`, `src/`, `scripts/` | Prompt and model configuration, adapters, extraction and intervention code |
| `experiments/` | Follow-up workers, checkpoint and sampling plans, and statistical analyses |
| `release_tools/`, `slurm/` | Configuration generation, image preparation, launchers, figure generators and result checks |
| `expected_results/paper/` | Structural, visual-control, order and held-out reference results |
| `expected_results/followup/` | Reference scores and summaries for the extended experiments |
| `tests/` | CPU tests for the analysis and estimators |

See [EXPERIMENTS.md](EXPERIMENTS.md) for a mapping from scientific questions to commands and reference files. Full hidden-state tensors and model weights can be regenerated or downloaded using the [reproduction guide](REPRODUCING.md).
