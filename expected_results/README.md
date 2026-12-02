# Expected headline results

`paper_metrics.csv` lists the five structural cells checked by
`release_tools/check_results.py`.

The pairwise strict-correct SugarCrepe image-control differences are:

| Model | Aligned - blank | Aligned - shuffled |
| --- | ---: | ---: |
| Qwen3-VL-8B | 0.01120 (N=123) | 0.00883 (N=302) |
| InternVL3-8B | 0.00263 (N=367) | 0.00589 (N=24) |

Both image-grouped, paired-residual SugarCrepe runs should return `PASS`. At
full direction removal, the order-averaged correct-margin damage is
approximately 2.01 for Qwen3-VL-8B and 1.67 for InternVL3-8B. The raw Qwen
effect is strongly routed through the swapped order; the readout-orthogonal
audit recovers positive damage in both orders and model families. These
logit-scale values are interpreted only within model.

After projecting out the two local A/B-margin gradient axes, more than 99.5%
of the paired-residual norm remains. Correct-margin damage is approximately
1.02/1.72 in Qwen's original/swapped orders and 0.16/0.16 in InternVL's.

Confidence intervals and item-level counts are written by each run and are the
authoritative outputs. Small numerical changes are expected across supported
CUDA and transformers versions. The headline checker therefore uses a default
absolute tolerance of `0.00025` for structural means.
