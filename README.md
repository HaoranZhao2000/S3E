<h1 align="center">Latent Semantic Stress in Behaviorally Correct<br>Vision-Language Decisions</h1>

<h3 align="center">Accepted at AAAI 2027</h3>

<p align="center">
  Haoran Zhao &nbsp;&nbsp; Caren Han &nbsp;&nbsp; Eduard Hovy
</p>
<p align="center">
  School of Computing and Information Systems, The University of Melbourne
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2612.01531"><img src="https://img.shields.io/badge/arXiv-2612.01531-b31b1b.svg" alt="arXiv abstract"></a>
  <a href="https://arxiv.org/pdf/2612.01531"><img src="https://img.shields.io/badge/Paper-PDF-red.svg" alt="Paper PDF"></a>
  <a href="assets/technical_appendix.pdf"><img src="https://img.shields.io/badge/Technical_appendix-PDF-blue.svg" alt="Technical appendix PDF"></a>
  <a href="https://github.com/HaoranZhao2000/S3E"><img src="https://img.shields.io/badge/GitHub-Code-black.svg" alt="GitHub repository"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-green.svg" alt="MIT license for the code"></a>
</p>

---

## Overview

A skier wears a red jacket. A vision-language model picks the red-jacket caption over the green-jacket caption, even when the choices swap places. What changes inside the model before it gives the same correct answer?

**Structured Semantic Stress Evaluation (S³E)** measures how a false alternative shifts the model's pre-answer hidden state on items it answers correctly in both orders. On SugarCrepe and Winoground, the size of this shift in Qwen3-VL depends on where the correct caption appears. On SugarCrepe, both Qwen3-VL-8B and InternVL3-8B respond more strongly with the matching image than with a blank or shuffled image. Removing the stress direction on held-out images reduces the margin between the correct and incorrect answer logits.

<p align="center">
  <img src="assets/teaser.png" width="100%" alt="The model picks the red-jacket caption in both orders. The lower-left quadrant, Latent Sensitivity, shows a correct choice with a stress-sensitive hidden state.">
  <br>
  <em>The model chooses the red jacket in both orders. S³E tracks the hidden-state shift across layers and tests how much it contributes to the answer margin.</em>
</p>

The [technical appendix (PDF)](assets/technical_appendix.pdf) describes how we construct the caption controls and compute the fixed-band estimates. It also reports results for each caption order, the number of items retained after image replacement, and the effects of direction removal on held-out images.

## Reproduce the experiments

Start with the [environment and image setup](REPRODUCING.md). Once the COCO validation images and model checkpoint are available, run the four-item GPU smoke test from the repository root:

```bash
bash release_tools/run_pipeline.sh qwen3vl_8b sugarcrepe smoke
```

To reproduce the Qwen3-VL-8B fixed-band estimate on SugarCrepe, replace `smoke` with `structure`. The reported run retained 7,086 items correct in both orders and yielded a mean stress-minus-lexical displacement of 0.02362 across layers 18–35.

| To find | Go to |
| --- | --- |
| Commands for all five structural runs, image controls, and held-out interventions | [Reproduction guide](REPRODUCING.md) |
| Implementation of each paper analysis | [Code-to-paper map](CODE_TO_PAPER.md) |
| Frozen manifests and upstream image sources | [Data guide](DATA.md) |
| Paper figures, appendix tables and follow-up experiments | [Experiment and results index](EXPERIMENTS.md) |
| Reference values for checking a run | [Expected results](expected_results/README.md) |

## Citation

```bibtex
@misc{zhao2026latentsemanticstress,
  title = {Latent Semantic Stress in Behaviorally Correct Vision-Language Decisions},
  author = {Haoran Zhao and Caren Han and Eduard Hovy},
  year = {2026},
  eprint = {2612.01531},
  archivePrefix = {arXiv},
  primaryClass = {cs.AI},
  url = {https://arxiv.org/abs/2612.01531}
}
```
