# Data

The release contains the frozen JSONL manifests used in the paper. It does not
redistribute benchmark images.

## SugarCrepe

SugarCrepe uses COCO 2017 validation images. Download and extract
`val2017.zip`, then pass the extracted `val2017` directory to
`release_tools/prepare_images.py`.

- SugarCrepe: <https://github.com/RAIVNLab/sugar-crepe>
- COCO: <https://cocodataset.org/#download>

## Winoground

Winoground is loaded from Hugging Face at the immutable revision recorded in
`release_tools/prepare_images.py`. Access requires accepting the dataset terms.

- Dataset: <https://huggingface.co/datasets/facebook/winoground>

The benchmark and image licenses remain those of their respective sources.
Generated blank images and deterministic shuffled-image assignments are stored
under `data/derived_controls/`.
