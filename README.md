# HyMT

Code and experiment configurations for **HyMT**, a hybrid multitask model that predicts interior aesthetic appeal (seven-bin distribution) together with coherence, fascination and hominess. A CLIP ViT-L/14 encoder with rank-8 LoRA on the last six blocks is fused with 27 handcrafted computational-aesthetic descriptors.

This layout follows common image-aesthetics releases such as [CLIP-IQA](https://github.com/IceClear/CLIP-IQA), [Q-Align](https://github.com/Q-Future/Q-Align) and [IQA-PyTorch](https://github.com/chaofengc/IQA-PyTorch): a Python package, YAML study configs, and a short example. Places365, ADE20K and SA-BENCH images are not shipped.

## Requirements

- Python 3.11+
- PyTorch 2.2 / torchvision 0.17
- A local or Hugging Face snapshot of `openai/clip-vit-large-patch14` (`model.local_files_only` in `configs/default.yaml`)

Training in the paper used a single NVIDIA RTX 4090, about 35 minutes per seed.

## Installation

```bash
git clone https://github.com/goodekang/HyMT.git
cd HyMT
pip install -e .
# optional: pip install -e ".[segment,inpaint,openclip]"
```

## Layout

- `src/hymt/` — model, descriptors, training, evaluation, interpretation
- `configs/` — main run, baselines, ablations, data-efficiency, external / expert / decluttering eval
- `examples/` — one-image inference

## Data not in this repository

Places365, ADE20K and SA-BENCH photographs remain with their maintainers. After curation, point `data.manifest` at a local CSV (`python -m hymt.curate`). Required columns are documented in `src/hymt/data.py`. Descriptor CSVs and trained weights are written under `data/processed/` and `runs/` and are gitignored.

## Usage

```bash
python -m hymt.train --config configs/hymt/main.yaml
python -m hymt.evaluate --config configs/hymt/main.yaml --ckpt runs/hymt_seed42/best.pt --split test
python -m hymt.extract --images /path/to/photos --out data/processed/descriptors.csv
python examples/infer_one_image.py --ckpt runs/hymt_seed42/best.pt --image /path/to/room.jpg
```

Five-seed protocol: `python -m hymt.train --config configs/hymt/main.yaml --all-seeds`.

Configs cover the main model, the nine comparison methods, the seven single-component ablations, the 10/25/50/75% data-efficiency runs, ADE20K / SA-BENCH evaluation, professional-head re-fitting, and the decluttering pairs.

Study defaults live in `configs/default.yaml`. Baseline, ablation, data-efficiency and evaluation YAMLs are under the corresponding folders in `configs/`.

## License

MIT (`LICENSE`). Third-party image corpora remain subject to their original licences.
