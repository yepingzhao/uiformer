# Urban Incivility Captioning: The UICO Benchmark and UIFormer for Civic Scene Understanding

Official code for the paper:

> **Urban Incivility Captioning: The UICO Benchmark and UIFormer for Civic Scene Understanding**
>
> Yeping Zhao, Jian Ma, Wei Zhou, Ping An, Linsheng Huang

[[Paper](#)] [[Dataset](#uico-dataset)] [[Models](#pretrained-models)]

> Paper link will be updated upon publication.

## Overview

UIFormer generates governance-aware descriptions of urban scenes depicting civic norm violations (illegal parking, littering, damaged infrastructure, etc.). It introduces two modules:

- **MFM** (Multi-level Feature Merging): fuses hierarchical features across all layers of a frozen CLIP ViT-L backbone.
- **MDDC** (Multiway Dynamic Dense Connection): a Transformer encoder with multiway cross-layer dense connections.

We also release **UICO** — 37,844 expert-annotated image-text pairs with fine-grained civic semantics.

## Installation

```bash
git clone --recurse-submodules https://github.com/yepingzhao/uiformer.git
cd uiformer
pip install -e .
```

Requirements: Python 3.8+, PyTorch 1.13+, torchvision, yacs, lmdbdict, h5py, transformers, einops.

## UICO Dataset

37,844 images (30,844 train / 3,500 val / 3,500 test), 5 captions each. Download from [ModelScope](https://www.modelscope.cn/datasets/YepingZhao/UICO).

Organize data as:
```
data/uico/
├── caption_data/
│   ├── uicotalk.json
│   ├── uicotalk_label.h5
│   └── uico-train-idxs.pkl
└── features/
    └── uico_clip_large_l24_mean/   # CLIP ViT-L, all 24 layers
```

Precompute CIDEr cache for RL training:
```bash
python scripts/prepro_ngrams.py \
    --input_json data/uico/caption_data/uicotalk.json \
    --dict_json data/uico/caption_data/uicotalk.json \
    --output_pkl data/uico/caption_data/uico-train --split train
```

## Training

Two-stage: cross-entropy (30 epochs) → self-critical RL (20 epochs).

```bash
# Stage 1: XE
python train.py --cfg configs/uiformer.yaml \
    --caption_model uiformer --max_epochs 30 --self_critical_after -1

# Stage 2: SCST (resume from XE checkpoint)
python train.py --cfg configs/uiformer.yaml \
    --caption_model uiformer --start_from checkpoints/uiformer_xe \
    --max_epochs 50 --self_critical_after 0 --learning_rate_rl 5e-5
```

## Evaluation

```bash
python scripts/eval.py --model model.pth --infos_path infos.pkl \
    --num_images 3500 --language_eval 1 --split test --beam_size 5
```

## Pretrained Models

| Model | BLEU-4 | CIDEr | SPICE | S<sub>m</sub> | Download |
|-------|--------|-------|-------|--------|----------|
| UIFormer (CLIP ViT-L) | 32.92 | 126.55 | 20.62 | 50.33 | Coming soon |

## Results (UICO Benchmark)

| Methods | BLEU-4 | METEOR | ROUGE-L | CIDEr | SPICE |
|---------|--------|--------|---------|-------|-------|
| Up-Down | 24.33 | 20.12 | 38.80 | 100.82 | 16.71 |
| AoANet | 25.09 | 20.48 | 39.50 | 103.13 | 16.92 |
| Transformer | 22.94 | 19.64 | 38.30 | 94.72 | 16.56 |
| M²-Transformer | 24.42 | 19.91 | 38.46 | 97.87 | 16.04 |
| X-LAN | 24.69 | 20.90 | 40.49 | 105.95 | 18.10 |
| DLCT | 21.18 | 17.29 | 33.42 | 155.96 | 23.28 |
| **UIFormer** | **32.92** | **24.99** | **46.60** | 126.55 | **20.62** |

## Citation

```bibtex
@article{zhao202Xuico,
  title={Urban Incivility Captioning: The UICO Benchmark and UIFormer for Civic Scene Understanding},
  author={Zhao, Yeping and Ma, Jian and Zhou, Wei and An, Ping and Huang, Linsheng},
  year={2025}
}
```

## Acknowledgements

Built on [ImageCaptioning.pytorch](https://github.com/ruotianluo/ImageCaptioning.pytorch) by Ruotian Luo. UICO dataset created in collaboration with municipal governance bodies.

## License

MIT — see [LICENSE](LICENSE).
