<div align="center">

# PEUCH

**Prompt-Enhanced Unsupervised Cross-Modal Hashing**

AAAI-27 · Accepted Paper

</div>

![PEUCH vs. conventional cross-modal hashing](Assets/f1.jpg)

## Overview

Without annotations, unsupervised cross-modal hashing struggles with noisy captions in feature learning and with structure loss during binarization.

PEUCH addresses both jointly: **it mines visually grounded concepts to build prompts, and reuses the resulting pseudo-class relations to constrain the Hamming space.**

![PEUCH framework](Assets/f2.jpg)

## Repository Structure

```
Code/             Reference implementation (pgft.py / scmf.py / dlah.py / pchl.py / train.py / config.py)
Latex/            Paper sources (main paper, supplementary, AAAI-27 style files)
Paper/            Compiled manuscript.pdf / supplement.pdf
Figure/ Origin/   Figure exports and Origin projects
Assets/ Web/      Project page and images
Vision/           Framework diagram source
```

## Quick Start

**Environment**: PyTorch 2.3.0 + CUDA 12.1, a single RTX 4090.

```bash
pip install torch==2.3.0 torchvision --index-url https://download.pytorch.org/whl/cu121
pip install numpy scipy pillow tqdm einops pytorch-metric-learning open_clip_torch
```

**Data**: each dataset is expected at `<project_root>/data_mat/<dataset>/`, containing `index.mat`, `caption.mat`, and `label.mat`. Preparation scripts live in `Code/dataset/` (`make_mirflickr25k.py`, `make_nuswid.py`, `make_coco.py`). Edit the absolute paths in `Code/config.py` and `Code/load_data.py` before running.

**Training and evaluation**:

```bash
cd Code
python train.py     # 30 epochs, per-epoch I2T / T2I / I2I mAP at every code length
```

Switch datasets in `config.py` → `"dataset": "mirflickr25k"` (also `nuswide` / `coco`).

## Acknowledgements

We thank **PromptHash** (CVPR 2026) for its contributions to prompt-guided cross-modal hashing.

## Contact

For any other questions, please contact the corresponding author.
