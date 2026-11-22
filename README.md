<div align="center">
<h1>gSAP: Global Average Precision for Representation Learning</h1>

**Bill Psomas, Mohammad Mahdi, Michalis Thomas, Danda Pani Paudel, Giorgos Tolias, Giorgos Kordopatis-Zilos**

[![arXiv](https://img.shields.io/badge/arXiv-2610.09863-b31b1b.svg)](https://arxiv.org/abs/2610.09863)
[![Code License: MIT](https://img.shields.io/badge/Code%20License-MIT-lightgray.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10%2B-lightgray.svg)](#)

</div>

Official implementation of the cross-modal experiments of **"Global Average Precision for Representation Learning"**: CLIP fine-tuning and CLIP training from scratch with **gSAP**, together with every loss we compare it with.

**TL;DR**: Standard losses judge similarities one query at a time. **gSAP** ranks all image–text pairs of a batch in one list and optimizes a smooth surrogate of the **global Average Precision (gAP)** of that list. It takes the same similarity matrix as InfoNCE, so it replaces it without any other change.

# Contents
1. [Overview](#overview)
2. [Installation](#installation)
3. [Data](#data)
4. [Quick Start](#quick-start)
5. [Fine-tuning CLIP](#fine-tuning-clip)
6. [Training CLIP from scratch](#training-clip-from-scratch)
7. [Evaluation](#evaluation)
8. [Reproducibility notes](#reproducibility-notes)
9. [Project Structure](#project-structure)
10. [Citation](#citation)
11. [License](#license)
12. [Acknowledgments](#acknowledgments)
13. [Contact](#contact)

# Overview

Every loss in this repository takes the similarity matrix of a batch, with matching pairs on the diagonal. The ranking losses compare each positive pair $p$ with a list of scores through a sigmoid of temperature $\tau$:

$$R^-_p=\sum_{n}\sigma\Bigl(\frac{s_n-s_p}{\tau}\Bigr),\qquad R^+_p=1+\sum_{q\neq p}\sigma\Bigl(\frac{s_q-s_p}{\tau}\Bigr),\qquad \mathrm{P}_p=\frac{R^+_p}{R^+_p+R^-_p},$$

where $n$ runs over the negatives and $q$ over the other positives of the list. They differ in three choices:

| Loss | `LOSS=` | List of each positive | Positives in the rank | Aggregation |
|---|---|---|---|---|
| InfoNCE (CLIP) | `infonce` | its row and its column (softmax) | – | $-\log$ |
| SigLIP | `siglip` | – (one threshold for all pairs) | – | – |
| CES (Veit & Wilber, 2020) | `ces` | the whole matrix (softmax) | no | $-\log$ |
| mSAP (Smooth-AP, Brown et al., 2020) | `msap` | its row and its column | yes | $1-\mathrm{P}$ |
| PNP-D<sub>s</sub> (Li et al., 2022) | `pnp-ds` | its row and its column | no | $-\log \mathrm{P}$ |
| PNP-D<sub>q</sub> (Li et al., 2022) | `pnp-dq` | its row and its column | no | $1-\mathrm{P}^{\alpha}$ |
| global PNP-D<sub>s</sub> | `gpnp-ds` | the whole matrix | no | $-\log \mathrm{P}$ |
| global PNP-D<sub>q</sub> | `gpnp-dq` | the whole matrix | no | $1-\mathrm{P}^{\alpha}$ |
| **gSAP** | `gsap` | the whole matrix | yes | $1-\mathrm{P}$ |
| gSAP, $-\log$ | `gsap-log` | the whole matrix | yes | $-\log \mathrm{P}$ |
| gSAP, annealed | `gsap-anneal` | the whole matrix | yes | $(1-\mathrm{P}^{\gamma})/\gamma$, $\gamma$: 0 → 1 |

With one positive per query, as in image–text training, mSAP is PNP-D<sub>q</sub> with $\alpha=1$.

The training code is a fork of [OpenCLIP](https://github.com/mlfoundations/open_clip). All ranking losses live in one class, `SGAPLoss` in [`src/open_clip/loss.py`](src/open_clip/loss.py), which computes them exactly on the gathered similarity matrix of all GPUs, in chunks and with the positives split across GPUs. [`gsap_loss.py`](gsap_loss.py) is a short, single-file reference implementation of the same family for reading and reuse.

# Installation

```bash
git clone https://github.com/billpsomas/gsap.git
cd gsap

python -m venv venv
source venv/bin/activate

pip install -r requirements.txt
```

For evaluation, install [CLIP_benchmark](https://github.com/LAION-AI/CLIP_benchmark) 1.6.2 and add the gAP and mAP metrics to it:

```bash
pip install clip_benchmark==1.6.2
patch -p1 -d "$(python -c 'import clip_benchmark, os; print(os.path.dirname(os.path.dirname(clip_benchmark.__file__)))')" < eval/clip_benchmark_gap.patch
```

# Data

- **Training**: [CC12M](https://github.com/google-research-datasets/conceptual-12m) as WebDataset shards (10,968,539 image–text pairs in our copy). Point `TRAIN_DATA` to the shards, e.g. `"/data/cc12m/cc12m-train-{0000..2175}.tar"`, and set `TRAIN_SAMPLES` if your copy has a different size.
- **Evaluation**: the WebDataset test sets of CLIP_benchmark (`wds/mscoco_captions`, `wds/flickr30k`, `wds/flickr8k`, `wds/imagenet1k`, `wds/imagenetv2`, `wds/imagenet-r`, `wds/imagenet_sketch`), each in `DATA_ROOT/<name>`.

# Quick Start

Use gSAP in your own training loop:

```python
import torch.nn.functional as F
from gsap_loss import gsap_loss

image_features = F.normalize(image_encoder(images), dim=-1)   # [N, d]
text_features = F.normalize(text_encoder(texts), dim=-1)      # [N, d], pair i matches pair i
loss = gsap_loss(image_features, text_features, tau=0.01)     # 1 - smooth AP over all N^2 pairs
```

`ranking_loss` in the same file gives the other ranking losses of the table above. To check that the reference and the training code agree (values and gradients, on CPU):

```bash
PYTHONPATH=src python tests/check_reference.py
```

# Fine-tuning CLIP

OpenAI CLIP ViT-B/32 fine-tuned on CC12M for 5 epochs at a global batch of 2,304, with AdamW, learning rate $10^{-5}$, 2,000 warmup steps and cosine decay. Only the loss differs.

```bash
export TRAIN_DATA="/data/cc12m/cc12m-train-{0000..2175}.tar"

LOSS=gsap    SEED=1 bash scripts/finetune.sh     # ours
LOSS=infonce SEED=1 bash scripts/finetune.sh
LOSS=siglip  SEED=1 bash scripts/finetune.sh
LOSS=ces     SEED=1 bash scripts/finetune.sh
LOSS=msap    SEED=1 bash scripts/finetune.sh
LOSS=pnp-ds  SEED=1 bash scripts/finetune.sh
LOSS=pnp-dq  SEED=1 bash scripts/finetune.sh     # alpha = 4, as published
LOSS=gpnp-ds SEED=1 bash scripts/finetune.sh
LOSS=gpnp-dq SEED=1 bash scripts/finetune.sh     # alpha = 1; ALPHA=4 for the published exponent
```

`DRY=1` prints the full command instead of running it. `ARCH` and `PRETRAINED` select another OpenCLIP model, `TAU` another temperature.

## Results

Retrieval is averaged over MS COCO, Flickr30k and Flickr8k. ZS-4 is the mean zero-shot top-1 accuracy over ImageNet-1k, -V2, -R and -Sketch. Mean over 3 seeds; ± is the standard deviation of gAP. For the sigmoid losses, $\tau$ (in cosine units) is the best of $\{10^{-5},10^{-4},10^{-3},10^{-2}\}$ by the retrieval gAP of one seed.

| Loss | $\tau$ | Retrieval gAP | mAP t→i | mAP i→t | IN-1k | ZS-4 |
|---|---|---|---|---|---|---|
| pretrained (no fine-tuning) | – | 29.8 | 58.6 | 52.4 | 59.6 | 54.6 |
| InfoNCE | learned | 39.1 ± 0.2 | 65.6 | 57.8 | 60.8 | 56.3 |
| SigLIP | learned | 40.4 ± 0.2 | 66.6 | 58.6 | 61.4 | 56.9 |
| CES | learned | 38.2 ± 0.4 | 64.7 | 57.9 | 58.7 | 54.1 |
| mSAP | $10^{-3}$ | 37.4 ± 0.4 | 65.5 | 57.7 | 60.0 | 55.3 |
| PNP-D<sub>s</sub> | $10^{-3}$ | 37.4 ± 0.6 | 65.2 | 57.3 | 60.2 | 55.6 |
| PNP-D<sub>q</sub>, $\alpha=4$ | $10^{-3}$ | 36.2 ± 0.7 | 64.8 | 57.2 | 58.9 | 54.4 |
| global PNP-D<sub>s</sub> | $10^{-4}$ | 41.1 ± 0.4 | 66.4 | **59.6** | 60.2 | 55.9 |
| global PNP-D<sub>q</sub>, $\alpha=1$ | $10^{-2}$ | 33.8 ± 1.0 | 61.6 | 54.4 | 52.3 | 49.1 |
| global PNP-D<sub>q</sub>, $\alpha=4$ | $10^{-2}$ | 26.2 ± 0.8 | 55.3 | 46.2 | 42.6 | 40.1 |
| **gSAP** | $10^{-5}$ | **41.7 ± 0.4** | **66.9** | 59.5 | **61.8** | **57.2** |

# Training CLIP from scratch

CLIP ViT-B/32 trained from scratch on CC12M for 32 epochs at a global batch of 2,304, with AdamW, learning rate $10^{-3}$, 10,000 warmup steps and cosine decay. Only the loss differs.

With two randomly initialized encoders, a matching pair starts at a random depth of the list, where plain gSAP gives it little gradient. We therefore start from the $-\log$ aggregation and anneal to gSAP with the Box-Cox family

$$L_\gamma=\frac{1}{\gamma}\Bigl(1-\frac{1}{P}\sum_p \mathrm{P}_p^{\,\gamma}\Bigr),$$

which is $-\frac{1}{P}\sum_p\log \mathrm{P}_p$ as $\gamma\to0$ and gSAP at $\gamma=1$. We use $\gamma=0$ for the first quarter of training, a linear ramp to 1 over the second quarter, and gSAP itself for the second half.

```bash
export TRAIN_DATA="/data/cc12m/cc12m-train-{0000..2175}.tar"

LOSS=gsap-anneal SEED=1 bash scripts/scratch.sh                # ours: -log -> gSAP
LOSS=gsap-log    SEED=1 bash scripts/scratch.sh                # -log throughout
LOSS=gsap        SEED=1 bash scripts/scratch.sh                # plain gSAP
LOSS=gsap        SEED=1 WARMUP=20000 bash scripts/scratch.sh   # plain gSAP, longer warmup
LOSS=infonce     SEED=1 bash scripts/scratch.sh
LOSS=siglip      SEED=1 bash scripts/scratch.sh
```

## Results

Same columns as above. Mean over 3 seeds, except the two plain gSAP rows (1 seed); ± is the standard deviation of gAP. $\tau=0.02$ for plain gSAP, its best, and $0.005$ for the last two rows.

| Loss | Retrieval gAP | mAP t→i | mAP i→t | IN-1k | ZS-4 |
|---|---|---|---|---|---|
| InfoNCE | 16.7 ± 0.2 | 44.0 | 34.8 | 33.2 | 31.7 |
| SigLIP | 16.7 ± 0.1 | 43.7 | 34.6 | **34.8** | 33.4 |
| gSAP | 10.9 | 35.5 | 27.0 | 29.9 | 27.2 |
| gSAP, 20k warmup steps | 11.2 | 36.8 | 28.1 | 30.3 | 27.9 |
| gSAP, $-\log$ throughout | 17.6 ± 0.2 | 44.0 | 34.5 | 34.3 | 33.3 |
| **gSAP, annealed** | **17.9 ± 0.6** | **44.7** | **35.0** | **34.8** | **33.9** |

# Evaluation

Zero-shot retrieval (gAP, mAP, Recall@k) and classification of one checkpoint:

```bash
CKPT=logs/ft-ViT-B-32-openai-gsap-seed1/checkpoints/epoch_5.pt DATA_ROOT=/data/clip_benchmark bash scripts/eval.sh
python eval/summarize.py results        # mean and std over seeds, in the columns of the tables above
```

Zero-shot video retrieval (MSR-VTT, MSVD, ActivityNet, with gAP) and video classification (Kinetics, UCF101, HMDB51) by frame averaging:

```bash
VIDEO_ROOT=/data/video PYTHONPATH=src python eval/eval_video_zeroshot.py \
    --run_name gsap_seed1 --checkpoint logs/ft-ViT-B-32-openai-gsap-seed1/checkpoints/epoch_5.pt --dataset msrvtt
```

# Reproducibility notes

- **Hardware.** The numbers above come from one node with 4 AMD MI250X GPUs (8 GPU dies, 288 pairs each), launched with SLURM and `srun`; [`scripts/lumi`](scripts/lumi) holds that setup. One fine-tuning run takes about 4 hours on such a node, one from-scratch run about 21 hours.
- **Launch.** `scripts/finetune.sh` and `scripts/scratch.sh` start the processes with `torchrun` by default, the standard OpenCLIP route. They pass exactly the options of our runs; the `torchrun` route itself is not the one we ran.
- **Precision.** We use bf16 mixed precision (`PRECISION=amp_bf16`); on the MI250X, fp16 fine-tuning diverges during warmup. With bf16 the similarity matrix has ties, so the sigmoid losses compute it in fp32 (`--sgap-fp32-matmul`).
- **Temperature.** `TAU` is in cosine units: the ranking losses act on cosine similarities (`--sgap-scale-mode raw`). In fine-tuning, $\tau=10^{-5}$ in these units equals $\tau=10^{-3}$ on similarities multiplied by CLIP's logit scale of 100, the setting written in the paper.
- **Cost.** The exact global losses compare every positive with all $B^2$ scores. `--sgap-shard` splits the positives across GPUs and `--sgap-chunk` bounds the memory.

# Project Structure

```
gsap/
├── gsap_loss.py                # Reference implementation of gSAP and of the loss family
├── src/
│   ├── open_clip/              # OpenCLIP models; loss.py holds SGAPLoss (all ranking losses)
│   └── open_clip_train/        # OpenCLIP training loop, with the loss options
├── scripts/
│   ├── finetune.sh             # Fine-tuning, one loss per run
│   ├── scratch.sh              # Training from scratch, one loss per run
│   ├── eval.sh                 # Zero-shot retrieval and classification of a checkpoint
│   └── lumi/                   # SLURM + srun launch on LUMI-G (AMD MI250X)
├── eval/
│   ├── clip_benchmark_gap.patch    # Adds gAP and mAP to CLIP_benchmark
│   ├── datasets_finetune.txt       # Evaluation sets of the tables
│   ├── summarize.py                # Mean and std over seeds
│   └── eval_video_zeroshot.py      # Zero-shot video retrieval and classification
├── tests/
│   ├── check_reference.py      # gsap_loss.py against the training loss
│   └── check_commands.py       # Every command of the scripts parses and builds its loss
├── requirements.txt
├── LICENSE
└── LICENSE.open_clip
```

# Citation

If you find gSAP useful in your research, please consider starring ⭐ the repository and citing 📚 the paper.

```bibtex
@article{psomas2026gsap,
    title={Global Average Precision for Representation Learning},
    author={Bill Psomas and Mohammad Mahdi and Michalis Thomas and Danda Pani Paudel and Giorgos Tolias and Giorgos Kordopatis-Zilos},
    journal={arXiv preprint arXiv:2610.09863},
    year={2026}
}
```

# License

This code is licensed under the MIT License, see [LICENSE](LICENSE). It builds on OpenCLIP, whose license is kept in [LICENSE.open_clip](LICENSE.open_clip).

# Acknowledgments

- Training code: [OpenCLIP](https://github.com/mlfoundations/open_clip)
- Evaluation: [CLIP_benchmark](https://github.com/LAION-AI/CLIP_benchmark)
- Compared losses: [Smooth-AP](https://arxiv.org/abs/2007.12163), [PNP](https://arxiv.org/abs/2102.04640), [CES](https://arxiv.org/abs/2011.08824), [SigLIP](https://arxiv.org/abs/2303.15343)

# Contact

For questions or issues, please open an issue on GitHub or contact Bill $\rightarrow$ vasileios.psomas@fel.cvut.cz.
