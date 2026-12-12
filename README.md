# Finding the right MIND set

**Meta-learning self-similarity descriptors through differentiable optimisation for accurate and generalisable registration**

Mattias P. Heinrich, Institute of Medical Informatics, University of Lübeck — MIDL 2027 (under review)

![Overview](docs/figures/overview.png)

Learned registration features often gain in-domain accuracy at the cost of generalisation, so hand-crafted descriptors such as MIND remain competitive on unseen data. This repository contains a registration method that learns *which* self-similarity features to match at each optimisation level, by meta-learning a small adapter through a differentiable Gauss–Newton optimiser. It stays close to MIND out of domain while clearly improving in-domain accuracy.

## Method

1. **Self-similarity bank.** Each image is described by a fixed bank of 120 MIND-SSC channels: 12 self-similarity pairs at five dilations (1, 2, 3, 4, 6) and two patch radii (1, 2), average-pooled to half resolution.
2. **Learned mixing with FiLM.** One light head per optimisation level gates and mixes the bank into a 16-channel descriptor (120 → 32 → 16, about 4.5k parameters per head). The heads are modulated voxel-wise (FiLM) by a context encoder that sees the whole image (0.68M parameters). The descriptor norm is fixed per voxel, so the network changes *what* is matched, not how strongly.
3. **Differentiable Gauss–Newton.** The descriptors drive a coarse-to-fine registration on cubic B-spline grids (control-point spacings 128, 64, 32, 24, 16 and 12 mm) with only 2–3 Gauss–Newton steps per level (15 in total). Each step solves (BᵀHB + λ_ℓR + μI) Δφ = −(Bᵀg + λ_ℓRφ), by dense Cholesky on coarse grids and matrix-free block-Jacobi PCG on fine grids.
4. **Meta-learning through the optimiser.** Gradients are backpropagated through all steps and levels by one adjoint linear solve per step (no unrolled iterations, no stored factorisations). The mixing heads, the context encoder and the per-level regularisation weights λ_ℓ are trained with weak supervision only: soft Dice of organ labels for abdominal CT, automatically computed keypoints for lung CT, plus a folding penalty.
5. **Inference.** Forward and backward registration with 15 inverse-consistency iterations, about 7–8 s per abdominal pair on an RTX A4000, with near-zero folding.

## Setting and results

| | Training data | Evaluated on |
|---|---|---|
| Abdominal model | AbdomenCTCT scans 1–20 (380 ordered inter-patient pairs), organ labels | AbdomenCTCT validation 21–30 and official test set; unseen liverDIR (40 intra-patient liver CT pairs) and Abdominal-DIR-QA (30 pairs, vessel-bifurcation landmarks), applied unchanged |
| Lung model | NLST pairs 100–110 (Learn2Reg keypoints) and 8 EMPIRE10 pairs (corrField correspondences), no manual annotation | DIR-Lab COPD (10 inhale/exhale pairs, 300 manual landmarks each), no COPD data in training |

Official AbdomenCTCT test set (Dice over the 7 labelled training organs) and landmark TRE (mm) on the unseen benchmarks:

| | AbdomenCTCT test Dice₇ (%) | liverDIR TRE | DIR-QA TRE | COPD TRE |
|---|---|---|---|---|
| Initial (pre-aligned) | 30.5 | 9.54 | 11.68 | 8.07 |
| MIND-12 + our solver | 54.0 | 1.14 | 4.03 | 1.44 |
| uniGradICON + 50 IO steps | 60.0 | 1.54 | 4.97 | 1.40 |
| anatomix + conv-LoRA (our solver) | 73.2 | 2.28 | 5.22 | – |
| **Ours** | 58.0 | 1.20 | 4.06 | 1.27 |
| **Ours + anatomix, joint** | **74.1** | 1.48 | 5.10 | – |

Semantic foundation features (anatomix) maximise in-domain label overlap but transfer less well to the unseen intra-patient benchmarks. Our self-similarity descriptor balances both. Training it jointly with anatomix features gives the best in-domain accuracy while keeping much of the robustness. See the paper for all baselines, ablations and statistics.

![Abdominal validation pair](docs/figures/abdomen_pair.png)
*AbdomenCTCT validation pair 30 ← 24 (coronal): fixed labels as fill, propagated moving labels as contours (blue: liver, orange: kidneys, green: stomach, red: aorta, purple: spleen); Dice and landmark TRE of this pair at the bottom.*

![COPD](docs/figures/copd.png)
*DIR-Lab COPD: case 2 before and after registration, and the cumulative landmark TRE over all ten cases.*

![In-domain vs out-of-domain accuracy](docs/figures/in_vs_out_of_domain.png)
*Official AbdomenCTCT test Dice against landmark TRE on liverDIR and DIR-QA.*

## Installation

```bash
git clone https://github.com/mattiaspaul/right_mindset && cd right_mindset
pip install -r requirements.txt        # torch, numpy, scipy, nibabel
```

The two anatomix-based models additionally need the [anatomix](https://github.com/neel-dey/anatomix) code (`export MINDSET_ANATOMIX=/path/to/anatomix`) and `huggingface_hub`. Their weights are rebuilt from the released `anatomix-dev` weights, which are downloaded from Hugging Face (see [Weights](#weights)).

## Registering a pair

```python
from mindset.registration import load_model, register
from mindset.toolbox.grid import warp

model, cfg = load_model('weights/abdomen_A_gnonly.pth', 'cuda')
cfg.solver = 'cg'
# img_fixed, img_moving: HU volumes (numpy, X x Y x Z) on the same isotropic grid, here 2 mm (as AbdomenCTCT)
u = register(model, cfg, img_fixed, img_moving, spacing=2.0)   # (1, 3, X, Y, Z), voxels: x -> x + u(x)
# warp a moving volume (torch tensor 1 x 1 x X x Y x Z on the same device) with warp(volume, u)
```

For lung CT, replace the intensities outside the lung masks by the nearest lung intensity (`mindset.features.lung_fill`) and use the extended schedule of the paper: `cfg = cfg.modified(steps=[6, 6, 6, 4, 4, 4, 4, 4], extra_levels=['4:3'])` with `weights/lung_gnonly.pth`, at 1.2 mm.

## Weights

| File | Model | Trained parameters | Size |
|---|---|---|---|
| `weights/abdomen_A_gnonly.pth` | Ours, abdomen | 0.72M | 2.7 MB |
| `weights/lung_gnonly.pth` | Ours, lung | 0.72M | 2.7 MB |
| `weights/abdomen_anatomix_lora16_slim.pth` | anatomix-dev + conv-LoRA (rank 16), our solver | 3.1M | 12.6 MB |
| `weights/abdomen_fusion_e2e_slim.pth` | Ours + anatomix, joint | 3.9M | 15.5 MB |

Each file stores the architecture, the weights and the learned per-level λ_ℓ. The anatomix-based files are *slim*: they leave out the frozen anatomix-dev backbone (94M parameters, identical to the released weights) and store a SHA-256 of those tensors instead. `load_model` rebuilds the backbone from the released weights and checks the hash. The paper evaluates both anatomix-based models with the learned λ_ℓ × 3 (`--lam_mult 3`), which matches the folding of our model on the validation scans.

## Data

No image data are included. The experiments use publicly available datasets:
- AbdomenCTCT and NLST from the [Learn2Reg challenge](https://learn2reg.grand-challenge.org/);
- [EMPIRE10](https://empire10.grand-challenge.org/);
- [DIR-Lab COPDgene](https://www.dir-lab.com/);
- liverDIR (Zhang et al., 2024) and Abdominal-DIR-QA (Criscuolo et al., 2025).

Locations are set in `mindset/paths.py`: raw data under `$MINDSET_DATA` (default `~/data`), derived data and results under `$MINDSET_RESULTS`. Preprocessing additionally uses TotalSegmentator (landmarks, organ and lung masks) and corrField (EMPIRE10 training correspondences).

## Reproducing the paper

```bash
export MINDSET_DATA=/path/to/data MINDSET_RESULTS=/path/to/output
GPU=0 bash scripts/1_preprocess.sh   # landmarks, masks and pair caches (see each script in preprocessing/)
GPU=0 bash scripts/2_train.sh        # abdominal and lung models, anatomix + LoRA, joint model
GPU=0 bash scripts/3_evaluate.sh     # released weights; W=$MINDSET_RESULTS/runs evaluates your own runs
python tests/test_solvers.py         # adjoint gradients of both solvers against plain autograd
```

The abdominal model trains in about 4 h on an RTX A4000 (10 GB); the joint model needs about 34 GB of GPU memory.

## Layout

```
mindset/
  features/        MIND-SSC and the 120-channel SSC bank; lung fill
  models/          stage-wise descriptor network with FiLM context encoder; MIND-12; anatomix + conv-LoRA; joint model
  toolbox/         B-splines, sampling/warping, Gauss-Newton solvers with adjoint backward (Cholesky, PCG)
  registration/    Gauss-Newton levels, model loading/saving, register() with inverse consistency
  evaluation/      Dice, landmark TRE, folding
  data/            AbdomenCTCT split and the pair-cache format of the other datasets
training/          train_abdomen.py, train_lung.py
evaluation/        eval_abdomen.py (AbdomenCTCT 21-30), eval_cache.py (liverDIR, DIR-QA, COPD)
preprocessing/     raw data -> landmarks, masks and pair caches
scripts/           reproduction scripts; slim_lora.py converts full conv-LoRA checkpoints to slim ones
weights/           released models
```

## Licence

Copyright (c) 2026 Mattias Heinrich. All rights reserved; see [LICENSE](LICENSE). Please contact the author for any use beyond reproducing the results of the paper.

## Citation

```bibtex
@inproceedings{heinrich2027mindset,
  title     = {Finding the right {MIND} set -- meta-learning self-similarity descriptors through differentiable
               optimisation for accurate and generalisable registration},
  author    = {Heinrich, Mattias P.},
  booktitle = {Medical Imaging with Deep Learning (MIDL), under review},
  year      = {2027}
}
```
