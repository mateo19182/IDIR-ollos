# Aliñamento de imaxes oftalmolóxicas usando representacións neuronais implícitas

Implementation of retinal image registration using Implicit Neural Representations (INRs), based on the [IDIR framework](https://github.com/MIAGroupUT/IDIR).

## About

This repository contains the implementation code for adapting the IDIR framework for 2D retinal image alignment, developed as part of my computer science degree thesis.

[mateo19182/TFG](https://github.com/mateo19182/TFG) - Contains the written thesis and presentation slides.

## Results

One method with one set of settings, and no training data: the network is fitted from scratch to each pair. The score is the mean success rate at 1, 2, ..., 25 px, where a pair succeeds if its mean landmark error is within the threshold. Landmarks never enter the registration.

| Benchmark | Pairs | Ours | Pairs not used for design | Best comparison found |
|---|---|---|---|---|
| FIRE, colour photos | 134 | **0.968** | 0.974 (68) | [GPO](https://arxiv.org/abs/2508.16852) 0.938 on 133 pairs (ours 0.970 with its formula) |
| FIMD, different cameras | 70 | **0.914** | 0.913 (56) | [Lloves-García et al.](https://zenodo.org/records/18400007) 0.854 |
| [COph100](https://arxiv.org/abs/2501.02800), infants | 491 | **0.835** | 0.786 (206) | SuperGlue 0.809, without vessel segmentation |
| FLoRI21, ultra-widefield angiography | 14 | 0.400 | none | Lloves-García et al. 0.400 |
| FLoRI21 at 100 px | 15 | 0.723 | none | [RetinaRegNet](https://arxiv.org/abs/2404.16017) **0.868** |

COph100 uses SuperRetina's formula (success counted per landmark). The 14 FLoRI21 pairs leave out Subject 2 image 2, as Lloves-García et al. do; on all 15 the score is 0.429. Their text does not make clear whether they align to the montage, as here, or to another photo of the subject, so that row may not compare the same pairs.

On the 15 official test pairs of [MEMO](https://arxiv.org/abs/2309.14550) (two different angiography techniques), none used for design:

| | RMSE < 10 px | Max error < 10 px | Mean RMSE |
|---|---|---|---|
| Ours | 86.7% | **80.0%** | **13.6 px** |
| VDD-Reg (trained) | 86.7% | 66.7% | 22.0 px |
| Our previous version | 93.3% | 86.7% | 4.7 px |

**Limits.** Settings were chosen on some pairs of FIRE, FIMD, COph100 and MEMO and on all of FLoRI21, and earlier versions had already been scored on most of the rest, so these are not blind tests. When the global map lands in the wrong place the network cannot recover: this happens on 2 of 15 FLoRI21 pairs, 3 of 30 MEMO pairs and some of the 13 COph100 pairs above 25 px. MEMO is worse than with our previous version, and we have not isolated why. A pair takes about 22 s on a shared RTX 3090.

### Replicate it

```bash
pip install torch==2.5.1 numpy==1.26.4 opencv-python-headless==4.11.0.86
python benchmark.py all --score                              # tables from the committed errors, no GPU or images
python benchmark.py fimd --data data/FIMD --jobs 4           # registers every pair again, then scores
```

The settings are fixed in `register.py` and are the same for every benchmark. [`benchmarks/`](benchmarks) holds the error of every landmark in every pair, and `design_pairs.json` lists the pairs that guided the design. A rerun overwrites the CSV, so `git diff benchmarks` shows any difference.

| Name | Download | Folder given to `--data` |
|---|---|---|
| `fire` | [FIRE](https://projects.ics.forth.gr/cvrl/fire/) | contains `Images`, `Ground Truth` and `Masks` |
| `fimd` | [FIMD](https://ieee-dataport.org/documents/fundus-image-myopia-development-fimd-dataset) (account needed) | contains `01_r_t` to `70_r_t` |
| `coph100` | [COph100 labels](https://doi.org/10.6084/m9.figshare.27061084) and the [photos they refer to](https://doi.org/10.6084/m9.figshare.c.6626162.v1) | contains both, unzipped anywhere inside |
| `memo` | [MEMO](https://chiaoyiwang0424.github.io/MEMO/) | `ema/EMA001.png`..., `svp/OCTA001.png`... and the landmark table as `gt.csv` |
| `flori21` | [FLoRI21](https://ieee-dataport.org/open-access/flori21-fluorescein-angiography-longitudinal-retinal-image-registration-dataset) (account needed) | contains `Subject_1` to `Subject_5` |

### FIRE against the thesis

Median of the mean landmark distances, at 2912 px:

| Category | Unregistered | Thesis (ReLU) | `register.py` | Score |
|---|---|---|---|---|
| S (71) | 29 px | 69 px | 0.8 px | 0.993 |
| P (49) | 785 px | 692 px | 1.3 px | 0.943 |
| A (14) | 44 px | 68 px | 2.0 px | 0.926 |
| All (134) | | | 1.0 px | 0.968 |

![Registered pairs by error threshold](figures/fire_before_after.png)

The landmarks of P37 are [known to be wrong](https://github.com/ruc-aimc-lab/SuperRetina/blob/main/data/README.md); it is included here.

### Rivals run here

Released code, default settings, each scored with its own formula:

| Rival | Pairs | Rival score | Ours | Rival mean error | Ours |
|---|---|---|---|---|---|
| [RetinaRegNet](https://arxiv.org/abs/2404.16017) | all 134 | 0.901 | 0.968 | 2.99 px | 1.36 px |
| | 68 not used for design | 0.906 | 0.974 | 2.87 px | 1.22 px |
| [GPO](https://arxiv.org/abs/2508.16852) | its 28 sample pairs | 0.912 | 0.974 | 2.76 px | 1.15 px |
| | 18 not used for design | 0.907 | 0.971 | 2.90 px | 1.22 px |

RetinaRegNet used a community mirror of the Stable Diffusion 2.1 weights, since the official ones were removed; it reproduces its published 0.901.

## Method

The thesis runs scored raw grey-level NCC, which mostly follows illumination fixed to the camera, so the true alignment often scored worse than not moving. The script:

1. removes local brightness and contrast, and scores only the overlap;
2. searches rotations of ±40°, zooms from half to double and every translation, and keeps 48 candidates;
3. lets image patches vote for their own displacement, and counts a vote only if at least 3 of its 8 nearest neighbours agree;
4. fits a robust quadratic map to the votes, the [classic model](https://doi.org/10.1109/34.990136) for the curved retina, and keeps the candidate with the most local agreement and image similarity;
5. trains the implicit network on what the quadratic map leaves over, coarse to fine, with a folding penalty.

### Does the implicit network matter?

Correcting what the quadratic map leaves over does matter:

| | FIRE | FIMD | COph100 | MEMO (30) | FLoRI21 (15) |
|---|---|---|---|---|---|
| Quadratic map only | 0.932 | 0.837 | 0.802 | 0.820 | 0.000 |
| With the network | 0.968 | 0.914 | 0.835 | 0.824 | 0.429 |

It does not have to be a network. With the previous version, on pairs not used for tuning and with the integrated AUC@25, a spline tied on FIRE (0.944 against 0.945) and won on COph100 (0.777 against 0.725), while the network won on FIMD (0.898 against 0.881, all 70 pairs, 1 to 25 px score).

## Reference

Implicit Neural Representations for Deformable Image Registration MIDL 2022 paper:

```bibtex
@inproceedings{wolterink2021implicit,
  title={Implicit Neural Representations for Deformable Image Registration},
  author={Wolterink, Jelmer M and Zwienenberg, Jesse C and Brune, Christoph},
  booktitle={Medical Imaging with Deep Learning 2022},
  year={2022},
  url={https://openreview.net/forum?id=BP29eKzQBu3}
}
```
