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

COph100 uses SuperRetina's formula (success counted per landmark). The 14 FLoRI21 pairs leave out Subject 2 image 2, as Lloves-García et al. do; on all 15 the score is 0.429.

On the 15 official test pairs of [MEMO](https://arxiv.org/abs/2309.14550) (two different angiography techniques), none used for design:

| | RMSE < 10 px | Max error < 10 px | Mean RMSE |
|---|---|---|---|
| Ours | 86.7% | **80.0%** | **13.6 px** |
| VDD-Reg (trained) | 86.7% | 66.7% | 22.0 px |
| Our previous version | 93.3% | 86.7% | 4.7 px |

**Limits.** Settings were chosen on some pairs of FIRE, FIMD, COph100 and MEMO and on all of FLoRI21, and earlier versions had already been scored on most of the rest, so these are not blind tests. When the global map lands in the wrong place the network cannot recover: this happens on 2 of 15 FLoRI21 pairs, 3 of 30 MEMO pairs and some of the 13 COph100 pairs above 25 px. MEMO is worse than with our previous version, and we have not isolated why. A pair takes about 22 s on a shared RTX 3090.

`python register_fire.py --data data/FIRE` reproduces FIRE. The loaders for the other benchmarks are not in this repository.

### FIRE against the thesis

Median of the mean landmark distances, at 2912 px:

| Category | Unregistered | Thesis (ReLU) | `register_fire.py` | Score |
|---|---|---|---|---|
| S (71) | 29 px | 69 px | 0.8 px | 0.993 |
| P (49) | 785 px | 692 px | 1.3 px | 0.943 |
| A (14) | 44 px | 68 px | 2.0 px | 0.926 |
| All (134) | | | 1.0 px | 0.968 |

![Registered pairs by error threshold](figures/fire_before_after.png)

The script prints the integrated AUC@25 instead, which is stricter: 0.945 overall. The landmarks of P37 are [known to be wrong](https://github.com/ruc-aimc-lab/SuperRetina/blob/main/data/README.md); it is included here.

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
