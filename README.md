# Aliñamento de imaxes oftalmolóxicas usando representacións neuronais implícitas

Implementation of retinal image registration using Implicit Neural Representations (INRs), based on the [IDIR framework](https://github.com/MIAGroupUT/IDIR).

## About

This repository contains the implementation code for adapting the IDIR framework for 2D retinal image alignment, developed as part of my computer science degree thesis.

[mateo19182/TFG](https://github.com/mateo19182/TFG) - Contains the written thesis and presentation slides.

## Results on FIRE

`python register_fire.py --data data/FIRE` registers all 134 pairs. Errors are mean landmark distances at 2912 px; landmarks are only used for scoring.

| Category | Unregistered | Thesis (ReLU) | `register_fire.py` | AUC@25 |
|---|---|---|---|---|
| S (71) | 29 px | 69 px | 0.9 px | 0.965 |
| P (49) | 785 px | 692 px | 1.5 px | 0.921 |
| A (14) | 44 px | 68 px | 2.3 px | 0.872 |
| All (134) | | | 1.1 px | 0.939 |

![Registered pairs by error threshold](figures/fire_before_after.png)

The thesis runs scored raw grey-level NCC, which mostly follows illumination fixed to the camera, so the true alignment often scored worse than not moving. The script:

1. removes local brightness and contrast, and scores only the overlap;
2. finds candidate rotations, scales and translations by exhaustive search;
3. lets image patches vote for their own displacement and fits a robust quadratic map to the votes, keeping the candidate most patches agree on;
4. trains the implicit network on what the quadratic map leaves over, with a folding penalty.

AUC@25 is the success curve integrated from 0 to 25 px. Settings were tuned on 66 pairs; the other 68 scored 0.946. The landmarks of P37 are [known to be wrong](https://github.com/ruc-aimc-lab/SuperRetina/blob/main/data/README.md); it is included here.

### Against published methods

Both rivals were run here with their released code and default settings, and are scored with their own formula. "Not tuned on" keeps only the pairs left out when choosing our settings.

| Rival | Pairs | Rival AUC@25 | Ours | Rival mean error | Ours |
|---|---|---|---|---|---|
| [RetinaRegNet](https://arxiv.org/abs/2404.16017) | all 134 | 0.901 | 0.962 | 2.99 px | 1.52 px |
| | 68 not tuned on | 0.906 | 0.969 | 2.87 px | 1.36 px |
| [GPO](https://arxiv.org/abs/2508.16852) | its 28 sample pairs | 0.912 | 0.967 | 2.76 px | 1.31 px |
| | 18 not tuned on | 0.907 | 0.963 | 2.90 px | 1.41 px |

RetinaRegNet used a community mirror of the Stable Diffusion 2.1 weights, since the official ones were removed; it reproduces its published 0.901. GPO publishes 0.938 on 133 pairs (without P37); ours scores 0.966 on those.

### Does the implicit network matter?

Same quadratic map, patch votes and loss, with only the model of the remaining deformation changed. AUC@25 (integrated) on pairs not used for tuning:

| Model | FIRE (68) | COph100 (206) |
|---|---|---|
| None (quadratic map only) | 0.922 | 0.711 |
| Implicit network (`register_fire.py`) | 0.945 | 0.725 |
| Gaussians | 0.946 | 0.770 |
| Spline | 0.944 | 0.777 |

Modelling the remaining deformation helps, but the implicit network has no advantage: the three tie on FIRE, and the spline and Gaussians are better on COph100. They were tuned over 12-13 settings each on separate pairs; the network's best tuned setting scored 0.945 and 0.728.

### Infant retinas

On [COph100](https://arxiv.org/abs/2501.02800) (491 pairs of infant retinas, different camera) it scores 0.810 with SuperRetina's AUC formula, level with the best published 0.809 without vessel segmentation (SuperGlue). The search was tuned on half of the patients; the other half scores 0.744, up from 0.695 with the previous search. 10 of the 491 pairs end above 25 px.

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
