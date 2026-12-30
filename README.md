# Aliñamento de imaxes oftalmolóxicas usando representacións neuronais implícitas

Implementation of retinal image registration using Implicit Neural Representations (INRs), based on the [IDIR framework](https://github.com/MIAGroupUT/IDIR).

## About

This repository contains the implementation code for adapting the IDIR framework for 2D retinal image alignment, developed as part of my computer science degree thesis.

[mateo19182/TFG](https://github.com/mateo19182/TFG) - Contains the written thesis and presentation slides.

## Results on FIRE

`python register_fire.py --data data/FIRE` registers all 134 pairs. Errors are mean landmark distances at 2912 px; landmarks are only used for scoring.

| Category | Unregistered | Thesis (ReLU) | `register_fire.py` | AUC@25 |
|---|---|---|---|---|
| S (71) | 29 px | 69 px | 0.8 px | 0.965 |
| P (49) | 785 px | 692 px | 1.6 px | 0.922 |
| A (14) | 44 px | 68 px | 2.4 px | 0.875 |
| All (134) | | | 1.1 px | 0.940 |

![Registered pairs by error threshold](figures/fire_before_after.png)

The thesis runs scored raw grey-level NCC, which mostly follows illumination fixed to the camera, so the true alignment often scored worse than not moving. The script:

1. removes local brightness and contrast, and scores only the overlap;
2. finds candidate rotations and translations by exhaustive search;
3. lets image patches vote for their own displacement and fits a robust quadratic map to the votes;
4. trains the implicit network on what the quadratic map leaves over, with a folding penalty.

AUC@25 is the success curve integrated from 0 to 25 px. For reference, RetinaRegNet reports 0.901 ([paper](https://arxiv.org/abs/2404.16017)). Settings were tuned on 66 pairs; the other 68 scored 0.946. The landmarks of P37 are [known to be wrong](https://github.com/ruc-aimc-lab/SuperRetina/blob/main/data/README.md); it is included here.

On [COph100](https://arxiv.org/abs/2501.02800) (491 pairs of infant retinas, different camera, same settings) it scores 0.764 with SuperRetina's AUC formula, below the best published 0.809 without vessel segmentation (SuperGlue). Median error is 3.8 px at 640 px, but 37 pairs end above 25 px, mostly because the global search picks the wrong position.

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
