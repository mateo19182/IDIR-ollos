# Aliñamento de imaxes oftalmolóxicas usando representacións neuronais implícitas

Implementation of retinal image registration using Implicit Neural Representations (INRs), based on the [IDIR framework](https://github.com/MIAGroupUT/IDIR).

## About

This repository contains the implementation code for adapting the IDIR framework for 2D retinal image alignment, developed as part of my computer science degree thesis.

[mateo19182/TFG](https://github.com/mateo19182/TFG) - Contains the written thesis and presentation slides.

## Results on FIRE

`python register_fire.py --data data/FIRE` registers all 134 pairs. Errors are mean landmark distances at 2912 px; landmarks are only used for scoring.

| Category | Unregistered | Thesis (ReLU) | `register_fire.py` | AUC@25 |
|---|---|---|---|---|
| S (71) | 29 px | 69 px | 1.2 px | 0.948 |
| P (49) | 785 px | 692 px | 2.1 px | 0.805 |
| A (14) | 44 px | 68 px | 4.7 px | 0.751 |

![Registered pairs by error threshold](figures/fire_before_after.png)

The thesis runs scored raw grey-level NCC, which mostly follows illumination fixed to the camera, so the true alignment often scored worse than not moving. The script removes local brightness and contrast, scores only the overlap, finds a global transform first and lets the network refine it.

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
