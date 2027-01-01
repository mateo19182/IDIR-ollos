# Benchmark details

One CSV per benchmark: `pair`, `used_for_design` (1 if it was used in [tuning rounds 1 or 2](../README.md#tuning)), `mean_px`, and `landmark_errors_px`, the error of every landmark in pixels of the moving image. `python benchmark.py all --score` turns them into the numbers below. A rerun overwrites the CSV, so `git diff benchmarks` shows any difference.

The errors behind the ablations, tuning and other methods' runs are in [`evidence/`](evidence).

## Comparison with published methods

| Benchmark | Pairs | Ours | Best comparison found |
|---|---|---|---|
| FIRE | 134 | **0.968** | [GPO](https://arxiv.org/abs/2508.16852) 0.938 on 133 pairs (ours 0.970 with its formula) |
| FIMD | 70 | **0.914** | [Lloves-García et al.](https://doi.org/10.1016/j.bspc.2026.111209) 0.854 |
| COph100 | 491 | **0.835** | SuperGlue 0.809, without vessel segmentation ([COph100](https://arxiv.org/abs/2501.02800)) |
| FLoRI21, 25 px | 14 | 0.400 | Lloves-García et al. 0.400 |
| FLoRI21, 100 px | 15 | 0.723 | [RetinaRegNet](https://arxiv.org/abs/2404.16017) **0.868** |

- COph100 uses SuperRetina's formula (success counted per landmark). Counted per pair, ours is 0.821.
- The 14 FLoRI21 pairs leave out Subject 2 image 2, as Lloves-García et al. do; on all 15 the score is 0.429. Their text does not make clear whether they align to the montage, as here, or to another photo of the subject, so that row may not compare the same pairs.
- Lloves-García et al. build wide-field mosaics, and registering a pair is one step of their system.

[MEMO](https://arxiv.org/abs/2309.14550) has 30 pairs, and its authors test on the 15 with odd numbers. We used those 15 in the second tuning round, but the version before it had never been run on MEMO:

| | Pairs | RMSE < 10 px | Max error < 10 px | Mean RMSE |
|---|---|---|---|---|
| VDD-Reg (trained on the even pairs) | odd, official test | 86.7% | 66.7% | 22.0 px |
| Ours, before using MEMO | odd, official test | **93.3%** | 86.7% | **4.7 px** |
| Ours, now | odd, official test | **93.3%** | **93.3%** | 10.0 px |
| Ours, before using MEMO | even, never used | 93.3% | 80.0% | 11.9 px |
| Ours, now | even, never used | 86.7% | 80.0% | 13.6 px |

Now is slightly worse on the unused half: one more pair, EMA030, ends in the wrong place. We have not isolated why.

### Methods run here

Released code, default settings, each scored with its own formula:

| Method | Pairs | Its score | Ours | Its mean error | Ours |
|---|---|---|---|---|---|
| RetinaRegNet | all 134 of FIRE | 0.901 | 0.968 | 2.99 px | 1.36 px |
| | 68 not used for tuning | 0.906 | 0.974 | 2.87 px | 1.22 px |
| GPO | its 28 sample pairs | 0.912 | 0.974 | 2.76 px | 1.15 px |
| | 18 not used for tuning | 0.907 | 0.971 | 2.90 px | 1.22 px |

RetinaRegNet used a community mirror of the Stable Diffusion 2.1 weights, since the official ones were removed; it reproduces its published 0.901.

## FIRE against the thesis

Median of the mean landmark errors, at 2912 px:

| Category | Unregistered | Thesis (ReLU) | Now | Score |
|---|---|---|---|---|
| S, high overlap (71) | 29 px | 69 px | 0.8 px | 0.993 |
| P, low overlap (49) | 785 px | 692 px | 1.3 px | 0.943 |
| A, anatomical change (14) | 44 px | 68 px | 2.0 px | 0.926 |
| All (134) | | | 1.0 px | 0.968 |

The landmarks of P37 are [known to be wrong](https://github.com/ruc-aimc-lab/SuperRetina/blob/main/data/README.md); it is included here.

## Does the implicit network matter?

Correcting what the quadratic map leaves over does matter:

| | FIRE | FIMD | COph100 | MEMO (30) | FLoRI21 (15) |
|---|---|---|---|---|---|
| Quadratic map only | 0.932 | 0.837 | 0.802 | 0.820 | 0.000 |
| With the network | 0.968 | 0.914 | 0.835 | 0.824 | 0.429 |

It does not have to be a network. With the previous version, on pairs not used for tuning and with the integrated AUC at 25 px, a spline tied on FIRE (0.944 against 0.945) and won on COph100 (0.777 against 0.725), while the network won on FIMD (0.898 against 0.881, all 70 pairs, 1 to 25 px score).

## Datasets

| Name | Download | Folder given to `--data` |
|---|---|---|
| `fire` | [FIRE](https://projects.ics.forth.gr/cvrl/fire/) (offline on 31 December 2026; [this copy](https://github.com/tester170/image-processing-data/releases/tag/datasets) has the same files) | contains `Images`, `Ground Truth` and `Masks` |
| `fimd` | [FIMD](https://ieee-dataport.org/documents/fundus-image-myopia-development-fimd-dataset) (account needed) | contains `01_r_t` to `70_r_t` |
| `coph100` | [COph100 labels](https://doi.org/10.6084/m9.figshare.27061084) and the [photos they refer to](https://doi.org/10.6084/m9.figshare.c.6626162.v1) | contains both, unzipped anywhere inside |
| `memo` | [MEMO](https://chiaoyiwang0424.github.io/MEMO/) | `ema/EMA001.png`..., `svp/OCTA001.png`... and the landmark table as `gt.csv` |
| `flori21` | [FLoRI21](https://ieee-dataport.org/open-access/flori21-fluorescein-angiography-longitudinal-retinal-image-registration-dataset) (account needed) | contains `Subject_1` to `Subject_5` |
