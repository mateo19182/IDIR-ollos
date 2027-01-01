# Retinal image registration with implicit neural representations

Aligns two photos of the same retina. It started as my bachelor thesis at the Universidade da Coruña (2025), *[Aliñamento de imaxes oftalmolóxicas usando representacións neuronais implícitas](https://hdl.handle.net/2183/45588)*, which adapted [IDIR](https://github.com/MIAGroupUT/IDIR) to 2D retinal images with poor results. This is what was wrong, and a version that works.

![Registered FIRE pairs by error threshold, thesis against now](figures/fire_before_after.png)

## Results

The same settings for the five benchmarks, and no training data: the network is fitted from scratch to each pair.

| Benchmark | Images | Pairs | Score | Pairs not used for tuning |
|---|---|---|---|---|
| [FIRE](https://www.aivojournal.com/index.php/AIVO/article/view/42) | colour photos | 134 | 0.968 | 0.974 (68 pairs) |
| [FIMD](https://ieee-dataport.org/documents/fundus-image-myopia-development-fimd-dataset) | different cameras | 70 | 0.914 | 0.913 (56) |
| [COph100](https://arxiv.org/abs/2501.02800) | infants | 491 | 0.835 | 0.786 (206) |
| [MEMO](https://chiaoyiwang0424.github.io/MEMO/) | two angiography techniques | 15 (official test) | 14 of 15 with RMSE < 10 px | 13 of the other 15 |
| [FLoRI21](https://ieee-dataport.org/open-access/flori21-fluorescein-angiography-longitudinal-retinal-image-registration-dataset) | ultra-widefield angiography | 15 | 0.723 (up to 100 px) | none |

The score is the usual AUC at 25 px: the share of pairs with a mean landmark error within 1, 2, ..., 25 px, averaged. COph100 counts landmarks instead of pairs, as its authors do. Landmarks are only used to score.

[`benchmarks/`](benchmarks) has the error of every landmark, the comparison with published methods and the ablations.

## What was wrong

The thesis compared grey levels. Lighting is fixed to the camera, not to the retina, so the correct alignment often scored no better than not moving at all (worse in 72 of the 134 FIRE pairs). And with little overlap, the network started too far away to find the way.

![Similarity on the way from not moving to the correct alignment](figures/why_it_failed.png)

## How it works now

1. **Normalise contrast.** Remove local brightness and contrast, and compare only where the images overlap.
2. **Search globally.** Try rotations of ±40°, zooms from half to double and every translation, and keep 48 candidates.
3. **Match blocks.** Each patch looks for its best match nearby ([block matching](https://doi.org/10.1007/978-3-540-40899-4_57)). A match counts only if at least 3 of its 8 neighbours moved the same way, an idea close to [GMS](https://doi.org/10.1109/cvpr.2017.302).
4. **Fit a quadratic map** with RANSAC, the [classic model](https://doi.org/10.1109/34.990136) for the curved retina, and keep the best candidate.
5. **Refine with the implicit network**, which learns what the quadratic map leaves over, coarse to fine, with a penalty against folding.

The pieces are known; the network is not essential either, since [a spline in its place gives similar results](benchmarks/README.md#does-the-implicit-network-matter).

## Tuning

Settings were chosen by hand, trying a few changes at a time, and are the same for every benchmark:

| Round | Pairs looked at | Versions tried |
|---|---|---|
| 0. Find what was wrong | up to all 134 of FIRE | about 10 |
| 1. Design | 66 of FIRE; then 28 COph100 patients to widen the search | about 20 |
| 2. One method for all five | 90: 22 FIRE, 24 COph100, 14 FIMD, 15 MEMO, 15 FLoRI21 | 15 |

There was also one small grid of 12 network settings, on 33 FIRE and 36 COph100 pairs from round 1; it kept the values already in use.

Round 2 only made a large difference on FLoRI21. On the pairs not used in rounds 1 and 2:

| | FIRE (68) | FIMD (56) | COph100 (206) | MEMO (15) | FLoRI21 (all 15 used) |
|---|---|---|---|---|---|
| After round 1 | 0.969 | 0.895 | 0.776 | 0.856 | 0.053 |
| After round 2 | 0.974 | 0.913 | 0.786 | 0.805 | 0.429 |

FIMD, MEMO and FLoRI21 had never been used when round 1 ended, so their first row is a result with no tuning on them.

The exact values matter little. Halving or doubling one setting at a time, on 24 pairs not used in rounds 1 and 2 (6 each from FIRE, FIMD, COph100 and MEMO), against a score of 0.855 with the settings as they are:

| Setting | Halved | Doubled |
|---|---|---|
| Contrast window | 0.853 | 0.820 |
| Neighbours that must agree | 0.858 | 0.852 |
| How closely they must agree | 0.855 | 0.857 |
| Patch size | 0.850 | 0.890 |
| Network smoothness | 0.855 | 0.855 |

The two larger changes are one pair each: FIRE P43 is lost with the wider contrast window, and MEMO EMA030 is recovered with larger patches. This only measures sensitivity; no setting was changed because of it.

These are not blind tests: earlier versions had been scored on the unused pairs, so their totals were known before the end. [`design_pairs.json`](benchmarks/design_pairs.json) lists the pairs used in rounds 1 and 2.

## Replicate it

```bash
pip install -r requirements.txt
python benchmark.py all --score                      # scores the saved errors: no GPU or images needed
python benchmark.py fire --data data/FIRE --jobs 4   # registers every pair again, then scores
```

Downloads and folder layouts are in [`benchmarks/README.md`](benchmarks/README.md#datasets). A pair takes about 22 s on a shared RTX 3090.

To register your own images (uint8 BGR arrays, and masks with 1 inside the photo):

```python
from register import normalise, register

phi = register(normalise(fixed, fixed_mask, "cuda"), normalise(moving, moving_mask, "cuda"))
# phi maps points of the fixed image to the moving one; both run from -1 to 1 over the longest side
```

## Limits

- If the global search lands in the wrong place, nothing later recovers it: 2 of 15 FLoRI21 pairs, 3 of 30 MEMO pairs and some of the 13 COph100 pairs above 25 px.
- In ultra-widefield images the centre aligns well and the edges do not; [RetinaRegNet](https://arxiv.org/abs/2404.16017) does better on FLoRI21 (0.868 against 0.723).
- On the COph100 pairs not used for tuning (0.786) it is below SuperGlue's published 0.809, which covers all pairs.

## Files

| | |
|---|---|
| [`register.py`](register.py) | the method |
| [`benchmark.py`](benchmark.py) | runs and scores the five benchmarks |
| [`benchmarks/`](benchmarks) | saved results, comparisons, datasets |
| [`thesis/`](thesis) | the original thesis code and figures |

The written thesis and slides are in [mateo19182/TFG](https://github.com/mateo19182/TFG).

Based on Wolterink, Zwienenberg and Brune, [Implicit Neural Representations for Deformable Image Registration](https://proceedings.mlr.press/v172/wolterink22a.html), MIDL 2022.
