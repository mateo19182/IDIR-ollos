# Evidence

The errors behind the ablations, tuning and comparisons in the READMEs. `python benchmarks/evidence/check.py` recomputes those numbers, without a GPU or images.

| File | What it holds |
|---|---|
| `quadratic_only.csv` | the current method without the network, all 740 pairs |
| `round1.csv` | the version after tuning round 1, with each model of what the quadratic map leaves over: none, network, spline or Gaussians |
| `grid.csv` | the settings tried for those models on 33 FIRE and 36 COph100 tuning pairs: 12 for the network, 13 for the spline and 12 for the Gaussians |
| `sensitivity.csv` | one setting halved or doubled at a time, and another random seed (`seed2`), on 24 pairs |
| `retinaregnet_fire.csv`, `gpo_fire.csv` | our runs of other methods' code |
| `thesis_fire.csv` | the thesis and no registration; the thesis run has no result for S71 |

Errors are in pixels of the moving image, rounded to 0.001. Two scores after round 1 differ by 0.001 from the main README: COph100 (0.775) by this rounding, and FIRE (0.968) because it is another run of the same version.

## Scripts

`scripts/` is a record of what ran, not maintained code; only the paths have changed, and they have not been run again since. The exceptions are the figure scripts: `fire_before_after.py` was rewritten to read these CSVs and draws the same image, and `why_it_failed.py` needs FIRE in `data/FIRE`.

| Script | Needs |
|---|---|
| `residual_models.py`, `round1_*.py` | `ROUND1`: a checkout of `70fa370`, the version after round 1 |
| `retinaregnet_fire.py` | [RetinaRegNet](https://github.com/mirthAI/RetinaRegNet) at `6e6307d` in `dl/rrn`, and the Stable Diffusion 2.1 weights from `sd2-community` in `hf` |
| `gpo_fire.py` | [GPO](https://github.com/xintian-99/GPOreg) at `eebf952` in `dl/gpo/repo` |
| `sensitivity.py` | the datasets in `data/`, as in [the dataset table](../README.md#datasets), with folder names in capitals |

Apart from the figure scripts, all read their inputs from the folder in `WORK`. `dev.json` and `coph_dev.json` there are the `fire` and `coph100_patients` lists of [`design_pairs.json`](../design_pairs.json).
