# Thesis code (2025)

The code and figures of the original thesis, kept for reference. The current method is [`register.py`](../register.py), and [the main README](../README.md) explains what was wrong here.

It includes later fixes to the objective, the deformation plot and the folding penalty. The code exactly as handed in is [commit `a8aeab6`](https://github.com/mateo19182/IDIR-ollos/tree/a8aeab6).

```bash
cd thesis
python run.py                          # settings are at the top of the file
PYTHONPATH=. python run/run_bs.py      # one script per experiment
```

The versions used are in `requirements.txt` (plus `pytorch_msssim`). It expects the datasets in `thesis/data/FIRE` and `thesis/data/RFMID`.

| | |
|---|---|
| `models/`, `networks/`, `objectives/` | IDIR adapted to 2D |
| `run.py`, `run/` | the experiments |
| `visualization/`, `figures/` | plots and their scripts |
| `utils/` | loading, sampling and evaluation |
