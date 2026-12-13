# A Conditional Normalizing Flow Prior for Auroral Electron Energy Spectra

[![arXiv](https://img.shields.io/badge/arXiv-2611.40211-b31b1b.svg)](https://arxiv.org/abs/2611.40211)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**9th Workshop on Machine Learning and the Physical Sciences (ML4PS 2026)**

This repository contains the official implementation of our conditional normalizing
flow prior for auroral electron energy spectra. The model learns a distribution over
19-channel DMSP SSJ measurements, conditioned on magnetic latitude, magnetic local
time and the planetary Kp index.

The scripts and notebooks reproduce the dataset, training procedure and evaluations
presented in the paper.

## Installation

The code was tested with Python 3.10.12.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install ipykernel pytest
```

`requirements.txt` installs the CUDA 12.6 build of PyTorch. For an installation on CPU
only, replace its index URL with `https://download.pytorch.org/whl/cpu`.

## Dataset preparation

The commands below run from this directory in the given order, since
`build_ssj_dataset.py` needs the CDF files and the notebooks need the Kp files under
`dataset/geomag/`.

```bash
# 1. Geomagnetic indices (OMNI2 hourly), about 38 MB downloaded and 1 MB stored.
python download_kp.py --years 2003 2004 2005 2006 2007 2008 2009 2010 2011 2012 2013 2014

# 2. The 240 satellite-days listed in download_plan.csv, about 3.4 GB of CDF files.
python download_ssj_cdf.py --plan download_plan.csv

# 3. Conversion to one npz file per satellite-day, about 0.9 GB.
python build_ssj_dataset.py --data-dir dmsp_ssj_cdf --out-dir dataset
```

`download_plan.csv` is the output of

```bash
python pick_days.py --per-year 10 --out download_plan.csv
```

which takes 10 days per satellite-year from the CDAWeb listings, stratified over the
maximum Kp of each day with the Kp files of step 1. When run before step 3, this command
reproduces the shipped file exactly. After step 3, it excludes the days already in
`dataset/manifest.csv`.

Every stage is resumable. The downloaders skip the files already present, and
`build_ssj_dataset.py` skips the satellite-days already in `dataset/manifest.csv`. The
option `--dry-run` makes either downloader list the files to fetch without downloading
them.

CDAWeb covers F16 from 2003 to 2014, and F17 and F18 from 2009 to 2014, which makes 24
satellite-years. The plan therefore holds 240 satellite-days, namely 120 for F16 and 60
each for F17 and F18. After the selection of the auroral oval (`60 < |cgm_lat| < 80`, in
either hemisphere), the dataset holds 5,229,127 training records and 580,530 test records.

## Tests

```bash
pytest test
```

The tests check the log-determinant and the inverse of the flow, the density which it
learns from a conditional Gaussian, the tensors against the records of the dataset, and
the data loaders. The tests which read the dataset are skipped when `dataset/` has not
been built. The whole suite takes about 1.5 minutes on CPU.

## Reproducing the paper results

The notebooks run in the following order:

| notebook | content | time on an RTX 4090 |
|---|---|---|
| `train.ipynb` | dataset statistics, train/test split, flow checks, learning-rate selection, main flow (3 seeds) | 15 min |
| `evaluate.ipynb` | test scores of the flow and of the baselines, deformations, samples, latitude structure | 1 min |
| `ablations.ipynb` | context, jitter width, training days near test dates (3 seeds each) | 40 min |

The days are split by satellite-day, stratified per satellite. The test days are 10% of
the days of each satellite (24 days in total), and only `evaluate.ipynb` and
`ablations.ipynb` use them. The tuning days are 10% of the training days (21 days), and
they only serve to select the learning rate.

Every trained model is cached under `checkpoints/`. A run is reloaded only if its training
days, context, seed, learning rate, number of epochs and jitter match, and if it reached
its last epoch. Deleting a file under `checkpoints/` makes the corresponding run train
again.

## Repository structure

| file | role |
|---|---|
| `download_kp.py` | OMNI2 hourly geomagnetic indices from CDAWeb |
| `pick_days.py` | selection of satellite-days, stratified over the daily maximum Kp |
| `download_plan.csv` | the 240 satellite-days used |
| `download_ssj_cdf.py` | DMSP SSJ CDF files from CDAWeb |
| `build_ssj_dataset.py` | conversion of the CDF files to one npz file per satellite-day |
| `ssj_channels.py` | SSJ5 energy channel constants |
| `ssj_dataset.py` | torch Dataset, Sampler and DataLoader |
| `ssj_tensors.py` | a set of days as GPU-resident tensors |
| `cnf_model.py` | the conditional normalizing flow |
| `experiments.py` | splits, training with checkpoint cache, scores, baselines |
| `train.ipynb`, `evaluate.ipynb`, `ablations.ipynb` | training, evaluation and ablations |
| `test/` | tests of the flow, the tensors and the data loaders |

## Data sources

Redmon, R. J., Denig, W. F., Kilcommons, L. M., and Knipp, D. J. (2017), New DMSP
database of precipitating auroral electrons and ions, *J. Geophys. Res. Space
Physics*, 122, 9056-9067, https://doi.org/10.1002/2016JA023339

Kp is republished by OMNI from GFZ, https://doi.org/10.5880/Kp.0001

## Citation

If you find this work useful in your research, please cite:

```bibtex
@inproceedings{misyats2026conditional,
  title     = {A Conditional Normalizing Flow Prior for Auroral Electron Energy Spectra},
  author    = {Misyats, Nazar and Fukizawa, Mizuki and Tanaka, Yoshimasa and Ikehata, Satoshi},
  booktitle = {9th Workshop on Machine Learning and the Physical Sciences (ML4PS)},
  year      = {2026},
  url       = {https://arxiv.org/abs/2611.40211}
}
```
