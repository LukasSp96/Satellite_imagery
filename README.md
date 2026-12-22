# Satellite Imagery – Multimodal Deep Learning

Project seminar: multi-label land-cover classification of satellite images using optical data (Sentinel-2) and radar data (Sentinel-1).
Clouds block optical sensors, but radar sees through them. The goal is to classify regions that are hidden by clouds in the optical image more reliably by adding radar data.

Dataset: [BigEarthNet v2.0 (reBEN)](https://bigearth.net/), 19 land-cover classes, 120×120 px patches.

## Approach

| Component | What we do |
|---|---|
| **Input** | 10 Sentinel-2 bands (B02–B12 without B01/B09, as in the reBEN paper) + 2 Sentinel-1 bands (VV, VH), each 120×120 px, normalized per channel |
| **Backbone** | ResNet18 pretrained on ImageNet; `conv1` adapted to 12/10/2 channels (RGB filters copied, the other channels get their mean, scaled by 3/in_channels) |
| **Fusion** | `early`: S2+S1 stacked as channels in one ResNet18 · `concat` (late fusion): two ResNet18 encoders, features concatenated · `gated`: two encoders, a small network weights S2 vs. S1 per image (weights can be inspected) |
| **Baselines** | S2 only, S1 only |
| **Robustness training** | synthetic clouds with shadows on S2 (`cloud_aug_max`) and modality dropout, which removes S2 completely (`modality_dropout`) |
| **Regularization** | flips/90° rotations, weight decay (AdamW), dropout, label smoothing |
| **Class imbalance** | optional `pos_weight` (sqrt/linear) and focal loss |
| **Metrics** | mAP and F1 (macro and micro, as in the reBEN paper); the best epoch is selected by validation mAP (micro) |
| **Evaluation** | mAP over increasing synthetic cloud coverage (0–100 %) and on real cloudy patches |

## Setup

Requirements: [Anaconda/Miniconda](https://www.anaconda.com/download). GPU training needs an NVIDIA GPU with a recent driver.

```powershell
conda create -n pytorch python=3.12
conda activate pytorch
pip install -r requirements.txt
```

Check whether PyTorch detects the GPU (should print `True`):

```powershell
python -c "import torch; print(torch.cuda.is_available())"
```

Without an NVIDIA GPU, adjust the `--extra-index-url ...` line and the `+cu132` suffixes in `requirements.txt` to the matching variant from
[pytorch.org](https://pytorch.org/get-started/locally/). `main.py` refuses to train on the CPU unless `ALLOW_CPU = True` is set.

**VS Code:** `Ctrl+Shift+P` → **Python: Select Interpreter** → choose the `pytorch` environment.

## Project structure

```
├── main.py                     Entry point: trains the selected experiment + evaluates the new runs
├── src/                        Importable code
│   ├── paths.py                Central paths (local or Kaggle), names of the norm_stats files
│   ├── dataset.py              BigEarthNetDataset: S2/S1 channels, multi-hot labels, normalization,
│   │                           clean/cloudy filter, augmentation, synthetic clouds, modality dropout
│   ├── clouds.py               Synthetic clouds + shadows for S2 (fractal noise)
│   ├── models.py               ResNet18 encoders, early fusion, DualEncoder (concat / gated)
│   ├── early_fusion.py         Training for all fusion types: DEFAULT_CONFIG, loss, run_experiment(config)
│   └── plotting.py             RunResults: load runs, summary tables, learning curves, comparisons
├── scripts/                    Helper scripts (run once or when needed)
│   ├── explore_data.py         Show patches (RGB, false color, VV, VH) and the label distribution
│   ├── compute_norm_stats.py   Mean/std per channel -> data/norm_stats/<tiles>_<subset>.json
│   └── evaluate_clouds.py      Robustness of trained models against synthetic and real clouds
├── data/                       Metadata + norm_stats/ are in the repo, image data is not (see below)
└── outputs/                    Not in the repo: runs in outputs/runs/, plots in outputs/figures/
```

## Usage

### Training with `main.py`

`main.py` is the regular entry point. Start it from the project folder, or use "Run Python File" in VS Code:

```powershell
python main.py
```

All predefined experiments are listed in the `EXPERIMENTS` dictionary at the top of `main.py`. To choose one, set the `EXPERIMENT` variable:

```python
EXPERIMENT = 'EF_T3_E15_aug'
```

Each experiment only lists the values that differ from `DEFAULT_CONFIG` (in `src/early_fusion.py`). Every value is a list, and **all combinations are trained**.

Before training starts, every configuration is checked, so typos and invalid combinations fail immediately instead of after hours. After training, the new runs are evaluated directly (tables + plots). The full console output is also written to `outputs/runs/<experiment>/log_<timestamp>.txt`.

### Predefined experiments

| # | Experiment | What it tests | Runs |
|---|---|---|---:|
| 1 | `DEBUG_overfit` | Sanity check: 64 training patches, train loss must go to ~0 | 1 |
| 2 | `EF_T3_E15` | Baselines: S2+S1 vs. S2 vs. S1 | 9 |
| 3 | `EF_T3_E15_aug` | Same with augmentation (flips/rotations) | 9 |
| 4 | `EF_T3_E15_aug_reg` | Weight decay × dropout × label smoothing | 8 |
| 5 | `EF_T3_E15_aug_loss` | `pos_weight` × focal loss (class imbalance) | 4 |
| 6 | `EF_T3_E15_aug_cld100` | Training with synthetic clouds (S2+S1, S2) | 6 |
| 7 | `EF_T3_E15_aug_cld100_md30` | Clouds + 30 % modality dropout | 3 |
| 8 | `LF_T3_E15_aug_cld100_md30` | Late fusion: `concat` vs. `gated` | 6 |

Experiments 2–3 and 6–8 use seeds 0, 1 and 2, so results are reported as mean ± std.

### Other scripts (run as modules)

Run all other files **as a module from the project folder**. Use `-m`, a dot instead of `/` and no `.py`. Otherwise imports like `from src.dataset import ...` fail with `ModuleNotFoundError: No module named 'src'`.

```powershell
python -m scripts.explore_data                         # look at the data
python -m scripts.compute_norm_stats --subset clean    # normalization stats for new tiles/subset (--tiles ...)
python -m scripts.evaluate_clouds                      # cloud robustness of all experiments
python -m scripts.evaluate_clouds EF_T3_E15_aug EF_T3_E15_aug_cld100_md30   # only these, plotted together
python -m src.dataset                                  # dataset tests (split sizes, shapes, labels, normalization)
python -m src.clouds                                   # example image of synthetic clouds
python -m src.early_fusion                             # a single training run with DEFAULT_CONFIG
python -m src.plotting                                 # evaluate each experiment separately
python -m src.plotting EF_T3_E15 EF_T3_E15_aug         # compare several experiments in one plot
```

## Configuration

The most important options in `DEFAULT_CONFIG` (`src/early_fusion.py`):

| Key | Default | Meaning |
|---|---|---|
| `modalities` | `('s2', 's1')` | `('s2', 's1')`, `('s2',)` or `('s1',)` |
| `fusion` | `'early'` | `'early'`, `'concat'`, `'gated'` (the last two need S2+S1) |
| `tiles` | 3 default tiles | full tile names or short form, e.g. `('T33UUP',)` |
| `subset` | `'clean'` | `'clean'` (no clouds/snow), `'cloudy'`, `'all'` |
| `augment` | `False` | random flips and 90° rotations (training only) |
| `cloud_aug_max` | `0.0` | synthetic clouds up to this coverage (0–1), training only |
| `cloud_aug_prob` | `0.5` | share of training images that get clouds |
| `modality_dropout` | `0.0` | probability of removing S2 completely (S2+S1 only) |
| `weight_decay` | `0.0` | AdamW weight decay, e.g. `0.05` |
| `dropout` | `0.0` | dropout before the classifier, e.g. `0.3` |
| `label_smoothing` | `0.0` | e.g. `0.1` → targets 0.05/0.95 |
| `pos_weight` | `None` | `None`, `'sqrt'`, `'linear'`: weight rare classes higher (capped by `pos_weight_max = 10`) |
| `focal_gamma` | `0.0` | focal loss, e.g. `2.0` |
| `lr` / `batch_size` / `epochs` | `1e-4` / `32` / `15` | |
| `scheduler` | `'cosine'` | `'cosine'` or `'step'` (×0.1 every 7 epochs) |
| `seed` | `0` | same seed = same initialization and batch order |
| `selection_metric` | `'mAP_micro'` | validation metric used to pick the best epoch |
| `overfit_test` | `False` | train on only 64 patches (sanity check) |

With all defaults, the loss is a plain `BCEWithLogitsLoss` and AdamW behaves like Adam.

## Naming conventions and outputs

**Experiment names** describe what stays *constant* within the experiment:
- `EF`/`LF`: early or late fusion
- `T<n>`: number of tiles
- `E<n>`: number of epochs
- optional `aug` (augmentation), `cld<p>` (cloud training up to p %) and `md<p>` (modality dropout p %)
- `lr`/`bs` only if they differ from the default

`run_experiment` warns if the name doesn't match the config.

**Run names** describe what *varies*: modalities, varied hyperparameters, seed and a timestamp. For example: `s2_s1_fusiongated_seed0_20261205-153012`.

Each run saves its results to `outputs/runs/<experiment>/<run>/`:

| File | Content |
|---|---|
| `config.json` | all settings (written *before* training, so aborted runs are traceable) |
| `history.csv` | loss, mAP/F1 macro/micro, learning rate, time and GPU memory per epoch and phase |
| `model.pth` | weights of the best validation epoch |
| `cloud_eval_<split>.csv` | cached results of `evaluate_clouds.py` |

Plots are saved to `outputs/figures/<experiment>/`. When several experiments are compared, the folder is named `<exp1>+<exp2>/`.

## Cloud robustness evaluation

`scripts/evaluate_clouds.py` loads every trained model (overfit tests are skipped) and evaluates it in two settings:

1. **Synthetic clouds** on clean patches with 0 / 25 / 50 / 75 / 100 % coverage. The cloud per patch is fixed (seed = patch index), so every model sees exactly the same clouds. At a higher coverage, the clouds of the lower coverages are contained ("growing" clouds).
2. **Real clouds:** patches flagged by BigEarthNet as containing clouds or shadows (`subset='cloudy'`). The number of such patches is small, so check `n` before drawing conclusions.

Normalization always uses the statistics from the model's training. The evaluation produces:
- a table of mAP over cloud coverage, including the mean over all levels as a robustness score
- `cloud_robustness_<split>.png`
- `gate_weights_<split>.png` for gated fusion: how much weight the model gives to radar

Results are saved to `outputs/figures/cloud_eval/<experiments>/`. By default the script evaluates the **validation** split (`SPLIT` in the script). Use `'test'` only for the final results.

## Data

The image data is not in the repository because it is too large. The repo only contains the metadata, the normalization statistics and the empty folder structure. Put the extracted patches into the existing folders:

```
data/
├── BigEarthNet-S1/
│   └── S1B_IW_GRDH_1SDV_20170612T165809/
│       └── S1B_IW_GRDH_1SDV_20170612T165809_33UUP_26_57/
│           ├── ..._VH.tif
│           └── ..._VV.tif
├── BigEarthNet-S2/
│   └── S2A_MSIL2A_20170613T101031_N9999_R022_T33UUP/
│       └── S2A_MSIL2A_20170613T101031_N9999_R022_T33UUP_26_57/
│           ├── ..._B01.tif
│           ├── ...
│           └── ..._B8A.tif
├── BigEarthNet-S2-Metadata/
│   ├── metadata.parquet
│   └── metadata_for_patches_with_snow_cloud_or_shadow.parquet
└── norm_stats/
    └── <tiles>_<subset>.json
```

### Tiles

By default, three tiles are used (`TILE` in `src/dataset.py`), each with S1 and S2. Together they contain 15,215 patches covering all 19 classes:

| Tile | Country | Acquisition | Patches | train / validation / test |
|---|---|---|---:|---|
| `S2A_MSIL2A_20170613T101031_N9999_R022_T33UUP` | Austria | 2017-06-13 | 3,305 | 1440 / 841 / 1024 |
| `S2A_MSIL2A_20171201T112431_N9999_R037_T29SNB` | Portugal | 2017-12-01 | 8,011 | 3847 / 2053 / 2111 |
| `S2A_MSIL2A_20180529T115401_N9999_R023_T29UNB` | Ireland | 2018-05-29 | 3,899 | 1751 / 954 / 1194 |

The table counts all patches. By default (`subset='clean'`), patches with clouds, shadows or snow are excluded, as recommended by BigEarthNet. That leaves **train / validation / test = 6845 / 3803 / 4322**.

Tiles can be chosen per run via `config['tiles']`, also in short form, e.g. `'tiles': [('T33UUP',)]` in an experiment. Short forms are resolved against the extracted tiles.

### Normalization statistics

Normalization statistics are stored per data configuration (tiles + subset) in `data/norm_stats/`, e.g. `T29SNB-20171201+T29UNB-20180529+T33UUP-20170613_clean.json`. They are computed on the **training split only**, to avoid data leakage.

The dataset picks the matching file automatically. If the file is missing, or its content doesn't match the name, it stops with the exact command to compute it. For a new configuration, compute the file once and commit it so the whole team uses the same values:

```powershell
python -m scripts.compute_norm_stats --subset clean --tiles T33UUP T29SNB
```

### Optional: download and extract the archives yourself

Download from <https://bigearth.net/#downloads> into `data/` (S2: 63.3 GB, S1: 54.4 GB). Verify the MD5 checksums:

```powershell
Get-FileHash data\BigEarthNet-S2.tar.zst -Algorithm MD5   # 2245ed2d1a93f6ce637d839bc856396e
Get-FileHash data\BigEarthNet-S1.tar.zst -Algorithm MD5   # a55eaa2cdf6a917e296bd6601ec1e348
```

Extract the S2 tiles. Windows `tar` supports `.zst`, and several tiles can be extracted in one pass (approx. 3 min):

```powershell
cd data
tar -xf BigEarthNet-S2.tar.zst "BigEarthNet-S2/S2A_MSIL2A_20170613T101031_N9999_R022_T33UUP" "BigEarthNet-S2/S2A_MSIL2A_20171201T112431_N9999_R037_T29SNB" "BigEarthNet-S2/S2A_MSIL2A_20180529T115401_N9999_R023_T29UNB"
```

For S1, the matching patches are listed in the `s1_name` column of the metadata. Generate a list and extract only those patches (approx. 10 min):

```powershell
python -c "import pandas as pd; from src.dataset import BigEarthNetDataset as D; m='data/BigEarthNet-S2-Metadata/'; d=pd.concat([pd.read_parquet(m+f) for f in ['metadata.parquet','metadata_for_patches_with_snow_cloud_or_shadow.parquet']]); s=d[d.patch_id.str.startswith(D.TILE)].s1_name; open('s1_list.txt','w',newline='\n').write('\n'.join('BigEarthNet-S1/'+n.rsplit('_',3)[0]+'/'+n for n in s)+'\n')"
cd data
tar -xf BigEarthNet-S1.tar.zst -T ..\s1_list.txt
```

## Running on Kaggle

`src/paths.py` detects Kaggle automatically:
- **Data:** read from the attached dataset under `/kaggle/input/...`. The folder containing `BigEarthNet-S2-Metadata` is found automatically. If several datasets are attached, the alphabetically first one is used and a warning is shown.
- **Outputs:** written to `/kaggle/working/outputs/` and kept with "Save Version".
- **Normalization statistics:** part of the repo, so they come along with `git clone`. The Kaggle dataset only needs to contain the raw data.

## Results

*To be filled in: validation mAP (micro/macro) per experiment (mean ± std over 3 seeds) and the cloud robustness plots. Final numbers on the test split.*