# TIDE-Oddball

Analysis of hierarchical local–global auditory oddball responses in the multicenter TIDE study. The workflow computes subject-level condition ERPs and evoked contrasts, constructs analysis cohorts with covariate control, and performs spatiotemporal cluster-based permutation testing.

## Structure

- **`Contrast_generation.py`**: Loads subject-level epoched EEG files (`epochs-<tag>.fif`), standardizes event labels (including Regensburg and Tübingen `xxxxy` stimulus conventions), maps native channels via `channel_mapping.csv` (`standard_1005` montage), crops to `0.0–1.8 s`, and saves condition averages (`Harmonized_*-ave.fif`) and evoked contrasts (`CustomContrast_<A>-<B>-ave.fif`).
- **`Cluster_Permutations.py`**: Runs mass-univariate spatiotemporal cluster permutation testing across groups (`T` vs. `C`) with optional covariate regression (Freedman–Lane site-restricted permutations) and optional NeuroComBat harmonization, exporting `T_obs` arrays/evokeds/CSV tables, cluster masks/summaries, and `reproducibility_log.txt`.
- **`requirements.txt`**: Python package dependencies.
- **`.gitignore`**: Excludes raw/derivative EEG files, metadata CSVs, and generated output directories.

## Usage

1. Install dependencies (or activate `tide_venv`):
   ```bash
   pip install -r requirements.txt