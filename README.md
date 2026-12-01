# TIDE-Oddball

Contrast generation and spatiotemporal cluster permutation analysis for multi-site local–global auditory oddball EEG in chronic tinnitus.

Built on data from the **TIDE** consortium across seven clinical sites (Austin, Dublin, Ghent, Illinois, Regensburg, Tübingen, and Zürich; 6 retained sites with `SNR >= 1.0`, `n = 440`: 226 tinnitus cases, 214 controls).

## What this repo does

1. **Epoch & contrast preparation** loads subject-level epoched EEG files (`epochs-<tag>.fif`), standardizes event labels (including Regensburg and Tübingen `xxxxy` conventions), maps native sensors to `standard_1005` via `channel_mapping.csv`, crops to `0.0–1.8 s`, baseline-centers condition ERPs, and writes `Harmonized_*-ave.fif` and `CustomContrast_<A>-<B>-ave.fif`.
2. **Harmonization & covariate control** supports optional mean-only NeuroComBat site harmonization and Freedman–Lane site-restricted permutations controlling for covariates such as `Age`, `Sex`, `PTA4_Mean`, and `HADS`.
3. **Cluster permutation testing** runs mass-univariate spatiotemporal cluster tests across the eight local–global oddball contrasts and exports `T_obs` arrays/evokeds/CSV tables, neighbor-filtered cluster masks/summaries, and `reproducibility_log.txt`.

## Contrast mapping

| Contrast File Prefix | Paradigm / Contrast Label | Contrast Family |
| :--- | :--- | :--- |
| `CustomContrast_2-1` | `deviant-standard xxxxx` | Local deviance |
| `CustomContrast_12-11` | `deviant-standard xxxxY` | Local deviance |
| `CustomContrast_3-4` | `omission xxxxx - standard omission` | Omission deviance |
| `CustomContrast_13-4` | `omission xxxxY - standard omission` | Omission deviance |
| `CustomContrast_3-1` | `omission xxxxx - standard xxxxx` | Within-block omission |
| `CustomContrast_13-11` | `omission xxxxY - standard xxxxY` | Within-block omission |
| `CustomContrast_12-1` | `xxxxx deviant - standard` | Global deviance |
| `CustomContrast_2-11` | `xxxxY deviant - standard` | Global deviance |

## Repository layout

```text
Contrast_generation.py      Subject-level ERP averaging and A - B contrast generation
Cluster_Permutations.py     Spatiotemporal cluster permutation analysis and logs
requirements.txt            Python package dependencies
.gitignore                  Excludes raw/derivative .fif files, data tables, and outputs
.pre-commit-config.yaml     Pre-commit hooks blocking large files, secrets, and data files
```

## Setup

```bash
conda activate tide_venv
pip install -r requirements.txt
```

Optional environment variables for local paths: `TIDE_PROJECT_DIR`, `TIDE_DATA_ROOT`, `TIDE_META_FILE`, `TIDE_MAPPING_FILE`, and `TIDE_OUT_DIR`.

Run the analysis scripts in order:

```bash
python Contrast_generation.py
python Cluster_Permutations.py
```

## Data availability

Raw EEG recordings, derivative `.fif` files, participant metadata, and generated results are governed by TIDE consortium data-sharing agreements and are excluded from this repository. Researchers may enquire about data access through the consortium or corresponding author.

## Reference

> Shields, N. et al. *Multicentre electrophysiology reveals the limits of auditory prediction responses as biomarkers of chronic tinnitus*.
