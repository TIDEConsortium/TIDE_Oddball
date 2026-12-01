# Local–Global Oddball Paradigm – Multi‑Site Cluster Analysis: Contrast Generation File

# Computes subject-level evoked contrasts (A - B) and condition ERPs for downstream cluster based permutation analysis.

# Run:
# conda activate tide_venv
# python Contrast_generation.py

# Optional environment variables for portability: TIDE_DATA_ROOT, TIDE_META_FILE, TIDE_MAPPING_FILE

from pathlib import Path
import os
import re
import pandas as pd
import numpy as np
import mne

# -----------------------------------------------------------------
# PATHS + CONSTANTS (PORTABLE DEFAULTS WITH ENV OVERRIDES)
# -----------------------------------------------------------------
PROJECT_DIR = Path(os.environ.get("TIDE_PROJECT_DIR", Path(__file__).resolve().parent))
data_root = Path(os.environ.get("TIDE_DATA_ROOT", Path.home() / "Documents" / "PhD" / "TIDE" / "EEG"))
meta_file = Path(os.environ.get("TIDE_META_FILE", PROJECT_DIR / "TiDe_data_FINAL_v3.csv"))
mapping_file = Path(os.environ.get("TIDE_MAPPING_FILE", PROJECT_DIR / "channel_mapping.csv"))

site_map = {
    "1": "Austin", "2": "Dublin", "3": "Ghent", "4": "Illinois",
    "5": "Regensburg", "6": "Tuebingen", "7": "Zuerich",
}


def detect_site(sub_id: str):
    first_digit = str(sub_id)[0]
    return site_map.get(first_digit, "Unknown")


# -----------------------------------------------------------------
# LOAD & CLEAN CHANNEL MAPPING CSV
# -----------------------------------------------------------------
print(f"Loading channel mapping from: {mapping_file}")
df_map_raw = pd.read_csv(mapping_file, keep_default_na=True)
df_map_clean = df_map_raw.dropna(subset=["NewName"]).copy()

for col in df_map_clean.columns:
    df_map_clean[col] = df_map_clean[col].astype(str).str.strip()

df_map = df_map_clean[
    (df_map_clean["NewName"].str.upper() != "NA") &
    (df_map_clean["NewName"].str.upper() != "NAN") &
    (df_map_clean["NewName"] != "")
]

TARGET_MONTAGE = mne.channels.make_standard_montage("standard_1005")


# -----------------------------------------------------------------
# LOAD METADATA & FILTER PARTICIPANTS
# -----------------------------------------------------------------
def clean_numeric(series):
    if series is None or pd.api.types.is_numeric_dtype(series):
        return pd.to_numeric(series, errors="coerce")

    def parse_val(val):
        if pd.isna(val):
            return np.nan
        val_str = str(val).strip().replace(",", ".")
        match = re.search(r"[-+]?\d*\.\d+|[-+]?\d+", val_str)
        return float(match.group()) if match else np.nan

    return series.apply(parse_val)


print(f"Loading metadata from: {meta_file}")
df_raw = pd.read_csv(meta_file)
df_raw.columns = df_raw.columns.astype(str).str.strip()

id_col = next(c for c in ["study_id", "ID", "id", "Subject", "subject_id"] if c in df_raw.columns)
site_col = next(c for c in ["Site.x", "Site.y", "Site", "site"] if c in df_raw.columns)
group_col = next(c for c in ["Group", "group", "GROUP", "Cohort"] if c in df_raw.columns)
snr_col = next((c for c in ["SNR", "snr", "SNR.x", "SNR.y", "SNR_mean"] if c in df_raw.columns), None)

site_lookup = {
    "Aus": "Austin", "Austin": "Austin",
    "Dub": "Dublin", "Dublin": "Dublin",
    "Ghe": "Ghent", "Ghe.": "Ghent", "Ghe,": "Ghent", "Ghent": "Ghent",
    "UIL": "Illinois", "Illinois": "Illinois", "Ill": "Illinois",
    "Rgb": "Regensburg", "Regensburg": "Regensburg", "Reg": "Regensburg",
    "UKT": "Tuebingen", "Tuebingen": "Tuebingen", "Tue": "Tuebingen",
    "ZUR": "Zuerich", "Zuerich": "Zuerich", "Zue": "Zuerich",
}

df_meta = pd.DataFrame({
    "ID": df_raw[id_col].astype(str).str.strip(),
    "Site": df_raw[site_col].astype(str).str.strip().map(lambda s: site_lookup.get(s, s)),
    "Group": df_raw[group_col].astype(str).str.upper().str.strip().map(
        lambda g: "T" if g.startswith("T") else ("C" if g.startswith("C") else None)
    ),
    "SNR": clean_numeric(df_raw[snr_col]) if snr_col is not None else 1.0,
})

active_sites = ["Austin", "Dublin", "Ghent", "Illinois", "Regensburg", "Tuebingen", "Zuerich"]
snr_thresholds = {s: 1.0 for s in active_sites}
df_filtered = df_meta[
    (df_meta["Group"].isin(["T", "C"])) &
    (df_meta.apply(lambda row: pd.notna(row["SNR"]) and row["SNR"] >= snr_thresholds.get(row["Site"], 1.0), axis=1))
]

all_subjects = df_filtered["ID"].tolist()
print(f"Loaded {len(all_subjects)} valid subjects (SNR >= 1.0).")

# -----------------------------------------------------------------
# COMPARISONS (condition file tags: xxxxx, xxxxy, omi)
# -----------------------------------------------------------------
COMPARISONS = [
    {"A_file": "xxxxx", "A": 2,  "B_file": "xxxxx", "B": 1},    # 0
    {"A_file": "xxxxy", "A": 12, "B_file": "xxxxy", "B": 11},   # 1
    {"A_file": "xxxxx", "A": 3,  "B_file": "omi",   "B": 4},    # 2
    {"A_file": "xxxxy", "A": 13, "B_file": "omi",   "B": 4},    # 3
    {"A_file": "xxxxx", "A": 3,  "B_file": "xxxxx", "B": 1},    # 4
    {"A_file": "xxxxy", "A": 13, "B_file": "xxxxy", "B": 11},   # 5
    {"A_file": "xxxxy", "A": 12, "B_file": "xxxxx", "B": 1},    # 6
    {"A_file": "xxxxx", "A": 2,  "B_file": "xxxxy", "B": 11},   # 7
]


# -----------------------------------------------------------------
# PREPROCESSING HELPERS (NATIVE CHANNELS PRESERVED)
# Renaming of files for Regensburg and Tuebingen sites to match correct convention
# -----------------------------------------------------------------
def load_and_fix_epochs(fname: Path, file_tag: str, site: str):
    if not fname.exists():
        raise FileNotFoundError(f"Missing epochs file: {fname}")
    epochs = mne.read_epochs(fname, preload=True, verbose=False)
    epochs.set_eeg_reference("average", projection=False, verbose=False)

    if file_tag == "xxxxy" and site in ["Regensburg", "Tuebingen"]:
        new_event_id = {}
        for label, code in epochs.event_id.items():
            lab = str(label).strip()
            if lab in ["Stimulus 1", "1"]:
                new_event_id["Stimulus 11"] = code
            elif lab in ["Stimulus 2", "2"]:
                new_event_id["Stimulus 12"] = code
            elif lab in ["Stimulus 3", "3"]:
                new_event_id["Stimulus 13"] = code
            else:
                new_event_id[label] = code
        epochs.event_id = new_event_id
    return epochs


def standardize_event_labels(epochs):
    new_event_id = {}
    for key, val in epochs.event_id.items():
        k = str(key).strip().lower()
        if k.isdigit():
            new_event_id[f"Stimulus {k}"] = val
            continue
        k = re.sub(r"stim(ulus)?/?s?", "stimulus ", k)
        m = re.search(r"stimulus\s*(\d+)", k)
        new_event_id[f"Stimulus {m.group(1)}" if m else key] = val
    epochs.event_id = new_event_id
    return epochs


def clean_native_channels(epochs, site):
    """Standardises channel names and drops auxiliary lines, preserving native layout."""
    epochs.pick_types(eeg=True)
    site_map_df = df_map[df_map["Site"] == site]

    rename_dict = dict(zip(site_map_df["OldName"], site_map_df["NewName"]))
    drop_list = [r["OldName"] for _, r in site_map_df.iterrows() if not r["NewName"]]

    epochs.drop_channels([ch for ch in drop_list if ch in epochs.ch_names])
    epochs.rename_channels({k: v for k, v in rename_dict.items() if k in epochs.ch_names})
    epochs.set_montage(TARGET_MONTAGE, on_missing="ignore")
    return epochs


# -----------------------------------------------------------------
# GENERATE NATIVE CONTRASTS
# -----------------------------------------------------------------
RECOMPUTE_EXISTING = True
tmin_crop, tmax_crop = 0.0, 1.8

for comp_idx, comp in enumerate(COMPARISONS):
    contrast_choice = f"{comp['A']}-{comp['B']}"
    stim_A = f"Stimulus {comp['A']}"
    stim_B = f"Stimulus {comp['B']}"
    file_tag_A = comp["A_file"]
    file_tag_B = comp["B_file"]

    print(f"\nProcessing Comparison {comp_idx}: {contrast_choice} ({stim_A} - {stim_B})")

    for sub in all_subjects:
        site = detect_site(sub)
        subj_path = data_root / sub
        if not subj_path.exists():
            continue

        out_contrast = subj_path / f"CustomContrast_{contrast_choice}-ave.fif"
        out_harm_A = subj_path / f"Harmonized_{file_tag_A}-ave.fif"
        out_harm_B = subj_path / f"Harmonized_{file_tag_B}-ave.fif"

        if not RECOMPUTE_EXISTING and out_contrast.exists():
            continue

        try:
            path_A = subj_path / f"epochs-{file_tag_A}.fif"
            path_B = subj_path / f"epochs-{file_tag_B}.fif"

            ep_A = load_and_fix_epochs(path_A, file_tag_A, site)
            ep_B = load_and_fix_epochs(path_B, file_tag_B, site)

            ep_A = standardize_event_labels(ep_A)
            ep_B = standardize_event_labels(ep_B)

            if stim_A not in ep_A.event_id:
                raise KeyError(f"Missing {stim_A} in {path_A.name}")
            if stim_B not in ep_B.event_id:
                raise KeyError(f"Missing {stim_B} in {path_B.name}")

            ep_A = clean_native_channels(ep_A, site)
            ep_B = clean_native_channels(ep_B, site)

            ev_A = ep_A[stim_A].average()
            ev_B = ep_B[stim_B].average()

            common_tmin = max(ev_A.tmin, ev_B.tmin, tmin_crop)
            common_tmax = min(ev_A.tmax, ev_B.tmax, tmax_crop)
            ev_A.crop(tmin=common_tmin, tmax=common_tmax)
            ev_B.crop(tmin=common_tmin, tmax=common_tmax)

            if len(ev_A.times) != len(ev_B.times):
                min_len = min(len(ev_A.times), len(ev_B.times))
                ev_A.crop(tmin=ev_A.times[0], tmax=ev_A.times[min_len - 1])
                ev_B.crop(tmin=ev_B.times[0], tmax=ev_B.times[min_len - 1])

            ev_A._data -= ev_A._data.mean(axis=1, keepdims=True)
            ev_B._data -= ev_B._data.mean(axis=1, keepdims=True)

            contrast_evoked = mne.combine_evoked([ev_A, ev_B], [1, -1])
            contrast_evoked.set_montage(TARGET_MONTAGE, on_missing="ignore")

            contrast_evoked.save(out_contrast, overwrite=True, verbose=False)

            if not out_harm_A.exists() or RECOMPUTE_EXISTING:
                ev_A.save(out_harm_A, overwrite=True, verbose=False)
            if not out_harm_B.exists() or RECOMPUTE_EXISTING:
                ev_B.save(out_harm_B, overwrite=True, verbose=False)

            print(f"[{site}] {sub} -> {out_contrast.name} ({len(contrast_evoked.ch_names)} native channels)")

        except Exception as e:
            print(f"Skipped {sub}: {e}")

print("\n=== Contrast Generation Complete ===")