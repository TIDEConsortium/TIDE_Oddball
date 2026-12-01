# Local–Global Oddball Paradigm – Multi‑Site Cluster Analysis: Cluster Permutations

# Executes mass-univariate spatiotemporal cluster permutation testing across groups (with optional covariate
# control and NeuroComBat) and saves statistical arrays, tables, cluster summaries, and reproducibility logs.

# Run:
# conda activate tide_venv
# python Cluster_Permutations.py
#
# Optional environment variables for portability: TIDE_DATA_ROOT, TIDE_META_FILE, TIDE_MAPPING_FILE, TIDE_OUT_DIR

from pathlib import Path
import os
import re
import time
import traceback
import warnings
import pandas as pd
import numpy as np
from scipy.stats import t
from numpy.linalg import pinv
import mne
from mne.stats import permutation_cluster_test, combine_adjacency
from mne.channels import find_ch_adjacency
from mne.stats.cluster_level import _find_clusters

mne.set_log_level("WARNING")
np.random.seed(42)

# --- OPTIONAL NEUROCOMBAT ---
try:
    from neuroCombat import neuroCombat
except ImportError:
    neuroCombat = None

# --- WARNING FILTERS ---
warnings_list = [
    ("ignore", RuntimeWarning, "Location for this channel is unknown or ambiguous.*"),
    ("ignore", RuntimeWarning, "tmax is not in time interval.*"),
]
for action, category, message in warnings_list:
    warnings.filterwarnings(action, category=category, message=message)

# -----------------------------------------------------------------
# GLOBAL TOGGLES & CONFIGURATION
# -----------------------------------------------------------------
# Set to True to apply Empirical Bayes site harmonization, False for raw signals
APPLY_NEUROCOMBAT = False

# Toggle which models to evaluate sequentially (Remove Site if using NeuroCombat)
covariate_configs = [
    [],
    #["Site"],
    ["Age"], 
    ["Sex"],
    ["PTA4_Mean"],
    #["Age", "Sex", "Site"],
    ["PTA4_Mean", "Age"],  
    ["PTA4_Mean", "Age", "Sex"],
    ["Age", "Sex", "PTA4_Mean", "HADS_A_SCORE", "HADS_D_SCORE"]  
]

# -----------------------------------------------------------------
# PATHS + CONSTANTS (PORTABLE DEFAULTS WITH ENV OVERRIDES)
# -----------------------------------------------------------------
PROJECT_DIR = Path(os.environ.get("TIDE_PROJECT_DIR", Path(__file__).resolve().parent))
data_root = Path(os.environ.get("TIDE_DATA_ROOT", Path.home() / "Documents" / "TIDE" / "EEG"))
meta_file = Path(os.environ.get("TIDE_META_FILE", PROJECT_DIR / "TiDe_data_FINAL_v3.csv"))
mapping_file = Path(os.environ.get("TIDE_MAPPING_FILE", PROJECT_DIR / "channel_mapping.csv"))
results_root = Path(os.environ.get("TIDE_OUT_DIR", PROJECT_DIR / "results"))

site_map = {
    "1": "Austin",
    "2": "Dublin",
    "3": "Ghent",
    "4": "Illinois",
    "5": "Regensburg",
    "6": "Tuebingen",
    "7": "Zuerich",
}


def detect_site(sub_id: str):
    first_digit = str(sub_id)[0]
    return site_map.get(first_digit, "Unknown")


TARGET_MONTAGE = mne.channels.make_standard_montage("standard_1005")

# -----------------------------------------------------------------
# LOAD CHANNEL MAPPING & ACTIVE INTERSECTION
# -----------------------------------------------------------------
print(f"\nLoading channel mapping from: {mapping_file}")
df_map_raw = pd.read_csv(mapping_file, keep_default_na=True)
df_map_clean = df_map_raw.dropna(subset=["NewName"]).copy()

for col in df_map_clean.columns:
    df_map_clean[col] = df_map_clean[col].astype(str).str.strip()

df_map = df_map_clean[
    (df_map_clean["NewName"].str.upper() != "NA") &
    (df_map_clean["NewName"].str.upper() != "NAN") &
    (df_map_clean["NewName"] != "")
]

active_sites = ["Austin", "Dublin", "Ghent", "Illinois", "Regensburg", "Tuebingen", "Zuerich"]
site_channel_sets = {
    site: set(df_map[df_map["Site"] == site]["NewName"].unique())
    for site in active_sites
}
SHARED_CHANNELS = sorted(list(set.intersection(*site_channel_sets.values())))
TARGET_CHANNELS = SHARED_CHANNELS
TARGET_SET = set(TARGET_CHANNELS)
print(f"Found {len(SHARED_CHANNELS)} common channels physically present across all active sites:")
print(SHARED_CHANNELS)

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

tmin = 0.0
tmax = 1.8
tol = 1e-3
n_permutations = 10000

print(f"\nLoading metadata from: {meta_file}")
df_raw = pd.read_csv(meta_file)
print(f"Successfully loaded metadata. Shape: {df_raw.shape}")

site_configs = [
    ("ALL_SITES", []),
    ("WITHOUT_AUSTIN", ["Dublin", "Ghent", "Illinois", "Regensburg", "Tuebingen", "Zuerich"])
]

COVARIATE_TYPES = {
    "Site": "categorical",
    "PTA4_Mean": "continuous",
    "Age": "continuous",
    "Sex": "categorical",
    "HADS_A_SCORE": "continuous",
    "HADS_D_SCORE": "continuous",
}

snr_thresholds = {s: 1.0 for s in active_sites}


# -----------------------------------------------------------------
# HELPER FUNCTIONS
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


def harmonize_meta(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = df.columns.astype(str).str.strip()

    id_col = next(c for c in ["study_id", "ID", "id", "Subject", "subject_id"] if c in df.columns)
    df["ID"] = df[id_col].astype(str).str.strip()

    site_col = next(c for c in ["Site.x", "Site.y", "Site", "site"] if c in df.columns)
    site_lookup = {
        "Aus": "Austin", "Austin": "Austin",
        "Dub": "Dublin", "Dublin": "Dublin",
        "Ghe": "Ghent", "Ghe.": "Ghent", "Ghe,": "Ghent", "Ghent": "Ghent",
        "UIL": "Illinois", "Illinois": "Illinois", "Ill": "Illinois",
        "Rgb": "Regensburg", "Regensburg": "Regensburg", "Reg": "Regensburg",
        "UKT": "Tuebingen", "Tuebingen": "Tuebingen", "Tue": "Tuebingen",
        "ZUR": "Zuerich", "Zuerich": "Zuerich", "Zue": "Zuerich",
    }
    df["Site"] = df[site_col].astype(str).str.strip().map(lambda s: site_lookup.get(s, s))

    group_col = next(c for c in ["Group", "group", "Cohort"] if c in df.columns)
    df["Group"] = (
        df[group_col].astype(str).str.upper().str.strip()
        .map(lambda g: "T" if g.startswith("T") else ("C" if g.startswith("C") else "Unknown"))
    )

    age_col = next((c for c in ["esit_a1", "Age", "age", "esit_a1_num"] if c in df.columns), None)
    df["Age"] = clean_numeric(df[age_col]) if age_col is not None else np.nan

    sex_col = next((c for c in ["intro_gender", "Sex", "sex", "Gender"] if c in df.columns), None)
    df["Sex"] = clean_numeric(df[sex_col]) if sex_col is not None else np.nan

    hads_a_col = next((c for c in df.columns if c.upper() == "HADS_A_SCORE"), None)
    df["HADS_A_SCORE"] = clean_numeric(df[hads_a_col]) if hads_a_col is not None else np.nan

    hads_d_col = next((c for c in df.columns if c.upper() == "HADS_D_SCORE"), None)
    df["HADS_D_SCORE"] = clean_numeric(df[hads_d_col]) if hads_d_col is not None else np.nan

    if "PTA4_Mean" in df.columns:
        df["PTA4_Mean"] = clean_numeric(df["PTA4_Mean"])
    else:
        r_col = next((c for c in ["PTA4_ARE", "PTA4_right"] if c in df.columns), None)
        l_col = next((c for c in ["PTA4_ALE", "PTA4_left"] if c in df.columns), None)
        r = clean_numeric(df[r_col]) if r_col is not None else None
        l = clean_numeric(df[l_col]) if l_col is not None else None

        if r is not None and l is not None:
            df["PTA4_Mean"] = (r + l) / 2.0
        elif r is not None:
            df["PTA4_Mean"] = r
        elif l is not None:
            df["PTA4_Mean"] = l
        else:
            df["PTA4_Mean"] = np.nan

    snr_col = next((c for c in ["SNR", "snr", "SNR.x", "SNR.y", "SNR_mean"] if c in df.columns), None)
    df["SNR"] = clean_numeric(df[snr_col]) if snr_col is not None else np.nan

    return df[["ID", "Site", "Group", "SNR", "PTA4_Mean", "Age", "Sex", "HADS_A_SCORE", "HADS_D_SCORE"]]


def load_group_contrasts(sub_ids, contrast_name, target_channels=TARGET_CHANNELS):
    """Loads native contrast files, subsets to target intersection, and handles missing channels."""
    evokeds, kept = [], []
    for sid in sub_ids:
        f = data_root / sid / f"{contrast_name}-ave.fif"
        if f.exists():
            try:
                ev = mne.read_evokeds(f, condition=0, verbose=False)
                missing_ch = [ch for ch in target_channels if ch not in ev.ch_names]
                if missing_ch:
                    ev = mne.add_reference_channels(ev, missing_ch)
                    ev.set_montage(TARGET_MONTAGE, on_missing="ignore")
                    ev.info["bads"] = missing_ch
                    ev.interpolate_bads(reset_bads=True, mode="accurate", verbose=False)
                else:
                    ev.set_montage(TARGET_MONTAGE, on_missing="ignore")

                ev.pick(target_channels)
                evokeds.append(ev)
                kept.append(sid)
            except Exception:
                pass
    return evokeds, kept


def crop_and_align(group, ids, ref_times):
    aligned_ev, aligned_ids = [], []
    for ev, sid in zip(group, ids):
        ev = ev.copy()
        if ev.times[0] <= tmin + tol and ev.times[-1] >= tmax - tol:
            ev = ev.crop(tmin=tmin, tmax=tmax)
            if len(ev.times) == len(ref_times) and np.allclose(ev.times, ref_times, atol=1e-6):
                aligned_ev.append(ev)
                aligned_ids.append(sid)
    return aligned_ev, aligned_ids


def find_all_clusters(t_map, t_threshold, adjacency):
    pos_clusters, pos_stats = _find_clusters(t_map, threshold=t_threshold, adjacency=adjacency, tail=1)
    neg_clusters, neg_stats = _find_clusters(t_map, threshold=-t_threshold, adjacency=adjacency, tail=-1)
    return pos_clusters, pos_stats, neg_clusters, neg_stats


def expand_cluster_to_2d_mask(cluster_obj, n_times, n_channels):
    n_features = n_times * n_channels
    flat = np.zeros(n_features, dtype=bool)
    if isinstance(cluster_obj, tuple) and len(cluster_obj) == 1:
        idx = np.asarray(cluster_obj[0], dtype=int)
        flat[idx] = True
    else:
        arr = np.asarray(cluster_obj)
        if arr.dtype == bool and arr.size == n_features:
            flat = arr.copy()
        else:
            idx = arr.astype(int).ravel()
            flat[idx] = True
    return flat.reshape(n_times, n_channels)


def passes_minnbchan(mask, spatial_adj, min_nb=2):
    for t_idx in range(mask.shape[0]):
        chan_active = mask[t_idx].astype(int)
        if chan_active.sum() < min_nb:
            continue
        neighbour_count = spatial_adj.dot(chan_active)
        valid = (neighbour_count >= min_nb) & chan_active
        if valid.sum() >= min_nb:
            return True
    return False


def extract_cluster_stats(T_obs_matrix, cluster_mask, times, ch_names):
    time_inds, ch_inds = np.where(cluster_mask)
    cluster_t_values = T_obs_matrix[time_inds, ch_inds]
    peak_idx = np.argmax(np.abs(cluster_t_values))
    peak_t = cluster_t_values[peak_idx]
    peak_time = times[time_inds[peak_idx]]
    peak_channel = ch_names[ch_inds[peak_idx]]
    mean_t = np.mean(cluster_t_values)
    cluster_mass = np.sum(cluster_t_values)
    return peak_t, peak_time, peak_channel, mean_t, cluster_mass


# -----------------------------------------------------------------
# SEQUENTIAL AUTOMATION LOOP
# -----------------------------------------------------------------
for comp_idx, comp in enumerate(COMPARISONS):
    contrast_choice = f"{comp['A']}-{comp['B']}"
    fname_prefix = f"CustomContrast_{contrast_choice}".replace(" ", "_")

    for site_label, include_sites in site_configs:
        for COVARIATES_TO_CONTROL in covariate_configs:
            np.random.seed(42)

            combat_label = "combat" if APPLY_NEUROCOMBAT else "nocombat"
            if COVARIATES_TO_CONTROL:
                out_subdir = "controlled_" + "_".join(COVARIATES_TO_CONTROL) + f"_site_{combat_label}"
            else:
                out_subdir = f"uncontrolled_site_{combat_label}"

            out_dir = results_root / site_label / fname_prefix / out_subdir

            print(f"\n" + "=" * 80)
            print(f"RUNNING: Comp {comp_idx} ({contrast_choice}) | Sites: {site_label} | Covariates: {COVARIATES_TO_CONTROL} | Mode: {combat_label.capitalize()}")
            print(f"Destination: {out_dir}")
            print("=" * 80)

            try:
                # -------------------------------------------------------------
                # 1. BASELINE METADATA HARMONIZATION & TRACKING
                # -------------------------------------------------------------
                df_initial_harmonized = harmonize_meta(df_raw).drop_duplicates(subset=["ID"], keep="first").copy()
                df = df_initial_harmonized.copy()
                initial_pool_ids = set(df["ID"].astype(str).tolist())

                if include_sites:
                    df = df[df["Site"].isin(include_sites)]

                if "Sex" in df.columns:
                    if "Sex" in COVARIATES_TO_CONTROL:
                        df = df[df["Sex"].isin([1, 2])]
                        df["Sex"] = df["Sex"].map({1: "Male", 2: "Female"})
                    else:
                        df["Sex"] = df["Sex"].map({1: "Male", 2: "Female"}).fillna("Unknown")

                df = df[df["Group"].isin(["T", "C"])]

                required_cols = list(COVARIATES_TO_CONTROL)
                if APPLY_NEUROCOMBAT:
                    for bio_cov in ["Sex", "Age", "PTA4_Mean"]:
                        if bio_cov in df.columns and bio_cov not in required_cols:
                            required_cols.append(bio_cov)

                if df["SNR"].notna().any():
                    required_cols.append("SNR")

                df = df.dropna(subset=required_cols)

                if "SNR" in required_cols:
                    threshold_limits = df["Site"].map(snr_thresholds).fillna(1.0)
                    df = df[df["SNR"] >= threshold_limits]

                active_sites_current = df["Site"].unique()
                site_mapped_sets = {
                    s: set(df_map[(df_map["Site"] == s) & (df_map["NewName"] != "")]["NewName"].unique()).intersection(TARGET_SET)
                    for s in active_sites_current
                }
                INTERSECTION_CHANNELS = [ch for ch in TARGET_CHANNELS if all(ch in site_mapped_sets[s] for s in active_sites_current)]

                if not INTERSECTION_CHANNELS:
                    print(f"[SKIP] Intersection of channels is empty for Sites: {site_label}.")
                    continue

                tinnitus_ids_meta = df.loc[df["Group"].str.upper() == "T", "ID"].astype(str).tolist()
                control_ids_meta = df.loc[df["Group"].str.upper() == "C", "ID"].astype(str).tolist()
                candidate_meta_ids = set(tinnitus_ids_meta + control_ids_meta)

                # -------------------------------------------------------------
                # 2. EVOKED FILE LOADING & TIMING ALIGNMENT
                # -------------------------------------------------------------
                contrast_name = f"CustomContrast_{contrast_choice}"
                G1_raw, tinnitus_loaded = load_group_contrasts(tinnitus_ids_meta, contrast_name, target_channels=INTERSECTION_CHANNELS)
                G2_raw, control_loaded = load_group_contrasts(control_ids_meta, contrast_name, target_channels=INTERSECTION_CHANNELS)

                loaded_fif_ids = set(tinnitus_loaded + control_loaded)

                if not G1_raw or not G2_raw:
                    print(f"[SKIP] No subjects loaded for {contrast_choice} ({site_label}).")
                    continue

                ref_times = G1_raw[0].copy().crop(tmin=tmin, tmax=tmax).times
                G1, tinnitus_ids = crop_and_align(G1_raw, tinnitus_loaded, ref_times)
                G2, control_ids = crop_and_align(G2_raw, control_loaded, ref_times)

                final_included_ids = set(tinnitus_ids + control_ids)

                # -------------------------------------------------------------
                # 3. EXCLUSION AUDIT & REASON LOGGING
                # -------------------------------------------------------------
                all_excluded_ids = sorted(list(initial_pool_ids - final_included_ids))

                print("\n" + "-" * 60)
                print(f"PARTICIPANT INCLUSION/EXCLUSION AUDIT (Comp {comp_idx} | {site_label})")
                print(f"  Initial pool in metadata : {len(initial_pool_ids)}")
                print(f"  Final included in analysis: {len(final_included_ids)} (T={len(tinnitus_ids)}, C={len(control_ids)})")
                print(f"  Total participants dropped: {len(all_excluded_ids)}")
                print("-" * 60)

                if not G1 or not G2:
                    print(f"[SKIP] No subjects remaining after alignment for {contrast_choice} ({site_label}).")
                    continue

                info = G1[0].info
                times = G1[0].times
                n_times = len(times)
                n_channels = len(INTERSECTION_CHANNELS)
                n_subj = len(tinnitus_ids) + len(control_ids)

                out_dir.mkdir(parents=True, exist_ok=True)

                valid_ids = tinnitus_ids + control_ids
                df_sub = df[df["ID"].isin(valid_ids)].copy().set_index("ID").reindex(valid_ids).reset_index()

                cov_cols = []
                cov_names = []
                for cov in COVARIATES_TO_CONTROL:
                    series = df_sub[cov]
                    cov_type = COVARIATE_TYPES.get(cov, "continuous" if pd.api.types.is_numeric_dtype(series) else "categorical")
                    if cov_type == "continuous":
                        vals = series.astype(float).values
                        cov_cols.append(vals - np.mean(vals))
                        cov_names.append(f"{cov}_demeaned")
                    elif cov_type == "categorical":
                        dummies = pd.get_dummies(series.astype(str), prefix=cov, drop_first=True)
                        for col in dummies.columns:
                            cov_cols.append(dummies[col].values.astype(float))
                            cov_names.append(col)

                group_all = np.array([1] * len(G1) + [0] * len(G2))
                D = np.column_stack([np.ones(n_subj), group_all] + cov_cols)
                regressor_idx = 1
                n_cov_regressors = D.shape[1] - 2
                cond_num = np.linalg.cond(D)

                X1 = np.array([ev.data.T for ev in G1])
                X2 = np.array([ev.data.T for ev in G2])
                X_all = np.concatenate([X1, X2], axis=0)
                X_flat = X_all.reshape(n_subj, n_times * n_channels)

                # =================================================================
                # OPTIONAL NEUROCOMBAT HARMONIZATION (BIOLOGICAL COVARIATES PROTECTED)
                # =================================================================
                if APPLY_NEUROCOMBAT:
                    if neuroCombat is None:
                        raise ImportError("APPLY_NEUROCOMBAT is True, but neuroCombat is not installed.")
                    print("Applying NeuroComBat Harmonization (blind to diagnostic status)...")
                    X_flat_uv = X_flat * 1e6

                    covars = pd.DataFrame({
                        "Site": df_sub["Site"].astype(str),
                        "Sex": df_sub["Sex"].astype(str),
                        "Age": df_sub["Age"].astype(float),
                        "PTA4_Mean": df_sub["PTA4_Mean"].astype(float),
                    })

                    combat_results = neuroCombat(
                        dat=X_flat_uv.T,
                        covars=covars,
                        batch_col="Site",
                        categorical_cols=["Sex"],
                        continuous_cols=["Age", "PTA4_Mean"],
                        mean_only=True,
                    )
                    X_flat = combat_results["data"].T / 1e6
                else:
                    print("Skipping NeuroComBat Harmonization (Raw Signal Selected)...")

                X_all = X_flat.reshape(n_subj, n_times, n_channels)
                X1 = X_all[:len(G1)]
                X2 = X_all[len(G1):]

                spatial_adj, ch_names = find_ch_adjacency(info, ch_type="eeg")
                adjacency = combine_adjacency(n_times, spatial_adj)

                dfree = n_subj - D.shape[1]
                if dfree <= 0:
                    print(f"[SKIP] Insufficient degrees of freedom ({dfree}).")
                    continue
                t_threshold = t.ppf(1 - 0.05 / 2, dfree)

                if not COVARIATES_TO_CONTROL:
                    def stat_fun_uncontrolled(a, b):
                        n1, n2 = a.shape[0], b.shape[0]
                        mean1, mean2 = a.mean(axis=0), b.mean(axis=0)
                        var1, var2 = a.var(axis=0, ddof=1), b.var(axis=0, ddof=1)
                        pooled = ((n1 - 1) * var1 + (n2 - 1) * var2) / (n1 + n2 - 2)
                        return (mean1 - mean2) / np.sqrt(pooled * (1 / n1 + 1 / n2))

                    T_obs, clusters, p_values, H0 = permutation_cluster_test(
                        [X1, X2], stat_fun=stat_fun_uncontrolled, threshold=t_threshold,
                        tail=0, n_permutations=n_permutations, adjacency=adjacency,
                        out_type="mask", verbose=True,
                    )
                else:
                    X_reduced = np.column_stack([np.ones(n_subj)] + cov_cols)
                    beta_red = pinv(X_reduced) @ X_flat
                    Y_hat_red = X_reduced @ beta_red
                    resid_red = X_flat - Y_hat_red

                    X_full_pinv = pinv(D)
                    XtX_inv = pinv(D.T @ D)

                    def compute_t_flat(Y_input):
                        beta_full = X_full_pinv @ Y_input
                        resid_full = Y_input - D @ beta_full
                        sigma2 = np.sum(resid_full ** 2, axis=0) / dfree
                        se2 = np.maximum(sigma2 * XtX_inv[regressor_idx, regressor_idx], np.finfo(float).eps)
                        return beta_full[regressor_idx] / np.sqrt(se2)

                    t_obs_flat = compute_t_flat(X_flat)
                    obs_pos_c, obs_pos_s, obs_neg_c, obs_neg_s = find_all_clusters(t_obs_flat, t_threshold, adjacency)

                    H0 = []
                    print(f"\nRunning {n_permutations} permutations (Freedman-Lane, Site-Restricted)...")
                    start_time = time.time()
                    for perm in range(n_permutations):
                        perm_idx = np.arange(n_subj)
                        for site in np.unique(df_sub["Site"]):
                            site_indices = np.where(df_sub["Site"].values == site)[0]
                            perm_idx[site_indices] = np.random.permutation(site_indices)

                        Y_perm = Y_hat_red + resid_red[perm_idx]
                        t_perm_flat = compute_t_flat(Y_perm)
                        _, p_stats, _, n_stats = find_all_clusters(t_perm_flat, t_threshold, adjacency)

                        masses = []
                        if len(p_stats):
                            masses.append(np.max(np.abs(p_stats)))
                        if len(n_stats):
                            masses.append(np.max(np.abs(n_stats)))
                        H0.append(np.max(masses) if len(masses) else 0.0)

                        if perm == 0 or (perm + 1) % 100 == 0 or (perm + 1) == n_permutations:
                            elapsed = time.time() - start_time
                            speed = (perm + 1) / elapsed if elapsed > 0 else 0.0
                            remaining = n_permutations - (perm + 1)
                            eta_s = remaining / speed if speed > 0 else 0.0
                            percent = ((perm + 1) / n_permutations) * 100
                            bar_length = 20
                            filled_length = int(round(bar_length * (perm + 1) / n_permutations))
                            bar = "█" * filled_length + "-" * (bar_length - filled_length)
                            eta_str = f"{int(eta_s // 60)}m {int(eta_s % 60)}s" if eta_s > 60 else f"{eta_s:.1f}s"
                            elapsed_str = f"{int(elapsed // 60)}m {int(elapsed % 60)}s" if elapsed > 60 else f"{elapsed:.1f}s"
                            print(f"\r|{bar}| {percent:.1f}% | Perms: {perm + 1}/{n_permutations} | Elapsed: {elapsed_str} | ETA: {eta_str} | Speed: {speed:.1f} perm/s   ", end="", flush=True)

                    print()

                    observed_clusters_flat = (obs_pos_c or []) + (obs_neg_c or [])
                    observed_stats = []
                    if len(obs_pos_s) and len(obs_neg_s):
                        observed_stats = np.concatenate([obs_pos_s, obs_neg_s])
                    elif len(obs_pos_s):
                        observed_stats = np.array(obs_pos_s)
                    elif len(obs_neg_s):
                        observed_stats = np.array(obs_neg_s)

                    p_values = np.array([(np.sum(H0 >= np.abs(stat)) + 1) / (n_permutations + 1) for stat in observed_stats])
                    T_obs = t_obs_flat.reshape(n_times, n_channels)
                    clusters = [expand_cluster_to_2d_mask(cl, n_times, n_channels) for cl in observed_clusters_flat]

                T_obs_matrix = T_obs.reshape(n_times, n_channels)
                np.save(out_dir / "cluster_times.npy", times)
                np.save(out_dir / "T_obs.npy", T_obs_matrix)

                T_evoked = mne.EvokedArray(T_obs_matrix.T, info, tmin=times[0], comment="T_obs")
                T_evoked.set_montage(TARGET_MONTAGE, on_missing="ignore")
                T_evoked.save(out_dir / "T_obs-ave.fif", overwrite=True)

                t_df = pd.DataFrame(T_obs_matrix, columns=ch_names, index=times)
                t_df.index.name = "Time_s"
                t_df.to_csv(out_dir / f"{contrast_choice}_T_statistics.csv")

                # -------------------------------------------------------------
                # 4. WRITE EXTENDED REPRODUCIBILITY LOG (PRE-FILTER BASELINE)
                # -------------------------------------------------------------
                retained_counts = df_sub.groupby(["Site", "Group"]).size().unstack(fill_value=0)
                for col in ["T", "C"]:
                    if col not in retained_counts.columns:
                        retained_counts[col] = 0
                retained_counts = retained_counts[["T", "C"]]
                retained_counts["Total"] = retained_counts.sum(axis=1)

                df_excluded = df_initial_harmonized[df_initial_harmonized["ID"].isin(all_excluded_ids)]
                excluded_counts = df_excluded.groupby(["Site", "Group"]).size().unstack(fill_value=0)
                for col in ["T", "C", "Unknown"]:
                    if col not in excluded_counts.columns:
                        excluded_counts[col] = 0
                excluded_counts = excluded_counts[["T", "C", "Unknown"]]
                excluded_counts["Total"] = excluded_counts.sum(axis=1)

                initial_counts = df_initial_harmonized.groupby(["Site", "Group"]).size().unstack(fill_value=0)
                for col in ["T", "C", "Unknown"]:
                    if col not in initial_counts.columns:
                        initial_counts[col] = 0
                initial_counts = initial_counts[["T", "C", "Unknown"]]
                initial_counts["Total"] = initial_counts.sum(axis=1)

                with open(out_dir / "reproducibility_log.txt", "w") as f:
                    f.write("=== Reproducibility Log ===\n")
                    f.write(f"Contrast Choice: {contrast_choice}\n")
                    f.write(f"Controlled Covariates: {COVARIATES_TO_CONTROL}\n")
                    f.write(f"Covariate Regressors (k): {n_cov_regressors}\n")
                    if cov_cols:
                        f.write(f"Design Matrix Condition Number: {cond_num:.4f}\n")
                    f.write(f"Degrees of Freedom (Threshold df): {dfree}\n")
                    f.write(f"Cluster-forming t-Threshold: {t_threshold:.4f}\n\n")

                    f.write("=" * 60 + "\n")
                    f.write("PARTICIPANT BREAKDOWN BY SITE & GROUP\n")
                    f.write("=" * 60 + "\n\n")

                    f.write("--- 1. FINAL INCLUDED (ANALYZED) PARTICIPANTS ---\n")
                    f.write(retained_counts.to_string())
                    f.write(f"\nTotal Analyzed: {len(final_included_ids)} (T={len(tinnitus_ids)}, C={len(control_ids)})\n\n")

                    f.write("--- 2. EXCLUDED PARTICIPANTS ---\n")
                    f.write(excluded_counts.to_string())
                    f.write(f"\nTotal Dropped: {len(all_excluded_ids)}\n\n")

                    f.write("--- 3. INITIAL POOL (HARMONIZED METADATA) ---\n")
                    f.write(initial_counts.to_string())
                    f.write(f"\nTotal Initial Pool: {len(initial_pool_ids)}\n\n")

                    f.write("=" * 60 + "\n")
                    f.write("DETAILED PARTICIPANT ID LISTS\n")
                    f.write("=" * 60 + "\n\n")

                    f.write(f"Tinnitus Subjects Kept (n={len(tinnitus_ids)}):\n" + ", ".join(sorted(tinnitus_ids)) + "\n\n")
                    f.write(f"Control Subjects Kept (n={len(control_ids)}):\n" + ", ".join(sorted(control_ids)) + "\n\n")

                    f.write("--- Retained IDs by Site ---\n")
                    for s in sorted(df_sub["Site"].unique()):
                        s_tin = df_sub[(df_sub["Site"] == s) & (df_sub["Group"] == "T")]["ID"].tolist()
                        s_ctl = df_sub[(df_sub["Site"] == s) & (df_sub["Group"] == "C")]["ID"].tolist()
                        f.write(f"[{s}] Total: {len(s_tin) + len(s_ctl)} (T={len(s_tin)}, C={len(s_ctl)})\n")
                        f.write(f"   T: {', '.join(sorted(s_tin))}\n")
                        f.write(f"   C: {', '.join(sorted(s_ctl))}\n")

                    f.write("\n--- Excluded IDs by Site ---\n")
                    for s in sorted(df_excluded["Site"].unique()):
                        s_ex_tin = df_excluded[(df_excluded["Site"] == s) & (df_excluded["Group"] == "T")]["ID"].tolist()
                        s_ex_ctl = df_excluded[(df_excluded["Site"] == s) & (df_excluded["Group"] == "C")]["ID"].tolist()
                        s_ex_unk = df_excluded[(df_excluded["Site"] == s) & (~df_excluded["Group"].isin(["T", "C"]))]["ID"].tolist()
                        f.write(f"[{s}] Total Excluded: {len(s_ex_tin) + len(s_ex_ctl) + len(s_ex_unk)} (T={len(s_ex_tin)}, C={len(s_ex_ctl)}, Other={len(s_ex_unk)})\n")
                        f.write(f"   T: {', '.join(sorted(s_ex_tin))}\n")
                        f.write(f"   C: {', '.join(sorted(s_ex_ctl))}\n")
                        if s_ex_unk:
                            f.write(f"   Other: {', '.join(sorted(s_ex_unk))}\n")

                    f.write("\nAll Excluded IDs:\n" + ", ".join(all_excluded_ids) + "\n")

                # -------------------------------------------------------------
                # 5. CLUSTER FILTERING & SUMMARY EXPORT
                # -------------------------------------------------------------
                filtered_clusters, filtered_p = [], []
                for m, p in zip(clusters, p_values):
                    if m.any() and passes_minnbchan(m, spatial_adj, min_nb=2):
                        filtered_clusters.append(m)
                        filtered_p.append(p)

                best_pos_mask = best_neg_mask = None
                best_pos_p = best_neg_p = None

                if filtered_p:
                    signs = [np.sign(T_obs_matrix[m].mean()) for m in filtered_clusters]
                    pos_clusters, neg_clusters, pos_p, neg_p = [], [], [], []
                    for m, p, s in zip(filtered_clusters, filtered_p, signs):
                        if s > 0:
                            pos_clusters.append(m)
                            pos_p.append(p)
                        else:
                            neg_clusters.append(m)
                            neg_p.append(p)
                    if pos_p:
                        i = int(np.argmin(pos_p))
                        best_pos_mask, best_pos_p = pos_clusters[i], float(pos_p[i])
                    if neg_p:
                        i = int(np.argmin(neg_p))
                        best_neg_mask, best_neg_p = neg_clusters[i], float(neg_p[i])

                    beta_full = pinv(D) @ X_flat
                    for kind, mask_k, p_k, fname in [
                        ("Positive", best_pos_mask, best_pos_p, "cluster_channels_POS.txt"),
                        ("Negative", best_neg_mask, best_neg_p, "cluster_channels_NEG.txt"),
                    ]:
                        if mask_k is None:
                            continue
                        cl_suffix = "_POS" if kind == "Positive" else "_NEG"
                        np.save(out_dir / f"best_mask{cl_suffix}.npy", mask_k)

                        ch_list = [ch_names[idx] for idx in np.where(mask_k.any(axis=0))[0]]
                        sel_times = times[np.where(mask_k.any(axis=1))[0]]
                        peak_t, peak_time, peak_channel, mean_t, cluster_mass = extract_cluster_stats(
                            T_obs_matrix, mask_k, times, ch_names
                        )
                        subj_means_k = np.array([np.mean(X_all[i][mask_k]) * 1e6 for i in range(n_subj)])
                        g1_m, g2_m = subj_means_k[:len(G1)], subj_means_k[len(G1):]
                        v1_k = np.var(g1_m, ddof=1) if len(g1_m) > 1 else 0.0
                        v2_k = np.var(g2_m, ddof=1) if len(g2_m) > 1 else 0.0
                        pooled_std_k = np.sqrt(((len(g1_m) - 1) * v1_k + (len(g2_m) - 1) * v2_k) / (n_subj - 2))
                        cohens_d_k = (np.mean(g1_m) - np.mean(g2_m)) / pooled_std_k if pooled_std_k > 0 else 0.0

                        beta_coeffs_k = pinv(D) @ subj_means_k
                        group_beta_k = beta_coeffs_k[regressor_idx]
                        std_y = np.std(subj_means_k, ddof=1)
                        adj_cohens_d = group_beta_k / std_y if std_y > 0 else 0.0

                        residuals_k = subj_means_k - D @ beta_coeffs_k
                        sigma2_k = np.sum(residuals_k ** 2) / (n_subj - D.shape[1])
                        se_group_beta_k = np.sqrt((sigma2_k * pinv(D.T @ D))[regressor_idx, regressor_idx])
                        t_crit = t.ppf(0.975, n_subj - D.shape[1])

                        with open(out_dir / fname, "w") as f:
                            f.write(f"{kind} cluster (T {'>' if kind == 'Positive' else '<'} 0)\n")
                            f.write(f"p-value: {p_k:.6f}\n\n")
                            if len(sel_times):
                                f.write(f"Time window: {float(sel_times[0]):.3f} – {float(sel_times[-1]):.3f} s\n")
                                f.write(f"Duration: {float(sel_times[-1]) - float(sel_times[0]):.3f} s\n")
                                f.write(f"Cluster size: {int(np.sum(mask_k))} bins ({len(ch_list)} channels, {len(sel_times)} timepoints)\n\n")
                                f.write(f"Peak t-value: {peak_t:.3f} | Peak time: {peak_time:.3f} s | Peak channel: {peak_channel}\n")
                                f.write(f"Mean t-value: {mean_t:.3f} | Cluster mass: {cluster_mass:.3f}\n\n")
                                f.write(f"Group Beta: {group_beta_k:.3f} µV (SE: {se_group_beta_k:.3f}, 95% CI: [{group_beta_k - t_crit * se_group_beta_k:+.3f}, {group_beta_k + t_crit * se_group_beta_k:+.3f}])\n")
                                f.write(f"Adjusted Cohen's d: {adj_cohens_d:.4f} | Raw Cohen's d: {cohens_d_k:.3f}\n\n")
                            f.write("Channels:\n" + "\n".join(ch_list) + "\n")

                print(f"[SUCCESS] Finished pipeline for Comp {comp_idx} | Sites {site_label} | Covariates {COVARIATES_TO_CONTROL}")

            except Exception:
                print(f"\n[ERROR] Pipeline failed on: Comp {comp_idx} | Sites {site_label} | Covariates {COVARIATES_TO_CONTROL}")
                print(traceback.format_exc())
                results_root.mkdir(parents=True, exist_ok=True)
                with open(results_root / "pipeline_errors.txt", "a") as f_err:
                    f_err.write(f"=== Error on Comp {comp_idx} | Sites {site_label} | Covariates {COVARIATES_TO_CONTROL} ===\n")
                    f_err.write(traceback.format_exc() + "\n\n")
                continue

print("\n=== Automated Multi-Site Analysis Complete ===")