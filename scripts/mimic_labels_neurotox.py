#!/usr/bin/env python3
"""
ÉTAPE 3 — LABELS NEUROTOX : strict, intermédiaire, proxy temporel, confounders

Produit pour chaque épisode cefepime :
  - neurotox_icd_strict       : G40*/R56*/G41* uniquement (haute spécificité)
  - neurotox_icd_intermediate : strict + G93.4*/G92*/myoclonus (sensibilité)
  - neurotox_post_cefepime_proxy : événement neuro DANS [cefepime_start+6h, +96h]
      Proxy A : AED "new start" (absent 48h avant, présent dans fenêtre)
      Proxy B : EEG dans la fenêtre (si timestamps procédures dispo)
      Proxy C : bolus benzo IV "new start" dans fenêtre
  - neuro_confounder_flag     : neuro-pathologie pré-existante/concomitante
  - eligible_exposure         : durée ≥48h OU n_doses ≥3

Usage :
  from scripts.mimic_labels_neurotox import build_neurotox_labels
  df = build_neurotox_labels(df_episodes, con, data_dir, configs_dir)
"""
from __future__ import annotations

import re
import yaml
import numpy as np
import pandas as pd
from pathlib import Path
from typing import List, Optional


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def load_yaml(path: Path) -> dict:
    if not path.exists():
        return {}
    with open(path) as f:
        return yaml.safe_load(f) or {}


def normalize_code(code: str) -> str:
    """Normalize ICD code: uppercase, strip dots."""
    return str(code).upper().replace(".", "").strip()


def code_matches_patterns(code: str, patterns: List[str]) -> bool:
    code_norm = normalize_code(code)
    for pat in patterns:
        pat_norm = normalize_code(pat)
        if code_norm.startswith(pat_norm):
            return True
    return False


def drug_matches_list(drug: str, drug_list: List[str]) -> bool:
    drug_lower = str(drug).lower()
    for d in drug_list:
        if d.lower() in drug_lower:
            return True
    return False


# ---------------------------------------------------------------------------
# ICD labels (strict + intermediate + confounder)
# ---------------------------------------------------------------------------

def build_icd_labels(
    con,
    hadm_ids: List[int],
    neurotox_cfg: dict,
    confounder_cfg: dict,
) -> pd.DataFrame:
    """
    Query diagnoses_icd for all hadm_ids, return per-hadm labels.
    Returns DataFrame with columns:
      hadm_id, neurotox_icd_strict, neurotox_icd_intermediate,
      neurotox_codes_strict, neurotox_codes_intermediate,
      neuro_confounder_flag, confounder_codes
    """
    if not hadm_ids:
        return pd.DataFrame(columns=[
            "hadm_id", "neurotox_icd_strict", "neurotox_icd_intermediate",
            "neurotox_codes_strict", "neurotox_codes_intermediate",
            "neuro_confounder_flag", "confounder_codes",
        ])

    ids_str = ",".join(str(h) for h in hadm_ids if pd.notna(h))
    q = f"""
    SELECT hadm_id, icd_code, icd_version, seq_num
    FROM diagnoses_icd
    WHERE hadm_id IN ({ids_str})
      AND icd_version = 10
    ORDER BY hadm_id, seq_num
    """
    try:
        df_dx = con.execute(q).df()
    except Exception as e:
        print(f"    [WARN] ICD query failed: {e}")
        return pd.DataFrame(columns=[
            "hadm_id", "neurotox_icd_strict", "neurotox_icd_intermediate",
            "neurotox_codes_strict", "neurotox_codes_intermediate",
            "neuro_confounder_flag", "confounder_codes",
        ])

    print(f"    -> {len(df_dx):,} ICD-10 records for {df_dx['hadm_id'].nunique():,} admissions")

    if df_dx.empty:
        return pd.DataFrame(columns=[
            "hadm_id", "neurotox_icd_strict", "neurotox_icd_intermediate",
            "neurotox_codes_strict", "neurotox_codes_intermediate",
            "neuro_confounder_flag", "confounder_codes",
        ])

    strict_patterns = neurotox_cfg.get("strict_patterns", ["G40", "R56", "G41"])
    intermediate_extra = neurotox_cfg.get("intermediate_extra_patterns", [
        "G93.4", "G93.40", "G93.41", "G93.49", "G92", "G92.0", "G92.8", "G25.3"
    ])
    intermediate_all = strict_patterns + intermediate_extra
    confounder_patterns = confounder_cfg.get("all_confounder_patterns", [])

    df_dx["_strict"] = df_dx["icd_code"].apply(
        lambda c: code_matches_patterns(c, strict_patterns)
    )
    df_dx["_intermediate"] = df_dx["icd_code"].apply(
        lambda c: code_matches_patterns(c, intermediate_all)
    )
    df_dx["_confounder"] = df_dx["icd_code"].apply(
        lambda c: code_matches_patterns(c, confounder_patterns)
    )

    def agg_codes(x, mask_col, df_ref=df_dx):
        mask = df_ref.loc[x.index, mask_col]
        return "|".join(x[mask].astype(str).unique()) if mask.any() else ""

    result = df_dx.groupby("hadm_id").agg(
        neurotox_icd_strict=("_strict", "max"),
        neurotox_icd_intermediate=("_intermediate", "max"),
        neuro_confounder_flag=("_confounder", "max"),
    ).reset_index()

    # Collect matching codes (no patient data, just codes)
    codes_strict = (
        df_dx[df_dx["_strict"]]
        .groupby("hadm_id")["icd_code"]
        .apply(lambda x: "|".join(x.unique()))
        .reset_index()
        .rename(columns={"icd_code": "neurotox_codes_strict"})
    )
    codes_inter = (
        df_dx[df_dx["_intermediate"]]
        .groupby("hadm_id")["icd_code"]
        .apply(lambda x: "|".join(x.unique()))
        .reset_index()
        .rename(columns={"icd_code": "neurotox_codes_intermediate"})
    )
    codes_conf = (
        df_dx[df_dx["_confounder"]]
        .groupby("hadm_id")["icd_code"]
        .apply(lambda x: "|".join(x.unique()))
        .reset_index()
        .rename(columns={"icd_code": "confounder_codes"})
    )

    result = result.merge(codes_strict, on="hadm_id", how="left")
    result = result.merge(codes_inter, on="hadm_id", how="left")
    result = result.merge(codes_conf, on="hadm_id", how="left")

    for col in ["neurotox_icd_strict", "neurotox_icd_intermediate", "neuro_confounder_flag"]:
        result[col] = result[col].fillna(False).astype(int)
    for col in ["neurotox_codes_strict", "neurotox_codes_intermediate", "confounder_codes"]:
        result[col] = result[col].fillna("")

    n_strict = result["neurotox_icd_strict"].sum()
    n_inter = result["neurotox_icd_intermediate"].sum()
    n_conf = result["neuro_confounder_flag"].sum()
    print(f"    neurotox_icd_strict=1: {n_strict} hadm_ids")
    print(f"    neurotox_icd_intermediate=1: {n_inter} hadm_ids")
    print(f"    neuro_confounder_flag=1: {n_conf} hadm_ids")

    return result


# ---------------------------------------------------------------------------
# Proxy temporel — Proxy A : AED new start
# ---------------------------------------------------------------------------

def build_proxy_aed(
    con,
    df_episodes: pd.DataFrame,
    proxy_cfg: dict,
    data_dir: Path,
) -> pd.Series:
    """
    For each episode, detect new AED start in [cefepime_start+6h, +96h].
    "New" = drug absent in lookback_h before cefepime_start.
    Returns Series indexed by episode_id: 0/1/NaN
    """
    window_start_h = proxy_cfg.get("proxy_window_start_h", 6)
    window_end_h = proxy_cfg.get("proxy_window_end_h", 96)
    lookback_h = proxy_cfg.get("new_drug_lookback_h", 48)
    aed_list = proxy_cfg.get("aed_drugs", [])

    if not aed_list:
        print("    [WARN] AED list empty — skipping proxy A")
        return pd.Series(np.nan, index=df_episodes["episode_id"])

    # Check if prescriptions available (has starttime for temporal logic)
    rx_path = data_dir / "prescriptions.csv.gz"
    emar_path = data_dir / "emar.csv.gz"

    # Build subject_id filter
    subject_ids = list(df_episodes["subject_id"].dropna().unique().astype(int))
    ids_str = ",".join(str(s) for s in subject_ids)

    # Try prescriptions first (has starttime)
    rx_available = rx_path.exists()
    emar_available = emar_path.exists()

    df_aed = pd.DataFrame()

    if rx_available:
        # Build pattern for SQL LIKE
        aed_pattern_sql = " OR ".join(
            [f"lower(drug) LIKE '%{d.lower()}%'" for d in aed_list]
        )
        q = f"""
        SELECT
            subject_id,
            hadm_id,
            starttime,
            stoptime,
            drug,
            route
        FROM read_csv_auto('{rx_path}', compression='gzip', ignore_errors=true)
        WHERE subject_id IN ({ids_str})
          AND ({aed_pattern_sql})
        ORDER BY subject_id, starttime
        """
        try:
            df_aed = con.execute(q).df()
            df_aed["starttime"] = pd.to_datetime(df_aed["starttime"], errors="coerce")
            df_aed = df_aed.dropna(subset=["starttime"])
            print(f"    -> AED prescriptions found: {len(df_aed):,} records")
        except Exception as e:
            print(f"    [WARN] AED prescription query failed: {e}")
            df_aed = pd.DataFrame()

    if df_aed.empty and emar_available:
        # Fallback: use emar (has charttime)
        aed_pattern_sql = " OR ".join(
            [f"lower(medication) LIKE '%{d.lower()}%'" for d in aed_list]
        )
        q = f"""
        SELECT
            subject_id,
            hadm_id,
            charttime AS starttime,
            medication AS drug,
            '' AS route
        FROM read_csv_auto('{emar_path}', compression='gzip', ignore_errors=true)
        WHERE subject_id IN ({ids_str})
          AND ({aed_pattern_sql})
        ORDER BY subject_id, charttime
        """
        try:
            df_aed = con.execute(q).df()
            df_aed["starttime"] = pd.to_datetime(df_aed["starttime"], errors="coerce")
            df_aed = df_aed.dropna(subset=["starttime"])
            print(f"    -> AED emar records found: {len(df_aed):,}")
        except Exception as e:
            print(f"    [WARN] AED emar query failed: {e}")
            df_aed = pd.DataFrame()

    if df_aed.empty:
        print("    [INFO] No AED data found — proxy A = NA for all episodes")
        return pd.Series(np.nan, index=df_episodes["episode_id"])

    # Group by subject
    aed_by_subject = {
        sid: grp.reset_index(drop=True)
        for sid, grp in df_aed.groupby("subject_id")
    }

    proxy_a = {}
    for _, ep in df_episodes.iterrows():
        ep_id = ep["episode_id"]
        pid = ep["subject_id"]
        start = ep["cefepime_start"]
        if pd.isna(start):
            proxy_a[ep_id] = np.nan
            continue
        start = pd.Timestamp(start)

        subj_aed = aed_by_subject.get(pid, pd.DataFrame())
        if subj_aed.empty:
            proxy_a[ep_id] = 0
            continue

        # Window
        win_start = start + pd.Timedelta(hours=window_start_h)
        win_end = start + pd.Timedelta(hours=window_end_h)
        lookback_start = start - pd.Timedelta(hours=lookback_h)

        # AEDs in window
        in_window = subj_aed[
            (subj_aed["starttime"] >= win_start) &
            (subj_aed["starttime"] <= win_end)
        ]
        if in_window.empty:
            proxy_a[ep_id] = 0
            continue

        # For each AED in window, check if it was already present before
        found_new = False
        for _, aed_row in in_window.iterrows():
            drug_name = str(aed_row["drug"]).lower()
            # Check if any similar drug in lookback window
            pre_existing = subj_aed[
                (subj_aed["starttime"] >= lookback_start) &
                (subj_aed["starttime"] < win_start)
            ]
            # "Similar drug" = same drug keyword match
            already_present = False
            for _, pre_row in pre_existing.iterrows():
                pre_drug = str(pre_row["drug"]).lower()
                # Check overlap of drug keywords
                for kw in aed_list:
                    kw_l = kw.lower()
                    if kw_l in drug_name and kw_l in pre_drug:
                        already_present = True
                        break
                if already_present:
                    break
            if not already_present:
                found_new = True
                break

        proxy_a[ep_id] = int(found_new)

    return pd.Series(proxy_a)


# ---------------------------------------------------------------------------
# Proxy temporel — Proxy C : Benzo IV new start
# ---------------------------------------------------------------------------

def build_proxy_benzo(
    con,
    df_episodes: pd.DataFrame,
    proxy_cfg: dict,
    data_dir: Path,
) -> pd.Series:
    """
    Detect new IV benzo start in temporal window.
    Returns Series indexed by episode_id: 0/1/NaN
    """
    window_start_h = proxy_cfg.get("proxy_window_start_h", 6)
    window_end_h = proxy_cfg.get("proxy_window_end_h", 96)
    lookback_h = proxy_cfg.get("new_drug_lookback_h", 48)
    benzo_list = proxy_cfg.get("benzo_iv_drugs", [])
    benzo_routes = proxy_cfg.get("benzo_iv_routes", ["IV", "IVPB", "IV BOLUS", "IM"])

    if not benzo_list:
        return pd.Series(np.nan, index=df_episodes["episode_id"])

    subject_ids = list(df_episodes["subject_id"].dropna().unique().astype(int))
    ids_str = ",".join(str(s) for s in subject_ids)

    rx_path = data_dir / "prescriptions.csv.gz"
    emar_path = data_dir / "emar.csv.gz"

    df_benzo = pd.DataFrame()

    if rx_path.exists():
        benzo_pattern_sql = " OR ".join(
            [f"lower(drug) LIKE '%{d.lower()}%'" for d in benzo_list]
        )
        route_sql = " OR ".join([f"route = '{r}'" for r in benzo_routes])
        q = f"""
        SELECT subject_id, hadm_id, starttime, drug, route
        FROM read_csv_auto('{rx_path}', compression='gzip', ignore_errors=true)
        WHERE subject_id IN ({ids_str})
          AND ({benzo_pattern_sql})
          AND ({route_sql})
        ORDER BY subject_id, starttime
        """
        try:
            df_benzo = con.execute(q).df()
            df_benzo["starttime"] = pd.to_datetime(df_benzo["starttime"], errors="coerce")
            df_benzo = df_benzo.dropna(subset=["starttime"])
            print(f"    -> Benzo IV prescriptions found: {len(df_benzo):,} records")
        except Exception as e:
            print(f"    [WARN] Benzo query failed: {e}")
            df_benzo = pd.DataFrame()

    if df_benzo.empty and emar_path.exists():
        benzo_pattern_sql = " OR ".join(
            [f"lower(medication) LIKE '%{d.lower()}%'" for d in benzo_list]
        )
        q = f"""
        SELECT subject_id, hadm_id, charttime AS starttime, medication AS drug, '' AS route
        FROM read_csv_auto('{emar_path}', compression='gzip', ignore_errors=true)
        WHERE subject_id IN ({ids_str})
          AND ({benzo_pattern_sql})
        ORDER BY subject_id, charttime
        """
        try:
            df_benzo = con.execute(q).df()
            df_benzo["starttime"] = pd.to_datetime(df_benzo["starttime"], errors="coerce")
            df_benzo = df_benzo.dropna(subset=["starttime"])
            print(f"    -> Benzo emar records found: {len(df_benzo):,}")
        except Exception as e:
            print(f"    [WARN] Benzo emar query failed: {e}")
            df_benzo = pd.DataFrame()

    if df_benzo.empty:
        return pd.Series(np.nan, index=df_episodes["episode_id"])

    benzo_by_subject = {
        sid: grp.reset_index(drop=True)
        for sid, grp in df_benzo.groupby("subject_id")
    }

    proxy_c = {}
    for _, ep in df_episodes.iterrows():
        ep_id = ep["episode_id"]
        pid = ep["subject_id"]
        start = ep["cefepime_start"]
        if pd.isna(start):
            proxy_c[ep_id] = np.nan
            continue
        start = pd.Timestamp(start)

        subj_benzo = benzo_by_subject.get(pid, pd.DataFrame())
        if subj_benzo.empty:
            proxy_c[ep_id] = 0
            continue

        win_start = start + pd.Timedelta(hours=window_start_h)
        win_end = start + pd.Timedelta(hours=window_end_h)
        lookback_start = start - pd.Timedelta(hours=lookback_h)

        in_window = subj_benzo[
            (subj_benzo["starttime"] >= win_start) &
            (subj_benzo["starttime"] <= win_end)
        ]
        if in_window.empty:
            proxy_c[ep_id] = 0
            continue

        found_new = False
        for _, bz_row in in_window.iterrows():
            drug_name = str(bz_row["drug"]).lower()
            pre_existing = subj_benzo[
                (subj_benzo["starttime"] >= lookback_start) &
                (subj_benzo["starttime"] < win_start)
            ]
            already_present = False
            for _, pre_row in pre_existing.iterrows():
                pre_drug = str(pre_row["drug"]).lower()
                for kw in benzo_list:
                    kw_l = kw.lower()
                    if kw_l in drug_name and kw_l in pre_drug:
                        already_present = True
                        break
                if already_present:
                    break
            if not already_present:
                found_new = True
                break

        proxy_c[ep_id] = int(found_new)

    return pd.Series(proxy_c)


# ---------------------------------------------------------------------------
# Proxy temporel — Proxy B : EEG (procédures, sans timestamp précis)
# ---------------------------------------------------------------------------

def build_proxy_eeg(
    con,
    hadm_ids: List[int],
    proc_cfg: dict,
) -> pd.Series:
    """
    Detect EEG procedure within hadm_id.
    Note: procedures_icd has no precise timestamp — returns hadm-level flag.
    Returns dict {hadm_id -> 0/1} or empty if unavailable.
    """
    eeg_prefixes = proc_cfg.get("eeg_icd10_pcs_prefixes", ["4A00", "4A10"])
    temporal_available = proc_cfg.get("temporal_available", False)

    if not hadm_ids:
        return {}

    ids_str = ",".join(str(h) for h in hadm_ids if pd.notna(h))
    q = f"""
    SELECT hadm_id, icd_code, icd_version
    FROM procedures_icd
    WHERE hadm_id IN ({ids_str})
      AND icd_version = 10
    ORDER BY hadm_id
    """
    try:
        df_proc = con.execute(q).df()
    except Exception as e:
        print(f"    [WARN] Procedures query failed: {e}")
        return {}

    if df_proc.empty:
        return {}

    eeg_matches = df_proc["icd_code"].apply(
        lambda c: code_matches_patterns(c, eeg_prefixes)
    )
    df_eeg = df_proc[eeg_matches]
    eeg_hadm = set(df_eeg["hadm_id"].unique())
    n_eeg = len(eeg_hadm)
    print(f"    -> EEG procedure (ICD-10-PCS) found in {n_eeg} admissions (no timestamp — hadm-level only)")

    return {hid: (1 if hid in eeg_hadm else 0) for hid in hadm_ids}


# ---------------------------------------------------------------------------
# Eligible exposure flag
# ---------------------------------------------------------------------------

def compute_eligible_exposure(df_episodes: pd.DataFrame) -> pd.Series:
    """
    eligible_exposure = 1 if duration_hours >= 48 OR n_doses >= 3
    """
    df = df_episodes.copy()

    # Compute duration if not present
    if "duration_hours" not in df.columns:
        df["cefepime_start"] = pd.to_datetime(df["cefepime_start"], errors="coerce")
        df["cefepime_end"] = pd.to_datetime(df["cefepime_end"], errors="coerce")
        df["duration_hours"] = (
            df["cefepime_end"] - df["cefepime_start"]
        ).dt.total_seconds() / 3600

    n_doses_col = "n_doses" if "n_doses" in df.columns else None

    dur_ok = df["duration_hours"].fillna(0) >= 48
    if n_doses_col:
        n_ok = df[n_doses_col].fillna(0) >= 3
        eligible = (dur_ok | n_ok).astype(int)
    else:
        eligible = dur_ok.astype(int)

    return eligible


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def build_neurotox_labels(
    df_episodes: pd.DataFrame,
    con,
    data_dir: Path,
    configs_dir: Path,
) -> pd.DataFrame:
    """
    Augment df_episodes with all neurotox labels, proxy signals, and confounder flags.

    Returns df_episodes with new columns:
      - neurotox_icd_strict
      - neurotox_icd_intermediate
      - neurotox_codes_strict
      - neurotox_codes_intermediate
      - neurotox_post_cefepime_proxy  (composite: A OR C; B added if available)
      - proxy_aed_new_start           (Proxy A)
      - proxy_benzo_iv_new_start      (Proxy C)
      - proxy_eeg_hadm                (Proxy B — hadm level, no timestamp)
      - neuro_confounder_flag
      - confounder_codes
      - eligible_exposure
    """
    print("  [Labels] Building neurotox labels (strict / intermediate / proxy / confounder)...", flush=True)

    # Load configs
    neurotox_cfg = load_yaml(configs_dir / "neurotox_icd10.yaml")
    proxy_cfg = load_yaml(configs_dir / "neurotox_proxy_meds.yaml")
    proc_cfg = load_yaml(configs_dir / "neurotox_proxy_procedures.yaml")
    confounder_cfg = load_yaml(configs_dir / "neuro_confounders_icd10.yaml")

    hadm_ids = [int(h) for h in df_episodes["hadm_id"].dropna().unique()]
    subject_ids = list(df_episodes["subject_id"].dropna().unique().astype(int))

    # --- ICD labels ---
    print("  [Labels] ICD-based labels...", flush=True)
    df_icd = build_icd_labels(con, hadm_ids, neurotox_cfg, confounder_cfg)

    # Merge ICD labels
    df_out = df_episodes.copy()
    df_out = df_out.merge(
        df_icd[[
            "hadm_id",
            "neurotox_icd_strict", "neurotox_icd_intermediate",
            "neurotox_codes_strict", "neurotox_codes_intermediate",
            "neuro_confounder_flag", "confounder_codes",
        ]],
        on="hadm_id", how="left",
    )
    for col in ["neurotox_icd_strict", "neurotox_icd_intermediate", "neuro_confounder_flag"]:
        df_out[col] = df_out[col].fillna(0).astype(int)

    # --- Proxy temporel : AED new start (A) ---
    print("  [Labels] Proxy A — AED new start...", flush=True)
    df_out["cefepime_start"] = pd.to_datetime(df_out["cefepime_start"], errors="coerce")
    try:
        proxy_a = build_proxy_aed(con, df_out, proxy_cfg, data_dir)
        df_out["proxy_aed_new_start"] = df_out["episode_id"].map(proxy_a)
    except Exception as e:
        print(f"    [WARN] Proxy A failed: {e}")
        df_out["proxy_aed_new_start"] = np.nan

    # --- Proxy temporel : Benzo IV (C) ---
    print("  [Labels] Proxy C — Benzo IV new start...", flush=True)
    try:
        proxy_c = build_proxy_benzo(con, df_out, proxy_cfg, data_dir)
        df_out["proxy_benzo_iv_new_start"] = df_out["episode_id"].map(proxy_c)
    except Exception as e:
        print(f"    [WARN] Proxy C failed: {e}")
        df_out["proxy_benzo_iv_new_start"] = np.nan

    # --- Proxy temporel : EEG (B — hadm level, no timestamp) ---
    print("  [Labels] Proxy B — EEG procedure (hadm-level)...", flush=True)
    try:
        eeg_hadm_map = build_proxy_eeg(con, hadm_ids, proc_cfg)
        if eeg_hadm_map:
            df_out["proxy_eeg_hadm"] = df_out["hadm_id"].map(eeg_hadm_map).fillna(0).astype(int)
        else:
            df_out["proxy_eeg_hadm"] = np.nan
    except Exception as e:
        print(f"    [WARN] Proxy B failed: {e}")
        df_out["proxy_eeg_hadm"] = np.nan

    # --- Composite proxy: neurotox_post_cefepime_proxy ---
    # = 1 if Proxy A OR Proxy C = 1
    # NA if both are NA
    # Note: Proxy B (EEG) is hadm-level only, kept separate
    a = df_out["proxy_aed_new_start"]
    c = df_out["proxy_benzo_iv_new_start"]

    proxy_composite = pd.Series(np.nan, index=df_out.index)
    both_valid = a.notna() | c.notna()
    proxy_composite[both_valid] = (
        (a.fillna(0) == 1) | (c.fillna(0) == 1)
    )[both_valid].astype(int)
    df_out["neurotox_post_cefepime_proxy"] = proxy_composite

    # --- Eligible exposure ---
    df_out["eligible_exposure"] = compute_eligible_exposure(df_out)

    # --- Summary ---
    n_ep = len(df_out)
    n_strict = df_out["neurotox_icd_strict"].sum()
    n_inter = df_out["neurotox_icd_intermediate"].sum()
    n_proxy = df_out["neurotox_post_cefepime_proxy"].sum() if df_out["neurotox_post_cefepime_proxy"].notna().any() else "NA"
    n_conf = df_out["neuro_confounder_flag"].sum()
    n_elig = df_out["eligible_exposure"].sum()

    print(f"  [Labels] Summary ({n_ep} episodes):")
    print(f"    neurotox_icd_strict=1:        {n_strict} ({100*n_strict/max(n_ep,1):.1f}%)")
    print(f"    neurotox_icd_intermediate=1:  {n_inter} ({100*n_inter/max(n_ep,1):.1f}%)")
    print(f"    neurotox_post_cefepime_proxy: {n_proxy}")
    print(f"    neuro_confounder_flag=1:      {n_conf} ({100*n_conf/max(n_ep,1):.1f}%)")
    print(f"    eligible_exposure=1:          {n_elig} ({100*n_elig/max(n_ep,1):.1f}%)")

    return df_out


# ---------------------------------------------------------------------------
# Standalone entry point
# ---------------------------------------------------------------------------

def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data_mimicv")
    parser.add_argument("--output-dir", default="outputs/mimicv_results")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    output_dir = Path(args.output_dir)
    configs_dir = Path("configs")

    ep_path = output_dir / "cefepime_features.parquet"
    if not ep_path.exists():
        ep_path = output_dir / "cefepime_episodes.parquet"
    if not ep_path.exists():
        raise FileNotFoundError(f"Episodes not found: run extract + features first.")

    import duckdb
    df_ep = pd.read_parquet(ep_path)
    if args.smoke:
        df_ep = df_ep.head(50)

    con = duckdb.connect(":memory:")
    con.execute("SET threads=4; SET memory_limit='6GB';")
    for tname, fname in [
        ("diagnoses_icd", "diagnoses_icd.csv.gz"),
        ("procedures_icd", "procedures_icd.csv.gz"),
    ]:
        p = data_dir / fname
        if p.exists():
            con.execute(
                f"CREATE OR REPLACE VIEW {tname} AS "
                f"SELECT * FROM read_csv_auto('{p}', compression='gzip', ignore_errors=true)"
            )

    df_out = build_neurotox_labels(df_ep, con, data_dir, configs_dir)
    out_path = output_dir / "cefepime_neurotox_labels.parquet"
    df_out.to_parquet(out_path, index=False)
    print(f"  Saved: {out_path}")
    con.close()
    return df_out


if __name__ == "__main__":
    main()
