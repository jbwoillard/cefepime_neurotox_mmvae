#!/usr/bin/env python3
"""
ÉTAPE 2+3 — COVARIABLES + LABELS
Joins cefepime_episodes avec :
- démographie (patients, admissions)
- poids/taille (omr)
- créatinine (labevents)
- MIC (microbiologyevents)
- neurotox labels stricts/intermédiaires/proxy temporels (mimic_labels_neurotox)
- neuro_confounder_flag
- eligible_exposure
- efficacy_label (discharge_location / hospital_expire_flag)

Produit cefepime_features.parquet

Usage: python scripts/mimic_build_episode_features.py --data-dir data_mimicv --output-dir outputs/mimicv_results
"""
import argparse
import sys
from pathlib import Path
import re
import yaml
import numpy as np
import pandas as pd
import duckdb

# Ensure project root on path for imports
ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))


# Cockcroft-Gault
def clcr_cg(age: float, wt_kg: float, scr_umol: float, sex_female: int) -> float:
    if any(np.isnan(v) for v in [age, wt_kg, scr_umol]) or scr_umol <= 0:
        return np.nan
    scr_mgdl = scr_umol / 88.4
    clcr = (140 - age) * wt_kg / (72 * scr_mgdl)
    if sex_female:
        clcr *= 0.85
    return max(clcr, 5.0)  # floor at 5


def lbw_janmahasatian(wt_kg: float, ht_cm: float, sex_female: int) -> float:
    if any(np.isnan(v) for v in [wt_kg, ht_cm]):
        return np.nan
    if ht_cm <= 0:
        return np.nan
    bmi = wt_kg / ((ht_cm / 100) ** 2)
    if sex_female:
        lbw = 9270 * wt_kg / (8780 + 244 * bmi)
    else:
        lbw = 9270 * wt_kg / (6680 + 216 * bmi)
    return max(lbw, 20.0)


def clcr_lbw(age, lbw, scr_umol, sex_female):
    if any(np.isnan(v) for v in [age, lbw, scr_umol]) or scr_umol <= 0:
        return np.nan
    scr_mgdl = scr_umol / 88.4
    clcr = (140 - age) * lbw / (72 * scr_mgdl)
    if sex_female:
        clcr *= 0.85
    return max(clcr, 5.0)


def setup_duckdb(data_dir: Path):
    con = duckdb.connect(":memory:")
    con.execute("SET threads=4; SET memory_limit='6GB';")
    tables = {
        "patients": "patients.csv.gz",
        "admissions": "admissions.csv.gz",
        "labevents": "labevents.csv.gz",
        "d_labitems": "d_labitems.csv.gz",
        "microbiologyevents": "microbiologyevents.csv.gz",
        "diagnoses_icd": "diagnoses_icd.csv.gz",
        "d_icd_diagnoses": "d_icd_diagnoses.csv.gz",
        "procedures_icd": "procedures_icd.csv.gz",
        "omr": "omr.csv.gz",
    }
    for tname, fname in tables.items():
        p = data_dir / fname
        if p.exists():
            con.execute(
                f"CREATE OR REPLACE VIEW {tname} AS "
                f"SELECT * FROM read_csv_auto('{p}', compression='gzip', ignore_errors=true)"
            )
    return con


def get_demographics(con, subject_ids: list) -> pd.DataFrame:
    """Extract age, sex, anchor_age, anchor_year from patients and admissions."""
    print("  Extracting demographics...", flush=True)
    ids_str = ",".join(str(s) for s in subject_ids)
    q = f"""
    SELECT
        p.subject_id,
        p.gender,
        p.anchor_age,
        p.anchor_year,
        p.dod,
        a.hadm_id,
        a.admittime,
        a.dischtime,
        a.deathtime,
        a.hospital_expire_flag,
        a.discharge_location
    FROM patients p
    LEFT JOIN admissions a USING (subject_id)
    WHERE p.subject_id IN ({ids_str})
    """
    df = con.execute(q).df()
    print(f"    -> {len(df):,} patient-admission records")
    return df


def get_weight_height(con, subject_ids: list) -> pd.DataFrame:
    """Extract weight and height from OMR table."""
    print("  Extracting weight/height from OMR...", flush=True)
    ids_str = ",".join(str(s) for s in subject_ids)
    q = f"""
    SELECT
        subject_id,
        chartdate,
        result_name,
        result_value
    FROM omr
    WHERE subject_id IN ({ids_str})
      AND (
        lower(result_name) LIKE '%weight%'
        OR lower(result_name) LIKE '%height%'
        OR lower(result_name) LIKE '%bmi%'
      )
    ORDER BY subject_id, chartdate
    """
    df = con.execute(q).df()
    print(f"    -> {len(df):,} weight/height records")
    return df


def get_creatinine(con, subject_ids: list, hadm_ids: list) -> pd.DataFrame:
    """Extract creatinine from labevents, filtered to relevant subjects/admissions."""
    print("  Extracting creatinine from labevents...", flush=True)
    ids_str = ",".join(str(s) for s in subject_ids)
    q = f"""
    SELECT
        l.labevent_id,
        l.subject_id,
        l.hadm_id,
        l.charttime,
        l.itemid,
        d.label,
        l.value,
        l.valuenum,
        l.valueuom
    FROM labevents l
    LEFT JOIN d_labitems d USING (itemid)
    WHERE l.subject_id IN ({ids_str})
      AND (
        lower(d.label) LIKE '%creatinine%'
        AND lower(d.label) NOT LIKE '%clearance%'
        AND lower(d.label) NOT LIKE '%ratio%'
        AND lower(d.label) NOT LIKE '%urine%'
        AND lower(d.fluid) NOT LIKE '%urine%'
      )
    ORDER BY l.subject_id, l.charttime
    """
    df = con.execute(q).df()
    print(f"    -> {len(df):,} creatinine records")
    return df


def get_mic(con, subject_ids: list) -> pd.DataFrame:
    """Extract cefepime MIC from microbiologyevents."""
    print("  Extracting MIC from microbiologyevents...", flush=True)
    ids_str = ",".join(str(s) for s in subject_ids)
    q = f"""
    SELECT
        subject_id,
        hadm_id,
        chartdate,
        charttime,
        org_name,
        ab_name,
        dilution_text,
        dilution_comparison,
        dilution_value,
        interpretation
    FROM microbiologyevents
    WHERE subject_id IN ({ids_str})
      AND (
        lower(ab_name) LIKE '%cefepime%'
        OR lower(ab_name) LIKE '%cefep%'
      )
    ORDER BY subject_id, chartdate
    """
    df = con.execute(q).df()
    print(f"    -> {len(df):,} cefepime susceptibility records")
    return df


def get_neurotox_labels(con, hadm_ids: list, neurotox_patterns: list) -> pd.DataFrame:
    """Extract diagnoses and apply neurotox ICD10 patterns."""
    print("  Extracting diagnoses for neurotox labels...", flush=True)
    ids_str = ",".join(str(h) for h in hadm_ids if pd.notna(h))
    if not ids_str:
        return pd.DataFrame(columns=["hadm_id", "neurotox_label", "neurotox_codes"])
    q = f"""
    SELECT
        hadm_id,
        icd_code,
        icd_version,
        seq_num
    FROM diagnoses_icd
    WHERE hadm_id IN ({ids_str})
      AND icd_version = 10
    ORDER BY hadm_id, seq_num
    """
    df_dx = con.execute(q).df()
    print(f"    -> {len(df_dx):,} ICD-10 diagnosis records")

    if df_dx.empty:
        return pd.DataFrame(columns=["hadm_id", "neurotox_label", "neurotox_codes"])

    # Apply patterns
    def matches_neurotox(code: str) -> bool:
        code = str(code).upper().replace(".", "")
        for pat in neurotox_patterns:
            pat_norm = pat.upper().replace(".", "")
            if code.startswith(pat_norm):
                return True
        return False

    df_dx["is_neurotox"] = df_dx["icd_code"].apply(matches_neurotox)
    neurotox = df_dx.groupby("hadm_id").agg(
        neurotox_label=("is_neurotox", "max"),
        neurotox_codes=("icd_code", lambda x: "|".join(x[df_dx.loc[x.index, "is_neurotox"]])),
    ).reset_index()
    neurotox["neurotox_label"] = neurotox["neurotox_label"].astype(int)
    return neurotox


def _parse_numeric(s) -> float:
    """Strip common unit suffixes and return float, or NaN."""
    if s is None or (isinstance(s, float) and np.isnan(s)):
        return np.nan
    cleaned = (str(s).strip().lower()
               .replace("kg", "").replace("lbs", "").replace("lb", "")
               .replace("cm", "").replace("in", "").replace('"', "")
               .replace(",", ".").strip())
    try:
        return float(cleaned)
    except (ValueError, TypeError):
        return np.nan


# WT_kg plausibility limits
_WT_MIN_KG = 20.0
_WT_MAX_KG = 300.0

# HT_cm plausibility limits
_HT_MIN_CM = 100.0
_HT_MAX_CM = 250.0

# SCr plausibility limits (mg/dL before conversion)
_SCR_MIN_MGDL = 0.1
_SCR_MAX_MGDL = 25.0   # ESRD max ~20 mg/dL; 808 observed is clearly an error

# Dose plausibility limits
DOSE_MAX_PER_ADMIN_MG = 6000.0   # 6 g per admin is extreme high bound
DOSE_MAX_DAILY_MG = 24000.0      # 6g q6h = 24 g/day upper bound


def parse_weight_from_omr(result_name: str, result_value) -> float:
    """
    Parse weight from OMR row with unit detection from result_name.

    MIMIC OMR stores weight as:
      - 'Weight (Lbs)' → value in pounds → convert to kg
      - 'Weight'       → also stored in pounds in MIMIC (US convention)
    Returns kg, filtered to [_WT_MIN_KG, _WT_MAX_KG]. NaN if implausible.
    """
    val = _parse_numeric(result_value)
    if np.isnan(val):
        return np.nan
    name_lower = str(result_name).lower()
    # All OMR weight rows in MIMIC are in lbs (US hospital convention)
    # 'Weight (Lbs)' is explicit; 'Weight' median is also ~170 → lbs
    val_kg = val * 0.453592
    if _WT_MIN_KG <= val_kg <= _WT_MAX_KG:
        return round(val_kg, 1)
    return np.nan


def parse_height_from_omr(result_name: str, result_value) -> float:
    """
    Parse height from OMR row with unit detection from result_name.

    MIMIC OMR stores height as:
      - 'Height (Inches)' → value in inches → convert to cm
      - 'Height'          → same convention, likely inches
    Returns cm, filtered to [_HT_MIN_CM, _HT_MAX_CM]. NaN if implausible.
    """
    val = _parse_numeric(result_value)
    if np.isnan(val):
        return np.nan
    name_lower = str(result_name).lower()
    if "inch" in name_lower or "in" in name_lower:
        val_cm = val * 2.54
    elif val < 10.0:    # likely meters
        val_cm = val * 100.0
    elif val <= 9.0:    # impossible
        return np.nan
    else:
        # 'Height' without unit in MIMIC is also inches (US convention)
        # Median ~67 inches ≈ 170 cm; if 50–84 inches → plausible
        if 48.0 <= val <= 96.0:
            val_cm = val * 2.54
        elif _HT_MIN_CM <= val <= _HT_MAX_CM:
            val_cm = val  # already cm
        else:
            return np.nan
    if _HT_MIN_CM <= val_cm <= _HT_MAX_CM:
        return round(val_cm, 1)
    return np.nan


# Keep old names as aliases for backward compat (unused after this refactor)
def parse_weight_value(val_str: str) -> float:
    return parse_weight_from_omr("Weight (Lbs)", val_str)


def parse_height_value(val_str: str) -> float:
    return parse_height_from_omr("Height (Inches)", val_str)


def creatinine_to_umol(val: float, unit: str) -> tuple:
    """
    Convert creatinine to µmol/L. Returns (value, unit_flag).
    Applies plausibility filter: SCr [_SCR_MIN_MGDL, _SCR_MAX_MGDL] mg/dL.
    """
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return np.nan, "missing"
    if val <= 0:
        return np.nan, "zero_or_negative"
    unit_s = str(unit).lower().strip() if unit else ""

    if "mg/dl" in unit_s or unit_s == "mg/dl":
        if not (_SCR_MIN_MGDL <= val <= _SCR_MAX_MGDL):
            return np.nan, "outlier_mgdl"
        return round(val * 88.4, 1), "converted_from_mgdl"
    elif "umol" in unit_s or "µmol" in unit_s or "μmol" in unit_s:
        # µmol/L range: ~8.8–2210
        if not (8.0 <= val <= 2210.0):
            return np.nan, "outlier_umol"
        return round(val, 1), "umol_L"
    elif "mmol" in unit_s:
        val_umol = val * 1000.0
        if not (8.0 <= val_umol <= 2210.0):
            return np.nan, "outlier_mmol"
        return round(val_umol, 1), "converted_from_mmol"
    else:
        # MIMIC: almost all creatinine in mg/dL (confirmed from audit)
        if _SCR_MIN_MGDL <= val <= _SCR_MAX_MGDL:
            return round(val * 88.4, 1), "assumed_mgdl"
        return np.nan, "unknown_unit"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data_mimicv")
    parser.add_argument("--output-dir", default="outputs/mimicv_results")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"=== ÉTAPE 2+3: Covariables + Labels {'[SMOKE]' if args.smoke else ''} ===")

    # Load episodes
    ep_path = output_dir / "cefepime_episodes.parquet"
    if not ep_path.exists():
        raise FileNotFoundError(f"Episodes not found: {ep_path}. Run mimic_extract_cefepime.py first.")
    df_ep = pd.read_parquet(ep_path)
    if args.smoke:
        df_ep = df_ep.head(50)
    print(f"  Loaded {len(df_ep)} episodes")

    subject_ids = list(df_ep["subject_id"].dropna().unique().astype(int))
    hadm_ids = list(df_ep["hadm_id"].dropna().unique().astype(int))

    # Load neurotox config (legacy broad patterns kept for backward compat)
    neurotox_cfg_path = Path("configs/neurotox_icd10.yaml")
    if neurotox_cfg_path.exists():
        with open(neurotox_cfg_path) as f:
            neurotox_cfg = yaml.safe_load(f)
        neurotox_patterns = neurotox_cfg.get("patterns", [])
    else:
        neurotox_patterns = ["G40", "R56", "G93.4", "G92", "F05", "R40", "G25.3", "G41"]
    print(f"  Neurotox patterns (legacy broad): {len(neurotox_patterns)}")

    con = setup_duckdb(data_dir)

    # --- Demographics ---
    df_demo = get_demographics(con, subject_ids)
    df_demo["admittime"] = pd.to_datetime(df_demo["admittime"], errors="coerce")
    df_demo["dischtime"] = pd.to_datetime(df_demo["dischtime"], errors="coerce")
    df_demo["deathtime"] = pd.to_datetime(df_demo["deathtime"], errors="coerce")

    # Compute age at admission: anchor_age is age at anchor_year
    # Use anchor_age directly as approximation (MIMIC de-identification)
    df_demo["AGE_y"] = df_demo["anchor_age"].astype(float)
    df_demo["SEX_F"] = (df_demo["gender"].str.upper() == "F").astype(float)

    # Keep most relevant admission per subject/hadm
    df_demo_clean = df_demo.drop_duplicates(subset=["subject_id", "hadm_id"])

    # --- Weight / Height from OMR ---
    df_wh = get_weight_height(con, subject_ids)
    df_wh["chartdate"] = pd.to_datetime(df_wh["chartdate"], errors="coerce")

    wt_rows = df_wh[df_wh["result_name"].str.lower().str.contains("weight", na=False)].copy()
    ht_rows = df_wh[df_wh["result_name"].str.lower().str.contains("height", na=False)].copy()

    # Use result_name for unit detection (lbs/inches vs kg/cm)
    wt_rows["WT_kg"] = wt_rows.apply(
        lambda r: parse_weight_from_omr(r["result_name"], r["result_value"]), axis=1
    )
    ht_rows["HT_cm"] = ht_rows.apply(
        lambda r: parse_height_from_omr(r["result_name"], r["result_value"]), axis=1
    )

    # QC: print pre/post distribution (counts only)
    n_wt_raw = wt_rows.shape[0]
    n_wt_valid = wt_rows["WT_kg"].notna().sum()
    print(f"  Weight QC: {n_wt_raw} raw records → {n_wt_valid} valid kg values ({100*n_wt_valid/max(n_wt_raw,1):.1f}%)")
    n_ht_raw = ht_rows.shape[0]
    n_ht_valid = ht_rows["HT_cm"].notna().sum()
    print(f"  Height QC: {n_ht_raw} raw records → {n_ht_valid} valid cm values ({100*n_ht_valid/max(n_ht_raw,1):.1f}%)")

    wt_rows = wt_rows.dropna(subset=["WT_kg"])
    ht_rows = ht_rows.dropna(subset=["HT_cm"])

    # Last weight per subject (closest to any time)
    wt_last = (
        wt_rows.sort_values("chartdate")
        .groupby("subject_id")
        .last()[["WT_kg", "chartdate"]]
        .rename(columns={"chartdate": "wt_date"})
        .reset_index()
    )
    ht_last = (
        ht_rows.sort_values("chartdate")
        .groupby("subject_id")
        .last()[["HT_cm", "chartdate"]]
        .rename(columns={"chartdate": "ht_date"})
        .reset_index()
    )

    # --- Creatinine ---
    df_scr = get_creatinine(con, subject_ids, hadm_ids)
    df_scr["charttime"] = pd.to_datetime(df_scr["charttime"], errors="coerce")
    df_scr = df_scr.dropna(subset=["charttime", "valuenum"])
    n_scr_raw = len(df_scr)
    df_scr["scr_umol"], df_scr["scr_unit_flag"] = zip(
        *df_scr.apply(lambda r: creatinine_to_umol(r["valuenum"], r["valueuom"]), axis=1)
    )
    n_scr_valid = df_scr["scr_umol"].notna().sum()
    n_scr_outlier = (df_scr["scr_unit_flag"].isin(["outlier_mgdl", "outlier_umol", "outlier_mmol"])).sum()
    print(f"  SCr QC: {n_scr_raw} raw → {n_scr_valid} valid µmol/L, {n_scr_outlier} outliers filtered")
    df_scr = df_scr.dropna(subset=["scr_umol"])

    # --- MIC ---
    df_mic = get_mic(con, subject_ids)
    if not df_mic.empty:
        df_mic["charttime"] = pd.to_datetime(
            df_mic["charttime"].combine_first(pd.to_datetime(df_mic["chartdate"])),
            errors="coerce",
        )
        # Parse MIC value
        def parse_mic(row):
            dv = row.get("dilution_value")
            if pd.notna(dv):
                try:
                    return float(dv)
                except (ValueError, TypeError):
                    pass
            dt = str(row.get("dilution_text", ""))
            m = re.search(r"(\d+(?:\.\d+)?)", dt)
            if m:
                return float(m.group(1))
            return np.nan

        df_mic["MIC_mg_L"] = df_mic.apply(parse_mic, axis=1)
        # Best MIC per hadm_id: minimum (most resistant), or median
        mic_per_hadm = (
            df_mic.dropna(subset=["MIC_mg_L"])
            .groupby(["subject_id", "hadm_id"])["MIC_mg_L"]
            .median()
            .reset_index()
        )
    else:
        mic_per_hadm = pd.DataFrame(columns=["subject_id", "hadm_id", "MIC_mg_L"])

    # --- Legacy broad neurotox labels (backward compat) ---
    df_neurotox = get_neurotox_labels(con, hadm_ids, neurotox_patterns)

    # --- Efficacy labels ---
    # Proxy 1 (default): survival (hospital_expire_flag=0 → alive → efficacy=1)
    df_efficacy = df_demo_clean[["subject_id", "hadm_id", "hospital_expire_flag"]].copy()
    df_efficacy["efficacy_label"] = (df_efficacy["hospital_expire_flag"] == 0).astype(float)
    # Flag NA if hospital_expire_flag missing
    df_efficacy.loc[df_efficacy["hospital_expire_flag"].isna(), "efficacy_label"] = np.nan

    # --- Join everything to episodes ---
    print("  Joining all covariates to episodes...", flush=True)

    # Merge demographics
    df_out = df_ep.copy()
    df_out = df_out.merge(
        df_demo_clean[["subject_id", "hadm_id", "AGE_y", "SEX_F", "admittime", "dischtime",
                        "hospital_expire_flag", "discharge_location"]],
        on=["subject_id", "hadm_id"],
        how="left",
    )

    # Merge weight / height per subject
    df_out = df_out.merge(wt_last[["subject_id", "WT_kg"]], on="subject_id", how="left")
    df_out = df_out.merge(ht_last[["subject_id", "HT_cm"]], on="subject_id", how="left")
    df_out["weight_missing"] = df_out["WT_kg"].isna()

    # Merge creatinine: pick closest value before cefepime_start within ±24h
    df_out["cefepime_start"] = pd.to_datetime(df_out["cefepime_start"])
    scr_merge_list = []
    for _, ep in df_out.iterrows():
        pid = ep["subject_id"]
        start = ep["cefepime_start"]
        if pd.isna(start):
            scr_merge_list.append({"episode_id": ep["episode_id"], "creatinine_umol_L": np.nan,
                                    "scr_unit_flag": "no_start_time"})
            continue
        cands = df_scr[df_scr["subject_id"] == pid].copy()
        if cands.empty:
            scr_merge_list.append({"episode_id": ep["episode_id"], "creatinine_umol_L": np.nan,
                                    "scr_unit_flag": "no_scr"})
            continue
        cands["dt_h"] = (cands["charttime"] - start).dt.total_seconds() / 3600
        # Prefer last value before start (dt_h <= 0), then closest within ±24h
        before = cands[cands["dt_h"] <= 0]
        if not before.empty:
            row = before.loc[before["dt_h"].abs().idxmin()]
        else:
            within24 = cands[cands["dt_h"].abs() <= 24]
            if not within24.empty:
                row = within24.loc[within24["dt_h"].abs().idxmin()]
            else:
                row = cands.loc[cands["dt_h"].abs().idxmin()]
        scr_merge_list.append({
            "episode_id": ep["episode_id"],
            "creatinine_umol_L": row["scr_umol"],
            "scr_unit_flag": row["scr_unit_flag"],
        })
    df_scr_ep = pd.DataFrame(scr_merge_list)
    df_out = df_out.merge(df_scr_ep, on="episode_id", how="left")
    df_out["scr_unit_unknown"] = df_out["scr_unit_flag"].isin(["unknown_unit", "no_scr"])

    # Compute LBW and CLCR
    def compute_lbw(row):
        return lbw_janmahasatian(
            row.get("WT_kg", np.nan),
            row.get("HT_cm", np.nan),
            row.get("SEX_F", np.nan),
        )

    def compute_clcr_tbw(row):
        return clcr_cg(
            row.get("AGE_y", np.nan),
            row.get("WT_kg", np.nan),
            row.get("creatinine_umol_L", np.nan),
            row.get("SEX_F", np.nan),
        )

    def compute_clcr_lbw_row(row):
        lbw = row.get("LBW_kg", np.nan)
        return clcr_lbw(
            row.get("AGE_y", np.nan),
            lbw,
            row.get("creatinine_umol_L", np.nan),
            row.get("SEX_F", np.nan),
        )

    df_out["LBW_kg"] = df_out.apply(compute_lbw, axis=1)
    df_out["CLCR_TBW_mL_min"] = df_out.apply(compute_clcr_tbw, axis=1)
    df_out["CLCR_LBW_mL_min"] = df_out.apply(compute_clcr_lbw_row, axis=1)
    df_out["CRRT"] = 0.0  # No ICU table available; default 0

    # Merge MIC
    df_out = df_out.merge(mic_per_hadm[["subject_id", "hadm_id", "MIC_mg_L"]],
                          on=["subject_id", "hadm_id"], how="left")
    df_out["mic_missing"] = df_out["MIC_mg_L"].isna()

    # Merge legacy broad neurotox labels (backward compat)
    df_out = df_out.merge(df_neurotox[["hadm_id", "neurotox_label", "neurotox_codes"]],
                          on="hadm_id", how="left")
    df_out["neurotox_label"] = df_out["neurotox_label"].fillna(0).astype(int)

    # Merge efficacy labels
    df_out = df_out.merge(df_efficacy[["subject_id", "hadm_id", "efficacy_label"]],
                          on=["subject_id", "hadm_id"], how="left")

    # --- NEW: strict / intermediate / proxy / confounder labels ---
    print("  Building strict/intermediate/proxy/confounder labels...", flush=True)
    try:
        from scripts.mimic_labels_neurotox import build_neurotox_labels
        df_out = build_neurotox_labels(df_out, con, data_dir, Path("configs"))
    except Exception as e:
        import traceback
        print(f"  [WARN] build_neurotox_labels failed: {e}")
        traceback.print_exc()
        # Add placeholder columns if failed
        for col in [
            "neurotox_icd_strict", "neurotox_icd_intermediate",
            "neurotox_codes_strict", "neurotox_codes_intermediate",
            "neurotox_post_cefepime_proxy", "proxy_aed_new_start",
            "proxy_benzo_iv_new_start", "proxy_eeg_hadm",
            "neuro_confounder_flag", "confounder_codes",
            "eligible_exposure",
        ]:
            if col not in df_out.columns:
                df_out[col] = np.nan if "codes" not in col else ""

    # --- duration_hours ---
    df_out["cefepime_start"] = pd.to_datetime(df_out["cefepime_start"], errors="coerce")
    df_out["cefepime_end"] = pd.to_datetime(df_out["cefepime_end"], errors="coerce")
    if "duration_hours" not in df_out.columns:
        df_out["duration_hours"] = (
            df_out["cefepime_end"] - df_out["cefepime_start"]
        ).dt.total_seconds() / 3600

    # Final column order
    cols = [
        "episode_id", "subject_id", "hadm_id", "stay_id",
        "source", "cefepime_start", "cefepime_end", "duration_hours",
        "dose_per_admin_mg", "ii_h", "tinf_h", "dose_daily_mg", "infusion_type", "route",
        "n_doses",
        "AGE_y", "WT_kg", "HT_cm", "LBW_kg", "SEX_F",
        "creatinine_umol_L", "scr_unit_flag", "CLCR_TBW_mL_min", "CLCR_LBW_mL_min",
        "CRRT", "MIC_mg_L",
        # Labels
        "neurotox_label",             # legacy broad (backward compat)
        "neurotox_icd_strict",        # HIGH SPECIFICITY (seizures only)
        "neurotox_icd_intermediate",  # INTERMEDIATE (+ encephalopathy)
        "neurotox_post_cefepime_proxy",  # temporal proxy (AED/benzo new start)
        "proxy_aed_new_start",        # Proxy A detail
        "proxy_benzo_iv_new_start",   # Proxy C detail
        "proxy_eeg_hadm",             # Proxy B (hadm-level, no timestamp)
        "neuro_confounder_flag",      # pre-existing neuro disease
        # Code details
        "neurotox_codes",             # legacy
        "neurotox_codes_strict",
        "neurotox_codes_intermediate",
        "confounder_codes",
        # Efficacy
        "efficacy_label",
        "hospital_expire_flag", "discharge_location",
        "admittime", "dischtime",
        # Quality flags
        "tinf_imputed", "ii_inferred", "weight_missing", "scr_unit_unknown", "mic_missing",
        "eligible_exposure",
    ]
    df_out = df_out[[c for c in cols if c in df_out.columns]]

    out_path = output_dir / "cefepime_features.parquet"
    df_out.to_parquet(out_path, index=False)
    print(f"  Saved: {out_path} ({len(df_out)} episodes)")

    # --- QC Report (distributions, no raw values) ---
    n_ep = len(df_out)
    print(f"\n  === QC Summary ({n_ep} episodes) ===")

    def _qc_stats(col):
        if col not in df_out:
            return "N/A"
        vals = df_out[col].dropna()
        if len(vals) == 0:
            return "0 valid values"
        return (f"n={len(vals)}, median={vals.median():.2f}, "
                f"IQR [{vals.quantile(0.25):.2f}–{vals.quantile(0.75):.2f}], "
                f"min={vals.min():.2f}, max={vals.max():.2f}")

    for col, label in [
        ("AGE_y", "Age (y)"),
        ("WT_kg", "Weight (kg) — CORRECTED from lbs"),
        ("HT_cm", "Height (cm) — CORRECTED from inches"),
        ("creatinine_umol_L", "SCr (µmol/L)"),
        ("CLCR_TBW_mL_min", "CLCR TBW (mL/min)"),
        ("CLCR_LBW_mL_min", "CLCR LBW (mL/min)"),
        ("MIC_mg_L", "MIC (mg/L)"),
    ]:
        print(f"    {label}: {_qc_stats(col)}")

    print(f"\n  Labels:")
    print(f"    neurotox_label=1 (legacy): {df_out['neurotox_label'].sum()}")
    if "neurotox_icd_strict" in df_out:
        print(f"    neurotox_icd_strict=1: {df_out['neurotox_icd_strict'].sum()}")
    if "neurotox_icd_intermediate" in df_out:
        print(f"    neurotox_icd_intermediate=1: {df_out['neurotox_icd_intermediate'].sum()}")
    if "neurotox_post_cefepime_proxy" in df_out:
        n_proxy = df_out["neurotox_post_cefepime_proxy"].sum()
        print(f"    neurotox_post_cefepime_proxy=1: {n_proxy}")
    if "neuro_confounder_flag" in df_out:
        print(f"    neuro_confounder_flag=1: {df_out['neuro_confounder_flag'].sum()}")
    if "eligible_exposure" in df_out:
        print(f"    eligible_exposure=1: {df_out['eligible_exposure'].sum()}")
    if "efficacy_label" in df_out:
        print(f"    efficacy_label=1: {df_out['efficacy_label'].sum()}")

    # Write QC report to file
    qc_path = output_dir / "qc_units_report.md"
    with open(qc_path, "w") as f:
        f.write(f"# QC Report — Unit Corrections\n\n")
        f.write(f"Generated: {pd.Timestamp.now().isoformat(timespec='seconds')}\n")
        f.write(f"Episodes: {n_ep}\n\n")
        f.write("## Corrections Applied\n")
        f.write("- **Weight**: OMR 'Weight (Lbs)' and 'Weight' converted lbs→kg (×0.4536). "
                f"Filter: [{_WT_MIN_KG}–{_WT_MAX_KG}] kg.\n")
        f.write("- **Height**: OMR 'Height (Inches)' converted inches→cm (×2.54). "
                f"Filter: [{_HT_MIN_CM}–{_HT_MAX_CM}] cm.\n")
        f.write(f"- **SCr**: mg/dL→µmol/L (×88.4). Filter: [{_SCR_MIN_MGDL}–{_SCR_MAX_MGDL}] mg/dL "
                f"(= [{_SCR_MIN_MGDL*88.4:.1f}–{_SCR_MAX_MGDL*88.4:.0f}] µmol/L).\n")
        f.write(f"- **Dose**: g→mg (×1000). Filter per-admin: [{DOSE_MAX_PER_ADMIN_MG/1000:.0f}g max], "
                f"daily: [24g/day max].\n\n")
        f.write("## Corrected Distributions\n")
        for col, label in [
            ("AGE_y", "Age (y)"),
            ("WT_kg", "Weight (kg)"),
            ("HT_cm", "Height (cm)"),
            ("creatinine_umol_L", "SCr (µmol/L)"),
            ("CLCR_TBW_mL_min", "CLCR TBW (mL/min)"),
        ]:
            f.write(f"- **{label}**: {_qc_stats(col)}\n")
    print(f"\n  QC report saved: {qc_path}")

    con.close()
    return df_out


if __name__ == "__main__":
    main()
