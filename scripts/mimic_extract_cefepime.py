#!/usr/bin/env python3
"""
ÉTAPE 1 — EXTRACTION CEFEPIME
Produit cefepime_episodes.parquet avec une ligne par épisode de cefepime.
Priorité 1: administrations réelles (emar + emar_detail)
Priorité 2: prescriptions

Usage: python scripts/mimic_extract_cefepime.py --data-dir data_mimicv --output-dir outputs/mimicv_results
       python scripts/mimic_extract_cefepime.py --data-dir data_mimicv --output-dir outputs/mimicv_results --smoke
"""
import argparse
import os
from pathlib import Path
from datetime import datetime

import duckdb
import pandas as pd
import numpy as np


# Default tinf when not determinable (hours)
DEFAULT_TINF_H = 0.5
EXTENDED_TINF_H = 3.0
CONTINUOUS_TINF_H = 24.0

# Minimum hours gap to split episodes
EPISODE_GAP_H = 48.0


def setup_duckdb(data_dir: Path):
    con = duckdb.connect(":memory:")
    con.execute("SET threads=4; SET memory_limit='6GB';")
    # Register CSV gz files as views — use ignore_errors + all_varchar for messy columns
    tables_basic = {
        "emar": "emar.csv.gz",
        "prescriptions": "prescriptions.csv.gz",
        "pharmacy": "pharmacy.csv.gz",
        "patients": "patients.csv.gz",
        "admissions": "admissions.csv.gz",
    }
    for tname, fname in tables_basic.items():
        p = data_dir / fname
        if p.exists():
            con.execute(
                f"CREATE OR REPLACE VIEW {tname} AS "
                f"SELECT * FROM read_csv_auto('{p}', compression='gzip', ignore_errors=true)"
            )
    # emar_detail has messy numeric columns — read all as varchar then cast manually
    p_detail = data_dir / "emar_detail.csv.gz"
    if p_detail.exists():
        con.execute(
            f"CREATE OR REPLACE VIEW emar_detail AS "
            f"SELECT * FROM read_csv_auto('{p_detail}', compression='gzip', "
            f"all_varchar=true, ignore_errors=true)"
        )
    return con


def extract_from_emar(con, smoke: bool = False) -> pd.DataFrame:
    """Extract cefepime administrations from emar + emar_detail."""
    print("  Extracting cefepime from emar (administrations)...", flush=True)
    q = f"""
    WITH emar_cef AS (
        SELECT
            e.subject_id,
            e.hadm_id,
            e.emar_id,
            e.emar_seq,
            e.pharmacy_id,
            e.charttime,
            e.medication,
            e.event_txt
        FROM emar e
        WHERE lower(e.medication) LIKE '%cefepime%'
           OR lower(e.medication) LIKE '%maxipime%'
    ),
    detail_cef AS (
        SELECT
            d.emar_id,
            d.emar_seq,
            d.administration_type,
            d.dose_given,
            d.dose_given_unit,
            d.dose_due,
            d.dose_due_unit,
            d.product_amount_given,
            d.product_unit,
            d.infusion_rate,
            d.infusion_rate_unit,
            d.infusion_complete,
            d.route
        FROM emar_detail d
        WHERE d.emar_id IN (SELECT emar_id FROM emar_cef)
    )
    SELECT
        ec.subject_id,
        ec.hadm_id,
        ec.emar_id,
        ec.emar_seq,
        ec.pharmacy_id,
        ec.charttime,
        ec.medication,
        ec.event_txt,
        dc.administration_type,
        dc.dose_given,
        dc.dose_given_unit,
        dc.dose_due,
        dc.dose_due_unit,
        dc.product_amount_given,
        dc.product_unit,
        dc.infusion_rate,
        dc.infusion_rate_unit,
        dc.infusion_complete,
        dc.route
    FROM emar_cef ec
    LEFT JOIN detail_cef dc USING (emar_id, emar_seq)
    ORDER BY ec.subject_id, ec.charttime
    {"LIMIT 500000" if smoke else ""}
    """
    df = con.execute(q).df()
    print(f"    -> {len(df):,} raw administration records")
    return df


def extract_from_prescriptions(con, smoke: bool = False) -> pd.DataFrame:
    """Extract cefepime from prescriptions as fallback."""
    print("  Extracting cefepime from prescriptions...", flush=True)
    q = f"""
    SELECT
        subject_id,
        hadm_id,
        pharmacy_id,
        poe_id,
        starttime,
        stoptime,
        drug,
        drug_type,
        prod_strength,
        dose_val_rx,
        dose_unit_rx,
        form_rx,
        form_val_disp,
        form_unit_disp,
        doses_per_24_hrs,
        route
    FROM prescriptions
    WHERE (lower(drug) LIKE '%cefepime%' OR lower(drug) LIKE '%maxipime%')
      AND route IN ('IV', 'IVPB', 'IV DRIP', 'INFUSION', 'IVPB BOLUS', 'IV BOLUS', 'IVPB/IV')
    ORDER BY subject_id, starttime
    {"LIMIT 100000" if smoke else ""}
    """
    df = con.execute(q).df()
    print(f"    -> {len(df):,} prescription records")
    return df


# Dose plausibility limits for cefepime
DOSE_MAX_PER_ADMIN_MG = 6000.0   # 6 g per admin (extreme upper bound)
DOSE_MIN_PER_ADMIN_MG = 50.0     # 50 mg minimum plausible dose


def normalize_dose_to_mg(dose_val, unit: str) -> float:
    """
    Convert dose to mg. Returns NaN if unparseable or implausible.
    Applies plausibility filter: [DOSE_MIN_PER_ADMIN_MG, DOSE_MAX_PER_ADMIN_MG].
    """
    if dose_val is None or (isinstance(dose_val, float) and np.isnan(dose_val)):
        return np.nan
    try:
        val = float(str(dose_val).strip().replace(",", "."))
    except (ValueError, TypeError):
        return np.nan
    if unit is None:
        return np.nan
    unit_lower = str(unit).lower().strip()

    if unit_lower in ("mg", "milligram", "milligrams"):
        val_mg = val
    elif unit_lower in ("g", "gram", "grams", "gm", "gg"):
        val_mg = val * 1000.0
    elif unit_lower in ("mcg", "ug", "microgram", "micrograms"):
        val_mg = val / 1000.0
    elif unit_lower in ("mg/ml", "mg/l"):
        return np.nan  # can't convert without volume
    elif unit_lower in ("ml", "tablet", "tab", "unit", "units", "vial"):
        return np.nan  # can't convert without concentration
    else:
        return np.nan

    # Plausibility filter
    if not (DOSE_MIN_PER_ADMIN_MG <= val_mg <= DOSE_MAX_PER_ADMIN_MG):
        return np.nan
    return val_mg


def infer_tinf_from_infusion_rate(dose_mg: float, rate: float, rate_unit: str) -> float:
    """
    Estimate tinf_h from dose and infusion rate.
    rate_unit examples: 'mL/hr', 'mg/hr', 'mcg/min', etc.
    """
    if np.isnan(dose_mg) or rate is None or np.isnan(float(rate)):
        return np.nan
    try:
        rate_val = float(rate)
    except (ValueError, TypeError):
        return np.nan
    if rate_val <= 0:
        return np.nan
    unit = str(rate_unit).lower().strip() if rate_unit else ""
    if "mg/hr" in unit or "mg/h" in unit:
        return dose_mg / rate_val
    elif "mg/min" in unit:
        return dose_mg / (rate_val * 60)
    elif "mcg/hr" in unit or "ug/hr" in unit:
        return dose_mg / (rate_val / 1000)
    # For mL/hr we can't convert without knowing concentration
    return np.nan


def infer_tinf_from_product(description: str) -> float:
    """Look for 'over Xh' or 'X hour' in product description."""
    if not description:
        return np.nan
    desc = str(description).lower()
    import re
    # "over 3 hours", "3h infusion", "3-hour", "extend"
    m = re.search(r"over\s+(\d+(?:\.\d+)?)\s*h", desc)
    if m:
        return float(m.group(1))
    m = re.search(r"(\d+(?:\.\d+)?)\s*-?\s*hour", desc)
    if m:
        return float(m.group(1))
    if "extend" in desc or "prolong" in desc:
        return EXTENDED_TINF_H
    if "continu" in desc:
        return CONTINUOUS_TINF_H
    return np.nan


def infer_ii_from_freq(freq: str) -> float:
    """Convert MIMIC frequency string to interval hours."""
    if not freq:
        return np.nan
    freq = str(freq).strip().upper()
    # Common patterns
    mapping = {
        "Q6H": 6, "Q6": 6, "EVERY 6 HOURS": 6, "Q6HR": 6,
        "Q8H": 8, "Q8": 8, "EVERY 8 HOURS": 8, "Q8HR": 8,
        "Q12H": 12, "Q12": 12, "EVERY 12 HOURS": 12, "Q12HR": 12,
        "Q24H": 24, "QD": 24, "DAILY": 24, "EVERY 24 HOURS": 24, "Q24HR": 24,
        "Q4H": 4, "Q4": 4, "EVERY 4 HOURS": 4,
        "TID": 8, "BID": 12, "QID": 6,
        "Q36H": 36, "Q48H": 48,
        "CONTINUOUS": 24,  # continuous infusion treated as q24
    }
    if freq in mapping:
        return float(mapping[freq])
    import re
    # "Q6H", "Q8H" style
    m = re.match(r"Q(\d+)H?R?$", freq)
    if m:
        return float(m.group(1))
    # "EVERY X HOURS"
    m = re.search(r"EVERY\s+(\d+)\s*H", freq)
    if m:
        return float(m.group(1))
    return np.nan


def process_emar_to_episodes(df_emar: pd.DataFrame) -> pd.DataFrame:
    """
    Process raw emar records to episode-level DataFrame.
    Group consecutive administrations into episodes (gap < EPISODE_GAP_H).
    """
    if df_emar.empty:
        return pd.DataFrame()

    df = df_emar.copy()
    df["charttime"] = pd.to_datetime(df["charttime"], errors="coerce")
    df = df.dropna(subset=["charttime"])

    # Normalize dose_given
    df["dose_mg"] = df.apply(
        lambda r: normalize_dose_to_mg(r["dose_given"], r["dose_given_unit"]), axis=1
    )
    # If dose_given empty, try dose_due
    mask_nan = df["dose_mg"].isna()
    df.loc[mask_nan, "dose_mg"] = df.loc[mask_nan].apply(
        lambda r: normalize_dose_to_mg(r["dose_due"], r["dose_due_unit"]), axis=1
    )

    # Infer tinf
    df["tinf_h_rate"] = df.apply(
        lambda r: infer_tinf_from_infusion_rate(
            r["dose_mg"],
            r["infusion_rate"] if pd.notna(r.get("infusion_rate")) else np.nan,
            r["infusion_rate_unit"] if pd.notna(r.get("infusion_rate_unit")) else "",
        ),
        axis=1,
    )
    df["tinf_h_desc"] = df["product_unit"].apply(infer_tinf_from_product)
    df["tinf_h_row"] = df["tinf_h_rate"].combine_first(df["tinf_h_desc"])

    # Filter to actual administrations (not holds/not-given)
    if "event_txt" in df.columns:
        given_mask = df["event_txt"].fillna("").str.lower().isin(
            ["administered", "given", "confirmed", "completed", ""]
        ) | df["event_txt"].isna()
        # Exclude explicit "not given" / "held"
        not_given_mask = df["event_txt"].fillna("").str.lower().str.contains(
            "not given|hold|held|refused|wasted|missed", na=False
        )
        df = df[~not_given_mask]

    # Sort and group into episodes
    df = df.sort_values(["subject_id", "hadm_id", "charttime"])
    episodes = []
    for (subject_id, hadm_id), grp in df.groupby(["subject_id", "hadm_id"]):
        grp = grp.sort_values("charttime").reset_index(drop=True)
        # Detect episode breaks
        time_diffs_h = grp["charttime"].diff().dt.total_seconds() / 3600
        episode_ids = (time_diffs_h.fillna(0) > EPISODE_GAP_H).cumsum()
        for ep_id, ep_grp in grp.groupby(episode_ids):
            if len(ep_grp) == 0:
                continue
            doses_mg = ep_grp["dose_mg"].dropna()
            times = ep_grp["charttime"]
            dose_mg = doses_mg.median() if len(doses_mg) > 0 else np.nan
            tinf_h_vals = ep_grp["tinf_h_row"].dropna()
            tinf_h = tinf_h_vals.median() if len(tinf_h_vals) > 0 else np.nan
            tinf_imputed = np.isnan(tinf_h)
            # Infer tinf from description keywords in medication name
            if tinf_imputed:
                for med in ep_grp["medication"].fillna(""):
                    t = infer_tinf_from_product(med)
                    if not np.isnan(t):
                        tinf_h = t
                        tinf_imputed = False
                        break
            # Default tinf fallback
            if np.isnan(tinf_h):
                tinf_h = DEFAULT_TINF_H
                tinf_imputed = True

            # Infer ii from inter-dose intervals
            if len(times) >= 2:
                diffs_h = times.diff().dt.total_seconds().dropna() / 3600
                # Filter reasonable intervals (1h - 48h)
                valid_diffs = diffs_h[(diffs_h >= 1) & (diffs_h <= 48)]
                ii_h = float(valid_diffs.median()) if len(valid_diffs) > 0 else np.nan
                ii_inferred = False
            else:
                ii_h = np.nan
                ii_inferred = True

            # Infer infusion type
            if tinf_h >= 23.5:
                infusion_type = "continuous_24h"
            elif tinf_h >= 2.0:
                infusion_type = f"extended_{tinf_h:.0f}h"
            else:
                infusion_type = f"short_{tinf_h:.1f}h"

            episodes.append(
                {
                    "subject_id": int(subject_id),
                    "hadm_id": int(hadm_id) if pd.notna(hadm_id) else np.nan,
                    "stay_id": np.nan,
                    "source": "emar",
                    "cefepime_start": times.min(),
                    "cefepime_end": times.max(),
                    "n_doses": len(ep_grp),
                    "dose_per_admin_mg": round(dose_mg, 1) if not np.isnan(dose_mg) else np.nan,
                    "dose_mg_std": round(doses_mg.std(), 1) if len(doses_mg) > 1 else 0.0,
                    "ii_h": round(ii_h, 2) if not np.isnan(ii_h) else np.nan,
                    "tinf_h": round(tinf_h, 2),
                    "infusion_type": infusion_type,
                    "route": "IV",
                    "tinf_imputed": bool(tinf_imputed),
                    "ii_inferred": bool(ii_inferred),
                    "pharmacy_id": ep_grp["pharmacy_id"].dropna().iloc[0] if ep_grp["pharmacy_id"].notna().any() else np.nan,
                }
            )
    return pd.DataFrame(episodes)


def process_prescriptions_to_episodes(df_rx: pd.DataFrame) -> pd.DataFrame:
    """Convert prescriptions to episode-level records."""
    if df_rx.empty:
        return pd.DataFrame()

    df = df_rx.copy()
    df["starttime"] = pd.to_datetime(df["starttime"], errors="coerce")
    df["stoptime"] = pd.to_datetime(df["stoptime"], errors="coerce")
    df = df.dropna(subset=["starttime"])

    df["dose_mg"] = df.apply(
        lambda r: normalize_dose_to_mg(r["dose_val_rx"], r["dose_unit_rx"]), axis=1
    )
    df["ii_h"] = df["form_rx"].apply(infer_ii_from_freq).combine_first(
        df["doses_per_24_hrs"].apply(lambda x: 24.0 / float(x) if pd.notna(x) and float(x) > 0 else np.nan)
    )
    df["tinf_h"] = df["prod_strength"].apply(infer_tinf_from_product)
    df["tinf_imputed"] = df["tinf_h"].isna()
    df["tinf_h"] = df["tinf_h"].fillna(DEFAULT_TINF_H)
    df["ii_inferred"] = df["ii_h"].isna()

    # Infusion type
    def get_infusion_type(row):
        t = row["tinf_h"]
        if t >= 23.5:
            return "continuous_24h"
        elif t >= 2.0:
            return f"extended_{t:.0f}h"
        return f"short_{t:.1f}h"

    episodes = []
    for _, row in df.iterrows():
        dose_mg = row["dose_mg"]
        ii_h = row["ii_h"]
        tinf_h = row["tinf_h"]
        episodes.append(
            {
                "subject_id": int(row["subject_id"]),
                "hadm_id": int(row["hadm_id"]) if pd.notna(row["hadm_id"]) else np.nan,
                "stay_id": np.nan,
                "source": "prescription",
                "cefepime_start": row["starttime"],
                "cefepime_end": row["stoptime"] if pd.notna(row["stoptime"]) else pd.NaT,
                "n_doses": np.nan,
                "dose_per_admin_mg": round(dose_mg, 1) if pd.notna(dose_mg) else np.nan,
                "dose_mg_std": np.nan,
                "ii_h": round(ii_h, 2) if pd.notna(ii_h) else np.nan,
                "tinf_h": round(tinf_h, 2),
                "infusion_type": get_infusion_type(row),
                "route": str(row.get("route", "IV")),
                "tinf_imputed": bool(row["tinf_imputed"]),
                "ii_inferred": bool(row["ii_inferred"]),
                "pharmacy_id": row.get("pharmacy_id", np.nan),
            }
        )
    return pd.DataFrame(episodes)


def merge_sources(df_emar_ep: pd.DataFrame, df_rx_ep: pd.DataFrame) -> pd.DataFrame:
    """
    Merge emar and prescription episodes.
    Prefer emar (real administrations). Use prescriptions only for
    patients/hadm not covered by emar.
    """
    if df_emar_ep.empty and df_rx_ep.empty:
        return pd.DataFrame()
    if df_emar_ep.empty:
        return df_rx_ep
    if df_rx_ep.empty:
        return df_emar_ep

    emar_keys = set(zip(df_emar_ep["subject_id"], df_emar_ep["hadm_id"].fillna(-1)))
    rx_only = df_rx_ep[
        ~df_rx_ep.apply(
            lambda r: (r["subject_id"], r["hadm_id"] if pd.notna(r["hadm_id"]) else -1)
            in emar_keys,
            axis=1,
        )
    ]
    combined = pd.concat([df_emar_ep, rx_only], ignore_index=True)
    combined = combined.sort_values(["subject_id", "hadm_id", "cefepime_start"])
    return combined


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data_mimicv")
    parser.add_argument("--output-dir", default="outputs/mimicv_results")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"=== ÉTAPE 1: Extraction Cefepime {'[SMOKE]' if args.smoke else ''} ===")
    con = setup_duckdb(data_dir)

    # Priority 1: emar (real administrations)
    df_emar = extract_from_emar(con, smoke=args.smoke)
    df_emar_ep = process_emar_to_episodes(df_emar)
    print(f"  EMAR episodes: {len(df_emar_ep)}")

    # Priority 2: prescriptions (fallback)
    df_rx = extract_from_prescriptions(con, smoke=args.smoke)
    df_rx_ep = process_prescriptions_to_episodes(df_rx)
    print(f"  Prescription episodes: {len(df_rx_ep)}")

    # Merge
    df_episodes = merge_sources(df_emar_ep, df_rx_ep)
    print(f"  Combined episodes (after dedup): {len(df_episodes)}")

    # Add daily dose
    df_episodes["dose_daily_mg"] = (
        df_episodes["dose_per_admin_mg"] * (24.0 / df_episodes["ii_h"])
    )

    # --- Dose QC: flag and nullify outlier daily doses ---
    DOSE_MAX_DAILY = 24000.0  # 6g q6h = 24g/day upper bound
    n_dose_valid = df_episodes["dose_per_admin_mg"].notna().sum()
    n_daily_outlier = (df_episodes["dose_daily_mg"].fillna(0) > DOSE_MAX_DAILY).sum()
    if n_daily_outlier > 0:
        print(f"  [QC] dose_daily_mg > {DOSE_MAX_DAILY:.0f}: {n_daily_outlier} flagged → dose_per_admin_mg set NaN")
        mask_outlier = df_episodes["dose_daily_mg"] > DOSE_MAX_DAILY
        df_episodes.loc[mask_outlier, "dose_per_admin_mg"] = np.nan
        df_episodes.loc[mask_outlier, "dose_daily_mg"] = np.nan
    print(f"  Dose QC: {n_dose_valid} valid per-admin doses → {df_episodes['dose_per_admin_mg'].notna().sum()} after outlier filter")

    # Dose distribution summary (no raw values)
    dose_vals = df_episodes["dose_per_admin_mg"].dropna()
    if len(dose_vals) > 0:
        print(f"  dose_per_admin_mg: median={dose_vals.median():.0f}, "
              f"IQR [{dose_vals.quantile(0.25):.0f}–{dose_vals.quantile(0.75):.0f}], "
              f"max={dose_vals.max():.0f} mg")

    # Assign episode ID
    df_episodes = df_episodes.reset_index(drop=True)
    df_episodes.insert(0, "episode_id", df_episodes.index)

    # Smoke subset
    if args.smoke:
        df_episodes = df_episodes.head(50)
        print(f"  [smoke] Trimmed to {len(df_episodes)} episodes")

    # Save
    out_path = output_dir / "cefepime_episodes.parquet"
    df_episodes.to_parquet(out_path, index=False)
    print(f"  Saved: {out_path} ({len(df_episodes)} episodes)")

    # Stats
    n_emar = (df_episodes["source"] == "emar").sum()
    n_rx = (df_episodes["source"] == "prescription").sum()
    n_tinf_imp = df_episodes["tinf_imputed"].sum()
    n_ii_inf = df_episodes["ii_inferred"].sum()
    n_dose_ok = df_episodes["dose_per_admin_mg"].notna().sum()
    print(f"\n  Source breakdown: emar={n_emar}, prescriptions={n_rx}")
    print(f"  tinf_imputed: {n_tinf_imp}/{len(df_episodes)} ({100*n_tinf_imp/max(len(df_episodes),1):.1f}%)")
    print(f"  ii_inferred: {n_ii_inf}/{len(df_episodes)} ({100*n_ii_inf/max(len(df_episodes),1):.1f}%)")
    print(f"  dose_per_admin known: {n_dose_ok}/{len(df_episodes)}")

    con.close()
    return df_episodes


if __name__ == "__main__":
    main()
