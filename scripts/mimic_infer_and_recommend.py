#!/usr/bin/env python3
"""
ÉTAPE 5+6 — INFÉRENCE + RECOMMANDATION
Charge le modèle MMVAE-MoE + scalers, prédit pour chaque épisode MIMIC,
recherche la posologie optimale, sauvegarde les résultats.

Usage:
  python scripts/mimic_infer_and_recommend.py --output-dir outputs/mimicv_results
  python scripts/mimic_infer_and_recommend.py --output-dir outputs/mimicv_results --smoke
"""
import argparse
import sys
import os
import json
import logging
from pathlib import Path
from typing import Dict, Optional

import warnings
warnings.filterwarnings("ignore", message="X does not have valid feature names")

import numpy as np
import pandas as pd
import joblib
import torch

# Project root on path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.models.mmvae import MMVAEMoE
from src.recommendation.engine import CefepimeDosageRecommender, DosingRegimen
from src.app.pk_simulator import compute_typical_pk, simulate_regimen, compute_pkpd_metrics

logging.basicConfig(level=logging.WARNING)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
MODEL_PATH = Path("data/models/mmvae_best.pt")
ARTIFACTS_DIR = Path("data/artifacts")
DEFAULT_HT_CM = 170.0   # fallback height when missing
DEFAULT_MIC = 1.0       # µg/mL fallback MIC
DEFAULT_WT = 70.0       # kg fallback weight


def load_model_and_scalers(device: torch.device):
    """Load MMVAE model and all scalers from artifacts."""
    # Load scalers
    scalers = {}
    for name in ["renal_scaler", "demo_scaler", "dosing_scaler",
                 "infusion_encoder", "mic_scaler", "seq_scaler"]:
        p = ARTIFACTS_DIR / f"{name}.joblib"
        if p.exists():
            scalers[name] = joblib.load(p)
        else:
            raise FileNotFoundError(f"Artifact not found: {p}")

    # Load model checkpoint
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

    ckpt = torch.load(MODEL_PATH, map_location="cpu", weights_only=False)
    # Build model with default config (matches training config)
    model_cfg = ckpt.get("config", {})
    latent_dim = model_cfg.get("latent_dim", 32)
    hidden_dims = model_cfg.get("hidden_dims", [128, 64])

    model = MMVAEMoE(latent_dim=latent_dim, hidden_dims=hidden_dims)
    state_key = "model_state_dict" if "model_state_dict" in ckpt else "state_dict"
    model.load_state_dict(ckpt[state_key])
    model.eval()
    model.to(device)

    return model, scalers


def build_patient_features(
    row: pd.Series,
    scalers: dict,
    ht_cm: float = DEFAULT_HT_CM,
) -> Dict[str, np.ndarray]:
    """
    Build MMVAE-compatible feature dict from episode row.
    pk_seq is masked (no observed concentrations in MIMIC hosp).
    """
    # Renal
    clcr_tbw = row.get("CLCR_TBW_mL_min", np.nan)
    clcr_lbw = row.get("CLCR_LBW_mL_min", np.nan)
    # If CLCR missing, estimate from scr (fallback)
    if np.isnan(clcr_tbw):
        clcr_tbw = 60.0  # median fallback
    if np.isnan(clcr_lbw):
        clcr_lbw = clcr_tbw * 0.85  # rough approximation

    renal_raw = np.array([[clcr_tbw, clcr_lbw]], dtype=np.float32)
    try:
        renal_scaled = scalers["renal_scaler"].transform(renal_raw)
    except Exception:
        renal_scaled = renal_raw

    # Demo
    age = row.get("AGE_y", 65.0)
    wt = row.get("WT_kg", DEFAULT_WT)
    sex_f = row.get("SEX_F", 0.5)
    if np.isnan(age):
        age = 65.0
    if np.isnan(wt):
        wt = DEFAULT_WT
    if np.isnan(sex_f):
        sex_f = 0.5

    demo_raw = np.array([[wt, age, sex_f]], dtype=np.float32)
    try:
        demo_scaled = scalers["demo_scaler"].transform(demo_raw)
    except Exception:
        demo_scaled = demo_raw

    # CRRT (no ICU data → 0)
    crrt = np.array([[row.get("CRRT", 0.0)]], dtype=np.float32)

    # MIC
    mic = row.get("MIC_mg_L", np.nan)
    if np.isnan(mic):
        mic = DEFAULT_MIC
    mic_raw = np.array([[mic]], dtype=np.float32)
    try:
        mic_scaled = scalers["mic_scaler"].transform(mic_raw)
    except Exception:
        mic_scaled = mic_raw

    return {
        "renal": renal_scaled,
        "demo": demo_scaled,
        "crrt": crrt,
        "mic": mic_scaled,
        # pk_seq intentionally absent → masked modality
    }


def compute_pk_concentrations(
    row: pd.Series,
    dose_mg: float,
    ii_h: float,
    tinf_h: float,
    ht_cm: float = DEFAULT_HT_CM,
) -> Dict[str, float]:
    """
    Use PK simulator to compute Cmin/Cmean under given dosing.
    Returns dict with Cmin_pred, Cmean_pred, fT_gt_MIC_pct.
    """
    age = float(row.get("AGE_y", 65.0) or 65.0)
    wt = float(row.get("WT_kg", DEFAULT_WT) or DEFAULT_WT)
    sex_f = float(row.get("SEX_F", 0.5) or 0.5)
    scr = float(row.get("creatinine_umol_L", np.nan) or np.nan)
    crrt = float(row.get("CRRT", 0.0) or 0.0)
    mic = float(row.get("MIC_mg_L", DEFAULT_MIC) or DEFAULT_MIC)
    if np.isnan(mic):
        mic = DEFAULT_MIC
    if np.isnan(scr):
        scr = 88.4  # ~1 mg/dL placeholder

    pk = compute_typical_pk(
        wt_kg=wt,
        age_y=age,
        ht_cm=ht_cm,
        scr_umol_L=scr,
        sex_female=sex_f,
        crrt=crrt,
    )

    times, cp = simulate_regimen(
        dose_mg=dose_mg,
        ii_h=ii_h,
        tinf_h=tinf_h,
        pk=pk,
        n_days=3.0,
        dt=0.1,
    )

    metrics = compute_pkpd_metrics(cp, times, mic=mic, last_hours=24.0)
    return {
        "Cmin_pred": round(metrics.get("Cmin", np.nan), 3),
        "Cmean_pred": round(metrics.get("Cmean", np.nan), 3),
        "Cmax_pred": round(metrics.get("Cmax", np.nan), 3),
        "fT_gt_MIC_pct": round(metrics.get("fT_gt_MIC_pct", np.nan), 1),
        "fT_gt_4MIC_pct": round(metrics.get("fT_gt_4MIC_pct", np.nan), 1),
        "CL_Lh": round(pk.get("CL", np.nan), 3),
        "V1_L": round(pk.get("V1", np.nan), 3),
        "CLCR_sim_mLmin": round(pk.get("CLCR_mL_min", np.nan), 1),
    }


def _build_grid_regimens(
    dose_grid, ii_grid, tinf_grid
) -> list:
    """Build list of valid DosingRegimen grid candidates."""
    regs = []
    for dose in dose_grid:
        for ii in ii_grid:
            for tinf in tinf_grid:
                if tinf >= ii:
                    if not (tinf >= 24 and ii >= 24):
                        continue
                regs.append(DosingRegimen(
                    dose_per_admin_mg=float(dose),
                    ii_h=float(ii),
                    tinf_h=float(tinf),
                ))
    return regs


def _batch_predict_regimens(
    model,
    patient_feat: Dict,
    regimens: list,
    scalers: dict,
    device: torch.device,
) -> np.ndarray:
    """
    Vectorized: predict for all regimens in a single forward pass.
    Returns array (N_regimens, 3): [efficacy_mean, neurotox, pkpd_mean]
    """
    N = len(regimens)

    # Build dosing matrix: (N, 7)
    dosing_vecs = np.vstack([
        r.to_feature_vector(scalers["dosing_scaler"], scalers["infusion_encoder"])
        for r in regimens
    ])  # (N, 7)

    def _t(arr, n_repeat=N):
        # Repeat patient tensor N times along batch dim
        t = torch.tensor(arr, dtype=torch.float32, device=device)
        if t.dim() == 2:
            t = t.expand(n_repeat, -1)
        elif t.dim() == 3:
            t = t.expand(n_repeat, -1, -1)
        return t.contiguous()

    mod_data = {}
    mod_mask = {}

    for key in ["renal", "demo", "crrt", "mic"]:
        if key in patient_feat and patient_feat[key] is not None:
            mod_data[key] = _t(patient_feat[key])
            mod_mask[key] = torch.ones(N, dtype=torch.bool, device=device)

    mod_data["dosing"] = torch.tensor(dosing_vecs, dtype=torch.float32, device=device)
    mod_mask["dosing"] = torch.ones(N, dtype=torch.bool, device=device)

    with torch.no_grad():
        out = model(mod_data, mod_mask, seq_len=None)
        preds = out["preds"]

    efficacy = preds["efficacy"].cpu().numpy().mean(axis=1)   # (N,)
    neurotox = preds["neurotox"].cpu().numpy()[:, 0]          # (N,)
    pkpd     = preds["pkpd"].cpu().numpy().mean(axis=1)       # (N,)

    return np.stack([efficacy, neurotox, pkpd], axis=1)  # (N, 3)


def infer_and_recommend_episode(
    row: pd.Series,
    model,
    scalers: dict,
    device: torch.device,
    grid_regimens: list,
    ht_cm: float = DEFAULT_HT_CM,
) -> Dict:
    """Process one episode with vectorized grid search (all candidates in one forward pass)."""
    result = {"episode_id": row["episode_id"]}

    # ---- Build patient features ----
    pat_feat = build_patient_features(row, scalers, ht_cm=ht_cm)

    # ---- Current regimen ----
    dose_init = row.get("dose_per_admin_mg", np.nan)
    ii_init = row.get("ii_h", np.nan)
    tinf_init = row.get("tinf_h", 0.5)
    if not isinstance(dose_init, (int, float)) or np.isnan(dose_init) or dose_init <= 0:
        dose_init = 1000.0
    if not isinstance(ii_init, (int, float)) or np.isnan(ii_init) or ii_init <= 0:
        ii_init = 8.0
    if not isinstance(tinf_init, (int, float)) or np.isnan(tinf_init) or tinf_init <= 0:
        tinf_init = 0.5

    # Clamp tinf_init < ii_init
    if tinf_init >= ii_init and not (tinf_init >= 24 and ii_init >= 24):
        tinf_init = min(tinf_init, ii_init * 0.9)

    current_regimen = DosingRegimen(
        dose_per_admin_mg=float(dose_init),
        ii_h=float(ii_init),
        tinf_h=float(tinf_init),
    )

    # ---- PK concentrations under current regimen ----
    pk_current = compute_pk_concentrations(row, dose_init, ii_init, tinf_init, ht_cm)

    try:
        # ---- Vectorized batch inference on grid ----
        preds_matrix = _batch_predict_regimens(
            model, pat_feat, grid_regimens, scalers, device
        )  # (N_reg, 3)

        # Score each candidate
        from src.recommendation.engine import CefepimeDosageRecommender
        # Use score_regimen logic inline (same formula as engine.py)
        scores = []
        for i, reg in enumerate(grid_regimens):
            eff, ntx, pkpd = float(preds_matrix[i, 0]), float(preds_matrix[i, 1]), float(preds_matrix[i, 2])
            dd = reg.dose_daily_mg
            dose_penalty = (dd / 1000.0) * 0.1
            if ntx > 0.20:
                s = -10.0 - ntx * 10.0 - dose_penalty * 5.0
            else:
                s = eff + 0.5 * pkpd - 5.0 * (ntx ** 2) - dose_penalty
            scores.append(s)

        # Score current regimen
        cur_dosing_vec = current_regimen.to_feature_vector(
            scalers["dosing_scaler"], scalers["infusion_encoder"]
        )
        cur_preds = _batch_predict_regimens(model, pat_feat, [current_regimen], scalers, device)
        cur_eff, cur_ntx, cur_pkpd = float(cur_preds[0, 0]), float(cur_preds[0, 1]), float(cur_preds[0, 2])
        cur_dd = current_regimen.dose_daily_mg
        cur_dose_penalty = (cur_dd / 1000.0) * 0.1
        if cur_ntx > 0.20:
            score_cur = -10.0 - cur_ntx * 10.0 - cur_dose_penalty * 5.0
        else:
            score_cur = cur_eff + 0.5 * cur_pkpd - 5.0 * (cur_ntx ** 2) - cur_dose_penalty

        best_idx = int(np.argmax(scores))
        best = grid_regimens[best_idx]
        best_eff = float(preds_matrix[best_idx, 0])
        best_ntx = float(preds_matrix[best_idx, 1])
        best_pkpd = float(preds_matrix[best_idx, 2])
        score_best = scores[best_idx]

        # PK under best regimen
        pk_best = compute_pk_concentrations(
            row, best.dose_per_admin_mg, best.ii_h, best.tinf_h, ht_cm
        )

        result.update({
            # Current regimen
            "dose_per_admin_mg_init": dose_init,
            "ii_h_init": ii_init,
            "tinf_h_init": tinf_init,
            "dose_daily_mg_init": current_regimen.dose_daily_mg,
            "infusion_type_init": current_regimen.infusion_type,
            # PK current
            "Cmin_pred_init": pk_current["Cmin_pred"],
            "Cmean_pred_init": pk_current["Cmean_pred"],
            "Cmax_pred_init": pk_current["Cmax_pred"],
            "fT_gt_MIC_pct_init": pk_current["fT_gt_MIC_pct"],
            "fT_gt_4MIC_pct_init": pk_current["fT_gt_4MIC_pct"],
            # MMVAE predictions current
            "efficacy_pred_init": round(cur_eff, 4),
            "neurotox_risk_pred_init": round(cur_ntx, 4),
            "pkpd_pred_init": round(cur_pkpd, 4),
            "score_init": round(score_cur, 4),
            # Best regimen
            "dose_per_admin_mg_best": best.dose_per_admin_mg,
            "ii_h_best": best.ii_h,
            "tinf_h_best": best.tinf_h,
            "dose_daily_mg_best": best.dose_daily_mg,
            "infusion_type_best": best.infusion_type,
            # PK best
            "Cmin_pred_best": pk_best["Cmin_pred"],
            "Cmean_pred_best": pk_best["Cmean_pred"],
            "Cmax_pred_best": pk_best["Cmax_pred"],
            "fT_gt_MIC_pct_best": pk_best["fT_gt_MIC_pct"],
            "fT_gt_4MIC_pct_best": pk_best["fT_gt_4MIC_pct"],
            # MMVAE best
            "efficacy_pred_best": round(best_eff, 4),
            "neurotox_risk_pred_best": round(best_ntx, 4),
            "pkpd_pred_best": round(best_pkpd, 4),
            "score_best": round(score_best, 4),
            # PK params
            "CL_Lh": pk_current["CL_Lh"],
            "V1_L": pk_current["V1_L"],
            "CLCR_sim_mLmin": pk_current["CLCR_sim_mLmin"],
            "infer_error": None,
        })

    except Exception as e:
        logger.warning(f"Episode {row.get('episode_id')}: inference error: {e}")
        result.update({
            "dose_per_admin_mg_init": dose_init,
            "ii_h_init": ii_init,
            "tinf_h_init": tinf_init,
            "dose_daily_mg_init": current_regimen.dose_daily_mg,
            "infusion_type_init": current_regimen.infusion_type,
            "Cmin_pred_init": pk_current["Cmin_pred"],
            "Cmean_pred_init": pk_current["Cmean_pred"],
            "Cmax_pred_init": pk_current["Cmax_pred"],
            "fT_gt_MIC_pct_init": pk_current["fT_gt_MIC_pct"],
            "fT_gt_4MIC_pct_init": pk_current["fT_gt_4MIC_pct"],
            "infer_error": str(e),
        })

    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="outputs/mimicv_results")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"=== ÉTAPE 5+6: Inférence + Recommandation {'[SMOKE]' if args.smoke else ''} ===")

    # Load features
    feat_path = output_dir / "cefepime_features.parquet"
    if not feat_path.exists():
        raise FileNotFoundError(f"Features not found: {feat_path}")
    df = pd.read_parquet(feat_path)
    if args.smoke:
        df = df.head(50)
    print(f"  Loaded {len(df)} episodes")

    device = torch.device(args.device)
    print(f"  Loading model and scalers...", flush=True)
    model, scalers = load_model_and_scalers(device)
    model.eval()

    from src.recommendation.engine import DOSE_GRID_MG, II_GRID_H, TINF_GRID_H
    grid_regimens = _build_grid_regimens(DOSE_GRID_MG, II_GRID_H, TINF_GRID_H)
    print(f"  Grid size: {len(grid_regimens)} regimens. Running batch inference on {len(df)} episodes...")

    results = []
    n_errors = 0
    for i, (_, row) in enumerate(df.iterrows()):
        if i % 500 == 0:
            print(f"    {i}/{len(df)} episodes processed...", flush=True)
        res = infer_and_recommend_episode(row, model, scalers, device, grid_regimens)
        results.append(res)
        if res.get("infer_error"):
            n_errors += 1

    df_results = pd.DataFrame(results)

    # Merge back with original features for the final output
    keep_cols = [
        "episode_id", "subject_id", "hadm_id", "stay_id",
        "source", "cefepime_start", "cefepime_end",
        "AGE_y", "WT_kg", "SEX_F", "creatinine_umol_L",
        "CLCR_TBW_mL_min", "CLCR_LBW_mL_min", "CRRT", "MIC_mg_L",
        # Legacy broad label
        "neurotox_label", "efficacy_label",
        # New strict/intermediate/proxy labels
        "neurotox_icd_strict", "neurotox_icd_intermediate",
        "neurotox_post_cefepime_proxy",
        "proxy_aed_new_start", "proxy_benzo_iv_new_start", "proxy_eeg_hadm",
        "neuro_confounder_flag",
        "eligible_exposure",
        # Quality flags
        "tinf_imputed", "ii_inferred", "weight_missing",
        "scr_unit_unknown", "mic_missing",
    ]
    df_meta = df[[c for c in keep_cols if c in df.columns]]
    df_final = df_meta.merge(df_results, on="episode_id", how="left")

    # Output CSV
    out_csv = output_dir / "cefepime_reco_results.csv"
    df_final.to_csv(out_csv, index=False)
    print(f"\n  Results saved: {out_csv} ({len(df_final)} rows)")
    print(f"  Inference errors: {n_errors}/{len(df)}")

    # Quick summary stats
    if "Cmin_pred_best" in df_final:
        cmin_vals = df_final["Cmin_pred_best"].dropna()
        if len(cmin_vals) > 0:
            print(f"  Cmin_pred_best: median={cmin_vals.median():.2f} [IQR {cmin_vals.quantile(0.25):.2f}-{cmin_vals.quantile(0.75):.2f}] mg/L")
    if "neurotox_risk_pred_best" in df_final:
        ntx_vals = df_final["neurotox_risk_pred_best"].dropna()
        if len(ntx_vals) > 0:
            print(f"  neurotox_risk_pred_best: median={ntx_vals.median():.4f} [IQR {ntx_vals.quantile(0.25):.4f}-{ntx_vals.quantile(0.75):.4f}]")

    return df_final


if __name__ == "__main__":
    main()
