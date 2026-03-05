#!/usr/bin/env python3
"""
scripts/mimic_refresh_predictions.py

Recompute MMVAE inference (init + best) on a pre-built MIMIC episode CSV/parquet.
Does NOT rerun MIMIC extraction — starts from an already-built episode file.

Typical usage:
  python scripts/mimic_refresh_predictions.py \\
    --input-csv outputs/mimicv_results/cefepime_features.parquet \\
    --output-csv outputs/mimicv_results/cefepime_reco_results.csv \\
    --checkpoint data/models/mmvae_best.pt \\
    --artifacts-dir data/artifacts \\
    --recommend

  # After retraining with new dataset:
  python scripts/mimic_refresh_predictions.py \\
    --input-csv outputs/mimicv_results/cefepime_features.parquet \\
    --output-csv outputs/mimicv_results/cefepime_reco_results_v2.csv \\
    --checkpoint outputs/train_real_20260224/checkpoints/best.pt \\
    --artifacts-dir outputs/train_real_20260224/artifacts \\
    --recommend --overwrite

  # With custom score weights:
  python scripts/mimic_refresh_predictions.py \\
    --input-csv outputs/mimicv_results/cefepime_features.parquet \\
    --output-csv outputs/mimicv_results/cefepime_reco_results.csv \\
    --checkpoint data/models/mmvae_best.pt \\
    --artifacts-dir data/artifacts \\
    --score-config configs/score_weights.yaml \\
    --recommend --overwrite

  # Smoke test (first 2000 rows):
  python scripts/mimic_refresh_predictions.py --smoke --recommend --overwrite
"""
import argparse
import json
import logging
import sys
import time
import warnings
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

warnings.filterwarnings("ignore", message="X does not have valid feature names")

import numpy as np
import pandas as pd
import joblib
import torch
import yaml

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.models.mmvae import MMVAEMoE
from src.recommendation.engine import DosingRegimen, DOSE_GRID_MG, II_GRID_H, TINF_GRID_H
from src.app.pk_simulator import compute_typical_pk, simulate_regimen, compute_pkpd_metrics

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Defaults
# ---------------------------------------------------------------------------
DEFAULT_CHECKPOINT = Path("data/models/mmvae_best.pt")
DEFAULT_ARTIFACTS_DIR = Path("data/artifacts")
DEFAULT_INPUT_CSV = Path("outputs/mimicv_results/cefepime_features.parquet")
DEFAULT_OUTPUT_CSV = Path("outputs/mimicv_results/cefepime_reco_results.csv")

DEFAULT_HT_CM = 170.0
DEFAULT_MIC = 1.0       # µg/mL  (EUCAST susceptible breakpoint)
DEFAULT_WT = 70.0       # kg
SMOKE_NROWS = 2000

# Score config defaults (mirrors engine.py scoring logic)
DEFAULT_SCORE_CFG: Dict = {
    "neurotox_veto_threshold": 0.20,       # hard veto above this
    "neurotox_quadratic_weight": 5.0,      # penalty = weight * neurotox²
    "efficacy_weight": 1.0,
    "pkpd_weight": 0.5,
    "dose_penalty_per_gram": 0.1,          # -0.1 per g/day
    "dose_penalty_veto_multiplier": 5.0,   # amplify dose penalty under veto
}

# Prediction columns produced (for documentation / validation)
PRED_COLS_INIT = [
    "dose_per_admin_mg_init", "ii_h_init", "tinf_h_init",
    "dose_daily_mg_init", "infusion_type_init",
    "Cmin_pred_init", "Cmean_pred_init", "Cmax_pred_init",
    "fT_gt_MIC_pct_init", "fT_gt_4MIC_pct_init",
    "efficacy_pred_init", "neurotox_risk_pred_init", "pkpd_pred_init",
    "score_init",
    "CL_Lh", "V1_L", "CLCR_sim_mLmin",
    "infer_error",
]
PRED_COLS_BEST = [
    "dose_per_admin_mg_best", "ii_h_best", "tinf_h_best",
    "dose_daily_mg_best", "infusion_type_best",
    "Cmin_pred_best", "Cmean_pred_best", "Cmax_pred_best",
    "fT_gt_MIC_pct_best", "fT_gt_4MIC_pct_best",
    "efficacy_pred_best", "neurotox_risk_pred_best", "pkpd_pred_best",
    "score_best",
]


# ---------------------------------------------------------------------------
# Model + scaler loading
# ---------------------------------------------------------------------------
def load_model_and_scalers(
    checkpoint: Path,
    artifacts_dir: Path,
    device: torch.device,
):
    """
    Load MMVAE checkpoint and all joblib scalers/encoders.

    Returns:
        model   : MMVAEMoE in eval mode
        scalers : dict of loaded scalers
        ckpt    : raw checkpoint dict (for metadata)
    """
    if not checkpoint.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint}\n"
            "  → Train with: python scripts/train_mmvae.py"
        )
    if not artifacts_dir.is_dir():
        raise FileNotFoundError(
            f"Artifacts directory not found: {artifacts_dir}\n"
            "  → Run: python scripts/build_processed_data.py"
        )

    required_scalers = [
        "renal_scaler", "demo_scaler", "dosing_scaler",
        "infusion_encoder", "mic_scaler", "seq_scaler",
    ]
    scalers = {}
    for name in required_scalers:
        p = artifacts_dir / f"{name}.joblib"
        if not p.exists():
            raise FileNotFoundError(
                f"Artifact not found: {p}\n"
                f"  → Artifacts must be in {artifacts_dir} (use --artifacts-dir to override)"
            )
        scalers[name] = joblib.load(p)

    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model_cfg = ckpt.get("config", {})
    latent_dim = model_cfg.get("latent_dim", 32)
    hidden_dims = model_cfg.get("hidden_dims", [128, 64])

    model = MMVAEMoE(latent_dim=latent_dim, hidden_dims=hidden_dims)
    state_key = "model_state_dict" if "model_state_dict" in ckpt else "state_dict"
    model.load_state_dict(ckpt[state_key])
    model.eval()
    model.to(device)

    return model, scalers, ckpt


# ---------------------------------------------------------------------------
# Score function
# ---------------------------------------------------------------------------
def score_regimen(
    efficacy: float,
    neurotox: float,
    pkpd: float,
    dose_daily_mg: float,
    cfg: Dict,
) -> float:
    """
    Configurable multi-objective score.
    Mirrors engine.CefepimeDosageRecommender.score_regimen but accepts cfg dict.
    """
    dose_penalty = (dose_daily_mg / 1000.0) * cfg["dose_penalty_per_gram"]
    if neurotox > cfg["neurotox_veto_threshold"]:
        return float(
            -10.0
            - neurotox * 10.0
            - dose_penalty * cfg["dose_penalty_veto_multiplier"]
        )
    neurotox_penalty = cfg["neurotox_quadratic_weight"] * (neurotox ** 2)
    return float(
        cfg["efficacy_weight"] * efficacy
        + cfg["pkpd_weight"] * pkpd
        - neurotox_penalty
        - dose_penalty
    )


# ---------------------------------------------------------------------------
# Patient feature construction
# ---------------------------------------------------------------------------
def build_patient_features(row: pd.Series, scalers: Dict) -> Dict[str, np.ndarray]:
    """
    Build MMVAE-compatible feature dict from one episode row.
    pk_seq is always absent (masked modality — no observed concentrations in MIMIC hosp).
    """
    def _float(key, fallback):
        v = row.get(key, fallback)
        try:
            v = float(v)
        except (TypeError, ValueError):
            return float(fallback)
        return fallback if np.isnan(v) else v

    clcr_tbw = _float("CLCR_TBW_mL_min", 60.0)
    clcr_lbw = _float("CLCR_LBW_mL_min", clcr_tbw * 0.85)

    renal_raw = np.array([[clcr_tbw, clcr_lbw]], dtype=np.float32)
    try:
        renal_scaled = scalers["renal_scaler"].transform(renal_raw)
    except Exception:
        renal_scaled = renal_raw

    wt = _float("WT_kg", DEFAULT_WT)
    age = _float("AGE_y", 65.0)
    sex_f = _float("SEX_F", 0.5)

    demo_raw = np.array([[wt, age, sex_f]], dtype=np.float32)
    try:
        demo_scaled = scalers["demo_scaler"].transform(demo_raw)
    except Exception:
        demo_scaled = demo_raw

    crrt = np.array([[_float("CRRT", 0.0)]], dtype=np.float32)

    mic = _float("MIC_mg_L", DEFAULT_MIC)
    if mic <= 0:
        mic = DEFAULT_MIC
    mic_raw = np.array([[mic]], dtype=np.float32)
    try:
        mic_scaled = scalers["mic_scaler"].transform(mic_raw)
    except Exception:
        mic_scaled = mic_raw

    return {
        "renal": renal_scaled,   # (1, 2)
        "demo": demo_scaled,     # (1, 3)
        "crrt": crrt,            # (1, 1)
        "mic": mic_scaled,       # (1, 1)
        # pk_seq intentionally absent → masked modality
    }


# ---------------------------------------------------------------------------
# Vectorized batch prediction
# ---------------------------------------------------------------------------
def batch_predict(
    model,
    patient_feat: Dict[str, np.ndarray],
    regimens: List[DosingRegimen],
    scalers: Dict,
    device: torch.device,
) -> np.ndarray:
    """
    Predict for all regimens in a single forward pass (vectorized over regimens).

    Returns:
        arr (N, 3): columns = [efficacy_mean, neurotox, pkpd_mean]
    """
    N = len(regimens)
    dosing_vecs = np.vstack([
        r.to_feature_vector(scalers["dosing_scaler"], scalers["infusion_encoder"])
        for r in regimens
    ])  # (N, 7)

    def _expand(arr: np.ndarray) -> torch.Tensor:
        t = torch.tensor(arr, dtype=torch.float32, device=device)
        if t.dim() == 2:
            return t.expand(N, -1).contiguous()
        if t.dim() == 3:
            return t.expand(N, -1, -1).contiguous()
        return t

    mod_data: Dict[str, torch.Tensor] = {}
    mod_mask: Dict[str, torch.Tensor] = {}
    for key in ["renal", "demo", "crrt", "mic"]:
        if key in patient_feat and patient_feat[key] is not None:
            mod_data[key] = _expand(patient_feat[key])
            mod_mask[key] = torch.ones(N, dtype=torch.bool, device=device)

    mod_data["dosing"] = torch.tensor(dosing_vecs, dtype=torch.float32, device=device)
    mod_mask["dosing"] = torch.ones(N, dtype=torch.bool, device=device)

    with torch.no_grad():
        out = model(mod_data, mod_mask, seq_len=None)
        preds = out["preds"]

    efficacy = preds["efficacy"].cpu().numpy().mean(axis=1)  # (N,)
    neurotox = preds["neurotox"].cpu().numpy()[:, 0]         # (N,)
    pkpd = preds["pkpd"].cpu().numpy().mean(axis=1)          # (N,)

    return np.stack([efficacy, neurotox, pkpd], axis=1)      # (N, 3)


# ---------------------------------------------------------------------------
# PK concentrations (2-cpt Euler)
# ---------------------------------------------------------------------------
def compute_pk_concentrations(
    row: pd.Series,
    dose_mg: float,
    ii_h: float,
    tinf_h: float,
) -> Dict[str, float]:
    """
    Simulate 2-compartment PK (An et al. JAC 2023) and return Cmin/Cmean/Cmax + fT%.
    """
    def _float(key, fallback):
        v = row.get(key, fallback)
        try:
            v = float(v)
        except (TypeError, ValueError):
            return float(fallback)
        return fallback if np.isnan(v) else v

    wt = _float("WT_kg", DEFAULT_WT)
    age = _float("AGE_y", 65.0)
    ht_cm = _float("HT_cm", DEFAULT_HT_CM)
    sex_f = _float("SEX_F", 0.5)
    scr = _float("creatinine_umol_L", 88.4)   # 88.4 µmol/L ≈ 1 mg/dL
    crrt = _float("CRRT", 0.0)
    mic = _float("MIC_mg_L", DEFAULT_MIC)

    if ht_cm <= 0:
        ht_cm = DEFAULT_HT_CM
    if mic <= 0:
        mic = DEFAULT_MIC
    if scr <= 0:
        scr = 88.4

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
    m = compute_pkpd_metrics(cp, times, mic=mic, last_hours=24.0)
    return {
        "Cmin_pred": round(m.get("Cmin", np.nan), 3),
        "Cmean_pred": round(m.get("Cmean", np.nan), 3),
        "Cmax_pred": round(m.get("Cmax", np.nan), 3),
        "fT_gt_MIC_pct": round(m.get("fT_gt_MIC_pct", np.nan), 1),
        "fT_gt_4MIC_pct": round(m.get("fT_gt_4MIC_pct", np.nan), 1),
        "CL_Lh": round(pk.get("CL", np.nan), 3),
        "V1_L": round(pk.get("V1", np.nan), 3),
        "CLCR_sim_mLmin": round(pk.get("CLCR_mL_min", np.nan), 1),
    }


# ---------------------------------------------------------------------------
# Grid regimen builder
# ---------------------------------------------------------------------------
def build_grid_regimens(
    dose_grid: List[float],
    ii_grid: List[float],
    tinf_grid: List[float],
) -> List[DosingRegimen]:
    """Build all valid (dose, ii, tinf) combinations."""
    regs = []
    for dose in dose_grid:
        for ii in ii_grid:
            for tinf in tinf_grid:
                if tinf >= ii and not (tinf >= 24 and ii >= 24):
                    continue
                regs.append(DosingRegimen(
                    dose_per_admin_mg=float(dose),
                    ii_h=float(ii),
                    tinf_h=float(tinf),
                ))
    return regs


# ---------------------------------------------------------------------------
# Per-episode processing (public API — importable by tests)
# ---------------------------------------------------------------------------
def process_episode(
    row: pd.Series,
    model,
    scalers: Dict,
    device: torch.device,
    grid_regimens: Optional[List[DosingRegimen]],
    score_cfg: Dict,
    recommend: bool,
    dose_col: str,
    ii_col: str,
    tinf_col: str,
) -> Dict:
    """
    Compute init (and optionally best) predictions for one episode.

    Args:
        row          : one episode row from input DataFrame
        model        : loaded MMVAEMoE model (eval mode)
        scalers      : dict of loaded joblib scalers/encoders
        device       : torch device
        grid_regimens: pre-built list of candidate regimens (None if not recommending)
        score_cfg    : score weight dict (see DEFAULT_SCORE_CFG)
        recommend    : if True, run grid search and populate *_best columns
        dose_col     : name of the dose column in row
        ii_col       : name of the interval column in row
        tinf_col     : name of the infusion duration column in row

    Returns:
        dict with all PRED_COLS_INIT (+ PRED_COLS_BEST if recommend=True)
    """
    result: Dict = {"infer_error": None}

    # --- Parse current (init) regimen ---
    def _safe_float(key, fallback):
        try:
            v = float(row.get(key, fallback) or fallback)
            return fallback if np.isnan(v) or v <= 0 else v
        except (TypeError, ValueError):
            return float(fallback)

    dose_init = _safe_float(dose_col, 1000.0)
    ii_init = _safe_float(ii_col, 8.0)
    tinf_init = _safe_float(tinf_col, 0.5)

    # Clamp tinf so it doesn't exceed interval (unless both are continuous 24h)
    if tinf_init >= ii_init and not (tinf_init >= 24 and ii_init >= 24):
        tinf_init = min(tinf_init, ii_init * 0.9)

    current_reg = DosingRegimen(
        dose_per_admin_mg=dose_init,
        ii_h=ii_init,
        tinf_h=tinf_init,
    )

    # --- PK concentrations under current regimen (deterministic, no model needed) ---
    pk_init = compute_pk_concentrations(row, dose_init, ii_init, tinf_init)
    result.update({
        "dose_per_admin_mg_init": dose_init,
        "ii_h_init": ii_init,
        "tinf_h_init": tinf_init,
        "dose_daily_mg_init": current_reg.dose_daily_mg,
        "infusion_type_init": current_reg.infusion_type,
        "Cmin_pred_init": pk_init["Cmin_pred"],
        "Cmean_pred_init": pk_init["Cmean_pred"],
        "Cmax_pred_init": pk_init["Cmax_pred"],
        "fT_gt_MIC_pct_init": pk_init["fT_gt_MIC_pct"],
        "fT_gt_4MIC_pct_init": pk_init["fT_gt_4MIC_pct"],
        "CL_Lh": pk_init["CL_Lh"],
        "V1_L": pk_init["V1_L"],
        "CLCR_sim_mLmin": pk_init["CLCR_sim_mLmin"],
    })

    # --- MMVAE inference ---
    pat_feat = build_patient_features(row, scalers)
    cur_preds = batch_predict(model, pat_feat, [current_reg], scalers, device)
    cur_eff = float(cur_preds[0, 0])
    cur_ntx = float(cur_preds[0, 1])
    cur_pkpd = float(cur_preds[0, 2])
    score_cur = score_regimen(cur_eff, cur_ntx, cur_pkpd, current_reg.dose_daily_mg, score_cfg)

    result.update({
        "efficacy_pred_init": round(cur_eff, 4),
        "neurotox_risk_pred_init": round(cur_ntx, 4),
        "pkpd_pred_init": round(cur_pkpd, 4),
        "score_init": round(score_cur, 4),
    })

    # --- Grid search for best regimen ---
    if recommend and grid_regimens:
        all_preds = batch_predict(model, pat_feat, grid_regimens, scalers, device)  # (N, 3)
        scores = [
            score_regimen(
                float(all_preds[i, 0]),
                float(all_preds[i, 1]),
                float(all_preds[i, 2]),
                grid_regimens[i].dose_daily_mg,
                score_cfg,
            )
            for i in range(len(grid_regimens))
        ]
        best_idx = int(np.argmax(scores))
        best = grid_regimens[best_idx]
        best_eff = float(all_preds[best_idx, 0])
        best_ntx = float(all_preds[best_idx, 1])
        best_pkpd = float(all_preds[best_idx, 2])
        score_best = scores[best_idx]

        pk_best = compute_pk_concentrations(row, best.dose_per_admin_mg, best.ii_h, best.tinf_h)
        result.update({
            "dose_per_admin_mg_best": best.dose_per_admin_mg,
            "ii_h_best": best.ii_h,
            "tinf_h_best": best.tinf_h,
            "dose_daily_mg_best": best.dose_daily_mg,
            "infusion_type_best": best.infusion_type,
            "Cmin_pred_best": pk_best["Cmin_pred"],
            "Cmean_pred_best": pk_best["Cmean_pred"],
            "Cmax_pred_best": pk_best["Cmax_pred"],
            "fT_gt_MIC_pct_best": pk_best["fT_gt_MIC_pct"],
            "fT_gt_4MIC_pct_best": pk_best["fT_gt_4MIC_pct"],
            "efficacy_pred_best": round(best_eff, 4),
            "neurotox_risk_pred_best": round(best_ntx, 4),
            "pkpd_pred_best": round(best_pkpd, 4),
            "score_best": round(score_best, 4),
        })

    return result


# ---------------------------------------------------------------------------
# Markdown report
# ---------------------------------------------------------------------------
def write_report(
    df_out: pd.DataFrame,
    checkpoint: Path,
    artifacts_dir: Path,
    score_cfg: Dict,
    recommend: bool,
    n_episodes: int,
    n_errors: int,
    smoke: bool,
    elapsed_s: float,
    report_path: Path,
    prev_csv_path: Optional[Path] = None,
):
    """Write refresh_report.md next to the output CSV."""

    def _stats(col: str) -> str:
        if col not in df_out.columns:
            return "N/A (column absent)"
        s = df_out[col].dropna()
        if len(s) == 0:
            return "N/A (all NaN)"
        return (
            f"min={s.min():.4f} / median={s.median():.4f} / max={s.max():.4f}"
            f"  (n={len(s)})"
        )

    lines = [
        "# Refresh Predictions Report",
        "",
        f"**Date**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"**Checkpoint**: `{checkpoint.resolve()}`",
        f"**Artifacts**: `{artifacts_dir.resolve()}`",
        f"**Episodes processed**: {n_episodes}{' [SMOKE]' if smoke else ''}",
        f"**Inference errors**: {n_errors}",
        f"**Elapsed**: {elapsed_s:.1f}s",
        f"**--recommend**: {recommend}",
        "",
        "## Score config",
        "```yaml",
    ]
    for k, v in score_cfg.items():
        lines.append(f"{k}: {v}")
    lines += [
        "```",
        "",
        "## Init predictions",
    ]
    for col in ["neurotox_risk_pred_init", "efficacy_pred_init", "pkpd_pred_init",
                "Cmin_pred_init", "Cmean_pred_init", "Cmax_pred_init", "score_init"]:
        lines.append(f"- **{col}**: {_stats(col)}")

    if recommend:
        lines += ["", "## Best predictions"]
        for col in ["neurotox_risk_pred_best", "efficacy_pred_best", "pkpd_pred_best",
                    "Cmin_pred_best", "Cmean_pred_best", "Cmax_pred_best", "score_best",
                    "dose_per_admin_mg_best", "ii_h_best", "tinf_h_best"]:
            lines.append(f"- **{col}**: {_stats(col)}")

        if "infusion_type_best" in df_out.columns:
            lines += ["", "### Infusion type (best regimen)"]
            for k, v in df_out["infusion_type_best"].value_counts().items():
                lines.append(f"- {k}: {v} ({100 * v / max(len(df_out), 1):.1f}%)")

    # Delta vs previous file
    if prev_csv_path is not None and prev_csv_path.exists():
        lines += ["", "## Delta vs previous output"]
        try:
            df_prev = pd.read_csv(prev_csv_path, low_memory=False)
            n_prev = len(df_prev)
            n_cur = len(df_out)
            lines.append(f"- Previous rows: {n_prev} / Current rows: {n_cur}")
            delta_cols = [c for c in ["neurotox_risk_pred_init", "efficacy_pred_init",
                                       "score_init", "score_best"] if c in df_prev.columns and c in df_out.columns]
            n_compare = min(n_prev, n_cur)
            for col in delta_cols:
                old_vals = df_prev[col].values[:n_compare]
                new_vals = df_out[col].values[:n_compare]
                changed = int(np.sum(np.abs(new_vals - old_vals) > 1e-6))
                lines.append(f"- **{col}**: {changed}/{n_compare} values changed")
        except Exception as e:
            lines.append(f"- Could not compute delta: {e}")

    report_path.write_text("\n".join(lines) + "\n")
    logger.info(f"Report → {report_path}")


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description=(
            "Recompute MMVAE inference + score on a pre-built MIMIC episode CSV/parquet. "
            "Does NOT rerun MIMIC extraction."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--input-csv",
        default=str(DEFAULT_INPUT_CSV),
        help=(
            "Input CSV or parquet. Can be cefepime_features.parquet (columns without _init suffix) "
            "or cefepime_reco_results.csv (columns with _init suffix — will be overwritten)."
        ),
    )
    parser.add_argument(
        "--output-csv",
        default=str(DEFAULT_OUTPUT_CSV),
        help="Output CSV path.",
    )
    parser.add_argument(
        "--checkpoint",
        default=str(DEFAULT_CHECKPOINT),
        help="Path to MMVAE checkpoint (.pt).",
    )
    parser.add_argument(
        "--artifacts-dir",
        default=str(DEFAULT_ARTIFACTS_DIR),
        help="Directory containing scaler/encoder .joblib files.",
    )
    parser.add_argument(
        "--processed-dir",
        default=None,
        help="(Optional) Processed data directory. Unused; reserved for forward compatibility.",
    )
    parser.add_argument(
        "--device",
        default="cpu",
        help="Torch device: cpu, cuda, mps.",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help=f"Limit to first {SMOKE_NROWS} rows (for quick sanity checks).",
    )
    parser.add_argument(
        "--recommend",
        action="store_true",
        help=(
            "Run discrete grid search over (dose, ii, tinf) to find the best regimen. "
            "Produces *_best columns in output."
        ),
    )
    parser.add_argument(
        "--score-config",
        default=None,
        help=(
            "Path to YAML or JSON with score weights. "
            "Accepts flat dict or nested under 'score:' key. "
            "Keys: neurotox_veto_threshold, neurotox_quadratic_weight, efficacy_weight, "
            "pkpd_weight, dose_penalty_per_gram, dose_penalty_veto_multiplier."
        ),
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite output CSV if it already exists.",
    )
    args = parser.parse_args()

    input_path = Path(args.input_csv)
    output_path = Path(args.output_csv)
    checkpoint = Path(args.checkpoint)
    artifacts_dir = Path(args.artifacts_dir)
    device = torch.device(args.device)

    # --- Guard: output already exists ---
    if output_path.exists() and not args.overwrite and output_path.resolve() != input_path.resolve():
        logger.error(
            f"Output already exists: {output_path}\n"
            "  Use --overwrite to replace it."
        )
        sys.exit(1)

    # --- Score config ---
    score_cfg = dict(DEFAULT_SCORE_CFG)
    if args.score_config:
        sc_path = Path(args.score_config)
        if not sc_path.exists():
            logger.error(f"Score config not found: {sc_path}")
            sys.exit(1)
        with sc_path.open() as f:
            raw = yaml.safe_load(f) if sc_path.suffix in (".yaml", ".yml") else json.load(f)
        # Accept flat dict or nested under "score" key
        user_cfg = raw.get("score", raw) if isinstance(raw, dict) else raw
        score_cfg.update(user_cfg)
        logger.info(f"Score config loaded from {sc_path}: {user_cfg}")

    # --- Load input ---
    if not input_path.exists():
        logger.error(f"Input not found: {input_path}")
        sys.exit(1)

    logger.info(f"Loading input: {input_path}")
    if input_path.suffix == ".parquet":
        df = pd.read_parquet(input_path)
    else:
        df = pd.read_csv(input_path, low_memory=False)

    if args.smoke:
        df = df.head(SMOKE_NROWS)
        logger.info(f"[SMOKE] Using first {len(df)} rows")
    else:
        logger.info(f"Loaded {len(df)} episodes")

    # --- Detect dosing column format ---
    if "dose_per_admin_mg_init" in df.columns:
        dose_col, ii_col, tinf_col = "dose_per_admin_mg_init", "ii_h_init", "tinf_h_init"
        logger.info("Input format: reco_results (columns have _init suffix)")
    elif "dose_per_admin_mg" in df.columns:
        dose_col, ii_col, tinf_col = "dose_per_admin_mg", "ii_h", "tinf_h"
        logger.info("Input format: features (columns without _init suffix)")
    else:
        logger.error(
            "Cannot find dosing columns. Expected 'dose_per_admin_mg' or "
            "'dose_per_admin_mg_init' in input. "
            "Columns found: " + ", ".join(df.columns[:20].tolist())
        )
        sys.exit(1)

    # Ensure episode_id exists
    if "episode_id" not in df.columns:
        logger.warning("No 'episode_id' column — using sequential index.")
        df = df.reset_index(drop=True)
        df["episode_id"] = df.index.astype(str)

    # --- Load model + scalers ---
    logger.info(f"Loading checkpoint: {checkpoint}")
    logger.info(f"Loading artifacts:  {artifacts_dir}")
    model, scalers, ckpt = load_model_and_scalers(checkpoint, artifacts_dir, device)
    model_cfg = ckpt.get("config", {})
    logger.info(
        f"Model config: latent_dim={model_cfg.get('latent_dim', '?')}, "
        f"hidden_dims={model_cfg.get('hidden_dims', '?')}, "
        f"epoch={ckpt.get('epoch', '?')}"
    )

    # --- Build recommendation grid ---
    grid_regimens: Optional[List[DosingRegimen]] = None
    if args.recommend:
        grid_regimens = build_grid_regimens(DOSE_GRID_MG, II_GRID_H, TINF_GRID_H)
        logger.info(f"Recommendation grid: {len(grid_regimens)} regimens")

    # --- Run inference ---
    t0 = time.time()
    results = []
    n_errors = 0

    for i, (_, row) in enumerate(df.iterrows()):
        if i % 500 == 0 and i > 0:
            elapsed_so_far = time.time() - t0
            rate = i / elapsed_so_far
            remaining = (len(df) - i) / rate if rate > 0 else 0
            logger.info(f"  {i}/{len(df)} episodes  ({rate:.1f}/s, ~{remaining:.0f}s remaining)")

        try:
            res = process_episode(
                row=row,
                model=model,
                scalers=scalers,
                device=device,
                grid_regimens=grid_regimens,
                score_cfg=score_cfg,
                recommend=args.recommend,
                dose_col=dose_col,
                ii_col=ii_col,
                tinf_col=tinf_col,
            )
        except Exception as e:
            logger.warning(f"Episode {row.get('episode_id', i)}: {e}")
            res = {"infer_error": str(e)}
            n_errors += 1

        res["episode_id"] = row["episode_id"]
        results.append(res)

    elapsed = time.time() - t0
    logger.info(
        f"Done: {len(results)} episodes in {elapsed:.1f}s "
        f"({elapsed / max(len(results), 1):.3f}s/ep) — {n_errors} errors"
    )

    # --- Merge predictions with input metadata ---
    df_preds = pd.DataFrame(results)
    # Normalize episode_id dtype for merge (cast both to str to handle int/object mismatch)
    df["episode_id"] = df["episode_id"].astype(str)
    df_preds["episode_id"] = df_preds["episode_id"].astype(str)
    # Drop any old prediction columns from input to avoid conflicts
    old_pred_cols = [c for c in df.columns if c in df_preds.columns and c != "episode_id"]
    if old_pred_cols:
        logger.info(f"Dropping {len(old_pred_cols)} old prediction columns from input")
    df_meta = df.drop(columns=old_pred_cols, errors="ignore")
    df_out = df_meta.merge(df_preds, on="episode_id", how="left")

    # --- Write output CSV ---
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df_out.to_csv(output_path, index=False)
    logger.info(f"Saved: {output_path} ({len(df_out)} rows × {len(df_out.columns)} cols)")

    # --- Write report ---
    report_path = output_path.parent / "refresh_report.md"
    prev_csv = output_path if args.overwrite and output_path.exists() else None
    write_report(
        df_out=df_out,
        checkpoint=checkpoint,
        artifacts_dir=artifacts_dir,
        score_cfg=score_cfg,
        recommend=args.recommend,
        n_episodes=len(df),
        n_errors=n_errors,
        smoke=args.smoke,
        elapsed_s=elapsed,
        report_path=report_path,
        prev_csv_path=prev_csv,
    )

    # --- Console summary ---
    print(f"\n{'='*60}")
    print(f"Refresh complete — {len(df_out)} episodes, {n_errors} errors")
    print(f"Output : {output_path}")
    print(f"Report : {report_path}")
    print(f"Elapsed: {elapsed:.1f}s")
    for col in ["score_init", "score_best", "Cmin_pred_best", "neurotox_risk_pred_best"]:
        if col in df_out.columns:
            s = df_out[col].dropna()
            if len(s) > 0:
                print(f"{col}: median={s.median():.4f} "
                      f"[IQR {s.quantile(0.25):.4f}–{s.quantile(0.75):.4f}]")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
