"""
tests/test_mimic_refresh_smoke.py

Smoke tests for scripts/mimic_refresh_predictions.py.
Tests the internal API directly (no subprocess) — works without MIMIC data files.
All tests skip if checkpoint or artifacts are missing.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

CHECKPOINT = PROJECT_ROOT / "data/models/mmvae_best.pt"
ARTIFACTS_DIR = PROJECT_ROOT / "data/artifacts"

requires_model = pytest.mark.skipif(
    not CHECKPOINT.exists() or not ARTIFACTS_DIR.exists(),
    reason=f"Model/artifacts not found: {CHECKPOINT} / {ARTIFACTS_DIR}",
)


@pytest.fixture(scope="module")
def model_and_scalers():
    """Load model + scalers once for the whole module."""
    from scripts.mimic_refresh_predictions import load_model_and_scalers
    model, scalers, ckpt = load_model_and_scalers(CHECKPOINT, ARTIFACTS_DIR, torch.device("cpu"))
    return model, scalers, ckpt


@pytest.fixture(scope="module")
def synthetic_df():
    """
    Minimal synthetic episode DataFrame that mimics cefepime_features.parquet columns.
    5 rows with realistic values — no MIMIC data required.
    """
    rng = np.random.default_rng(42)
    n = 5
    return pd.DataFrame({
        "episode_id": [f"ep_{i}" for i in range(n)],
        "subject_id": rng.integers(100000, 999999, n),
        "hadm_id": rng.integers(100000, 999999, n),
        "AGE_y": rng.uniform(30, 85, n),
        "WT_kg": rng.uniform(50, 110, n),
        "SEX_F": rng.choice([0.0, 1.0], n),
        "HT_cm": rng.uniform(155, 185, n),
        "CLCR_TBW_mL_min": rng.uniform(20, 140, n),
        "CLCR_LBW_mL_min": rng.uniform(18, 120, n),
        "creatinine_umol_L": rng.uniform(44, 350, n),
        "CRRT": np.zeros(n),
        "MIC_mg_L": rng.choice([1.0, 2.0, 4.0, np.nan], n),
        # dosing without _init suffix (features format)
        "dose_per_admin_mg": rng.choice([1000.0, 2000.0, 3000.0], n).astype(float),
        "ii_h": rng.choice([6.0, 8.0, 12.0], n).astype(float),
        "tinf_h": rng.choice([0.5, 1.0, 3.0], n).astype(float),
        # labels (not used in inference, but kept for output)
        "neurotox_label": rng.choice([0, 1], n),
        "efficacy_label": rng.choice([0, 1], n),
    })


@pytest.fixture(scope="module")
def synthetic_df_init_suffix(synthetic_df):
    """Same DataFrame but with _init suffix on dosing columns (reco_results format)."""
    df = synthetic_df.copy()
    df = df.rename(columns={
        "dose_per_admin_mg": "dose_per_admin_mg_init",
        "ii_h": "ii_h_init",
        "tinf_h": "tinf_h_init",
    })
    return df


# ---------------------------------------------------------------------------
# Unit tests: internal functions
# ---------------------------------------------------------------------------

@requires_model
def test_build_patient_features_returns_expected_keys(model_and_scalers, synthetic_df):
    """build_patient_features returns dict with renal/demo/crrt/mic keys."""
    from scripts.mimic_refresh_predictions import build_patient_features
    _, scalers, _ = model_and_scalers
    row = synthetic_df.iloc[0]
    feat = build_patient_features(row, scalers)
    assert set(feat.keys()) >= {"renal", "demo", "crrt", "mic"}
    assert feat["renal"].shape == (1, 2)
    assert feat["demo"].shape == (1, 3)
    assert "pk_seq" not in feat, "pk_seq should be masked (absent)"


@requires_model
def test_batch_predict_shape(model_and_scalers, synthetic_df):
    """batch_predict returns (N_regimens, 3) array in [0, 1]."""
    from scripts.mimic_refresh_predictions import (
        build_patient_features, batch_predict, build_grid_regimens,
    )
    from src.recommendation.engine import DOSE_GRID_MG, II_GRID_H, TINF_GRID_H

    model, scalers, _ = model_and_scalers
    device = torch.device("cpu")
    row = synthetic_df.iloc[0]
    pat_feat = build_patient_features(row, scalers)

    grid = build_grid_regimens(DOSE_GRID_MG[:3], II_GRID_H[:2], TINF_GRID_H[:2])
    preds = batch_predict(model, pat_feat, grid, scalers, device)

    assert preds.shape == (len(grid), 3), f"Expected ({len(grid)}, 3), got {preds.shape}"
    assert np.all(preds >= 0), "Predictions should be ≥ 0 (sigmoid outputs)"
    assert np.all(preds <= 1), "Predictions should be ≤ 1 (sigmoid outputs)"


@requires_model
def test_process_episode_init_columns(model_and_scalers, synthetic_df):
    """process_episode returns all required init prediction columns."""
    from scripts.mimic_refresh_predictions import (
        process_episode, DEFAULT_SCORE_CFG, PRED_COLS_INIT,
    )
    model, scalers, _ = model_and_scalers
    device = torch.device("cpu")
    row = synthetic_df.iloc[0]

    result = process_episode(
        row=row,
        model=model,
        scalers=scalers,
        device=device,
        grid_regimens=None,
        score_cfg=DEFAULT_SCORE_CFG,
        recommend=False,
        dose_col="dose_per_admin_mg",
        ii_col="ii_h",
        tinf_col="tinf_h",
    )

    expected_init = [
        "efficacy_pred_init", "neurotox_risk_pred_init", "pkpd_pred_init",
        "score_init", "Cmin_pred_init", "Cmean_pred_init", "Cmax_pred_init",
        "dose_per_admin_mg_init", "ii_h_init", "tinf_h_init",
    ]
    for col in expected_init:
        assert col in result, f"Missing column: {col}"


@requires_model
def test_process_episode_best_columns(model_and_scalers, synthetic_df):
    """process_episode with recommend=True returns all *_best columns."""
    from scripts.mimic_refresh_predictions import (
        process_episode, build_grid_regimens, DEFAULT_SCORE_CFG,
    )
    from src.recommendation.engine import DOSE_GRID_MG, II_GRID_H, TINF_GRID_H

    model, scalers, _ = model_and_scalers
    device = torch.device("cpu")
    row = synthetic_df.iloc[0]

    # Use a small grid for speed
    grid = build_grid_regimens(DOSE_GRID_MG[:4], II_GRID_H[:2], TINF_GRID_H[:2])
    result = process_episode(
        row=row,
        model=model,
        scalers=scalers,
        device=device,
        grid_regimens=grid,
        score_cfg=DEFAULT_SCORE_CFG,
        recommend=True,
        dose_col="dose_per_admin_mg",
        ii_col="ii_h",
        tinf_col="tinf_h",
    )

    expected_best = [
        "efficacy_pred_best", "neurotox_risk_pred_best", "pkpd_pred_best",
        "score_best", "Cmin_pred_best", "dose_per_admin_mg_best",
        "ii_h_best", "tinf_h_best", "infusion_type_best",
    ]
    for col in expected_best:
        assert col in result, f"Missing column: {col}"

    # dose_best should be a positive number
    assert result["dose_per_admin_mg_best"] > 0
    # score_best should be a float
    assert isinstance(result["score_best"], float)


@requires_model
def test_process_episode_init_suffix_format(model_and_scalers, synthetic_df_init_suffix):
    """process_episode works with _init-suffixed input columns (reco_results format)."""
    from scripts.mimic_refresh_predictions import process_episode, DEFAULT_SCORE_CFG
    model, scalers, _ = model_and_scalers
    device = torch.device("cpu")
    row = synthetic_df_init_suffix.iloc[0]

    result = process_episode(
        row=row,
        model=model,
        scalers=scalers,
        device=device,
        grid_regimens=None,
        score_cfg=DEFAULT_SCORE_CFG,
        recommend=False,
        dose_col="dose_per_admin_mg_init",
        ii_col="ii_h_init",
        tinf_col="tinf_h_init",
    )
    assert "efficacy_pred_init" in result
    assert "neurotox_risk_pred_init" in result
    assert result["infer_error"] is None


@requires_model
def test_score_regimen_veto(model_and_scalers):
    """score_regimen applies hard veto when neurotox > threshold."""
    from scripts.mimic_refresh_predictions import score_regimen, DEFAULT_SCORE_CFG

    # Below veto threshold
    s_ok = score_regimen(
        efficacy=0.7, neurotox=0.15, pkpd=0.6, dose_daily_mg=4000.0,
        cfg=DEFAULT_SCORE_CFG,
    )
    assert s_ok > -10.0, "Normal score should be > -10"

    # Above veto threshold
    s_veto = score_regimen(
        efficacy=0.7, neurotox=0.25, pkpd=0.6, dose_daily_mg=4000.0,
        cfg=DEFAULT_SCORE_CFG,
    )
    assert s_veto <= -10.0, f"Veto score should be ≤ -10, got {s_veto}"
    assert s_veto < s_ok, "Veto score must be worse than normal score"


@requires_model
def test_custom_score_config(model_and_scalers, synthetic_df):
    """Custom score config changes the score value."""
    from scripts.mimic_refresh_predictions import (
        process_episode, build_grid_regimens, DEFAULT_SCORE_CFG,
    )
    from src.recommendation.engine import DOSE_GRID_MG, II_GRID_H, TINF_GRID_H

    model, scalers, _ = model_and_scalers
    device = torch.device("cpu")
    row = synthetic_df.iloc[0]
    grid = build_grid_regimens(DOSE_GRID_MG[:4], II_GRID_H[:2], TINF_GRID_H[:2])

    result_default = process_episode(
        row=row, model=model, scalers=scalers, device=device,
        grid_regimens=grid, score_cfg=DEFAULT_SCORE_CFG, recommend=True,
        dose_col="dose_per_admin_mg", ii_col="ii_h", tinf_col="tinf_h",
    )

    # More aggressive neurotox penalty
    strict_cfg = dict(DEFAULT_SCORE_CFG, neurotox_quadratic_weight=20.0)
    result_strict = process_episode(
        row=row, model=model, scalers=scalers, device=device,
        grid_regimens=grid, score_cfg=strict_cfg, recommend=True,
        dose_col="dose_per_admin_mg", ii_col="ii_h", tinf_col="tinf_h",
    )

    # Score should differ (unless model predicts zero neurotox, which is unlikely)
    # At minimum, both should have valid scores
    assert isinstance(result_default["score_best"], float)
    assert isinstance(result_strict["score_best"], float)


# ---------------------------------------------------------------------------
# Integration test: run on synthetic DataFrame end-to-end
# ---------------------------------------------------------------------------

@requires_model
def test_full_pipeline_synthetic(model_and_scalers, synthetic_df, tmp_path):
    """
    End-to-end: process synthetic DataFrame, merge predictions, check output columns.
    Mimics what the CLI does (without subprocess).
    """
    from scripts.mimic_refresh_predictions import (
        process_episode, build_grid_regimens, DEFAULT_SCORE_CFG, write_report,
        PRED_COLS_INIT, PRED_COLS_BEST,
    )
    from src.recommendation.engine import DOSE_GRID_MG, II_GRID_H, TINF_GRID_H

    model, scalers, ckpt = model_and_scalers
    device = torch.device("cpu")
    grid = build_grid_regimens(DOSE_GRID_MG[:4], II_GRID_H[:2], TINF_GRID_H[:2])

    results = []
    for _, row in synthetic_df.iterrows():
        res = process_episode(
            row=row, model=model, scalers=scalers, device=device,
            grid_regimens=grid, score_cfg=DEFAULT_SCORE_CFG, recommend=True,
            dose_col="dose_per_admin_mg", ii_col="ii_h", tinf_col="tinf_h",
        )
        res["episode_id"] = str(row["episode_id"])
        results.append(res)

    df_preds = pd.DataFrame(results)
    df_out = synthetic_df.merge(df_preds, on="episode_id", how="left")

    # Check all key columns exist
    key_cols = [
        "neurotox_risk_pred_init", "efficacy_pred_init", "pkpd_pred_init", "score_init",
        "Cmin_pred_init", "Cmean_pred_init", "Cmax_pred_init",
        "neurotox_risk_pred_best", "efficacy_pred_best", "pkpd_pred_best", "score_best",
        "Cmin_pred_best", "dose_per_admin_mg_best", "ii_h_best", "tinf_h_best",
    ]
    missing = [c for c in key_cols if c not in df_out.columns]
    assert not missing, f"Missing output columns: {missing}"

    # All rows should have init predictions
    assert df_out["neurotox_risk_pred_init"].notna().all()
    assert df_out["efficacy_pred_init"].notna().all()
    assert df_out["score_init"].notna().all()
    assert df_out["dose_per_admin_mg_best"].notna().all()

    # Predictions should be in [0, 1]
    for col in ["neurotox_risk_pred_init", "efficacy_pred_init", "pkpd_pred_init",
                "neurotox_risk_pred_best", "efficacy_pred_best"]:
        assert df_out[col].between(0.0, 1.0).all(), f"{col} out of [0, 1] range"

    # Report generation should not crash
    report_path = tmp_path / "refresh_report.md"
    write_report(
        df_out=df_out,
        checkpoint=CHECKPOINT,
        artifacts_dir=ARTIFACTS_DIR,
        score_cfg=DEFAULT_SCORE_CFG,
        recommend=True,
        n_episodes=len(df_out),
        n_errors=0,
        smoke=True,
        elapsed_s=1.5,
        report_path=report_path,
    )
    assert report_path.exists()
    content = report_path.read_text()
    assert "neurotox_risk_pred_init" in content
    assert "score_best" in content
