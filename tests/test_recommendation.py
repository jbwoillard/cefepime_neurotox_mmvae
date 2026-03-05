"""
tests/test_recommendation.py
Tests du moteur de recommandation posologique.
"""
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pytest
import torch

from src.models.mmvae import MMVAEMoE
from src.recommendation.engine import (
    CefepimeDosageRecommender, DosingRegimen, DOSE_GRID_MG, II_GRID_H
)


@pytest.fixture(scope="module")
def recommender():
    model = MMVAEMoE(latent_dim=16, hidden_dims=[32, 16], gru_hidden=16)
    model.eval()

    # Scalers identity (pas de transformation)
    class IdentityScaler:
        def transform(self, X):
            return np.array(X, dtype=np.float32)

    class IdentityEncoder:
        classes_ = ["short_0.5h"]
        def transform(self, X):
            return np.zeros(len(X), dtype=np.int64)

    return CefepimeDosageRecommender(
        model=model,
        dosing_scaler=IdentityScaler(),
        infusion_encoder=IdentityEncoder(),
        device=torch.device("cpu"),
    )


@pytest.fixture(scope="module")
def patient_feats():
    return {
        "renal":  np.array([[60.0, 50.0]], dtype=np.float32),
        "demo":   np.array([[80.0, 65.0, 0.0]], dtype=np.float32),
        "crrt":   np.array([[0.0]], dtype=np.float32),
        "mic":    np.array([[2.0]], dtype=np.float32),
    }


class TestDosingRegimen:
    def test_daily_dose_computation(self):
        r = DosingRegimen(dose_per_admin_mg=2000, ii_h=8, tinf_h=0.5)
        assert r.dose_daily_mg == pytest.approx(6000)

    def test_infusion_type_short(self):
        r = DosingRegimen(dose_per_admin_mg=2000, ii_h=8, tinf_h=0.5)
        assert "short" in r.infusion_type

    def test_infusion_type_extended(self):
        r = DosingRegimen(dose_per_admin_mg=2000, ii_h=8, tinf_h=3.0)
        assert "extended" in r.infusion_type

    def test_infusion_type_continuous(self):
        r = DosingRegimen(dose_per_admin_mg=6000, ii_h=24, tinf_h=24.0)
        assert r.is_continuous_24h == 1.0


class TestRecommendation:
    def test_returns_result(self, recommender, patient_feats):
        current = DosingRegimen(dose_per_admin_mg=2000, ii_h=8, tinf_h=0.5)
        result = recommender.recommend(
            patient_features=patient_feats,
            current_regimen=current,
            dose_grid=[1000, 2000],
            ii_grid=[8, 12],
            tinf_grid=[0.5, 1.0],
        )
        assert result is not None

    def test_recommended_regimen_not_none(self, recommender, patient_feats):
        current = DosingRegimen(dose_per_admin_mg=2000, ii_h=8, tinf_h=0.5)
        result = recommender.recommend(
            patient_features=patient_feats,
            current_regimen=current,
            dose_grid=[2000],
            ii_grid=[8, 12],
            tinf_grid=[0.5],
        )
        assert result.recommended_regimen is not None

    def test_top_regimens_non_empty(self, recommender, patient_feats):
        current = DosingRegimen(dose_per_admin_mg=2000, ii_h=8, tinf_h=0.5)
        result = recommender.recommend(
            patient_features=patient_feats,
            current_regimen=current,
            dose_grid=[1000, 2000],
            ii_grid=[8, 12],
            tinf_grid=[0.5],
        )
        assert len(result.top_regimens) >= 1

    def test_top_regimens_sorted(self, recommender, patient_feats):
        current = DosingRegimen(dose_per_admin_mg=2000, ii_h=8, tinf_h=0.5)
        result = recommender.recommend(
            patient_features=patient_feats,
            current_regimen=current,
            dose_grid=[1000, 2000, 3000],
            ii_grid=[6, 8, 12],
            tinf_grid=[0.5, 1.0],
        )
        scores = [c["score"] for c in result.top_regimens]
        assert scores == sorted(scores, reverse=True)

    def test_scores_contain_efficacy_neurotox(self, recommender, patient_feats):
        current = DosingRegimen(dose_per_admin_mg=2000, ii_h=8, tinf_h=0.5)
        result = recommender.recommend(
            patient_features=patient_feats,
            current_regimen=current,
            dose_grid=[2000],
            ii_grid=[8],
            tinf_grid=[0.5],
        )
        top = result.top_regimens[0]
        assert "efficacy" in top
        assert "neurotox" in top
        assert "pkpd"     in top
        assert "score"    in top

    def test_score_values_reasonable(self, recommender, patient_feats):
        current = DosingRegimen(dose_per_admin_mg=2000, ii_h=8, tinf_h=0.5)
        result = recommender.recommend(
            patient_features=patient_feats,
            current_regimen=current,
            dose_grid=[2000],
            ii_grid=[8],
            tinf_grid=[0.5],
        )
        assert result.efficacy_pred >= 0.0
        assert result.neurotox_pred >= 0.0
        assert result.pkpd_pred     >= 0.0
