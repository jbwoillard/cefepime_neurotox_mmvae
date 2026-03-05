#!/usr/bin/env python
"""
scripts/demo_recommendation.py
Démonstration du module de recommandation posologique.

Succès si :
  - un patient d'exemple est évalué
  - une recherche discrète est effectuée
  - au moins 1 schéma recommandé est retourné
  - les scores incluent efficacité / neurotox / pkpd
"""
from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

import joblib
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("demo_recommendation")

from src.models.mmvae import MMVAEMoE
from src.recommendation.engine import CefepimeDosageRecommender, DosingRegimen


def load_model(ckpt_path: Path) -> MMVAEMoE:
    if not ckpt_path.exists():
        logger.warning("Checkpoint absent — modèle non entraîné, smoke seulement")
        return MMVAEMoE()

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg  = ckpt.get("config", {})
    model = MMVAEMoE(
        latent_dim=cfg.get("latent_dim", 32),
        hidden_dims=cfg.get("hidden_dims", [128, 64]),
        gru_hidden=cfg.get("gru_hidden", 64),
        gru_layers=cfg.get("gru_layers", 2),
    )
    model.load_state_dict(ckpt["state_dict"])
    logger.info("Modèle chargé: epoch=%s", ckpt.get("epoch", "?"))
    return model


def build_patient_features(artifacts_dir: Path) -> dict:
    """
    Construit les features patient d'exemple pour le test.
    Patient: femme 70 ans, 65 kg, CLCR 45 mL/min, pas CRRT, MIC 4 mg/L.
    """
    # Charger scalers
    def load_scaler(name):
        p = artifacts_dir / f"{name}.joblib"
        if p.exists():
            return joblib.load(p)
        return None

    renal_scaler   = load_scaler("renal_scaler")
    demo_scaler    = load_scaler("demo_scaler")
    mic_scaler     = load_scaler("mic_scaler")
    dosing_scaler  = load_scaler("dosing_scaler")
    infusion_enc   = load_scaler("infusion_encoder")

    # Valeurs brutes
    renal_raw  = np.array([[45.0, 38.0]], dtype=np.float32)   # CLCR_TBW, CLCR_LBW
    demo_raw   = np.array([[65.0, 70.0, 1.0]], dtype=np.float32)   # WT, AGE, SEX
    crrt_raw   = np.array([[0.0]], dtype=np.float32)
    mic_raw    = np.array([[4.0]], dtype=np.float32)

    # Normalisation
    try:
        renal = renal_scaler.transform(renal_raw) if renal_scaler else renal_raw
        demo  = demo_scaler.transform(demo_raw)   if demo_scaler  else demo_raw
        mic   = mic_scaler.transform(mic_raw)     if mic_scaler   else mic_raw
    except Exception as e:
        logger.warning("Scaler error: %s — using raw values", e)
        renal, demo, mic = renal_raw, demo_raw, mic_raw

    return {
        "renal":  renal,
        "demo":   demo,
        "crrt":   crrt_raw,
        "mic":    mic,
        "_dosing_scaler":   dosing_scaler,
        "_infusion_encoder": infusion_enc,
    }


def main():
    logger.info("=== Demo Recommandation Posologique ===")

    ckpt_path     = PROJECT_ROOT / "data" / "models" / "mmvae_best.pt"
    artifacts_dir = PROJECT_ROOT / "data" / "artifacts"

    model = load_model(ckpt_path)
    model.eval()

    patient_feats = build_patient_features(artifacts_dir)
    dosing_scaler  = patient_feats.pop("_dosing_scaler")
    infusion_enc   = patient_feats.pop("_infusion_encoder")

    device = torch.device("cpu")

    recommender = CefepimeDosageRecommender(
        model=model,
        dosing_scaler=dosing_scaler,
        infusion_encoder=infusion_enc,
        device=device,
        lambda_neurotox=0.3,
        neurotox_threshold=0.5,
    )

    # Schéma actuel
    current = DosingRegimen(
        dose_per_admin_mg=2000.0,
        ii_h=8.0,
        tinf_h=0.5,
    )

    logger.info("Schéma actuel: %g mg q%gh tinf=%gh (daily=%g mg/j)",
                current.dose_per_admin_mg, current.ii_h, current.tinf_h,
                current.dose_daily_mg)

    # Recommandation (grille réduite pour la démo)
    result = recommender.recommend(
        patient_features=patient_feats,
        current_regimen=current,
        dose_grid=[1000, 2000, 3000, 4000],
        ii_grid=[6, 8, 12, 24],
        tinf_grid=[0.5, 1.0, 3.0],
        mode="a_priori",
    )

    logger.info("--- Résultats ---")
    logger.info("Schéma actuel: score=%.4f", result.score_current)
    logger.info("Schéma recommandé: %g mg q%gh tinf=%gh (daily=%g mg/j)",
                result.recommended_regimen.dose_per_admin_mg,
                result.recommended_regimen.ii_h,
                result.recommended_regimen.tinf_h,
                result.recommended_regimen.dose_daily_mg)
    logger.info("  Score recommandé: %.4f", result.score_recommended)
    logger.info("  Efficacy prédite: %.4f", result.efficacy_pred)
    logger.info("  Neurotox prédite: %.4f", result.neurotox_pred)
    logger.info("  PKPD %%fT prédite: %.4f", result.pkpd_pred)

    logger.info("Top 3 schémas:")
    for i, c in enumerate(result.top_regimens[:3]):
        logger.info("  #%d: %g mg q%gh tinf=%gh → score=%.4f eff=%.4f ntx=%.4f pkpd=%.4f",
                    i+1, c["dose_per_admin_mg"], c["ii_h"], c["tinf_h"],
                    c["score"], c["efficacy"], c["neurotox"], c["pkpd"])

    # Vérifications
    assert result.score_recommended is not None
    assert result.recommended_regimen is not None
    assert len(result.top_regimens) >= 1

    output = {
        "current": {
            "dose_per_admin_mg": current.dose_per_admin_mg,
            "ii_h": current.ii_h,
            "tinf_h": current.tinf_h,
            "score": result.score_current,
        },
        "recommended": {
            "dose_per_admin_mg": result.recommended_regimen.dose_per_admin_mg,
            "ii_h": result.recommended_regimen.ii_h,
            "tinf_h": result.recommended_regimen.tinf_h,
            "dose_daily_mg": result.recommended_regimen.dose_daily_mg,
            "score": result.score_recommended,
            "efficacy": result.efficacy_pred,
            "neurotox": result.neurotox_pred,
            "pkpd": result.pkpd_pred,
        },
        "top_3": result.top_regimens[:3],
    }

    print(json.dumps(output, indent=2))
    logger.info("=== SUCCES: Recommandation fonctionnelle ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
