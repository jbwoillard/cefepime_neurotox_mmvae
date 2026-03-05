"""
src/recommendation/engine.py
Algorithme de recommandation posologique du céfépime.

Approche : recherche discrète sur la grille (dose, ii, tinf)
Score multi-objectif : efficacité ↑ / neurotoxicité ↓

Configuration A (déploiement clinique) : sans outcomes comme inputs.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Grille posologique discrète (céfépime)
# ---------------------------------------------------------------------------
DOSE_GRID_MG = [250, 500, 750, 1000, 1500, 2000, 2500, 3000, 3500, 4000, 4500, 5000, 5500, 6000]     # mg/admin
II_GRID_H    = [6, 8, 12, 24, 36, 48]                             # intervalle (h)
TINF_GRID_H  = [0.5, 1.0, 3.0,  24.0]               # durée perfusion (h)


@dataclass
class DosingRegimen:
    """Un schéma posologique candidat."""
    dose_per_admin_mg: float
    ii_h: float
    tinf_h: float
    dose_daily_mg: float = field(init=False)
    infusion_type: str   = field(init=False)
    is_continuous_24h: float = field(init=False)

    def __post_init__(self):
        self.dose_daily_mg = (24.0 / self.ii_h) * self.dose_per_admin_mg
        if self.tinf_h >= 24.0:
            self.infusion_type   = "continuous_24h"
            self.is_continuous_24h = 1.0
        elif self.tinf_h >= 3.0:
            self.infusion_type   = f"extended_{self.tinf_h:.0f}h"
            self.is_continuous_24h = 0.0
        else:
            self.infusion_type   = f"short_{self.tinf_h:.1f}h"
            self.is_continuous_24h = 0.0

    def to_feature_vector(
        self, dosing_scaler, infusion_encoder
    ) -> np.ndarray:
        """
        Encode le schéma en vecteur normalisé (7 dims : 6 num + 1 cat).
        Doit être cohérent avec src/data/preprocessing.py DOSING_NUM_COLS + DOSING_CAT_COLS.
        """
        # DOSING_NUM_COLS = ["dose_daily_mg","dose_per_admin_mg","ii_h","tinf_h",
        #                    "is_continuous_24h","window_last_interval_h"]
        window = self.ii_h  # window_last_interval_h ≈ ii_h

        num_arr = np.array([[
            self.dose_daily_mg,
            self.dose_per_admin_mg,
            self.ii_h,
            self.tinf_h,
            self.is_continuous_24h,
            window,
        ]], dtype=np.float32)

        try:
            num_scaled = dosing_scaler.transform(num_arr)
        except Exception:
            num_scaled = num_arr

        # Infusion type encoding
        inf_type = self.infusion_type
        try:
            known_classes = set(infusion_encoder.classes_)
            if inf_type not in known_classes:
                # Utilise la classe la plus proche
                if self.is_continuous_24h:
                    candidates = [c for c in known_classes if "cont" in c.lower()]
                elif self.tinf_h >= 3.0:
                    candidates = [c for c in known_classes if "ext" in c.lower()]
                else:
                    candidates = [c for c in known_classes if "short" in c.lower()]
                inf_type = candidates[0] if candidates else infusion_encoder.classes_[0]

            cat_encoded = infusion_encoder.transform([inf_type]).reshape(1, 1).astype(np.float32)
        except Exception:
            cat_encoded = np.zeros((1, 1), dtype=np.float32)

        return np.concatenate([num_scaled, cat_encoded], axis=1).astype(np.float32)


@dataclass
class RecommendationResult:
    """Résultat de la recommandation posologique."""
    current_regimen: DosingRegimen
    recommended_regimen: DosingRegimen
    score_current:     float
    score_recommended: float
    top_regimens: List[Dict]
    efficacy_pred:  float
    neurotox_pred:  float
    pkpd_pred:      float
    mode: str = "a_priori"   # ou "a_posteriori"


class CefepimeDosageRecommender:
    """
    Recommandeur posologique céfépime.

    Mode a priori  : utilise uniquement les covariables + schéma
    Mode a posteriori : inclut les paramètres PK individuels MAP-BE
    """

    def __init__(
        self,
        model: "MMVAEMoE",
        dosing_scaler,
        infusion_encoder,
        renal_scaler=None,
        demo_scaler=None,
        mic_scaler=None,
        device: torch.device = None
       # lambda_neurotox: float = 0.3,
       # neurotox_threshold: float = 0.5,
    ):
        self.model = model
        self.dosing_scaler   = dosing_scaler
        self.infusion_encoder = infusion_encoder
        self.renal_scaler    = renal_scaler
        self.demo_scaler     = demo_scaler
        self.mic_scaler      = mic_scaler
        self.device          = device or torch.device("cpu")
        #self.lambda_neurotox = lambda_neurotox
        #self.neurotox_threshold = neurotox_threshold

        self.model.eval()
        self.model.to(self.device)

    # ------------------------------------------------------------------
    #def score_regimen(
     #   self,
     #   efficacy: float,
      #  neurotox: float,
       # pkpd: float,
    #) -> float:
     #   """Score multi-objectif : efficacité ↑, neurotox ↓."""
      #  # Pénalité neurotox si au-dessus du seuil
       # neurotox_penalty = max(0.0, neurotox - self.neurotox_threshold)
       # return float(efficacy + 0.5 * pkpd - self.lambda_neurotox * neurotox_penalty)
    def score_regimen(
        self,
        efficacy: float,
        neurotox: float,
        pkpd: float,
        dose_daily_mg: float,  # <-- NOUVEAU PARAMÈTRE
    ) -> float:
        """Score multi-objectif avec Garde-Fou Pharmacologique."""
        
        absolute_max_tox = 0.20 
        
        # Garde-fou : Légère pénalité de -0.1 par Gramme de céfépime administré.
        # Cela force l'algorithme à chercher la dose minimale efficace.
        dose_penalty = (dose_daily_mg / 1000.0) * 0.1

        # 1. LE VETO (Tox > 20%)
        if neurotox > absolute_max_tox:
            # On pénalise la tox, MAIS on multiplie par 5 la pénalité de dose
            # pour forcer violemment l'IA à baisser la dose journalière totale en cas de danger !
            return float(-10.0 - (neurotox * 10.0) - (dose_penalty * 5.0))

        # 2. PÉNALITÉ quadratique (pour pénaliser fortement les tox élevées même en dessous du seuil)
        neurotox_penalty = 5.0 * (neurotox ** 2)
        # 2. PÉNALITÉ LINÉAIRE FORTE (pour tox < 20%)
        # Ex: pour 15% de tox, la pénalité sera de 7.5 * 0.15 = 1.125
        # Cela vient annuler presque tout le bénéfice d'efficacité !
        #neurotox_penalty = 7.5 * neurotox

        return float(efficacy + 0.5 * pkpd - neurotox_penalty - dose_penalty)

    # ------------------------------------------------------------------
    def recommend(
        self,
        patient_features: Dict[str, np.ndarray],
        current_regimen: DosingRegimen,
        dose_grid: List[float] = None,
        ii_grid:   List[float] = None,
        tinf_grid: List[float] = None,
        mode: str = "a_priori",
        pk_individual: Optional[Dict] = None,
    ) -> RecommendationResult:
        """
        Recherche discrète sur la grille posologique.

        Args:
            patient_features: features patient (renal, demo, crrt, mic, pk_seq)
                              au format préprocessé (scalé)
            current_regimen: schéma actuel
            dose_grid / ii_grid / tinf_grid : grilles discrètes
            mode: "a_priori" ou "a_posteriori"
            pk_individual: dict {CL, V1, V2, Q} si mode a_posteriori
        """
        dose_grid = dose_grid or DOSE_GRID_MG
        ii_grid   = ii_grid   or II_GRID_H
        tinf_grid = tinf_grid or TINF_GRID_H

        # Score du schéma actuel
        eff_cur, ntx_cur, pkpd_cur = self._predict_for_regimen(
            patient_features, current_regimen
        )
        score_cur = self.score_regimen(eff_cur, ntx_cur, pkpd_cur, current_regimen.dose_daily_mg)

        # Recherche sur la grille
        candidates = []
        for dose in dose_grid:
            for ii in ii_grid:
                for tinf in tinf_grid:
                    if tinf >= ii:   # perfusion plus longue que l'intervalle
                        if not (tinf == 24 and ii == 24):
                            continue

                    reg = DosingRegimen(
                        dose_per_admin_mg=dose,
                        ii_h=ii,
                        tinf_h=tinf,
                    )
                    eff, ntx, pkpd = self._predict_for_regimen(patient_features, reg)
                    score = self.score_regimen(eff, ntx, pkpd, reg.dose_daily_mg)

                    candidates.append({
                        "dose_per_admin_mg": dose,
                        "ii_h": ii,
                        "tinf_h": tinf,
                        "dose_daily_mg": reg.dose_daily_mg,
                        "infusion_type": reg.infusion_type,
                        "efficacy": round(eff, 4),
                        "neurotox": round(ntx, 4),
                        "pkpd":     round(pkpd, 4),
                        "score":    round(score, 4),
                    })

        if not candidates:
            raise RuntimeError("Aucun candidat valide dans la grille posologique")

        # Trier par score décroissant
        candidates.sort(key=lambda x: x["score"], reverse=True)
        best = candidates[0]

        best_regimen = DosingRegimen(
            dose_per_admin_mg=best["dose_per_admin_mg"],
            ii_h=best["ii_h"],
            tinf_h=best["tinf_h"],
        )
        score_best = best["score"]

        return RecommendationResult(
            current_regimen=current_regimen,
            recommended_regimen=best_regimen,
            score_current=score_cur,
            score_recommended=score_best,
            top_regimens=candidates[:10],
            efficacy_pred=best["efficacy"],
            neurotox_pred=best["neurotox"],
            pkpd_pred=best["pkpd"],
            mode=mode,
        )

    # ------------------------------------------------------------------
    def _predict_for_regimen(
        self,
        patient_features: Dict[str, np.ndarray],
        regimen: DosingRegimen,
    ) -> Tuple[float, float, float]:
        """
        Prédit efficacité, neurotox et pkpd pour un schéma donné.
        Retourne (efficacy_mean, neurotox, pkpd_mean).
        """
        # Encoder le schéma
        dosing_vec = regimen.to_feature_vector(
            self.dosing_scaler, self.infusion_encoder
        )   # (1, 7)

        # Construire le batch avec 1 patient
        mod_data, mod_mask = self._build_batch(patient_features, dosing_vec)

        with torch.no_grad():
            out = self.model(mod_data, mod_mask, seq_len=None)
            preds = out["preds"]

        efficacy = preds["efficacy"].cpu().numpy()[0].mean()
        neurotox = preds["neurotox"].cpu().numpy()[0, 0]
        pkpd     = preds["pkpd"].cpu().numpy()[0].mean()

        return float(efficacy), float(neurotox), float(pkpd)

    # ------------------------------------------------------------------
    def _build_batch(
        self,
        patient_features: Dict[str, np.ndarray],
        dosing_vec: np.ndarray,
    ) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
        """Construit mod_data + mod_mask pour 1 patient."""
        def _t(arr):
            return torch.tensor(arr, dtype=torch.float32).to(self.device)

        mod_data = {}
        mod_mask = {}

        for key in ["renal", "demo", "crrt", "mic", "pk_seq"]:
            if key in patient_features and patient_features[key] is not None:
                arr = patient_features[key]
                if arr.ndim == 1:
                    arr = arr.reshape(1, -1)
                mod_data[key] = _t(arr)
                mod_mask[key] = torch.ones(1, dtype=torch.bool, device=self.device)

        # Schéma posologique (remplace la feature courante)
        mod_data["dosing"] = _t(dosing_vec)
        mod_mask["dosing"] = torch.ones(1, dtype=torch.bool, device=self.device)

        return mod_data, mod_mask
