#!/usr/bin/env python
"""
scripts/demo_tdm_mapbe.py
Démonstration du bridge TDM/MAP-BE Python -> Rscript -> mapbayr.

Succès si :
  - status = "ok"
  - pk_individual.CL, V1, V2 présents
  - pred_profile (times + CP) présent
"""
import json
import logging
import sys
from pathlib import Path

# Ajout du root projet dans sys.path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("demo_tdm_mapbe")

from src.tdm.interfaces import (
    MapBEInput, PatientCovariates, DoseEvent, TDMObservation,
)
from src.tdm.mapbe_r_bridge import MapBERBridge


def build_example_input() -> MapBEInput:
    """Patient example: homme 65 ans, 90 kg, CLCR 54 mL/min, pas CRRT."""
    patient = PatientCovariates(
        ID=1, AGE=65, WT=90, HT=170, SCR=70, SEX=0, CRRT=0, CLCR_LBW_IN=-1
    )

    # Schéma : 2 g q8h perfusion 0.5 h (5 doses)
    doses = [
        DoseEvent(time=t * 8, amt=2000.0, tinf_h=0.5)
        for t in range(5)
    ]

    # Observations TDM (simulées)
    observations = [
        TDMObservation(time=4.0,  DV=35.2),
        TDMObservation(time=12.0, DV=18.7),
        TDMObservation(time=20.0, DV=22.1),
        TDMObservation(time=28.0, DV=15.4),
        TDMObservation(time=31.5, DV=31.8),
    ]

    pred_times = [t * 0.5 for t in range(0, 97)]  # 0 à 48 h, pas 0.5 h

    return MapBEInput(
        patient=patient,
        doses=doses,
        observations=observations,
        pred_times=pred_times,
    )


def validate_result(result) -> bool:
    """Vérifie les critères d'acceptance minimaux."""
    ok = True

    if result.status != "ok":
        logger.error("FAIL: status = %r (attendu 'ok')", result.status)
        logger.error("  message: %s", result.message)
        return False

    pk = result.pk_individual
    if pk is None:
        logger.error("FAIL: pk_individual est None")
        return False

    for attr in ("CL", "V1", "V2"):
        v = getattr(pk, attr)
        if v <= 0:
            logger.warning("WARN: pk_individual.%s = %s (attendu > 0)", attr, v)
        else:
            logger.info("  pk_individual.%s = %.4f", attr, v)

    prof = result.pred_profile
    if prof is None or len(prof.get("CP", [])) == 0:
        logger.error("FAIL: pred_profile absent ou vide")
        ok = False
    else:
        n = len(prof["CP"])
        logger.info("  pred_profile: %d points, Cmax=%.2f mg/L", n, max(prof["CP"]))

    if result.pred_profile_apriori:
        n2 = len(result.pred_profile_apriori.get("CP", []))
        logger.info("  pred_profile_apriori: %d points", n2)

    if result.eta_map:
        logger.info("  eta_map: %s", result.eta_map)

    return ok


def main():
    logger.info("=== Demo TDM MAP-BE ===")
    bridge = MapBERBridge()
    logger.info("Bridge initialisé: %s", bridge.r_script)

    inp = build_example_input()
    logger.info("Input: %d doses, %d observations, patient ID=%d",
                len(inp.doses), len(inp.observations), inp.patient.ID)

    logger.info("Appel Rscript -> mapbayr...")
    result = bridge.run(inp)

    success = validate_result(result)

    if success:
        logger.info("=== SUCCES: Bridge MAP-BE fonctionnel ===")
        print(json.dumps({
            "status": result.status,
            "CL": result.pk_individual.CL if result.pk_individual else None,
            "V1": result.pk_individual.V1 if result.pk_individual else None,
            "V2": result.pk_individual.V2 if result.pk_individual else None,
            "Q":  result.pk_individual.Q  if result.pk_individual else None,
            "eta_map": result.eta_map,
            "n_pred_points": len(result.pred_profile.get("CP", [])) if result.pred_profile else 0,
        }, indent=2))
        sys.exit(0)
    else:
        logger.error("=== ECHEC: Bridge MAP-BE - voir les erreurs ci-dessus ===")
        sys.exit(1)


if __name__ == "__main__":
    main()
