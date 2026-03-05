"""
tests/test_tdm_bridge_smoke.py
Tests smoke du bridge TDM MAP-BE Python -> R -> mapbayr.
"""
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import pytest

from src.tdm.interfaces import (
    MapBEInput, PatientCovariates, DoseEvent, TDMObservation,
)
from src.tdm.mapbe_r_bridge import MapBERBridge


@pytest.fixture(scope="module")
def bridge():
    return MapBERBridge()


@pytest.fixture(scope="module")
def example_input():
    patient = PatientCovariates(
        ID=1, AGE=65, WT=90, HT=170, SCR=70, SEX=0, CRRT=0, CLCR_LBW_IN=-1
    )
    doses = [
        DoseEvent(time=t * 8, amt=2000.0, tinf_h=0.5)
        for t in range(4)
    ]
    observations = [
        TDMObservation(time=4.0,  DV=35.2),
        TDMObservation(time=12.0, DV=18.7),
        TDMObservation(time=28.0, DV=15.4),
    ]
    pred_times = list(range(0, 49))
    return MapBEInput(patient=patient, doses=doses,
                      observations=observations, pred_times=pred_times)


def test_bridge_returns_ok(bridge, example_input):
    """Le bridge retourne status='ok'."""
    result = bridge.run(example_input)
    assert result.status == "ok", f"status={result.status!r} message={result.message}"


def test_bridge_pk_individual(bridge, example_input):
    """pk_individual contient CL, V1, V2 > 0."""
    result = bridge.run(example_input)
    assert result.status == "ok", result.message
    pk = result.pk_individual
    assert pk is not None
    assert pk.CL > 0, f"CL={pk.CL}"
    assert pk.V1 > 0, f"V1={pk.V1}"
    assert pk.V2 > 0, f"V2={pk.V2}"


def test_bridge_pred_profile(bridge, example_input):
    """pred_profile contient des temps et concentrations."""
    result = bridge.run(example_input)
    assert result.status == "ok", result.message
    assert result.pred_profile is not None
    assert len(result.pred_profile.get("CP", [])) > 0
    assert len(result.pred_profile.get("times", [])) > 0
    # Cmax > 0
    assert max(result.pred_profile["CP"]) > 0


def test_bridge_pred_profile_apriori(bridge, example_input):
    """pred_profile_apriori est présent et non vide."""
    result = bridge.run(example_input)
    assert result.status == "ok", result.message
    assert result.pred_profile_apriori is not None
    assert len(result.pred_profile_apriori.get("CP", [])) > 0


def test_bridge_eta_map(bridge, example_input):
    """eta_map contient ETA1, ETA2, ETA3."""
    result = bridge.run(example_input)
    assert result.status == "ok", result.message
    assert "ETA1" in result.eta_map
    assert "ETA2" in result.eta_map
    assert "ETA3" in result.eta_map


def test_bridge_error_handling():
    """En cas d'échec R, une erreur explicite est retournée (pas un crash Python)."""
    bridge = MapBERBridge()
    # Input invalide : observations vides mais doses aussi vides → mapbayr va échouer
    pat = PatientCovariates()
    inp = MapBEInput(
        patient=pat,
        doses=[DoseEvent(time=0, amt=0, tinf_h=0.5)],  # dose=0 → invalid
        observations=[],
        pred_times=[0, 1],
    )
    result = bridge.run(inp)
    # Doit retourner status="ok" OU "error" — ne doit PAS lever une exception Python
    assert result.status in ("ok", "error")
    if result.status == "error":
        assert len(result.message) > 0
