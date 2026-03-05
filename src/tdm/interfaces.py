"""
src/tdm/interfaces.py
Interfaces stables pour le module TDM/MAP-BE.
Les implémentations concrètes (R bridge, PyMC, CmdStanPy) partagent ce contrat.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Dict, List, Optional


@dataclass
class PatientCovariates:
    """Covariables démographiques / rénales d'un patient."""
    ID: int = 1
    AGE: float = 65.0       # ans
    WT: float = 90.0        # kg
    HT: float = 170.0       # cm
    SCR: float = 70.0       # µmol/L (créatinine sérique)
    SEX: float = 0.0        # 0 = Homme, 1 = Femme
    CRRT: float = 0.0       # 0/1
    CLCR_LBW_IN: float = -1.0  # mL/min ; -1 => calculé en interne


@dataclass
class DoseEvent:
    """Un événement de dosage."""
    time: float       # heures depuis t=0
    amt: float        # mg
    tinf_h: float     # durée de perfusion (heures)
    cmt: int = 1      # compartiment (1 = central)


@dataclass
class TDMObservation:
    """Une observation de concentration."""
    time: float   # heures
    DV: float     # mg/L (concentration mesurée)


@dataclass
class PKIndividual:
    """Paramètres PK individuels estimés."""
    CL: float   # L/h
    V1: float   # L
    V2: float   # L
    Q: float    # L/h


@dataclass
class MapBEResult:
    """Résultat complet d'une estimation MAP-BE."""
    status: str               # "ok" ou "error"
    message: str              # message d'erreur si status == "error"
    pk_individual: Optional[PKIndividual] = None
    eta_map: Dict[str, float] = field(default_factory=dict)
    pred_profile: Optional[Dict[str, List[float]]] = None          # {"times": [], "CP": []}
    pred_profile_apriori: Optional[Dict[str, List[float]]] = None
    diagnostics: Dict = field(default_factory=dict)

    @classmethod
    def error(cls, message: str) -> "MapBEResult":
        return cls(status="error", message=message)


@dataclass
class MapBEInput:
    """Input complet pour une estimation MAP-BE."""
    patient: PatientCovariates
    doses: List[DoseEvent]
    observations: List[TDMObservation]
    pred_times: Optional[List[float]] = None  # grille de prédiction (h)

    def to_dict(self) -> dict:
        """Sérialisation pour le bridge R (JSON)."""
        import dataclasses
        return {
            "patient": dataclasses.asdict(self.patient),
            "doses": [dataclasses.asdict(d) for d in self.doses],
            "observations": [dataclasses.asdict(o) for o in self.observations],
            "pred_times": self.pred_times if self.pred_times is not None
                          else list(range(0, 73)),
        }
