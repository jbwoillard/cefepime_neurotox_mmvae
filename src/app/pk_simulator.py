"""
src/app/pk_simulator.py
Simulateur PK 2-compartiments (céfépime, An et al. JAC 2023).
Intégration Euler pour la démo — suffisant pour visualisation congrès.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# PK parameters computation from patient covariates (An et al. JAC 2023)
# ---------------------------------------------------------------------------

def compute_typical_pk(
    wt_kg: float,
    age_y: float,
    ht_cm: float,
    scr_umol_L: float,
    sex_female: float,
    crrt: float,
    clcr_lbw_in: float = -1.0,
) -> dict:
    """
    Calcule les paramètres PK typiques (ETAs = 0).
    Retourne: CL (L/h), V1 (L), V2 (L), Q (L/h), CLCR (mL/min)
    """
    # LBW Janmahasatian
    ht_m = ht_cm / 100.0
    bmi  = wt_kg / (ht_m ** 2) if ht_m > 0.1 else 0.0
    if sex_female > 0.5:
        lbw = (9270.0 * wt_kg) / (8780.0 + 244.0 * bmi)
    else:
        lbw = (9270.0 * wt_kg) / (6680.0 + 216.0 * bmi)
    lbw = max(lbw, 30.0)

    # CLCR Cockcroft-Gault sur LBW
    if clcr_lbw_in > 0:
        clcr = clcr_lbw_in
    else:
        coeff = 1.04 if sex_female > 0.5 else 1.23
        clcr = coeff * (140.0 - age_y) * lbw / scr_umol_L
        clcr = max(clcr, 0.0)

    # Modèle An et al.
    fcrrt   = 1.0 if crrt > 0.5 else 0.0
    ref_clcr = 54.0
    ref_wt   = 90.0

    cl_renal = 2.00 * (clcr / ref_clcr)
    cl_typ   = cl_renal * (1.0 - fcrrt) + 0.526 + 1.64 * fcrrt
    v1_typ   = 13.4 * (wt_kg / ref_wt)
    v2_typ   = 7.52
    q_typ    = 12.0

    return {
        "CL": float(cl_typ),
        "V1": float(v1_typ),
        "V2": float(v2_typ),
        "Q":  float(q_typ),
        "CLCR_mL_min": float(clcr),
        "LBW_kg": float(lbw),
    }


def apply_etas(pk: dict, eta1: float = 0.0, eta2: float = 0.0, eta3: float = 0.0) -> dict:
    """Applique les ETAs aux paramètres typiques."""
    return {
        "CL": pk["CL"] * np.exp(eta1),
        "V1": pk["V1"] * np.exp(eta2),
        "V2": pk["V2"] * np.exp(eta3),
        "Q":  pk["Q"],
        "CLCR_mL_min": pk["CLCR_mL_min"],
        "LBW_kg": pk.get("LBW_kg", pk["V1"]),
    }


# ---------------------------------------------------------------------------
# ODE 2-compartiment simulation
# ---------------------------------------------------------------------------

def simulate_2cpt(
    doses_mg: List[float],
    doses_time: List[float],
    doses_tinf_h: List[float],
    CL: float,
    V1: float,
    V2: float,
    Q: float,
    t_end: float = 48.0,
    dt: float = 0.05,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Simulation 2-compartiments avec perfusions multiples (Euler).

    Args:
        doses_mg:      liste des doses (mg)
        doses_time:    liste des débuts de perfusion (h)
        doses_tinf_h:  liste des durées de perfusion (h)
        CL, V1, V2, Q: paramètres PK individuels
        t_end:         fin de simulation (h)
        dt:            pas de temps (h)

    Returns:
        times (np.ndarray), cp_mg_L (np.ndarray)
    """
    k10 = CL / V1
    k12 = Q  / V1
    k21 = Q  / V2

    t_grid = np.arange(0.0, t_end + dt, dt)
    n = len(t_grid)

    c1 = 0.0   # concentration centrale (mg/L)
    c2 = 0.0   # concentration périphérique (mg/L)

    cp_arr = np.zeros(n)

    for i, t in enumerate(t_grid):
        # Calcul du taux de perfusion actuel (mg/h)
        rate = 0.0
        for amt, t0, tinf in zip(doses_mg, doses_time, doses_tinf_h):
            if tinf <= 0:
                tinf = 0.01   # éviter division par zéro
            if t0 <= t < t0 + tinf:
                rate += amt / tinf

        # Euler step
        dc1 = (rate / V1) - k10 * c1 - k12 * c1 + k21 * c2
        dc2 = k12 * c1 - k21 * c2

        c1 = max(c1 + dc1 * dt, 0.0)
        c2 = max(c2 + dc2 * dt, 0.0)
        cp_arr[i] = c1

    return t_grid, cp_arr


def simulate_regimen(
    dose_mg: float,
    ii_h: float,
    tinf_h: float,
    pk: dict,
    n_days: float = 3.0,
    dt: float = 0.05,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Simule un régime posologique complet sur n_days.
    Génère les doses au bon intervalle.
    """
    n_doses = int(np.floor((n_days * 24) / ii_h)) + 1

    # Perfusion continue 24h — dose unique renouvelée toutes les 24h
    if tinf_h >= 24.0:
        doses_mg   = [dose_mg * (24 / ii_h)] * int(n_days)
        doses_time = [float(i * 24) for i in range(int(n_days))]
        doses_tinf = [24.0] * int(n_days)
    else:
        doses_mg   = [dose_mg] * n_doses
        doses_time = [float(i * ii_h) for i in range(n_doses)]
        doses_tinf = [tinf_h] * n_doses

    t_end = n_days * 24.0
    return simulate_2cpt(
        doses_mg, doses_time, doses_tinf,
        pk["CL"], pk["V1"], pk["V2"], pk["Q"],
        t_end=t_end, dt=dt,
    )


def compute_pkpd_metrics(
    cp: np.ndarray,
    times: np.ndarray,
    mic: float,
    last_hours: float = 24.0,
) -> dict:
    """Calcule les métriques PK/PD sur la fenêtre 'last_hours'."""
    t_end   = times[-1]
    t_start = t_end - last_hours
    mask    = times >= t_start

    cp_window = cp[mask]
    t_window  = times[mask]
    dt_vals   = np.diff(t_window)

    if len(cp_window) < 2:
        return {
            "fT_gt_MIC_pct": 0.0,
            "fT_gt_4MIC_pct": 0.0,
            "Cmin": float(cp_window.min()) if len(cp_window) else 0.0,
            "Cmean": float(cp_window.mean()) if len(cp_window) else 0.0,
            "Cmax": float(cp_window.max()) if len(cp_window) else 0.0,
        }

    # Fraction of time > threshold (trapézoïde)
    window_dur = float(t_window[-1] - t_window[0])
    if window_dur <= 0:
        window_dur = last_hours

    def frac_above(threshold):
        above = cp_window[:-1] > threshold
        dt_sum = np.sum(dt_vals[above])
        return dt_sum / window_dur * 100.0

    return {
        "fT_gt_MIC_pct":  frac_above(mic),
        "fT_gt_4MIC_pct": frac_above(4.0 * mic),
        "Cmin":  float(cp_window.min()),
        "Cmean": float(cp_window.mean()),
        "Cmax":  float(cp_window.max()),
        "window_h": window_dur,
    }
