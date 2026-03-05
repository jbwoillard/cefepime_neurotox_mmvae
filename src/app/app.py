"""
src/app/app.py
Interface Streamlit congrès — Céfépime TDM / Recommandation Posologique
Prototype MMVAE-MoE + MAP-BE (An et al. JAC 2023)

Lancement:
    streamlit run src/app/app.py
    bash scripts/launch_streamlit.sh
"""
from __future__ import annotations

import json
import logging
import warnings
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import streamlit as st
import torch

APP_DIR    = Path(__file__).parent
PROJECT_ROOT = APP_DIR.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.app.pk_simulator import (
    compute_typical_pk, apply_etas, simulate_regimen, compute_pkpd_metrics
)
from src.models.mmvae import MMVAEMoE
from src.recommendation.engine import (
    CefepimeDosageRecommender, DosingRegimen,
    DOSE_GRID_MG, II_GRID_H, TINF_GRID_H,
)
from src.tdm.interfaces import MapBEInput, PatientCovariates, DoseEvent, TDMObservation
from src.tdm.mapbe_r_bridge import MapBERBridge

logger = logging.getLogger("app")

ARTIFACTS_DIR = PROJECT_ROOT / "data" / "artifacts"
MODELS_DIR    = PROJECT_ROOT / "data" / "models"
OUTPUTS_DIR   = PROJECT_ROOT / "outputs"

# ---------------------------------------------------------------------------
# Presets patients de démonstration
# ---------------------------------------------------------------------------
PRESETS = {
    "Normal (65 ans, CLCR 70)": dict(
        age=65, wt=80.0, ht=170, sex="Homme",
        scr=90.0, crrt="Non", clcr=-1.0,
        dose=2000, ii=8, tinf=0.5, mic=4.0,
    ),
    "Insuffisance rénale sévère (CLCR ~15)": dict(
        age=72, wt=68.0, ht=165, sex="Femme",
        scr=380.0, crrt="Non", clcr=-1.0,
        dose=1000, ii=12, tinf=1.0, mic=4.0,
    ),
    "CRRT (dialyse continue)": dict(
        age=58, wt=90.0, ht=175, sex="Homme",
        scr=500.0, crrt="Oui", clcr=-1.0,
        dose=2000, ii=12, tinf=3.0, mic=8.0,
    ),
    "Obèse + fonction rénale préservée": dict(
        age=45, wt=130.0, ht=175, sex="Homme",
        scr=75.0, crrt="Non", clcr=-1.0,
        dose=2000, ii=8, tinf=0.5, mic=4.0,
    ),
}

# ---------------------------------------------------------------------------
# Chargement (mis en cache par Streamlit)
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Chargement du modèle MMVAE-MoE...")
def load_model():
    ckpt_path = MODELS_DIR / "mmvae_best.pt"
    if not ckpt_path.exists():
        st.warning("⚠️ Checkpoint absent — modèle non entraîné. Lancer train_mmvae.py.")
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
    model.eval()
    return model


@st.cache_resource(show_spinner="Chargement des artefacts...")
def load_artifacts():
    arts = {}
    for name in ["renal_scaler", "demo_scaler", "dosing_scaler",
                 "mic_scaler", "infusion_encoder", "umap_reducer", "seq_scaler"]:
        p = ARTIFACTS_DIR / f"{name}.joblib"
        arts[name] = joblib.load(p) if p.exists() else None
    return arts


@st.cache_resource(show_spinner=False)
def load_latent_data():
    npz = OUTPUTS_DIR / "latent_umap_data.npz"
    if not npz.exists():
        return None
    d = np.load(npz)
    return {k: d[k] for k in d.files}


@st.cache_resource(show_spinner=False)
def get_bridge():
    try:
        return MapBERBridge()
    except FileNotFoundError:
        return None


#@st.cache_data(show_spinner=False)
def load_eval_metrics():
    p = OUTPUTS_DIR / "eval_metrics.json"
    if p.exists():
        return json.loads(p.read_text())
    return {}


# ---------------------------------------------------------------------------
# Helper: scaling
# ---------------------------------------------------------------------------
def scale_safe(scaler, arr: np.ndarray) -> np.ndarray:
    if scaler is None:
        return arr
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            return scaler.transform(arr)
        except Exception:
            return arr


# ---------------------------------------------------------------------------
# Helper: calcul CLCR et features patient
# ---------------------------------------------------------------------------
def compute_patient_features(age, wt, ht, sex, scr, crrt, clcr_input, mic, arts):
    sex_val  = 1.0 if sex == "Femme" else 0.0
    crrt_val = 1.0 if crrt == "Oui"  else 0.0

    # CLCR
    if clcr_input > 0:
        clcr_lbw = clcr_input
        clcr_tbw = clcr_lbw * 1.1
    else:
        ht_m = ht / 100.0
        bmi  = wt / (ht_m ** 2) if ht_m > 0.1 else 0.0
        if sex == "Femme":
            lbw = (9270.0 * wt) / (8780.0 + 244.0 * bmi)
        else:
            lbw = (9270.0 * wt) / (6680.0 + 216.0 * bmi)
        lbw = max(lbw, 30.0)
        coeff   = 1.04 if sex == "Femme" else 1.23
        clcr_lbw = coeff * (140.0 - age) * lbw / scr
        clcr_lbw = max(clcr_lbw, 0.0)
        clcr_tbw = coeff * (140.0 - age) * wt / scr
        clcr_tbw = max(clcr_tbw, 0.0)

    renal_raw = np.array([[clcr_tbw, clcr_lbw]], dtype=np.float32)
    demo_raw  = np.array([[wt, float(age), sex_val]], dtype=np.float32)
    crrt_raw  = np.array([[crrt_val]], dtype=np.float32)
    mic_raw   = np.array([[mic]], dtype=np.float32)

    return {
        "renal":      scale_safe(arts.get("renal_scaler"), renal_raw),
        "demo":       scale_safe(arts.get("demo_scaler"),  demo_raw),
        "crrt":       crrt_raw,
        "mic":        scale_safe(arts.get("mic_scaler"),   mic_raw),
        "clcr_lbw":   clcr_lbw,
        "clcr_tbw":   clcr_tbw,
    }


# ---------------------------------------------------------------------------
# Plotly: courbe PK/PD
# ---------------------------------------------------------------------------
def make_pk_figure(
    times_cur, cp_cur,
    times_rec=None, cp_rec=None,
    mic=4.0,
    obs_times=None, obs_dv=None,
    t_apriori=None, cp_apriori=None,
    title="Profil PK Céfépime",
    n_days=3.0,
) -> go.Figure:
    fig = go.Figure()

    # Courbe actuelle
    fig.add_trace(go.Scatter(
        x=times_cur, y=cp_cur,
        mode="lines", name="Schéma actuel",
        line=dict(color="#3498db", width=2.5),
    ))

    # Courbe recommandée
    if times_rec is not None and cp_rec is not None:
        fig.add_trace(go.Scatter(
            x=times_rec, y=cp_rec,
            mode="lines", name="Schéma recommandé",
            line=dict(color="#2ecc71", width=2.5, dash="dash"),
        ))

    # A priori populationnelle
    if t_apriori is not None and cp_apriori is not None:
        fig.add_trace(go.Scatter(
            x=t_apriori, y=cp_apriori,
            mode="lines", name="A priori populationnelle",
            line=dict(color="#95a5a6", width=1.5, dash="dot"),
            opacity=0.6,
        ))

    # TDM observées
    if obs_times is not None and obs_dv is not None and len(obs_times) > 0:
        fig.add_trace(go.Scatter(
            x=obs_times, y=obs_dv,
            mode="markers", name="TDM observées",
            marker=dict(color="#e74c3c", size=10, symbol="circle",
                        line=dict(width=2, color="darkred")),
        ))

    # MIC threshold
    t_max = float(max(
        max(times_cur) if len(times_cur) else 0,
        max(times_rec) if times_rec is not None and len(times_rec) else 0
    ))
    fig.add_hline(y=mic, line_dash="dot", line_color="#e67e22", line_width=1.5,
                  annotation_text=f"MIC = {mic} mg/L", annotation_position="right")
    fig.add_hline(y=4 * mic, line_dash="dot", line_color="#e74c3c", line_width=1.5,
                  annotation_text=f"4×MIC = {4*mic:.1f} mg/L", annotation_position="right")

    # Fenêtre dernières 24h
    if t_max > 24:
        fig.add_vrect(
            x0=t_max - 24, x1=t_max,
            fillcolor="lightyellow", opacity=0.3,
            layer="below", line_width=0,
            annotation_text="Dernières 24h", annotation_position="top left",
        )

    fig.update_layout(
        title=dict(text=title, font=dict(size=16)),
        xaxis_title="Temps (h)",
        yaxis_title="Concentration (mg/L)",
        legend=dict(orientation="h", y=-0.2),
        height=420,
        margin=dict(l=60, r=80, t=50, b=80),
        hovermode="x unified",
        plot_bgcolor="#f8f9fa",
    )
    fig.update_xaxes(gridcolor="#e9ecef")
    fig.update_yaxes(gridcolor="#e9ecef", rangemode="tozero")
    return fig


# ---------------------------------------------------------------------------
# Plotly: comparaison barres
# ---------------------------------------------------------------------------
def make_comparison_figure(cur_scores, rec_scores) -> go.Figure:
    labels   = ["Efficacité<br>(100%fT>4MIC)", "%fT>4MIC", "Prob Neurotox"]
    cur_vals = [
        cur_scores.get("efficacy", 0),
        cur_scores.get("pkpd",     0),
        cur_scores.get("neurotox", 0),
    ]
    rec_vals = [
        rec_scores.get("efficacy", 0),
        rec_scores.get("pkpd",     0),
        rec_scores.get("neurotox", 0),
    ]
    colors_cur = ["#3498db", "#3498db", "#e74c3c"]
    colors_rec = ["#2ecc71", "#2ecc71", "#c0392b"]

    fig = go.Figure(data=[
        go.Bar(
            name="Schéma actuel",
            x=labels, y=cur_vals,
            marker_color=["#5dade2", "#5dade2", "#ec7063"],
            text=[f"{v:.1%}" for v in cur_vals],
            textposition="outside",
        ),
        go.Bar(
            name="Schéma recommandé",
            x=labels, y=rec_vals,
            marker_color=["#27ae60", "#27ae60", "#c0392b"],
            text=[f"{v:.1%}" for v in rec_vals],
            textposition="outside",
        ),
    ])
    fig.update_layout(
        barmode="group",
        title="Comparaison schéma actuel vs recommandé",
        yaxis=dict(range=[0, 1.15], title="Score (0–1)", tickformat=".0%"),
        legend=dict(orientation="h", y=-0.2),
        height=380,
        margin=dict(l=50, r=50, t=50, b=80),
        plot_bgcolor="#f8f9fa",
    )
    fig.update_xaxes(gridcolor="#e9ecef")
    fig.update_yaxes(gridcolor="#e9ecef")
    return fig


# ---------------------------------------------------------------------------
# Plotly: espace latent
# ---------------------------------------------------------------------------
def make_latent_figure(latent_data, patient_xy=None, color_by="efficacy") -> go.Figure:
    if latent_data is None:
        fig = go.Figure()
        fig.update_layout(title="Espace latent (données non disponibles)")
        return fig

    xy  = latent_data["xy"]
    col = latent_data[color_by]

    colorscale = "RdYlGn" if color_by == "efficacy" else "RdYlGn_r"
    colorbar_title = "Efficacité" if color_by == "efficacy" else "Neurotox"

    fig = go.Figure(data=go.Scatter(
        x=xy[:, 0], y=xy[:, 1],
        mode="markers",
        marker=dict(
            color=col,
            colorscale=colorscale,
            size=6,
            opacity=0.7,
            colorbar=dict(title=colorbar_title, thickness=12),
            showscale=True,
        ),
        text=[f"Efficacy: {e:.2f}<br>Neurotox: {n:.2f}"
              for e, n in zip(latent_data["efficacy"], latent_data["neurotox"])],
        hovertemplate="%{text}<extra></extra>",
        name="Patients d'entraînement",
    ))

    # Point patient courant
    if patient_xy is not None:
        fig.add_trace(go.Scatter(
            x=[patient_xy[0]], y=[patient_xy[1]],
            mode="markers",
            marker=dict(color="white", size=14, symbol="star",
                        line=dict(color="black", width=2)),
            name="Patient courant",
            hovertemplate="Patient courant<extra></extra>",
        ))

    fig.update_layout(
        title=dict(text=f"Espace latent MMVAE-MoE — coloré par {colorbar_title}",
                   font=dict(size=15)),
        xaxis_title="UMAP Dim 1",
        yaxis_title="UMAP Dim 2",
        height=480,
        margin=dict(l=60, r=60, t=60, b=60),
        plot_bgcolor="#f8f9fa",
        legend=dict(orientation="h", y=-0.15),
    )
    fig.update_xaxes(gridcolor="#e9ecef")
    fig.update_yaxes(gridcolor="#e9ecef")
    return fig


# ---------------------------------------------------------------------------
# Sidebar — params patient
# ---------------------------------------------------------------------------
def apply_preset():
    """Callback exécuté quand on sélectionne un preset dans la liste."""
    p_name = st.session_state.get("preset_select")
    if p_name and p_name != "— choisir —":
        # On injecte de force les valeurs du preset dans la mémoire des widgets
        p = PRESETS[p_name]
        st.session_state["age"]  = p["age"]
        st.session_state["wt"]   = p["wt"]
        st.session_state["ht"]   = p["ht"]
        st.session_state["sex"]  = p["sex"]
        st.session_state["scr"]  = p["scr"]
        st.session_state["crrt"] = p["crrt"]
        st.session_state["clcr"] = p["clcr"]
        st.session_state["dose"] = p["dose"]
        st.session_state["ii"]   = p["ii"]
        st.session_state["tinf"] = p["tinf"]
        st.session_state["mic"]  = p["mic"]

def render_sidebar():
    # 1. Initialisation de la mémoire (pour le premier chargement de la page)
    defaults = dict(
        age=65, wt=80.0, ht=170, sex="Homme", scr=90.0, crrt="Non", clcr=-1.0,
        dose=2000, ii=8, tinf=0.5, mic=4.0, mode="A priori"
    )
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

    # 2. Rendu de la barre latérale
    with st.sidebar:
        st.image("https://img.icons8.com/ios/50/pill.png", width=40)
        st.title("Céfépime TDM")
        st.caption("Prototype MMVAE-MoE + MAP-BE")
        st.divider()

        # --- Presets ---
        with st.expander("⚡ Presets de démonstration", expanded=False):
            st.selectbox(
                "Charger un preset",
                ["— choisir —"] + list(PRESETS.keys()),
                key="preset_select",
                on_change=apply_preset  # <-- C'est ça qui déclenche la mise à jour !
            )
            if st.session_state.get("preset_select", "— choisir —") != "— choisir —":
                st.success(f"Preset chargé: {st.session_state['preset_select']}")

        st.subheader("👤 Patient")
        # Attention: plus besoin de mettre la valeur par défaut ou l'index ici,
        # la "key" synchronise automatiquement le widget avec le session_state.
        age  = st.number_input("Âge (ans)", 18, 100, key="age")
        wt   = st.number_input("Poids (kg)", 30.0, 200.0, key="wt")
        ht   = st.number_input("Taille (cm)", 100, 220, key="ht")
        sex  = st.selectbox("Sexe", ["Homme", "Femme"], key="sex")
        scr  = st.number_input("Créatinine (µmol/L)", 20.0, 1000.0, step=10.0, key="scr")
        crrt = st.selectbox("CRRT", ["Non", "Oui"], key="crrt")
        clcr = st.number_input("CLCR LBW (mL/min, -1=auto)", -1.0, 200.0, key="clcr",
                                help="Laisser -1 pour calcul automatique Cockcroft-Gault")

        st.divider()
        st.subheader("💉 Schéma actuel")
        dose_cur = st.selectbox("Dose/admin (mg)",[250,500,750,1000,1500,2000,2500,3000,3500,4000,4500,5000,5500,6000], key="dose")
        ii_cur   = st.selectbox("Intervalle (h)",[6, 8, 12, 24, 36, 48], key="ii")
        tinf_cur = st.selectbox("Durée perf (h)",[0.5, 1.0, 3.0, 24.0], key="tinf")

        st.divider()
        st.subheader("🦠 CMI/MIC")
        mic = st.number_input("MIC (mg/L)", 0.5, 64.0, step=0.5, key="mic", help="CMI de la bactérie ciblée")

        st.divider()
        st.subheader("🔬 Mode d'estimation")
        mode = st.radio("Mode", ["A priori", "A posteriori (TDM)"], key="mode")

        # TDM input (mode a posteriori)
        mapbe_inputs = None
        if mode == "A posteriori (TDM)":
            st.subheader("📊 Données TDM")
            n_obs = st.number_input("Nombre de prélèvements", 1, 10, 3, key="n_obs")
            obs_t, obs_dv = [],[]
            cols = st.columns(2)
            cols[0].markdown("**Temps (h)**")
            cols[1].markdown("**Conc (mg/L)**")
            for i in range(int(n_obs)):
                c1, c2 = st.columns(2)
                t_def  = float(4 + i * 8)
                dv_def = 30.0
                t  = c1.number_input(f"t{i+1}", 0.0, 300.0, t_def,  key=f"obs_t_{i}")
                dv = c2.number_input(f"C{i+1}", 0.0, 500.0, dv_def, key=f"obs_dv_{i}")
                obs_t.append(t); obs_dv.append(dv)

            n_doses_hist = st.number_input("Doses administrées (historique)", 1, 30, 3, key="n_doses_hist")
            mapbe_inputs = {"obs_t": obs_t, "obs_dv": obs_dv, "n_doses": int(n_doses_hist)}

        st.divider()
        run_btn = st.button("🔍 Analyser / Recommander", type="primary", use_container_width=True, key="run_btn")

    return {
        "age": age, "wt": wt, "ht": ht, "sex": sex, "scr": scr,
        "crrt": crrt, "clcr": clcr,
        "dose": dose_cur, "ii": ii_cur, "tinf": tinf_cur,
        "mic": mic, "mode": mode,
        "mapbe_inputs": mapbe_inputs,
        "run": run_btn,
    }
# ---------------------------------------------------------------------------
# Main app
# ---------------------------------------------------------------------------
def main():
    st.set_page_config(
        page_title="Céfépime — Recommandation Posologique",
        page_icon="💊",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    # ---- Header ----
    st.title("💊 Céfépime — Recommandation Posologique Assistée par IA")
    st.markdown(
        "**Prototype de recherche** | MMVAE-MoE + TDM/MAP-BE | "
        "An et al. JAC 2023 | Données simulées (mrgsolve)"
    )
    st.warning(
        "⚠️ **Prototype de recherche — NON VALIDÉ CLINIQUEMENT.** "
        "Usage réservé à la démonstration scientifique. "
        "Ne pas utiliser pour des décisions thérapeutiques réelles.",
        icon="⚠️",
    )

    # ---- Chargement modèle ----
    model    = load_model()
    arts     = load_artifacts()
    latent_d = load_latent_data()
    bridge   = get_bridge()
    metrics  = load_eval_metrics()

    # ---- Sidebar ----
    params = render_sidebar()

    # ---- Session state results ----
    if "result" not in st.session_state:
        st.session_state["result"] = None
    if "mapbe_result" not in st.session_state:
        st.session_state["mapbe_result"] = None

    # ---- Run Analysis ----
    if params["run"]:
        with st.spinner("Analyse en cours..."):
            _run_analysis(params, model, arts, bridge)

    result     = st.session_state.get("result")
    mapbe_res  = st.session_state.get("mapbe_result")

    if result is None:
        # Page d'accueil avant analyse
        _render_welcome(metrics, latent_d, arts)
        return

    # ---- Tabs principaux ----
    tab_patient, tab_pk, tab_efficacy, tab_reco, tab_latent, tab_details = st.tabs([
        "👤 Résumé patient",
        "📈 Courbes PK/PD",
        "🎯 Efficacité / Toxicité",
        "💊 Recommandation",
        "🗺️ Espace latent",
        "🔧 Détails / Logs",
    ])

    with tab_patient:
        _render_patient_tab(params, result)

    with tab_pk:
        _render_pk_tab(params, result, mapbe_res)

    with tab_efficacy:
        _render_efficacy_tab(result)

    with tab_reco:
        _render_recommendation_tab(result)

    with tab_latent:
        _render_latent_tab(latent_d, result)

    with tab_details:
        _render_details_tab(params, result, mapbe_res, metrics)


# ---------------------------------------------------------------------------
# Analysis pipeline
# ---------------------------------------------------------------------------
def _run_analysis(params, model, arts, bridge):
    age  = params["age"]
    wt   = params["wt"]
    ht   = params["ht"]
    sex  = params["sex"]
    scr  = params["scr"]
    crrt = params["crrt"]
    clcr = params["clcr"]
    mic  = params["mic"]
    mode = params["mode"]
    dose = params["dose"]
    ii   = params["ii"]
    tinf = params["tinf"]

    # -- MAP-BE si mode a posteriori --
    mapbe_res = None
    if mode == "A posteriori (TDM)" and bridge is not None:
        tdm = params["mapbe_inputs"]
        try:
            pat_cov = PatientCovariates(
                ID=1, AGE=float(age), WT=float(wt), HT=float(ht),
                SCR=float(scr), SEX=1.0 if sex == "Femme" else 0.0,
                CRRT=1.0 if crrt == "Oui" else 0.0,
                CLCR_LBW_IN=float(clcr),
            )
            n_d = tdm["n_doses"]
            doses_ev =[DoseEvent(time=float(i * ii), amt=float(dose), tinf_h=float(tinf))
                        for i in range(n_d)]
            obs_ev =[TDMObservation(time=t, DV=dv)
                      for t, dv in zip(tdm["obs_t"], tdm["obs_dv"])]
            
            # --- CORRECTION : Fenêtre dynamique ---
            max_t_history = 0.0
            if doses_ev:
                max_t_history = max(max_t_history, max(d.time for d in doses_ev))
            if obs_ev:
                max_t_history = max(max_t_history, max(o.time for o in obs_ev))
                
            # On prédit depuis t=0 jusqu'à 24h après le dernier événement
            pred_times = list(np.arange(0, max_t_history + 24.5, 0.5))
            
            inp = MapBEInput(patient=pat_cov, doses=doses_ev, observations=obs_ev,
                             pred_times=pred_times)
            mapbe_res = bridge.run(inp)
            if mapbe_res.status == "ok":
                st.session_state["mapbe_result"] = mapbe_res
        except Exception as e:
            st.error(f"Erreur MAP-BE: {e}")

    elif mode == "A posteriori (TDM)" and bridge is None:
        st.warning("Bridge R non disponible — basculement en mode a priori.")

    # -- Features patient --
    patient_feats = compute_patient_features(
        age, wt, ht, sex, scr, crrt, clcr, mic, arts
    )

    # -- Recommandation MMVAE-MoE --
    recommender = CefepimeDosageRecommender(
        model=model,
        dosing_scaler=arts.get("dosing_scaler"),
        infusion_encoder=arts.get("infusion_encoder"),
        device=torch.device("cpu"),
    )
    current_reg = DosingRegimen(
        dose_per_admin_mg=float(dose),
        ii_h=float(ii),
        tinf_h=float(tinf),
    )
    reco_result = recommender.recommend(
        patient_features={k: v for k, v in patient_feats.items()
                          if k not in ("clcr_lbw", "clcr_tbw")},
        current_regimen=current_reg,
        mode="a_priori" if mode == "A priori" else "a_posteriori",
    )

    # -- PK params (a priori ou a posteriori) --
    sex_f = 1.0 if sex == "Femme" else 0.0
    crrt_v = 1.0 if crrt == "Oui" else 0.0
    pk_typ = compute_typical_pk(wt, age, ht, scr, sex_f, crrt_v, clcr)

    if mapbe_res is not None and mapbe_res.status == "ok":
        pk_ind = {
            "CL": mapbe_res.pk_individual.CL,
            "V1": mapbe_res.pk_individual.V1,
            "V2": mapbe_res.pk_individual.V2,
            "Q":  mapbe_res.pk_individual.Q,
            "CLCR_mL_min": pk_typ["CLCR_mL_min"],
            "LBW_kg": pk_typ.get("LBW_kg", wt),
        }
    else:
        pk_ind = pk_typ

    # -- Simulation PK courante --
    n_sim_days = max(3.0, (max_t_history + 48.0) / 24.0) if 'max_t_history' in locals() else 3.0
    t_cur, cp_cur = simulate_regimen(dose, ii, tinf, pk_ind, n_days=n_sim_days)

    # -- Simulation PK recommandée --
    rec_reg = reco_result.recommended_regimen
    t_rec, cp_rec = simulate_regimen(
        rec_reg.dose_per_admin_mg,
        rec_reg.ii_h, rec_reg.tinf_h,
        pk_ind, n_days=n_sim_days
    )

    # -- Métriques PK/PD --
    pkpd_cur = compute_pkpd_metrics(cp_cur, t_cur, mic, last_hours=24.0)
    pkpd_rec = compute_pkpd_metrics(cp_rec, t_rec, mic, last_hours=24.0)

    # -- Score courant --
    eff_cur, ntx_cur, pf_cur = recommender._predict_for_regimen(
        {k: v for k, v in patient_feats.items() if k not in ("clcr_lbw", "clcr_tbw")},
        current_reg,
    )
    
    # -- Projection UMAP patient courant --
    umap_reducer = arts.get("umap_reducer")
    patient_xy = None
    if umap_reducer is not None:
        try:
            dosing_vec = current_reg.to_feature_vector(
                arts.get("dosing_scaler"), arts.get("infusion_encoder")
            )
            feats_for_model = {k: v for k, v in patient_feats.items() if k not in ("clcr_lbw", "clcr_tbw")}
            
            # --- NOUVEAUTÉ : On nourrit l'expert Séquentiel (GRU) ---
            # On prend la courbe bleue simulée (cp_cur) et on calcule la fraction libre (x 0.8)
            seq_scaler = arts.get("seq_scaler")
            if seq_scaler is not None and cp_cur is not None and len(cp_cur) > 0:
                # Création du tableau [CP_totale, Cfree]
                seq_raw = np.column_stack([cp_cur, cp_cur * 0.8]).astype(np.float32)
                seq_scaled = scale_safe(seq_scaler, seq_raw)
                # Ajout de la dimension Batch (1, Temps, 2) pour le modèle
                feats_for_model["pk_seq"] = np.expand_dims(seq_scaled, axis=0)

            # L'IA a maintenant ses 5 experts pour calculer la position !
            mod_data, mod_mask = recommender._build_batch(feats_for_model, dosing_vec)
            
            with torch.no_grad():
                out = model(mod_data, mod_mask, seq_len=None)
                mu  = out["mu_moe"].cpu().numpy()
                
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                patient_xy = umap_reducer.transform(mu)[0]
        except Exception as e:
            logger.debug(f"UMAP transform failed: {e}")

    st.session_state["result"] = {
        "reco_result":  reco_result,
        "pk_ind":       pk_ind,
        "pk_typ":       pk_typ,
        "t_cur": t_cur, "cp_cur": cp_cur,
        "t_rec": t_rec, "cp_rec": cp_rec,
        "pkpd_cur": pkpd_cur,
        "pkpd_rec": pkpd_rec,
        "eff_cur": eff_cur, "ntx_cur": ntx_cur, "pf_cur": pf_cur,
        "patient_xy": patient_xy,
        "mapbe_res": mapbe_res,
    }


# ---------------------------------------------------------------------------
# Tab renderers
# ---------------------------------------------------------------------------
def _render_welcome(metrics, latent_d, arts):
    st.markdown("## ← Saisir les données patient et cliquer sur **Analyser / Recommander**")

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Patients entraînement", "700")
    col2.metric("Epochs", str(metrics.get("n_epochs", "—")))
    col3.metric(
        "AUC-ROC efficacité",
        f"{metrics.get('auc_roc_efficacy', 0):.3f}" if metrics else "—",
    )
    col4.metric("Val Loss (best)", f"{metrics.get('best_val_loss', 0):.4f}" if metrics else "—")

    st.divider()
    if latent_d is not None:
        st.subheader("Espace latent (700 patients d'entraînement)")
        col_btn1, col_btn2 = st.columns([1, 1])
        color_by = col_btn1.radio("Colorer par", ["efficacy", "neurotox"],
                                  horizontal=True, key="welcome_color")
        fig = make_latent_figure(latent_d, color_by=color_by)
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("""
    ---
    ### Comment utiliser cette démo ?
    1. **Saisir les données patient** dans la barre latérale gauche
    2. Ou **charger un preset** (Normal, IR, CRRT)
    3. **Sélectionner le mode** : A priori (covariables seules) ou A posteriori (+ TDM)
    4. Cliquer sur **Analyser / Recommander**
    5. Explorer les onglets : Courbes PK/PD, Efficacité, Recommandation, Espace latent
    """)


def _render_patient_tab(params, result):
    pk_ind = result["pk_ind"]
    pk_typ = result["pk_typ"]
    pkpd_cur = result["pkpd_cur"]

    st.subheader("Résumé patient")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Âge", f"{params['age']} ans")
    c2.metric("Poids", f"{params['wt']} kg")
    c3.metric("Taille", f"{params['ht']} cm")
    c4.metric("Sexe", params["sex"])

    c5, c6, c7, c8 = st.columns(4)
    c5.metric("Créatinine", f"{params['scr']:.0f} µmol/L")
    c6.metric("CRRT", params["crrt"])
    c7.metric("CLCR (LBW)", f"{pk_ind.get('CLCR_mL_min', 0):.1f} mL/min")
    c8.metric("MIC", f"{params['mic']} mg/L")

    st.divider()
    st.subheader("Paramètres PK individuels estimés")

    co1, co2, co3, co4 = st.columns(4)
    delta_cl = f"Δ={pk_ind['CL'] - pk_typ['CL']:+.2f}" if pk_ind != pk_typ else None
    co1.metric("CL (L/h)",  f"{pk_ind['CL']:.2f}", delta=delta_cl)
    co2.metric("V1 (L)",    f"{pk_ind['V1']:.2f}")
    co3.metric("V2 (L)",    f"{pk_ind['V2']:.2f}")
    co4.metric("Q (L/h)",   f"{pk_ind['Q']:.2f}")

    st.divider()
    st.subheader("Schéma actuel + métriques PK/PD")
    ca, cb, cc = st.columns(3)
    ca.metric(f"Dose journalière",
              f"{(24/params['ii'])*params['dose']:.0f} mg/j",
              help=f"{params['dose']}mg q{params['ii']}h, perf {params['tinf']}h")
    cb.metric("%fT > MIC",   f"{pkpd_cur.get('fT_gt_MIC_pct', 0):.1f}%",
              help="Fraction du temps > MIC, dernières 24h (simulé)")
    cc.metric("%fT > 4×MIC", f"{pkpd_cur.get('fT_gt_4MIC_pct', 0):.1f}%",
              help="Fraction du temps > 4×MIC, dernières 24h (simulé)")

    cd, ce, cf = st.columns(3)
    cd.metric("Cmin (dernières 24h)", f"{pkpd_cur.get('Cmin', 0):.2f} mg/L")
    ce.metric("Cmoy (dernières 24h)", f"{pkpd_cur.get('Cmean', 0):.2f} mg/L")
    cf.metric("Cmax (dernières 24h)", f"{pkpd_cur.get('Cmax', 0):.2f} mg/L")


def _render_pk_tab(params, result, mapbe_res):
    st.subheader("Profils concentration-temps — PK céfépime")

    col_opt1, col_opt2 = st.columns([1, 1])
    show_rec = col_opt1.checkbox("Afficher schéma recommandé", value=True)
    show_apriori = col_opt2.checkbox("Afficher profil a priori populationnel",
                                     value=(mapbe_res is not None))

    t_cur = result["t_cur"]
    cp_cur = result["cp_cur"]
    t_rec  = result["t_rec"] if show_rec else None
    cp_rec = result["cp_rec"] if show_rec else None

    # A priori populationnel (ETAs=0)
    t_ap = cp_ap = None
    if show_apriori:
        pk_typ = result["pk_typ"]
        t_ap, cp_ap = simulate_regimen(
            params["dose"], params["ii"], params["tinf"], pk_typ, n_days=3.0
        )

    # TDM observations si MAP-BE
    obs_t = obs_dv = None
    if mapbe_res is not None and mapbe_res.status == "ok":
        if mapbe_res.pred_profile:
            t_cur = np.array(mapbe_res.pred_profile["times"])
            cp_cur = np.array(mapbe_res.pred_profile["CP"])
        if mapbe_res.pred_profile_apriori:
            t_ap  = np.array(mapbe_res.pred_profile_apriori["times"])
            cp_ap = np.array(mapbe_res.pred_profile_apriori["CP"])
        tdm_in = params.get("mapbe_inputs")
        if tdm_in:
            obs_t  = tdm_in["obs_t"]
            obs_dv = tdm_in["obs_dv"]

    fig = make_pk_figure(
        t_cur, cp_cur,
        times_rec=t_rec, cp_rec=cp_rec,
        mic=params["mic"],
        obs_times=obs_t, obs_dv=obs_dv,
        t_apriori=t_ap, cp_apriori=cp_ap,
        title=f"Profil PK céfépime — {params['mode']}",
        n_days=3.0,
    )
    st.plotly_chart(fig, use_container_width=True)

    # PK/PD metrics side by side
    st.divider()
    col_cur, col_rec = st.columns(2)
    with col_cur:
        st.markdown("**📊 Schéma actuel (dernières 24h simulées)**")
        m = result["pkpd_cur"]
        st.metric("%fT > MIC",   f"{m.get('fT_gt_MIC_pct', 0):.1f}%")
        st.metric("%fT > 4×MIC", f"{m.get('fT_gt_4MIC_pct', 0):.1f}%")
        st.metric("Cmin",  f"{m.get('Cmin', 0):.2f} mg/L")
        st.metric("Cmean", f"{m.get('Cmean', 0):.2f} mg/L")
    with col_rec:
        st.markdown("**📊 Schéma recommandé (dernières 24h simulées)**")
        m = result["pkpd_rec"]
        st.metric("%fT > MIC",   f"{m.get('fT_gt_MIC_pct', 0):.1f}%")
        st.metric("%fT > 4×MIC", f"{m.get('fT_gt_4MIC_pct', 0):.1f}%")
        st.metric("Cmin",  f"{m.get('Cmin', 0):.2f} mg/L")
        st.metric("Cmean", f"{m.get('Cmean', 0):.2f} mg/L")


def _render_efficacy_tab(result):
    reco = result["reco_result"]
    eff_cur  = result["eff_cur"]
    ntx_cur  = result["ntx_cur"]
    pf_cur   = result["pf_cur"]

    st.subheader("Scores d'efficacité et toxicité prédits (MMVAE-MoE)")

    # KPI principale rangée
    k1, k2, k3, k4 = st.columns(4)
    k1.metric(
        "Efficacité (100%fT>4MIC)",
        f"{reco.efficacy_pred:.1%}",
        delta=f"{reco.efficacy_pred - eff_cur:+.1%}",
        delta_color="normal",
        help="Prédiction MMVAE-MoE — schéma recommandé",
    )
    k2.metric(
        "%fT>4MIC continu",
        f"{reco.pkpd_pred:.1%}",
        delta=f"{reco.pkpd_pred - pf_cur:+.1%}",
        delta_color="normal",
    )
    k3.metric(
        "Prob. neurotoxicité",
        f"{reco.neurotox_pred:.1%}",
        delta=f"{reco.neurotox_pred - ntx_cur:+.1%}",
        delta_color="inverse",
        help="↑ rouge = plus risqué, ↓ vert = moins risqué",
    )
    k4.metric(
        "Score multi-objectif",
        f"{reco.score_recommended:.3f}",
        delta=f"{reco.score_recommended - reco.score_current:+.3f}",
        delta_color="normal",
    )

    st.divider()

    # Graphe comparaison
    cur_s  = {"efficacy": eff_cur, "pkpd": pf_cur, "neurotox": ntx_cur}
    rec_s  = {"efficacy": reco.efficacy_pred, "pkpd": reco.pkpd_pred,
               "neurotox": reco.neurotox_pred}
    fig = make_comparison_figure(cur_s, rec_s)
    st.plotly_chart(fig, use_container_width=True)

    st.info(
        "ℹ️ **Interprétation** : Les scores sont des prédictions du modèle MMVAE-MoE "
        "(entraîné sur données simulées). Ils ne constituent pas un avis clinique. "
        "AUC-ROC du modèle sur le jeu test : voir onglet Détails."
    )


def _render_recommendation_tab(result):
    reco = result["reco_result"]
    rec  = reco.recommended_regimen
    cur  = reco.current_regimen

    st.subheader("Recommandation posologique MMVAE-MoE")

    col_cur, col_arr, col_rec = st.columns([2, 0.5, 2])

    with col_cur:
        st.markdown("### 🔵 Schéma actuel")
        st.markdown(f"**Dose :** {cur.dose_per_admin_mg:.0f} mg")
        st.markdown(f"**Intervalle :** toutes les {cur.ii_h:.0f}h")
        st.markdown(f"**Perfusion :** {cur.tinf_h:.1f}h ({cur.infusion_type})")
        st.markdown(f"**Dose journalière :** {cur.dose_daily_mg:.0f} mg/j")
        st.metric("Score", f"{reco.score_current:.3f}")

    col_arr.markdown("## →", unsafe_allow_html=True)

    with col_rec:
        st.markdown("### ✅ Schéma recommandé")
        st.markdown(f"**Dose :** {rec.dose_per_admin_mg:.0f} mg")
        st.markdown(f"**Intervalle :** toutes les {rec.ii_h:.0f}h")
        st.markdown(f"**Perfusion :** {rec.tinf_h:.1f}h ({rec.infusion_type})")
        st.markdown(f"**Dose journalière :** {rec.dose_daily_mg:.0f} mg/j")
        st.metric("Score", f"{reco.score_recommended:.3f}",
                  delta=f"{reco.score_recommended - reco.score_current:+.3f}")

    st.divider()
    st.subheader("Top 10 schémas candidats")
    df = pd.DataFrame(reco.top_regimens[:10])
    df = df.rename(columns={
        "dose_per_admin_mg": "Dose (mg)",
        "ii_h": "Intervalle (h)",
        "tinf_h": "Perf (h)",
        "dose_daily_mg": "Dose/j (mg)",
        "infusion_type": "Type",
        "efficacy": "Efficacité",
        "neurotox": "Neurotox",
        "pkpd": "%fT>4MIC",
        "score": "Score",
    })
    # Style le meilleur schéma
    def highlight_best(row):
        return ["background-color: #d5f5e3" if i == 0 else ""
                for i in range(len(row))]

    st.dataframe(
        df.style.apply(highlight_best, axis=1)
                .format({
                    "Efficacité": "{:.1%}",
                    "Neurotox":   "{:.1%}",
                    "%fT>4MIC":   "{:.1%}",
                    "Score":      "{:.3f}",
                }),
        use_container_width=True,
        height=380,
    )

    st.caption(
       "Grille : doses=[250, 500, 750, 1000, 1500, ..., 6000] mg × "
        "ii=[6, 8, 12, 24, 48]h × tinf=[0.5, 1, 3, 8, 24]h. | "
        "Score = Efficacité + 0.5×%fT − 5×(Neurotox)² − 0.1×(Dose/j en g). "
        "[Veto et pénalisation stricte si Neurotox > 20%]."
    )


def _render_latent_tab(latent_d, result):
    st.subheader("Espace latent MMVAE-MoE (UMAP 2D)")

    patient_xy = result.get("patient_xy")
    color_by = st.radio("Colorer par", ["efficacy", "neurotox"],
                        horizontal=True, key="latent_color")

    fig = make_latent_figure(latent_d, patient_xy=patient_xy, color_by=color_by)
    st.plotly_chart(fig, use_container_width=True)

    if patient_xy is not None:
        st.success(
            f"⭐ Le patient courant est projeté dans l'espace latent "
            f"(UMAP = [{patient_xy[0]:.2f}, {patient_xy[1]:.2f}])."
        )
    else:
        st.info("Projection du patient courant non disponible (UMAP reducer non chargé).")

    st.caption(
        "700 patients d'entraînement. Couleurs : vert = haute efficacité / faible neurotox, "
        "rouge = inverse. Le modèle apprend une représentation latente structurée."
    )


def _render_details_tab(params, result, mapbe_res, metrics):
    st.subheader("Informations techniques")

    with st.expander("📊 Métriques du modèle (jeu test)", expanded=True):
        if metrics:
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("AUC-ROC efficacité", f"{metrics.get('auc_roc_efficacy', 0):.4f}")
            m2.metric("Avg Precision",      f"{metrics.get('ap_efficacy', 0):.4f}")
            m3.metric("MSE Neurotox",       f"{metrics.get('mse_neurotox', 0):.5f}")
            m4.metric("MSE %fT>4MIC",       f"{metrics.get('mse_pkpd', 0):.5f}")
            st.caption(f"Jeu test: {metrics.get('n_test', '?')} patients. "
                       f"Best epoch: {metrics.get('best_epoch', '?')} / "
                       f"{metrics.get('n_epochs', '?')}. "
                       f"Val loss: {metrics.get('best_val_loss', 0):.4f}.")
        else:
            st.info("Métriques non disponibles — lancer eval_mmvae.py")

    with st.expander("🔬 Résultat MAP-BE (a posteriori)", expanded=False):
        if mapbe_res is not None:
            st.code(json.dumps({
                "status": mapbe_res.status,
                "pk_individual": {
                    "CL": mapbe_res.pk_individual.CL,
                    "V1": mapbe_res.pk_individual.V1,
                    "V2": mapbe_res.pk_individual.V2,
                    "Q":  mapbe_res.pk_individual.Q,
                },
                "eta_map": mapbe_res.eta_map,
                "diagnostics": mapbe_res.diagnostics,
            }, indent=2), language="json")
        else:
            st.info("Mode a priori — aucun résultat MAP-BE disponible.")

    with st.expander("⚙️ Paramètres PK utilisés", expanded=False):
        st.json(result["pk_ind"])

    with st.expander("📋 Logs de recommandation", expanded=False):
        reco = result["reco_result"]
        st.write(f"**Mode:** {reco.mode}")
        st.write(f"**Score actuel:** {reco.score_current:.4f}")
        st.write(f"**Score recommandé:** {reco.score_recommended:.4f}")
        st.write(f"**Nb candidats évalués:** {len(reco.top_regimens)}")

    st.divider()
    st.caption(
        "**Références :** An G et al. *J Antimicrob Chemother* 2023 (modèle PK). "
        "Shi J et al. NeurIPS 2019 (MMVAE-MoE). "
        "mapbayr: Le Louedec F et al. CPT Pharmacometrics Syst Pharmacol 2021. | "
        "Ce prototype ne constitue pas un dispositif médical."
    )


if __name__ == "__main__":
    main()
