"""
src/data/preprocessing.py
Preprocessing multimodal du dataset céfépime.
- Split par patient ID (jamais par ligne temporelle)
- Fit scalers sur train uniquement
- Sauvegarde artefacts
- Deux configurations : A (déploiement) et B (recherche)
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, LabelEncoder

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Colonnes par rôle
# ---------------------------------------------------------------------------
SEQ_COLS = ["time_h", "CP_mg_L", "Cfree_mg_L"]

RENAL_COLS = ["CLCR_TBW_mL_min", "CLCR_LBW_mL_min"]

DEMO_COLS = ["WT_kg", "AGE_y", "SEX_F"]

DOSING_NUM_COLS = ["dose_daily_mg", "dose_per_admin_mg", "ii_h", "tinf_h",
                   "is_continuous_24h", "window_last_interval_h"]
DOSING_CAT_COLS = ["infusion_type"]

CRRT_COLS = ["CRRT"]

MIC_COLS = ["MIC_mg_L"]

# Targets (configuration A - déploiement)
TARGET_BINARY_COLS = [
    "efficacy_100pct_fT_gt_4MIC",
    "efficacy_100pct_fT_gt_MIC_last24",
    "efficacy_100pct_fT_gt_MIC_last_interval",
    "efficacy_100pct_fT_gt_4MIC_last24",
    "efficacy_100pct_fT_gt_4MIC_last_interval",
]
TARGET_PKPD_COLS = [
    "fT_gt_MIC_pct_last24",
    "fT_gt_MIC_pct_last_interval",
    "fT_gt_4MIC_pct_last24",
    "fT_gt_4MIC_pct_last_interval",
]
TARGET_NEUROTOX_COLS = ["neurotox_prob"]

# Mode recherche : exposition agrégée (config B)
EXPOSURE_COLS = ["Cmin_last24_mg_L", "Cmean_last24_mg_L",
                 "Cmin_last_interval_mg_L", "Cmean_last_interval_mg_L"]

# PK parametres individuels (mode a posteriori MAP-BE)
PK_INDIVIDUAL_COLS = ["CL_L_h", "V1_L", "V2_L", "Q_L_h"]


# ---------------------------------------------------------------------------
# Colonnes statiques (niveau patient) : 1ère valeur par ID
# ---------------------------------------------------------------------------
STATIC_COLS = list(dict.fromkeys(
    RENAL_COLS + DEMO_COLS + CRRT_COLS + MIC_COLS +
    DOSING_NUM_COLS + DOSING_CAT_COLS +
    TARGET_BINARY_COLS + TARGET_PKPD_COLS + TARGET_NEUROTOX_COLS +
    EXPOSURE_COLS + PK_INDIVIDUAL_COLS
))


# ---------------------------------------------------------------------------
# Split par ID patient
# ---------------------------------------------------------------------------
def split_patient_ids(
    ids: np.ndarray,
    train_frac: float = 0.70,
    val_frac: float = 0.15,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Split les IDs patients (jamais par ligne temporelle)."""
    rng = np.random.RandomState(seed)
    unique_ids = np.unique(ids)
    rng.shuffle(unique_ids)

    n = len(unique_ids)
    n_train = int(n * train_frac)
    n_val   = int(n * val_frac)

    train_ids = unique_ids[:n_train]
    val_ids   = unique_ids[n_train:n_train + n_val]
    test_ids  = unique_ids[n_train + n_val:]

    assert len(set(train_ids) & set(val_ids)) == 0, "Fuite: IDs partagés train/val"
    assert len(set(train_ids) & set(test_ids)) == 0, "Fuite: IDs partagés train/test"
    assert len(set(val_ids)   & set(test_ids)) == 0, "Fuite: IDs partagés val/test"

    logger.info("Split IDs — train: %d, val: %d, test: %d (total: %d)",
                len(train_ids), len(val_ids), len(test_ids), n)
    return train_ids, val_ids, test_ids


# ---------------------------------------------------------------------------
# Données statiques (niveau patient)
# ---------------------------------------------------------------------------
def build_static_df(df: pd.DataFrame) -> pd.DataFrame:
    """Agrège les features statiques au niveau patient (1ère valeur par ID)."""
    static_cols_present = [c for c in STATIC_COLS if c in df.columns]
    static_df = (
        df[["ID"] + static_cols_present]
        .groupby("ID", as_index=False)
        .first()
    )
    return static_df


# ---------------------------------------------------------------------------
# Séquences temporelles (niveau patient)
# ---------------------------------------------------------------------------
def build_sequence_array(
    df: pd.DataFrame,
    max_seq_len: int = 96,
    subsample_step: int = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Construit les séquences PK par patient.
    Retourne:
      - seq_array: (N_patients, max_seq_len, 2) — [CP_mg_L, Cfree_mg_L]
      - seq_lengths: (N_patients,) — longueur réelle de chaque séquence
    """
    ids = df["ID"].unique()
    N = len(ids)
    seq_array = np.zeros((N, max_seq_len, 2), dtype=np.float32)
    seq_lengths = np.zeros(N, dtype=np.int32)

    for i, pid in enumerate(sorted(ids)):
        pdata = df[df["ID"] == pid].sort_values("time_h")

        if subsample_step is not None:
            pdata = pdata.iloc[::subsample_step]

        cp = pdata["CP_mg_L"].values.astype(np.float32)
        cf = pdata["Cfree_mg_L"].values.astype(np.float32)

        seq_len = min(len(cp), max_seq_len)
        seq_array[i, :seq_len, 0] = cp[:seq_len]
        seq_array[i, :seq_len, 1] = cf[:seq_len]
        seq_lengths[i] = seq_len

    return seq_array, seq_lengths


# ---------------------------------------------------------------------------
# Preprocessing principal
# ---------------------------------------------------------------------------
class CefepimePreprocessor:
    """
    Fit sur train, applique sur val/test.
    Sauvegarde les scalers/encoders dans artifacts_dir.
    """

    def __init__(
        self,
        artifacts_dir: Path,
        max_seq_len: int = 96,
        subsample_step: Optional[int] = None,
        config: str = "A",   # "A" = déploiement, "B" = recherche
    ):
        self.artifacts_dir = Path(artifacts_dir)
        self.artifacts_dir.mkdir(parents=True, exist_ok=True)
        self.max_seq_len = max_seq_len
        self.subsample_step = subsample_step
        self.config = config

        # Scalers (fit sur train uniquement)
        self.renal_scaler    = StandardScaler()
        self.demo_scaler     = StandardScaler()
        self.dosing_scaler   = StandardScaler()
        self.mic_scaler      = StandardScaler()
        self.seq_scaler      = StandardScaler()     # fit sur valeurs CP/Cfree du train
        self.exposure_scaler = StandardScaler()
        self.pkpd_scaler     = StandardScaler()
        self.pk_scaler       = StandardScaler()

        # Encodeur catégoriel infusion_type
        self.infusion_encoder = LabelEncoder()

        self._fitted = False

    # ------------------------------------------------------------------
    def fit_transform(
        self, df_train: pd.DataFrame
    ) -> Dict[str, np.ndarray]:
        """Fit sur train et retourne les features transformées."""
        self._fit(df_train)
        return self._transform(df_train, split="train")

    def transform(
        self, df: pd.DataFrame, split: str = "val"
    ) -> Dict[str, np.ndarray]:
        if not self._fitted:
            raise RuntimeError("Appeler fit_transform() d'abord")
        return self._transform(df, split=split)

    # ------------------------------------------------------------------
    def _fit(self, df_train: pd.DataFrame):
        """Fit tous les scalers sur les données train."""
        static_df = build_static_df(df_train)

        # Renal
        rn = self._safe_cols(static_df, RENAL_COLS)
        if len(rn.columns): self.renal_scaler.fit(rn.fillna(0))

        # Demo
        dm = self._safe_cols(static_df, DEMO_COLS)
        if len(dm.columns): self.demo_scaler.fit(dm.fillna(0))

        # Dosing numérique
        ds = self._safe_cols(static_df, DOSING_NUM_COLS)
        if len(ds.columns): self.dosing_scaler.fit(ds.fillna(0))

        # MIC
        mc = self._safe_cols(static_df, MIC_COLS)
        if len(mc.columns): self.mic_scaler.fit(mc.fillna(0))

        # Infusion type (LabelEncoder)
        if "infusion_type" in static_df.columns:
            vals = static_df["infusion_type"].fillna("unknown").astype(str)
            self.infusion_encoder.fit(vals)

        # Séquences PK
        cp_vals = df_train["CP_mg_L"].fillna(0).values.reshape(-1, 1)
        cf_vals = df_train["Cfree_mg_L"].fillna(0).values.reshape(-1, 1)
        seq_vals = np.concatenate([cp_vals, cf_vals], axis=0)
        self.seq_scaler.fit(seq_vals)

        # Exposition (config B seulement)
        ex = self._safe_cols(static_df, EXPOSURE_COLS)
        if len(ex.columns): self.exposure_scaler.fit(ex.fillna(0))

        # PK/PD targets (normalisation en %fT : /100)
        pk = self._safe_cols(static_df, TARGET_PKPD_COLS)
        if len(pk.columns): self.pkpd_scaler.fit(pk.fillna(0) / 100.0)

        # PK individuel
        pki = self._safe_cols(static_df, PK_INDIVIDUAL_COLS)
        if len(pki.columns): self.pk_scaler.fit(pki.fillna(0))

        self._fitted = True
        self._save_artifacts()
        logger.info("Preprocessor fitted OK (config=%s)", self.config)

    # ------------------------------------------------------------------
    def _transform(self, df: pd.DataFrame, split: str) -> Dict[str, np.ndarray]:
        static_df = build_static_df(df)
        ids_sorted = np.sort(static_df["ID"].values)
        static_df = static_df.set_index("ID").loc[ids_sorted].reset_index()

        out: Dict[str, np.ndarray] = {"IDs": ids_sorted}

        # -- Expert B: Renal
        rn = self._safe_cols(static_df, RENAL_COLS).fillna(0)
        if len(rn.columns):
            out["renal"] = self.renal_scaler.transform(rn).astype(np.float32)

        # -- Expert C: Demographics
        dm = self._safe_cols(static_df, DEMO_COLS).fillna(0)
        if len(dm.columns):
            out["demo"] = self.demo_scaler.transform(dm).astype(np.float32)

        # -- Expert D: Dosing
        ds = self._safe_cols(static_df, DOSING_NUM_COLS).fillna(0)
        if "infusion_type" in static_df.columns:
            inf_enc = self.infusion_encoder.transform(
                static_df["infusion_type"].fillna("unknown").astype(str)
            ).reshape(-1, 1).astype(np.float32)
            ds_arr = self.dosing_scaler.transform(ds).astype(np.float32)
            out["dosing"] = np.concatenate([ds_arr, inf_enc], axis=1)
        elif len(ds.columns):
            out["dosing"] = self.dosing_scaler.transform(ds).astype(np.float32)

        # -- Expert D (CRRT)
        crrt = self._safe_cols(static_df, CRRT_COLS).fillna(0)
        if len(crrt.columns):
            out["crrt"] = crrt.values.astype(np.float32)

        # -- Expert F: MIC
        mc = self._safe_cols(static_df, MIC_COLS).fillna(0)
        if len(mc.columns):
            out["mic"] = self.mic_scaler.transform(mc).astype(np.float32)

        # -- Expert A: Séquences PK (CP, Cfree)
        seq_arr, seq_lengths = build_sequence_array(
            df, self.max_seq_len, self.subsample_step
        )
        # Normaliser CP et Cfree
        N, T, _ = seq_arr.shape
        cp_flat = seq_arr[:, :, 0].reshape(-1, 1)
        cf_flat = seq_arr[:, :, 1].reshape(-1, 1)
        cp_norm = self.seq_scaler.transform(cp_flat).reshape(N, T)
        cf_norm = self.seq_scaler.transform(cf_flat).reshape(N, T)
        out["pk_seq"]    = np.stack([cp_norm, cf_norm], axis=-1).astype(np.float32)
        out["seq_len"]   = seq_lengths

        # -- Targets (config A : déploiement)
        tgt_bin = self._safe_cols(static_df, TARGET_BINARY_COLS).fillna(0)
        if len(tgt_bin.columns):
            out["target_efficacy_binary"] = tgt_bin.values.astype(np.float32)

        tgt_pkpd = self._safe_cols(static_df, TARGET_PKPD_COLS).fillna(0) / 100.0
        if len(tgt_pkpd.columns):
            out["target_pkpd"] = tgt_pkpd.values.astype(np.float32)

        tgt_ntx = self._safe_cols(static_df, TARGET_NEUROTOX_COLS).fillna(0)
        if len(tgt_ntx.columns):
            out["target_neurotox"] = tgt_ntx.values.astype(np.float32)

        # -- Config B : exposition + PK individuels
        if self.config == "B":
            ex = self._safe_cols(static_df, EXPOSURE_COLS).fillna(0)
            if len(ex.columns):
                out["exposure"] = self.exposure_scaler.transform(ex).astype(np.float32)
            pki = self._safe_cols(static_df, PK_INDIVIDUAL_COLS).fillna(0)
            if len(pki.columns):
                out["pk_individual"] = self.pk_scaler.transform(pki).astype(np.float32)

        return out

    # ------------------------------------------------------------------
    @staticmethod
    def _safe_cols(df: pd.DataFrame, cols: List[str]) -> pd.DataFrame:
        present = [c for c in cols if c in df.columns]
        return df[present]

    # ------------------------------------------------------------------
    def _save_artifacts(self):
        joblib.dump(self.renal_scaler,    self.artifacts_dir / "renal_scaler.joblib")
        joblib.dump(self.demo_scaler,     self.artifacts_dir / "demo_scaler.joblib")
        joblib.dump(self.dosing_scaler,   self.artifacts_dir / "dosing_scaler.joblib")
        joblib.dump(self.mic_scaler,      self.artifacts_dir / "mic_scaler.joblib")
        joblib.dump(self.seq_scaler,      self.artifacts_dir / "seq_scaler.joblib")
        joblib.dump(self.exposure_scaler, self.artifacts_dir / "exposure_scaler.joblib")
        joblib.dump(self.pkpd_scaler,     self.artifacts_dir / "pkpd_scaler.joblib")
        joblib.dump(self.pk_scaler,       self.artifacts_dir / "pk_scaler.joblib")
        joblib.dump(self.infusion_encoder,self.artifacts_dir / "infusion_encoder.joblib")
        logger.info("Artifacts saved to %s", self.artifacts_dir)

    @classmethod
    def load(cls, artifacts_dir: Path, **kwargs) -> "CefepimePreprocessor":
        obj = cls(artifacts_dir=artifacts_dir, **kwargs)
        obj.renal_scaler    = joblib.load(artifacts_dir / "renal_scaler.joblib")
        obj.demo_scaler     = joblib.load(artifacts_dir / "demo_scaler.joblib")
        obj.dosing_scaler   = joblib.load(artifacts_dir / "dosing_scaler.joblib")
        obj.mic_scaler      = joblib.load(artifacts_dir / "mic_scaler.joblib")
        obj.seq_scaler      = joblib.load(artifacts_dir / "seq_scaler.joblib")
        obj.exposure_scaler = joblib.load(artifacts_dir / "exposure_scaler.joblib")
        obj.pkpd_scaler     = joblib.load(artifacts_dir / "pkpd_scaler.joblib")
        obj.pk_scaler       = joblib.load(artifacts_dir / "pk_scaler.joblib")
        obj.infusion_encoder= joblib.load(artifacts_dir / "infusion_encoder.joblib")
        obj._fitted = True
        return obj
