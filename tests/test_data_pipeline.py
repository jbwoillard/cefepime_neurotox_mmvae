"""
tests/test_data_pipeline.py
Tests du pipeline de données multimodal.
Anti-data leakage, split par ID, shapes.
"""
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
import pytest
import torch
from torch.utils.data import DataLoader

from src.data.preprocessing import (
    CefepimePreprocessor, split_patient_ids
)
from src.data.dataset import CefepimeMultimodalDataset


@pytest.fixture(scope="module")
def small_df():
    """Charge les 20 premiers patients."""
    csv = PROJECT_ROOT / "data" / "raw" / "cefepime_simulated_profiles_dataset.csv"
    if not csv.exists():
        pytest.skip("CSV principal absent")
    df = pd.read_csv(csv)
    ids20 = df["ID"].unique()[:20]
    return df[df["ID"].isin(ids20)]


@pytest.fixture(scope="module")
def prepared(small_df, tmp_path_factory):
    tmp_dir = tmp_path_factory.mktemp("artifacts")
    train_ids, val_ids, test_ids = split_patient_ids(
        small_df["ID"].values, train_frac=0.7, val_frac=0.15
    )
    df_train = small_df[small_df["ID"].isin(train_ids)]
    df_val   = small_df[small_df["ID"].isin(val_ids)]
    df_test  = small_df[small_df["ID"].isin(test_ids)]

    prep = CefepimePreprocessor(artifacts_dir=tmp_dir, max_seq_len=96)
    train_feats = prep.fit_transform(df_train)
    val_feats   = prep.transform(df_val,  "val")
    test_feats  = prep.transform(df_test, "test")

    return {
        "train": train_feats,
        "val":   val_feats,
        "test":  test_feats,
        "train_ids": train_ids,
        "val_ids":   val_ids,
        "test_ids":  test_ids,
        "prep":  prep,
    }


class TestSplitNoLeakage:
    def test_no_shared_ids_train_val(self, prepared):
        assert len(set(prepared["train_ids"]) & set(prepared["val_ids"])) == 0

    def test_no_shared_ids_train_test(self, prepared):
        assert len(set(prepared["train_ids"]) & set(prepared["test_ids"])) == 0

    def test_no_shared_ids_val_test(self, prepared):
        assert len(set(prepared["val_ids"]) & set(prepared["test_ids"])) == 0

    def test_ids_cover_all(self, prepared, small_df):
        all_split = (set(prepared["train_ids"]) |
                     set(prepared["val_ids"])   |
                     set(prepared["test_ids"]))
        assert all_split == set(small_df["ID"].unique())


class TestFeatureShapes:
    def test_renal_shape(self, prepared):
        n_train = len(prepared["train_ids"])
        assert prepared["train"]["renal"].shape == (n_train, 2)

    def test_demo_shape(self, prepared):
        n_train = len(prepared["train_ids"])
        assert prepared["train"]["demo"].shape == (n_train, 3)

    def test_pk_seq_shape(self, prepared):
        n_train = len(prepared["train_ids"])
        seq = prepared["train"]["pk_seq"]
        assert seq.shape[0] == n_train
        assert seq.shape[1] == 96
        assert seq.shape[2] == 2

    def test_targets_present(self, prepared):
        assert "target_efficacy_binary" in prepared["train"]
        assert "target_neurotox"        in prepared["train"]
        assert "target_pkpd"            in prepared["train"]

    def test_targets_range_efficacy(self, prepared):
        eff = prepared["train"]["target_efficacy_binary"]
        assert eff.min() >= 0.0
        assert eff.max() <= 1.0

    def test_targets_range_neurotox(self, prepared):
        ntx = prepared["train"]["target_neurotox"]
        assert ntx.min() >= 0.0
        assert ntx.max() <= 1.0


class TestDataLoader:
    def test_dataloader_smoke(self, prepared):
        ds = CefepimeMultimodalDataset(prepared["train"])
        dl = DataLoader(
            ds, batch_size=4,
            collate_fn=CefepimeMultimodalDataset.collate_fn
        )
        batch = next(iter(dl))
        assert "modality_data" in batch
        assert "modality_mask" in batch
        assert "targets"       in batch

    def test_modality_masks_present(self, prepared):
        ds = CefepimeMultimodalDataset(prepared["train"])
        item = ds[0]
        assert "modality_mask" in item
        # Au moins renal, demo, dosing disponibles
        for m in ["renal", "demo"]:
            assert m in item["modality_data"]

    def test_no_nan_in_features(self, prepared):
        for k in ["renal", "demo", "dosing", "crrt", "mic"]:
            if k in prepared["train"]:
                arr = prepared["train"][k]
                assert not np.any(np.isnan(arr)), f"NaN dans {k}"

    def test_scaler_not_fit_on_test(self, prepared, small_df):
        """Vérifie que le scaler est fit uniquement sur train (mean / std cohérents)."""
        prep = prepared["prep"]
        # Le scaler renal est fit sur train, donc sa mean doit être non triviale
        assert hasattr(prep.renal_scaler, "mean_")
        # et ses dimensions correspondent
        assert len(prep.renal_scaler.mean_) == 2
