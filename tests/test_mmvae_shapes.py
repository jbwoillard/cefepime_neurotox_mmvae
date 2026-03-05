"""
tests/test_mmvae_shapes.py
Tests de forme et de fonctionnement du MMVAE-MoE.
Forward pass, loss sans NaN, modalités manquantes.
"""
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import pytest
import torch
import numpy as np

from src.models.mmvae import MMVAEMoE


@pytest.fixture(scope="module")
def model():
    m = MMVAEMoE(latent_dim=16, hidden_dims=[32, 16], gru_hidden=16, gru_layers=1)
    m.eval()
    return m


@pytest.fixture(scope="module")
def batch():
    B, T = 4, 32
    return {
        "modality_data": {
            "pk_seq": torch.randn(B, T, 2),
            "renal":  torch.randn(B, 2),
            "demo":   torch.randn(B, 3),
            "dosing": torch.randn(B, 7),
            "crrt":   torch.randn(B, 1),
            "mic":    torch.randn(B, 1),
        },
        "modality_mask": {
            "pk_seq": torch.ones(B, dtype=torch.bool),
            "renal":  torch.ones(B, dtype=torch.bool),
            "demo":   torch.ones(B, dtype=torch.bool),
            "dosing": torch.ones(B, dtype=torch.bool),
            "crrt":   torch.ones(B, dtype=torch.bool),
            "mic":    torch.ones(B, dtype=torch.bool),
        },
        "targets": {
            "target_efficacy_binary": torch.randint(0, 2, (B, 5)).float(),
            "target_neurotox":        torch.rand(B, 1),
            "target_pkpd":            torch.rand(B, 4),
        },
        "seq_len": torch.full((B,), T, dtype=torch.long),
    }


class TestForwardShape:
    def test_output_keys(self, model, batch):
        out = model(batch["modality_data"], batch["modality_mask"], batch["seq_len"])
        for k in ["z", "mu_moe", "log_var_moe", "recons", "preds"]:
            assert k in out, f"Clé manquante: {k}"

    def test_z_shape(self, model, batch):
        B = 4
        out = model(batch["modality_data"], batch["modality_mask"], batch["seq_len"])
        assert out["z"].shape == (B, model.latent_dim)

    def test_mu_moe_no_nan(self, model, batch):
        out = model(batch["modality_data"], batch["modality_mask"], batch["seq_len"])
        assert not torch.isnan(out["mu_moe"]).any(), "NaN dans mu_moe"

    def test_preds_efficacy_shape(self, model, batch):
        out = model(batch["modality_data"], batch["modality_mask"], batch["seq_len"])
        assert out["preds"]["efficacy"].shape == (4, 5)

    def test_preds_neurotox_shape(self, model, batch):
        out = model(batch["modality_data"], batch["modality_mask"], batch["seq_len"])
        assert out["preds"]["neurotox"].shape == (4, 1)

    def test_preds_pkpd_shape(self, model, batch):
        out = model(batch["modality_data"], batch["modality_mask"], batch["seq_len"])
        assert out["preds"]["pkpd"].shape == (4, 4)

    def test_preds_in_range(self, model, batch):
        out = model(batch["modality_data"], batch["modality_mask"], batch["seq_len"])
        for k, v in out["preds"].items():
            assert v.min() >= 0.0 and v.max() <= 1.0, \
                f"Prédiction {k} hors [0,1]: min={v.min():.4f} max={v.max():.4f}"


class TestLoss:
    def test_loss_no_nan(self, model, batch):
        out = model(batch["modality_data"], batch["modality_mask"], batch["seq_len"])
        losses = model.compute_loss(batch, out)
        assert not torch.isnan(losses["loss"]), "NaN dans la loss"

    def test_loss_positive(self, model, batch):
        out = model(batch["modality_data"], batch["modality_mask"], batch["seq_len"])
        losses = model.compute_loss(batch, out)
        assert losses["loss"].item() > 0

    def test_loss_keys(self, model, batch):
        out = model(batch["modality_data"], batch["modality_mask"], batch["seq_len"])
        losses = model.compute_loss(batch, out)
        for k in ["loss", "recon_loss", "kl_loss", "pred_loss"]:
            assert k in losses, f"Clé loss manquante: {k}"

    def test_backward(self, model, batch):
        m = MMVAEMoE(latent_dim=16, hidden_dims=[32, 16], gru_hidden=16, gru_layers=1)
        m.train()
        out = m(batch["modality_data"], batch["modality_mask"], batch["seq_len"])
        losses = m.compute_loss(batch, out)
        losses["loss"].backward()
        # Vérifier que des gradients existent
        for p in m.parameters():
            if p.requires_grad and p.grad is not None:
                assert not torch.isnan(p.grad).any(), "NaN dans les gradients"
                break


class TestMissingModalities:
    def test_missing_pk_seq(self, model):
        """Doit fonctionner sans série PK (mode a priori)."""
        B = 2
        mod_data = {
            "renal":  torch.randn(B, 2),
            "demo":   torch.randn(B, 3),
            "dosing": torch.randn(B, 7),
        }
        mod_mask = {
            "renal":  torch.ones(B, dtype=torch.bool),
            "demo":   torch.ones(B, dtype=torch.bool),
            "dosing": torch.ones(B, dtype=torch.bool),
        }
        out = model(mod_data, mod_mask, seq_len=None)
        assert out["z"].shape == (B, model.latent_dim)
        assert not torch.isnan(out["mu_moe"]).any()

    def test_single_modality(self, model):
        """Doit fonctionner avec une seule modalité."""
        B = 2
        mod_data = {"demo": torch.randn(B, 3)}
        mod_mask = {"demo": torch.ones(B, dtype=torch.bool)}
        out = model(mod_data, mod_mask)
        assert out["z"].shape == (B, model.latent_dim)

    def test_all_missing_fallback(self, model):
        """Sans aucune modalité → retourne le prior z~N(0,I), B=1."""
        out = model({}, {})
        assert out["z"].shape[1] == model.latent_dim
        assert not torch.isnan(out["mu_moe"]).any()

    def test_partial_batch_mask(self, model):
        """Certains samples ont une modalité masquée, d'autres non."""
        B = 4
        mask = torch.tensor([True, False, True, False])
        mod_data = {"renal": torch.randn(B, 2), "demo": torch.randn(B, 3)}
        mod_mask = {"renal": mask, "demo": torch.ones(B, dtype=torch.bool)}
        out = model(mod_data, mod_mask)
        assert out["z"].shape == (B, model.latent_dim)
