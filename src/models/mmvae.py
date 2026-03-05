"""
src/models/mmvae.py
MMVAE-MoE (Shi et al. NeurIPS 2019 style).

Architecture :
  - 5 experts (modalités) : pk_seq (GRU), renal (MLP), demo (MLP),
                              dosing (MLP), crrt+mic (MLP)
  - MoE posterior : mixture uniforme des posteriors q_m(z|x_m)
  - KL approx : (1/M) Σ KL[q_m || N(0,I)]
  - Décodeurs MLP per modalité
  - Têtes de prédiction : efficacy (binaire), neurotox (continu), pkpd (%fT)
"""
from __future__ import annotations

import logging
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Encodeurs par expert
# ---------------------------------------------------------------------------

class MLPEncoder(nn.Module):
    """MLP encoder → (mu, log_var)."""

    def __init__(self, input_dim: int, hidden_dims: List[int], latent_dim: int,
                 dropout: float = 0.1):
        super().__init__()
        layers = []
        prev = input_dim
        for h in hidden_dims:
            layers += [nn.Linear(prev, h), nn.LayerNorm(h), nn.ReLU(), nn.Dropout(dropout)]
            prev = h
        self.net = nn.Sequential(*layers)
        self.mu_head  = nn.Linear(prev, latent_dim)
        self.lv_head  = nn.Linear(prev, latent_dim)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.net(x)
        return self.mu_head(h), self.lv_head(h)


class GRUEncoder(nn.Module):
    """GRU encoder pour séries temporelles → (mu, log_var)."""

    def __init__(self, input_dim: int, hidden_dim: int, latent_dim: int,
                 n_layers: int = 2, dropout: float = 0.1):
        super().__init__()
        self.gru = nn.GRU(
            input_dim, hidden_dim, num_layers=n_layers,
            batch_first=True, dropout=dropout if n_layers > 1 else 0.0,
        )
        self.mu_head = nn.Linear(hidden_dim, latent_dim)
        self.lv_head = nn.Linear(hidden_dim, latent_dim)
        self.drop    = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        seq_len: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # x: (B, T, F)
        if seq_len is not None:
            # Pack → GRU → unpack, take last real hidden state
            lengths_cpu = seq_len.cpu().clamp(min=1)
            packed = nn.utils.rnn.pack_padded_sequence(
                x, lengths_cpu, batch_first=True, enforce_sorted=False
            )
            _, h_n = self.gru(packed)
        else:
            _, h_n = self.gru(x)

        h = self.drop(h_n[-1])   # last layer, (B, hidden_dim)
        return self.mu_head(h), self.lv_head(h)


# ---------------------------------------------------------------------------
# Décodeurs par expert
# ---------------------------------------------------------------------------

class MLPDecoder(nn.Module):
    """MLP decoder z → x̂ reconstruit."""

    def __init__(self, latent_dim: int, hidden_dims: List[int], output_dim: int,
                 activation_out: Optional[str] = None, dropout: float = 0.1):
        super().__init__()
        layers = []
        prev = latent_dim
        for h in hidden_dims:
            layers += [nn.Linear(prev, h), nn.LayerNorm(h), nn.ReLU(), nn.Dropout(dropout)]
            prev = h
        layers.append(nn.Linear(prev, output_dim))
        if activation_out == "sigmoid":
            layers.append(nn.Sigmoid())
        elif activation_out == "relu":
            layers.append(nn.ReLU())
        self.net = nn.Sequential(*layers)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z)


# ---------------------------------------------------------------------------
# MMVAE-MoE principal
# ---------------------------------------------------------------------------

class MMVAEMoE(nn.Module):
    """
    Multimodal VAE avec Mixture-of-Experts posterior.

    Modalités utilisées (configuration A - déploiement) :
      - pk_seq   : séries PK (2 features × T pas de temps)
      - renal    : fonction rénale (2 features)
      - demo     : démographie (3 features)
      - dosing   : schéma (7 features : 6 num + 1 cat)
      - crrt_mic : CRRT + MIC combinés (2 features)
    """

    MODALITY_DIMS: Dict[str, int] = {
        "pk_seq":   2,    # per time-step (GRU encoder)
        "renal":    2,
        "demo":     3,
        "dosing":   7,    # 6 num + 1 cat encoded
        "crrt_mic": 2,    # CRRT (1) + MIC (1)
    }

    def __init__(
        self,
        latent_dim: int = 32,
        hidden_dims: List[int] = None,
        gru_hidden: int = 64,
        gru_layers: int = 2,
        pred_hidden: int = 64,
        dropout: float = 0.1,
    ):
        super().__init__()
        hidden_dims = hidden_dims or [128, 64]
        self.latent_dim = latent_dim

        # -- Encodeurs --
        self.enc_pk_seq = GRUEncoder(
            input_dim=self.MODALITY_DIMS["pk_seq"],
            hidden_dim=gru_hidden,
            latent_dim=latent_dim,
            n_layers=gru_layers,
            dropout=dropout,
        )
        self.enc_renal = MLPEncoder(
            self.MODALITY_DIMS["renal"],  hidden_dims, latent_dim, dropout
        )
        self.enc_demo  = MLPEncoder(
            self.MODALITY_DIMS["demo"],   hidden_dims, latent_dim, dropout
        )
        self.enc_dosing = MLPEncoder(
            self.MODALITY_DIMS["dosing"], hidden_dims, latent_dim, dropout
        )
        self.enc_crrt_mic = MLPEncoder(
            self.MODALITY_DIMS["crrt_mic"], hidden_dims[:1], latent_dim, dropout
        )

        # -- Décodeurs --
        self.dec_pk_agg = MLPDecoder(
            latent_dim, hidden_dims, 2, activation_out=None    # CP, Cfree agrégés
        )
        self.dec_renal = MLPDecoder(
            latent_dim, hidden_dims, self.MODALITY_DIMS["renal"]
        )
        self.dec_demo  = MLPDecoder(
            latent_dim, hidden_dims, self.MODALITY_DIMS["demo"]
        )
        self.dec_dosing = MLPDecoder(
            latent_dim, hidden_dims, self.MODALITY_DIMS["dosing"]
        )
        self.dec_crrt_mic = MLPDecoder(
            latent_dim, hidden_dims[:1], self.MODALITY_DIMS["crrt_mic"],
            activation_out="sigmoid"
        )

        # -- Têtes de prédiction --
        self.pred_efficacy = nn.Sequential(
            nn.Linear(latent_dim, pred_hidden), nn.ReLU(),
            nn.Linear(pred_hidden, 5),          # 5 critères binaires
            nn.Sigmoid()
        )
        self.pred_neurotox = nn.Sequential(
            nn.Linear(latent_dim, pred_hidden), nn.ReLU(),
            nn.Linear(pred_hidden, 1),
            nn.Sigmoid()
        )
        self.pred_pkpd = nn.Sequential(
            nn.Linear(latent_dim, pred_hidden), nn.ReLU(),
            nn.Linear(pred_hidden, 4),          # 4 métriques %fT
            nn.Sigmoid()                         # 0-1 (= 0-100%)
        )

    # ------------------------------------------------------------------
    # Reparameterization trick
    # ------------------------------------------------------------------
    @staticmethod
    def reparameterize(mu: torch.Tensor, log_var: torch.Tensor) -> torch.Tensor:
        std = torch.exp(0.5 * log_var)
        eps = torch.randn_like(std)
        return mu + eps * std

    # ------------------------------------------------------------------
    # Encode toutes les modalités disponibles → MoE posterior
    # ------------------------------------------------------------------
    def encode_all(
        self,
        modality_data: Dict[str, torch.Tensor],
        modality_mask: Dict[str, torch.Tensor],
        seq_len: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, List[Tuple]]:
        """
        Encode toutes les modalités disponibles.
        MoE posterior : q_moe = (1/M) Σ_m q_m(z|x_m)
        Pour Gaussiennes, approximation : μ_moe = mean(μ_m), σ²_moe = mean(σ²_m)

        Returns:
            mu_moe, log_var_moe, list of (mu_m, log_var_m, mask_m)
        """
        if not modality_data:
            # Aucune modalité : retourner le prior N(0,I)
            # B ne peut pas être inféré — utiliser 1 par défaut
            B = 1
            dev = next(self.parameters()).device
            zero = torch.zeros(B, self.latent_dim, device=dev)
            return zero, zero, []
        B = next(iter(modality_data.values())).shape[0]
        mus, log_vars, masks = [], [], []

        def _encode_maybe(name: str, enc_fn, *args):
            mask = modality_mask.get(name, None)
            if mask is None:
                return
            m = mask.float()  # (B,)
            mu, lv = enc_fn(*args)
            # Zero-out masked samples
            mu  = mu  * m.unsqueeze(1)
            lv  = lv  * m.unsqueeze(1)
            mus.append(mu)
            log_vars.append(lv)
            masks.append(m)

        # Expert A — PK séquence
        if "pk_seq" in modality_data:
            _encode_maybe("pk_seq", lambda: self.enc_pk_seq(
                modality_data["pk_seq"], seq_len
            ))

        # Expert B — Renal
        if "renal" in modality_data:
            _encode_maybe("renal", lambda: self.enc_renal(modality_data["renal"]))

        # Expert C — Demo
        if "demo" in modality_data:
            _encode_maybe("demo", lambda: self.enc_demo(modality_data["demo"]))

        # Expert D — Dosing
        if "dosing" in modality_data:
            _encode_maybe("dosing", lambda: self.enc_dosing(modality_data["dosing"]))

        # Expert D2 — CRRT + MIC
        if "crrt" in modality_data and "mic" in modality_data:
            crrt_mic = torch.cat([modality_data["crrt"], modality_data["mic"]], dim=-1)
            mask_cm  = modality_mask.get("crrt", torch.ones(B)).float() * \
                       modality_mask.get("mic",  torch.ones(B)).float()
            modality_mask["crrt_mic"] = mask_cm.bool()
            modality_data["crrt_mic"] = crrt_mic
            _encode_maybe("crrt_mic", lambda: self.enc_crrt_mic(crrt_mic))

        if not mus:
            # Aucune modalité disponible : retourner le prior
            zero_mu  = torch.zeros(B, self.latent_dim, device=next(self.parameters()).device)
            zero_lv  = torch.zeros(B, self.latent_dim, device=next(self.parameters()).device)
            return zero_mu, zero_lv, []

        # Stack : (M, B, latent_dim)
        mu_stack  = torch.stack(mus,      dim=0)   # (M, B, D)
        lv_stack  = torch.stack(log_vars, dim=0)   # (M, B, D)
        m_stack   = torch.stack(masks,    dim=0)   # (M, B)

        # Nombre de modalités disponibles par sample
        n_avail = m_stack.sum(dim=0, keepdim=True).unsqueeze(-1)  # (1, B, 1)
        n_avail = n_avail.clamp(min=1)

        # MoE: mu_moe = (1/M) Σ mu_m  (pondéré par mask)
        m_expand = m_stack.unsqueeze(-1)            # (M, B, 1)
        mu_moe   = (mu_stack * m_expand).sum(0) / n_avail.squeeze(0)
        # Var_moe  = mean of vars (approximation PoE simplifié)
        var_stack = torch.exp(lv_stack)
        var_moe   = (var_stack * m_expand).sum(0) / n_avail.squeeze(0)
        log_var_moe = torch.log(var_moe + 1e-8)

        expert_params = list(zip(mus, log_vars, masks))
        return mu_moe, log_var_moe, expert_params

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------
    def forward(
        self,
        modality_data: Dict[str, torch.Tensor],
        modality_mask: Dict[str, torch.Tensor],
        seq_len: Optional[torch.Tensor] = None,
    ) -> Dict:
        # Encode
        mu_moe, log_var_moe, expert_params = self.encode_all(
            modality_data, modality_mask, seq_len
        )

        # Sample z
        z = self.reparameterize(mu_moe, log_var_moe)

        # Decode
        recons = {
            "pk_agg":   self.dec_pk_agg(z),
            "renal":    self.dec_renal(z),
            "demo":     self.dec_demo(z),
            "dosing":   self.dec_dosing(z),
            "crrt_mic": self.dec_crrt_mic(z),
        }

        # Predict
        preds = {
            "efficacy": self.pred_efficacy(z),
            "neurotox": self.pred_neurotox(z),
            "pkpd":     self.pred_pkpd(z),
        }

        return {
            "z":             z,
            "mu_moe":        mu_moe,
            "log_var_moe":   log_var_moe,
            "expert_params": expert_params,
            "recons":        recons,
            "preds":         preds,
        }

    # ------------------------------------------------------------------
    # Loss ELBO
    # ------------------------------------------------------------------
    def compute_loss(
        self,
        batch: Dict,
        outputs: Dict,
        beta: float = 1.0,
        recon_weights: Optional[Dict[str, float]] = None,
        pred_weight: float = 10.0,#changed from 1.0 to 10.0 to put more emphasis on prediction accuracy
    ) -> Dict[str, torch.Tensor]:
        """
        ELBO = E[log p(x|z)] - beta * KL[q_moe || N(0,I)]
               + pred_weight * prediction_loss

        KL approx (MoE): (1/M) Σ_m KL[q_m || N(0,I)]
        """
        recon_weights = recon_weights or {
            "renal": 1.0, "demo": 1.0, "dosing": 1.0,
            "pk_agg": 2.0, "crrt_mic": 0.5,
        }

        mu_moe   = outputs["mu_moe"]
        lv_moe   = outputs["log_var_moe"]
        recons   = outputs["recons"]
        preds    = outputs["preds"]
        mod_data = batch["modality_data"]
        mod_mask = batch["modality_mask"]
        targets  = batch["targets"]

        # -- 1) KL divergence (MoE approximation) --
        expert_params = outputs["expert_params"]
        if expert_params:
            kl_list = []
            for (mu_m, lv_m, mask_m) in expert_params:
                kl_m = -0.5 * (1 + lv_m - mu_m.pow(2) - lv_m.exp()).sum(dim=-1)
                # Mask les samples sans cette modalité
                kl_m = (kl_m * mask_m).sum() / (mask_m.sum() + 1e-8)
                kl_list.append(kl_m)
            kl_loss = torch.stack(kl_list).mean()
        else:
            kl_loss = torch.tensor(0.0, device=mu_moe.device)

        # -- 2) Reconstruction losses --
        recon_loss = torch.tensor(0.0, device=mu_moe.device)
        recon_detail = {}

        def _mse_masked(pred, target, mask):
            """MSE sur les samples disponibles."""
            if mask is None:
                return F.mse_loss(pred, target)
            m = mask.float().unsqueeze(1)
            loss = (F.mse_loss(pred, target, reduction="none") * m).sum()
            return loss / (mask.float().sum() + 1e-8)

        if "renal" in mod_data:
            m = mod_mask.get("renal")
            rl = _mse_masked(recons["renal"], mod_data["renal"], m)
            recon_detail["renal"] = rl
            recon_loss = recon_loss + recon_weights.get("renal", 1.0) * rl

        if "demo" in mod_data:
            m = mod_mask.get("demo")
            rl = _mse_masked(recons["demo"], mod_data["demo"], m)
            recon_detail["demo"] = rl
            recon_loss = recon_loss + recon_weights.get("demo", 1.0) * rl

        if "dosing" in mod_data:
            m = mod_mask.get("dosing")
            rl = _mse_masked(recons["dosing"], mod_data["dosing"], m)
            recon_detail["dosing"] = rl
            recon_loss = recon_loss + recon_weights.get("dosing", 1.0) * rl

        if "pk_seq" in mod_data:
            # Reconstruction de la moyenne du profil (agrégée)
            m = mod_mask.get("pk_seq")
            # Target : moyenne temporelle du profil (Cmin/Cmean proxy)
            pk_seq_mean = mod_data["pk_seq"].mean(dim=1)   # (B, 2)
            rl = _mse_masked(recons["pk_agg"], pk_seq_mean, m)
            recon_detail["pk_agg"] = rl
            recon_loss = recon_loss + recon_weights.get("pk_agg", 2.0) * rl

        if "crrt_mic" in recons and "crrt_mic" in mod_data:
            m = mod_mask.get("crrt_mic")
            rl = _mse_masked(recons["crrt_mic"], mod_data["crrt_mic"], m)
            recon_detail["crrt_mic"] = rl
            recon_loss = recon_loss + recon_weights.get("crrt_mic", 0.5) * rl

        # -- 3) Prediction losses --
        pred_loss = torch.tensor(0.0, device=mu_moe.device)

        if "target_efficacy_binary" in targets:
            tgt = targets["target_efficacy_binary"]
            pred_loss = pred_loss + F.binary_cross_entropy(
                preds["efficacy"], tgt, reduction="mean"
            )

        if "target_neurotox" in targets:
            tgt = targets["target_neurotox"]
            pred_loss = pred_loss + F.mse_loss(preds["neurotox"], tgt)

        if "target_pkpd" in targets:
            tgt = targets["target_pkpd"]          # déjà /100 dans preprocessing
            pred_loss = pred_loss + F.mse_loss(preds["pkpd"], tgt)

        # -- 4) Total ELBO --
        elbo = recon_loss + beta * kl_loss + pred_weight * pred_loss

        return {
            "loss":       elbo,
            "recon_loss": recon_loss,
            "kl_loss":    kl_loss,
            "pred_loss":  pred_loss,
            **{f"recon_{k}": v for k, v in recon_detail.items()},
        }

    # ------------------------------------------------------------------
    # Inférence clinique : encoder + prédire sans reconstruction
    # ------------------------------------------------------------------
    @torch.no_grad()
    def predict(
        self,
        modality_data: Dict[str, torch.Tensor],
        modality_mask: Dict[str, torch.Tensor],
        seq_len: Optional[torch.Tensor] = None,
        n_samples: int = 50,
    ) -> Dict:
        """
        Monte Carlo sampling pour obtenir des intervalles de confiance.
        Retourne mediane + percentiles.
        """
        self.eval()
        samples = []
        for _ in range(n_samples):
            out = self.forward(modality_data, modality_mask, seq_len)
            samples.append({k: v.cpu() for k, v in out["preds"].items()})

        result = {}
        for k in samples[0]:
            stacked = torch.stack([s[k] for s in samples], dim=0)  # (n, B, dim)
            result[f"{k}_mean"]   = stacked.mean(dim=0)
            result[f"{k}_p2_5"]   = stacked.quantile(0.025, dim=0)
            result[f"{k}_p97_5"]  = stacked.quantile(0.975, dim=0)

        return result
