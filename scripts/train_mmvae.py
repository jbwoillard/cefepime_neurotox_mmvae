#!/usr/bin/env python
"""
scripts/train_mmvae.py
Entraînement MMVAE-MoE.

Usage:
    python scripts/train_mmvae.py --smoke          # 1 epoch, mini-batch, rapide
    python scripts/train_mmvae.py --epochs 30      # entraînement complet
"""
from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("train_mmvae")

from src.data.dataset import CefepimeMultimodalDataset
from src.models.mmvae import MMVAEMoE


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--smoke",     action="store_true", help="1 epoch, premier mini-batch")
    p.add_argument("--epochs",    type=int,   default=30)
    p.add_argument("--batch-size",type=int,   default=32)
    p.add_argument("--lr",        type=float, default=1e-3)
    p.add_argument("--latent-dim",type=int,   default=32)
    p.add_argument("--beta",      type=float, default=1.0, help="KL weight")
    p.add_argument("--seed",      type=int,   default=42)
    p.add_argument("--processed-dir", type=str, default=None)
    p.add_argument("--output-dir",    type=str, default=None)
    p.add_argument("--device",    type=str,   default="auto")
    return p.parse_args()


def load_features(processed_dir: Path, split: str) -> dict:
    npz_path = processed_dir / f"{split}_features.npz"
    if not npz_path.exists():
        raise FileNotFoundError(f"Features introuvables: {npz_path}")
    data = np.load(npz_path, allow_pickle=True)
    return {k: data[k] for k in data.files}


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    # Paths
    processed_dir = Path(args.processed_dir) if args.processed_dir \
                    else PROJECT_ROOT / "data" / "processed"
    output_dir = Path(args.output_dir) if args.output_dir \
                 else PROJECT_ROOT / "data" / "models"
    output_dir.mkdir(parents=True, exist_ok=True)

    # Device
    if args.device == "auto":
        device = torch.device("mps" if torch.backends.mps.is_available()
                              else "cuda" if torch.cuda.is_available()
                              else "cpu")
    else:
        device = torch.device(args.device)
    logger.info("Device: %s", device)

    # Data
    logger.info("Chargement features depuis %s", processed_dir)
    try:
        train_feats = load_features(processed_dir, "train")
        val_feats   = load_features(processed_dir, "val")
    except FileNotFoundError:
        logger.warning("Features manquantes — lancement build_processed_data --smoke")
        ret = os.system(f"{sys.executable} {PROJECT_ROOT}/scripts/build_processed_data.py --smoke")
        if ret != 0:
            raise RuntimeError("build_processed_data --smoke a échoué")
        train_feats = load_features(processed_dir, "train")
        val_feats   = load_features(processed_dir, "val")

    train_ds = CefepimeMultimodalDataset(train_feats)
    val_ds   = CefepimeMultimodalDataset(val_feats)

    bs = min(args.batch_size, len(train_ds))
    train_loader = DataLoader(
        train_ds, batch_size=bs, shuffle=True,
        collate_fn=CefepimeMultimodalDataset.collate_fn,
        drop_last=False,
    )
    val_loader = DataLoader(
        val_ds, batch_size=bs, shuffle=False,
        collate_fn=CefepimeMultimodalDataset.collate_fn,
    )
    logger.info("Train: %d samples | Val: %d samples", len(train_ds), len(val_ds))

    # Modèle
    model = MMVAEMoE(
        latent_dim=args.latent_dim,
        hidden_dims=[128, 64],
        gru_hidden=64,
        gru_layers=2,
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info("Modèle MMVAE-MoE: %d paramètres", n_params)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=1e-5
    )

    n_epochs = 1 if args.smoke else args.epochs
    best_val_loss = float("inf")
    history = []

    for epoch in range(1, n_epochs + 1):
        # ---- Train ----
        model.train()
        train_losses = []

        for batch_idx, batch in enumerate(train_loader):
            # Move to device
            mod_data = {k: v.to(device) for k, v in batch["modality_data"].items()}
            mod_mask = {k: v.to(device) for k, v in batch["modality_mask"].items()}
            targets  = {k: v.to(device) for k, v in batch["targets"].items()}
            seq_len  = batch["seq_len"].to(device) if batch["seq_len"] is not None else None

            batch_dev = {
                "modality_data": mod_data,
                "modality_mask": mod_mask,
                "targets":       targets,
            }

            optimizer.zero_grad()
            outputs = model(mod_data, mod_mask, seq_len)
            losses  = model.compute_loss(batch_dev, outputs, beta=args.beta)
            loss    = losses["loss"]

            if torch.isnan(loss):
                logger.warning("NaN loss à epoch %d batch %d — skipped", epoch, batch_idx)
                continue

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            train_losses.append(loss.item())

            if args.smoke and batch_idx == 0:
                logger.info("Smoke: 1 batch traité OK. loss=%.4f recon=%.4f kl=%.4f pred=%.4f",
                            losses["loss"].item(),
                            losses["recon_loss"].item(),
                            losses["kl_loss"].item(),
                            losses["pred_loss"].item())
                break

        scheduler.step()

        mean_train = np.mean(train_losses) if train_losses else float("nan")

        # ---- Val ----
        model.eval()
        val_losses = []
        with torch.no_grad():
            for batch in val_loader:
                mod_data = {k: v.to(device) for k, v in batch["modality_data"].items()}
                mod_mask = {k: v.to(device) for k, v in batch["modality_mask"].items()}
                targets  = {k: v.to(device) for k, v in batch["targets"].items()}
                seq_len  = batch["seq_len"].to(device) if batch["seq_len"] is not None else None
                batch_dev = {"modality_data": mod_data,
                             "modality_mask": mod_mask, "targets": targets}
                outputs = model(mod_data, mod_mask, seq_len)
                losses  = model.compute_loss(batch_dev, outputs, beta=args.beta)
                val_losses.append(losses["loss"].item())

        mean_val = np.mean(val_losses) if val_losses else float("nan")
        logger.info("Epoch %3d/%d — train=%.4f val=%.4f",
                    epoch, n_epochs, mean_train, mean_val)

        history.append({"epoch": epoch, "train": mean_train, "val": mean_val})

        # Checkpoint
        if mean_val < best_val_loss:
            best_val_loss = mean_val
            ckpt_path = output_dir / "mmvae_best.pt"
            torch.save({
                "epoch":      epoch,
                "state_dict": model.state_dict(),
                "optimizer":  optimizer.state_dict(),
                "val_loss":   best_val_loss,
                "config": {
                    "latent_dim":  args.latent_dim,
                    "hidden_dims": [128, 64],
                    "gru_hidden":  64,
                    "gru_layers":  2,
                },
            }, ckpt_path)

    # Dernier checkpoint
    last_ckpt = output_dir / "mmvae_last.pt"
    torch.save({"state_dict": model.state_dict(), "history": history}, last_ckpt)

    logger.info("=== Entraînement terminé ===")
    logger.info("Best val loss: %.4f — checkpoint: %s", best_val_loss,
                output_dir / "mmvae_best.pt")

    print(f"OK: train={mean_train:.4f} val={mean_val:.4f} checkpoint={last_ckpt}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
