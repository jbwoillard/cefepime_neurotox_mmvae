#!/usr/bin/env python
"""
scripts/eval_mmvae.py
Évaluation MMVAE-MoE + calcul des métriques + visualisation latent (t-SNE / UMAP).
"""
from __future__ import annotations

import argparse
import logging
import sys
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import roc_auc_score, average_precision_score, mean_squared_error

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("eval_mmvae")

from src.data.dataset import CefepimeMultimodalDataset
from src.models.mmvae import MMVAEMoE

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--smoke",        action="store_true")
    p.add_argument("--checkpoint",   type=str, default=None)
    p.add_argument("--processed-dir",type=str, default=None)
    p.add_argument("--output-dir",   type=str, default=None)
    p.add_argument("--device",       type=str, default="auto")
    p.add_argument("--viz",          choices=["tsne", "umap"], default="umap")
    return p.parse_args()

def collect_latents_and_metrics(model, loader, device):
    """Collecte les embeddings latents, les targets et les prédictions."""
    model.eval()
    mus, tgt_eff, tgt_ntx, tgt_pkpd = [], [], [],[]
    pred_eff, pred_ntx, pred_pkpd = [], [],[]

    with torch.no_grad():
        for batch in loader:
            mod_data = {k: v.to(device) for k, v in batch["modality_data"].items()}
            mod_mask = {k: v.to(device) for k, v in batch["modality_mask"].items()}
            seq_len  = batch["seq_len"].to(device) if batch["seq_len"] is not None else None

            out = model(mod_data, mod_mask, seq_len)
            mus.append(out["mu_moe"].cpu().numpy())
            
            # Récupération des prédictions
            preds = out["preds"]
            pred_eff.append(preds["efficacy"].cpu().numpy()[:, 0]) # Index 0 = cible principale
            pred_ntx.append(preds["neurotox"].cpu().numpy()[:, 0])
            pred_pkpd.append(preds["pkpd"].cpu().numpy()[:, 0])

            # Récupération des vraies cibles
            tgts = batch["targets"]
            if "target_efficacy_binary" in tgts:
                tgt_eff.append(tgts["target_efficacy_binary"].numpy()[:, 0])
            if "target_neurotox" in tgts:
                tgt_ntx.append(tgts["target_neurotox"].numpy()[:, 0])
            if "target_pkpd" in tgts:
                tgt_pkpd.append(tgts["target_pkpd"].numpy()[:, 0])

    # Concaténation
    res = {
        "mus": np.concatenate(mus, axis=0),
        "tgt_eff": np.concatenate(tgt_eff, axis=0) if tgt_eff else None,
        "pred_eff": np.concatenate(pred_eff, axis=0) if pred_eff else None,
        "tgt_ntx": np.concatenate(tgt_ntx, axis=0) if tgt_ntx else None,
        "pred_ntx": np.concatenate(pred_ntx, axis=0) if pred_ntx else None,
        "tgt_pkpd": np.concatenate(tgt_pkpd, axis=0) if tgt_pkpd else None,
        "pred_pkpd": np.concatenate(pred_pkpd, axis=0) if pred_pkpd else None,
    }
    return res

def reduce_2d(mus: np.ndarray, method: str = "umap"):
    n = len(mus)
    reducer = None
    if method == "umap":
        try:
            import umap
            reducer = umap.UMAP(n_components=2, random_state=42, n_neighbors=min(15, n-1))
            xy = reducer.fit_transform(mus)
            return xy, reducer
        except ImportError:
            pass
    from sklearn.manifold import TSNE
    xy = TSNE(n_components=2, perplexity=min(30, n - 1), random_state=42).fit_transform(mus)
    return xy, None

def plot_latent(xy, color_vals, color_label, title, save_path):
    fig, ax = plt.subplots(figsize=(7, 5))
    sc = ax.scatter(xy[:, 0], xy[:, 1], c=color_vals, cmap="RdYlGn", alpha=0.7, s=30)
    plt.colorbar(sc, ax=ax, label=color_label)
    ax.set_title(title)
    plt.tight_layout()
    plt.savefig(save_path, dpi=100)
    plt.close()

def main():
    args = parse_args()
    processed_dir = Path(args.processed_dir) if args.processed_dir else PROJECT_ROOT / "data" / "processed"
    output_dir    = Path(args.output_dir) if args.output_dir else PROJECT_ROOT / "outputs"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    ckpt_path = Path(args.checkpoint) if args.checkpoint else (PROJECT_ROOT / "data" / "models" / "mmvae_best.pt")
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu") if args.device == "auto" else torch.device(args.device)

    # Load test data
    npz_path = processed_dir / "test_features.npz"
    feats = {k: v for k, v in np.load(npz_path, allow_pickle=True).items()}
    ds = CefepimeMultimodalDataset(feats)
    loader = DataLoader(ds, batch_size=len(ds), collate_fn=CefepimeMultimodalDataset.collate_fn)

    # Load model
    if not ckpt_path.exists():
        raise FileNotFoundError("Checkpoint absent. Lancez train_mmvae.py d'abord.")
    
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg  = ckpt.get("config", {})
    model = MMVAEMoE(
        latent_dim=cfg.get("latent_dim", 32),
        hidden_dims=cfg.get("hidden_dims",[128, 64]),
        gru_hidden=cfg.get("gru_hidden", 64),
        gru_layers=cfg.get("gru_layers", 2),
    ).to(device)
    model.load_state_dict(ckpt["state_dict"])

    # Collect predictions and targets
    res = collect_latents_and_metrics(model, loader, device)
    
    # ---------------------------------------------------------
    # CALCUL DES MÉTRIQUES (AUC-ROC, MSE)
    # ---------------------------------------------------------
    metrics = {
        "n_test": len(res["tgt_eff"]),
        "best_epoch": ckpt.get("epoch", "?"),
        "best_val_loss": round(ckpt.get("val_loss", 0.0), 4)
    }

    # AUC ROC Efficacité
    if len(np.unique(res["tgt_eff"])) > 1:
        metrics["auc_roc_efficacy"] = round(float(roc_auc_score(res["tgt_eff"], res["pred_eff"])), 4)
        metrics["ap_efficacy"]      = round(float(average_precision_score(res["tgt_eff"], res["pred_eff"])), 4)
    else:
        metrics["auc_roc_efficacy"] = 0.5
        metrics["ap_efficacy"]      = 0.5

    # MSE Neurotox & PKPD
    metrics["mse_neurotox"] = round(float(mean_squared_error(res["tgt_ntx"], res["pred_ntx"])), 5)
    metrics["mse_pkpd"]     = round(float(mean_squared_error(res["tgt_pkpd"], res["pred_pkpd"])), 5)

    # Sauvegarde JSON
    json_path = output_dir / "eval_metrics.json"
    with open(json_path, "w") as f:
        json.dump(metrics, f, indent=4)
    logger.info("Métriques sauvegardées dans %s : %s", json_path, metrics)

    # ---------------------------------------------------------
    # PLOTS UMAP
    # ---------------------------------------------------------

    xy, reducer = reduce_2d(res["mus"], args.viz)
    
    # Sauvegarde du nouveau traducteur UMAP pour l'application !
    if reducer is not None:
        import joblib
        artifacts_dir = PROJECT_ROOT / "data" / "artifacts"
        joblib.dump(reducer, artifacts_dir / "umap_reducer.joblib")
        logger.info("Modèle UMAP sauvegardé dans les artefacts.")

    plot_latent(xy, res["tgt_eff"], "Efficacy", f"Latent MMVAE-MoE — Efficacy", output_dir / f"latent_{args.viz}_efficacy.png")
    plot_latent(xy, res["tgt_ntx"], "Neurotox", f"Latent MMVAE-MoE — Neurotox", output_dir / f"latent_{args.viz}_neurotox.png")
    
    np.savez(output_dir / "latent_umap_data.npz", xy=xy, efficacy=res["tgt_eff"], neurotox=res["tgt_ntx"])

    print(f"OK: AUC={metrics.get('auc_roc_efficacy', 0.5)} | JSON généré.")
    return 0

if __name__ == "__main__":
    sys.exit(main())