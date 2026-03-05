#!/usr/bin/env python
"""
scripts/build_processed_data.py
Construit les données preprocessées train/val/test.
Split par patient ID — jamais par ligne temporelle.

Usage:
    python scripts/build_processed_data.py [--smoke] [--config {A,B}]
"""
import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("build_processed_data")

from src.data.preprocessing import CefepimePreprocessor, split_patient_ids


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--smoke", action="store_true",
                   help="Mode smoke: 50 patients seulement")
    p.add_argument("--config", choices=["A", "B"], default="A",
                   help="A=déploiement, B=recherche")
    p.add_argument("--csv", type=str, default=None,
                   help="Chemin CSV (défaut: data/raw/...)")
    p.add_argument("--max-seq-len", type=int, default=96)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def verify_no_id_leakage(splits: dict):
    train_ids = set(splits["train_ids"])
    val_ids   = set(splits["val_ids"])
    test_ids  = set(splits["test_ids"])

    assert len(train_ids & val_ids)  == 0, "FUITE: IDs train/val partagés!"
    assert len(train_ids & test_ids) == 0, "FUITE: IDs train/test partagés!"
    assert len(val_ids   & test_ids) == 0, "FUITE: IDs val/test partagés!"

    total = len(train_ids) + len(val_ids) + len(test_ids)
    logger.info("Check anti-leakage OK: %d IDs uniques répartis train=%d val=%d test=%d",
                total, len(train_ids), len(val_ids), len(test_ids))


def main():
    args = parse_args()

    # Chemins
    raw_dir     = PROJECT_ROOT / "data" / "raw"
    processed_dir = PROJECT_ROOT / "data" / "processed"
    artifacts_dir = PROJECT_ROOT / "data" / "artifacts"
    processed_dir.mkdir(parents=True, exist_ok=True)
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    csv_path = Path(args.csv) if args.csv else (
        raw_dir / ("test_cefepime_simulated_profiles_dataset.csv"
                   if args.smoke else "cefepime_simulated_profiles_dataset.csv")
    )
    if not csv_path.exists():
        # Fallback sur test CSV
        csv_path = raw_dir / "test_cefepime_simulated_profiles_dataset.csv"
        if not csv_path.exists():
            raise FileNotFoundError(f"CSV introuvable: {csv_path}")

    logger.info("Lecture CSV: %s", csv_path)

    # Lecture CSV (chunked si grand)
    if args.smoke:
        # Mode smoke: prend les 20 premiers patients de la CSV principale
        smoke_csv = raw_dir / "cefepime_simulated_profiles_dataset.csv"
        if smoke_csv.exists():
            csv_path = smoke_csv
        df = pd.read_csv(csv_path, nrows=None)
        unique_ids = df["ID"].unique()[:20]
        df = df[df["ID"].isin(unique_ids)]
        logger.info("Mode smoke: %d patients, %d lignes", len(unique_ids), len(df))
    else:
        # Lecture par chunks pour grands CSV (187 MB)
        chunks = []
        for chunk in pd.read_csv(csv_path, chunksize=100_000):
            chunks.append(chunk)
        df = pd.concat(chunks, ignore_index=True)
        logger.info("CSV chargé: %d lignes, %d patients",
                    len(df), df["ID"].nunique())

    # Split par ID
    all_ids = df["ID"].values
    train_ids, val_ids, test_ids = split_patient_ids(
        all_ids, train_frac=0.70, val_frac=0.15, seed=args.seed
    )

    splits = {
        "train_ids": train_ids.tolist(),
        "val_ids":   val_ids.tolist(),
        "test_ids":  test_ids.tolist(),
    }
    verify_no_id_leakage(splits)

    # Sauvegarder le split
    with open(processed_dir / "splits.json", "w") as f:
        json.dump(splits, f, indent=2)
    logger.info("Split sauvegardé: data/processed/splits.json")

    df_train = df[df["ID"].isin(train_ids)]
    df_val   = df[df["ID"].isin(val_ids)]
    df_test  = df[df["ID"].isin(test_ids)]

    logger.info("Train: %d patients | Val: %d patients | Test: %d patients",
                len(train_ids), len(val_ids), len(test_ids))

    # Preprocessing
    prep = CefepimePreprocessor(
        artifacts_dir=artifacts_dir,
        max_seq_len=args.max_seq_len,
        config=args.config,
    )

    logger.info("Fit + transform train...")
    train_features = prep.fit_transform(df_train)

    logger.info("Transform val...")
    val_features   = prep.transform(df_val,  split="val")

    logger.info("Transform test...")
    test_features  = prep.transform(df_test, split="test")

    # Sauvegarder les features (format numpy .npz)
    for split_name, feats in [
        ("train", train_features),
        ("val",   val_features),
        ("test",  test_features),
    ]:
        out_path = processed_dir / f"{split_name}_features.npz"
        np.savez_compressed(out_path, **feats)
        logger.info("Saved: %s (%d patients)", out_path,
                    feats.get("IDs", np.array([])).shape[0])

    # Résumé
    logger.info("=== Pipeline data OK ===")
    logger.info("Features train: %s", {k: v.shape for k, v in train_features.items()})

    print("OK: Pipeline data terminé")
    return 0


if __name__ == "__main__":
    sys.exit(main())
