"""
src/data/dataset.py
Dataset PyTorch multimodal pour MMVAE-MoE.
Gère les modalités manquantes via modality_masks.
"""
from __future__ import annotations

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

logger = logging.getLogger(__name__)

# Noms des modalités (experts) disponibles
MODALITY_NAMES = [
    "pk_seq",     # A — série PK (GRU encoder)
    "renal",      # B — fonction rénale
    "demo",       # C — démographie
    "dosing",     # D — schéma posologique
    "crrt",       # D2 — CRRT
    "mic",        # F — MIC
]


class CefepimeMultimodalDataset(Dataset):
    """
    Dataset multimodal PyTorch.
    Chaque item contient :
      - modality_data: dict modality_name -> Tensor
      - modality_mask: dict modality_name -> bool (True si disponible)
      - targets: dict target_name -> Tensor
      - metadata: dict (ID, seq_len...)
    """

    def __init__(
        self,
        features: Dict[str, np.ndarray],
        modality_masks: Optional[Dict[str, np.ndarray]] = None,
        available_modalities: Optional[List[str]] = None,
    ):
        """
        Args:
            features: sortie de CefepimePreprocessor.transform()
            modality_masks: (N,) bool arrays par modalité ; None = toutes dispo
            available_modalities: sous-ensemble de MODALITY_NAMES à utiliser
        """
        self.features = features
        self.N = len(features.get("IDs", features.get("demo",
                                  features.get("renal", next(iter(features.values()))))))

        self.available_modalities = available_modalities or MODALITY_NAMES

        # Masks de modalités : (N,) bool, True = disponible
        if modality_masks is not None:
            self.masks = modality_masks
        else:
            self.masks = {
                m: np.ones(self.N, dtype=bool)
                for m in self.available_modalities
                if m in features
            }

    def __len__(self) -> int:
        return self.N

    def __getitem__(self, idx: int) -> Dict:
        item: Dict = {}

        # Données de modalités
        mod_data = {}
        mod_mask = {}
        for m in self.available_modalities:
            if m not in self.features:
                mod_data[m] = torch.zeros(1, dtype=torch.float32)
                mod_mask[m] = False
                continue

            arr = self.features[m][idx]
            mod_data[m] = torch.tensor(arr, dtype=torch.float32)
            mod_mask[m] = bool(self.masks.get(m, np.ones(self.N, dtype=bool))[idx])

        item["modality_data"] = mod_data
        item["modality_mask"] = mod_mask

        # Séquences : longueur réelle
        if "seq_len" in self.features:
            item["seq_len"] = int(self.features["seq_len"][idx])

        # Targets
        targets = {}
        for k in ["target_efficacy_binary", "target_pkpd", "target_neurotox",
                  "exposure", "pk_individual"]:
            if k in self.features:
                targets[k] = torch.tensor(
                    self.features[k][idx], dtype=torch.float32
                )
        item["targets"] = targets

        # Metadata
        item["metadata"] = {
            "ID": int(self.features["IDs"][idx]) if "IDs" in self.features else idx,
        }

        return item

    @staticmethod
    def collate_fn(batch: List[Dict]) -> Dict:
        """Collate une liste d'items en batch tensors."""
        from torch.utils.data.dataloader import default_collate

        # Empiler modality_data par clé
        mod_keys = list(batch[0]["modality_data"].keys())
        mod_data_batch = {
            k: torch.stack([b["modality_data"][k] for b in batch])
            for k in mod_keys
        }

        # Empiler modality_mask par clé (bool -> float pour matmul)
        mod_mask_batch = {
            k: torch.tensor([b["modality_mask"][k] for b in batch], dtype=torch.bool)
            for k in mod_keys
        }

        # Targets
        tgt_keys = list(batch[0]["targets"].keys())
        targets_batch = {}
        for k in tgt_keys:
            if batch[0]["targets"][k] is not None:
                targets_batch[k] = torch.stack([b["targets"][k] for b in batch])

        # Seq lengths
        seq_lens = None
        if "seq_len" in batch[0]:
            seq_lens = torch.tensor([b["seq_len"] for b in batch], dtype=torch.long)

        # IDs
        ids = [b["metadata"]["ID"] for b in batch]

        return {
            "modality_data": mod_data_batch,
            "modality_mask": mod_mask_batch,
            "targets": targets_batch,
            "seq_len": seq_lens,
            "IDs": ids,
        }
