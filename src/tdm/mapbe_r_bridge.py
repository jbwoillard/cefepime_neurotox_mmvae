"""
src/tdm/mapbe_r_bridge.py
Bridge Python -> Rscript -> mapbayr -> Python.
Utilise subprocess + fichiers temporaires JSON.
"""
from __future__ import annotations

import json
import logging
import os
import subprocess
import tempfile
from pathlib import Path
from typing import Optional

from src.tdm.interfaces import (
    MapBEInput, MapBEResult, PKIndividual
)

logger = logging.getLogger(__name__)

# Chemin par défaut du script R (résolu relativement à ce fichier)
_THIS_DIR = Path(__file__).parent
_PROJECT_ROOT = _THIS_DIR.parent.parent
_DEFAULT_R_SCRIPT = _PROJECT_ROOT / "r" / "mapbe_bridge_cefepime.R"


class MapBERBridge:
    """
    Appelle r/mapbe_bridge_cefepime.R via subprocess.
    Thread-safe (chaque appel utilise des fichiers temporaires uniques).
    """

    def __init__(
        self,
        r_script_path: Optional[Path] = None,
        rscript_executable: str = "Rscript",
        timeout_s: int = 120,
    ):
        self.r_script = Path(r_script_path) if r_script_path else _DEFAULT_R_SCRIPT
        self.rscript = rscript_executable
        self.timeout = timeout_s

        if not self.r_script.exists():
            raise FileNotFoundError(f"R script introuvable: {self.r_script}")

    # ------------------------------------------------------------------
    def run(self, inp: MapBEInput) -> MapBEResult:
        """Lance l'estimation MAP-BE et retourne un MapBEResult structuré."""
        inp_dict = inp.to_dict()

        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".json", delete=False, prefix="mapbe_in_"
        ) as f_in:
            json.dump(inp_dict, f_in)
            in_path = f_in.name

        out_path = in_path.replace("mapbe_in_", "mapbe_out_")

        try:
            result = self._call_rscript(in_path, out_path)
        finally:
            for p in [in_path]:
                try:
                    os.unlink(p)
                except OSError:
                    pass

        try:
            os.unlink(out_path)
        except OSError:
            pass

        return result

    # ------------------------------------------------------------------
    def _call_rscript(self, in_path: str, out_path: str) -> MapBEResult:
        cmd = [self.rscript, str(self.r_script), in_path, out_path]
        logger.debug("Calling Rscript: %s", " ".join(cmd))

        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=self.timeout,
            )
        except subprocess.TimeoutExpired:
            return MapBEResult.error(
                f"Rscript timeout après {self.timeout}s"
            )
        except FileNotFoundError:
            return MapBEResult.error(
                f"Rscript introuvable: '{self.rscript}'. "
                "Vérifier que R est installé et dans le PATH."
            )

        # Log stderr de R
        if proc.stderr:
            for line in proc.stderr.strip().splitlines():
                logger.debug("[R] %s", line)

        if proc.returncode != 0:
            stderr_tail = proc.stderr[-2000:] if proc.stderr else "(vide)"
            return MapBEResult.error(
                f"Rscript a retourné code={proc.returncode}.\n"
                f"stderr (tail):\n{stderr_tail}"
            )

        # Lire output JSON
        if not os.path.exists(out_path):
            return MapBEResult.error(
                f"Fichier output absent: {out_path}\n"
                f"stderr:\n{proc.stderr[-1000:]}"
            )

        try:
            with open(out_path, "r") as f:
                raw = json.load(f)
        except (json.JSONDecodeError, OSError) as e:
            return MapBEResult.error(f"Lecture JSON output échouée: {e}")

        return self._parse_output(raw)

    # ------------------------------------------------------------------
    @staticmethod
    def _parse_output(raw: dict) -> MapBEResult:
        status = raw.get("status", "error")
        message = raw.get("message", "")

        if status != "ok":
            return MapBEResult.error(message or "Statut inconnu depuis R")

        # pk_individual
        pk_raw = raw.get("pk_individual") or {}
        pk = PKIndividual(
            CL=float(pk_raw.get("CL", 0)),
            V1=float(pk_raw.get("V1", 0)),
            V2=float(pk_raw.get("V2", 0)),
            Q=float(pk_raw.get("Q", 0)),
        )

        # eta_map
        eta_raw = raw.get("eta_map") or {}
        eta_map = {k: float(v) for k, v in eta_raw.items()}

        # profils
        pred = raw.get("pred_profile")
        apriori = raw.get("pred_profile_apriori")

        diag = raw.get("diagnostics") or {}

        return MapBEResult(
            status="ok",
            message=message,
            pk_individual=pk,
            eta_map=eta_map,
            pred_profile=pred,
            pred_profile_apriori=apriori,
            diagnostics=diag,
        )
