"""
conftest.py — Configuration pytest pour le projet cefepime.
Import torch en premier pour éviter les conflits d'assertion rewriting.
"""
import sys
from pathlib import Path

# Assurer que le projet est dans le path
PROJECT_ROOT = Path(__file__).parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Pre-import torch pour éviter les conflits d'initialisation
# (torch.overrides conflict avec pytest assertion rewriting sous Python 3.10)
try:
    import torch  # noqa: F401
except Exception:
    pass
