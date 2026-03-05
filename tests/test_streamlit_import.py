"""
tests/test_streamlit_import.py
Vérifie que l'app Streamlit peut être importée sans crash.
"""
import sys
import importlib
from pathlib import Path
import unittest.mock as mock

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


def test_streamlit_import():
    """L'app peut être importée sans crash."""
    # Mock streamlit pour éviter d'avoir besoin d'un serveur
    with mock.patch.dict("sys.modules", {
        "streamlit": mock.MagicMock(),
    }):
        try:
            import src.app.app as app_module
            assert hasattr(app_module, "main"), "Fonction main() manquante dans app.py"
        except ImportError as e:
            raise ImportError(f"Import app.py échoué: {e}") from e


def test_app_dependencies_importable():
    """Les dépendances de l'app sont importables."""
    modules = [
        "src.models.mmvae",
        "src.recommendation.engine",
        "src.tdm.interfaces",
        "src.tdm.mapbe_r_bridge",
    ]
    for m in modules:
        try:
            importlib.import_module(m)
        except ImportError as e:
            raise ImportError(f"Module {m!r} non importable: {e}") from e


def test_streamlit_installed():
    """Streamlit est installé."""
    import streamlit
    assert streamlit.__version__


def test_torch_available():
    """PyTorch est disponible."""
    import torch
    assert torch.__version__


def test_model_instantiation():
    """Le modèle MMVAE peut être instancié."""
    from src.models.mmvae import MMVAEMoE
    m = MMVAEMoE()
    n_params = sum(p.numel() for p in m.parameters())
    assert n_params > 0


def test_pk_simulator_importable():
    """Le simulateur PK est importable."""
    from src.app.pk_simulator import compute_typical_pk, simulate_regimen, compute_pkpd_metrics
    pk = compute_typical_pk(80, 65, 170, 90.0, 0.0, 0.0)
    assert pk["CL"] > 0
    assert pk["V1"] > 0


def test_pk_simulator_results():
    """Le simulateur PK produit des résultats cohérents."""
    from src.app.pk_simulator import compute_typical_pk, simulate_regimen, compute_pkpd_metrics
    pk = compute_typical_pk(80, 65, 170, 90.0, 0.0, 0.0)
    t, cp = simulate_regimen(2000, 8, 0.5, pk, n_days=2.0)
    assert len(t) > 0
    assert max(cp) > 0
    assert max(cp) < 2000   # concentration max raisonnable pour 2g IV
    m = compute_pkpd_metrics(cp, t, mic=4.0)
    assert 0 <= m["fT_gt_MIC_pct"] <= 100
    assert 0 <= m["fT_gt_4MIC_pct"] <= 100


def test_pk_crrt_reduces_cl():
    """CRRT réduit CL par rapport au patient normal."""
    from src.app.pk_simulator import compute_typical_pk
    pk_normal = compute_typical_pk(80, 65, 170, 90.0, 0.0, 0.0)
    pk_crrt   = compute_typical_pk(80, 65, 170, 500.0, 0.0, 1.0)  # CRRT=1, SCR élevée
    assert pk_crrt["CL"] < pk_normal["CL"]


def test_plotly_importable():
    """Plotly est importable."""
    import plotly.graph_objects as go
    import plotly.express as px
    fig = go.Figure()
    assert fig is not None
