#!/bin/bash
# scripts/launch_streamlit.sh
# Lance l'application Streamlit céfépime — version congrès
# Usage: bash scripts/launch_streamlit.sh [--port 8501]

set -e
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"
PORT="${2:-8501}"

cd "$PROJECT_ROOT"

echo "===================================================="
echo " Céfépime — Recommandation Posologique (MMVAE-MoE)"
echo " Prototype de recherche | Non validé cliniquement"
echo "===================================================="
echo ""

# Vérifier les artefacts critiques
if [ ! -f "data/models/mmvae_best.pt" ]; then
    echo "[WARN] Checkpoint manquant: data/models/mmvae_best.pt"
    echo "       Lancer: python scripts/train_mmvae.py --epochs 30"
fi
if [ ! -f "data/processed/train_features.npz" ]; then
    echo "[WARN] Données non buildées — lancement auto..."
    .venv/bin/python scripts/build_processed_data.py
fi

echo "URL: http://localhost:${PORT}"
echo ""

.venv/bin/streamlit run src/app/app.py \
    --server.port "${PORT}" \
    --server.address localhost \
    --browser.gatherUsageStats false \
    --server.runOnSave false \
    --logger.level warning
