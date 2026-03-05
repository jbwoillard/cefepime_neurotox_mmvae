Tu travailles dans mon repo local (projet céfépime : MMVAE-MoE + TDM/MAP-BE + Streamlit).

MISSION
Créer (ou réécrire) un README.md COMPLET, EXÉCUTABLE, orienté utilisateur/développeur, basé sur l’état RÉEL du code présent dans le repo.

IMPORTANT
- Ne pas inventer des scripts, fichiers, options CLI ou fonctionnalités.
- Le README doit refléter ce qui existe réellement dans le repo (scripts, chemins, commandes, artefacts).
- Si une fonctionnalité est partielle / MVP / smoke test seulement, l’indiquer clairement.
- Le README doit être utile pour :
  1) installation locale,
  2) entraînement,
  3) évaluation,
  4) lancement Streamlit,
  5) démo congrès,
  6) debug de base.

MODE DE TRAVAIL (OBLIGATOIRE)
1) Scanner l’arborescence réelle du repo
2) Identifier scripts, configs, modules, dossier data/outputs, requirements/pyproject
3) Lire les `--help` des scripts Python clés (train/eval/build/launch si dispo)
4) Vérifier les commandes réellement exécutables (au moins smoke)
5) Ensuite seulement rédiger le README
6) Sauvegarder le résultat dans `README.md`

Si certains éléments sont absents/incomplets :
- ne pas halluciner
- documenter comme “TODO / Limitation actuelle”

SECTIONS OBLIGATOIRES DU README

1. Titre + résumé du projet
- ce que fait le projet (recommandation posologique céfépime)
- statut (prototype de recherche / non validé cliniquement)

2. Fonctionnalités actuelles (réelles)
- MMVAE-MoE (si présent)
- pipeline preprocessing
- entraînement / évaluation
- TDM / MAP-BE via bridge R (si présent et fonctionnel)
- app Streamlit (si présente)
- recommandation posologique (si présente)
- préciser ce qui est MVP / smoke / expérimental

3. Architecture du projet (arborescence)
- afficher l’arborescence utile
- expliquer brièvement les dossiers principaux (`src/`, `scripts/`, `r/`, `data/`, `outputs/`, `tests/`, etc.)

4. Prérequis
- Python (version)
- R (si nécessaire)
- packages système éventuels
- mrgsolve/mapbayr (si utilisés)
- Streamlit / PyTorch (si utilisés)
- préciser Mac/Linux/Windows (si info dispo)

5. Installation (pas à pas)
- création venv
- activation
- installation dépendances Python (`requirements.txt` ou `pyproject.toml`)
- dépendances R (si bridge mapbayr)
- vérifications rapides (`python --version`, imports, etc.)

6. Données d’entrée
- description du CSV de simulation (colonnes principales)
- où placer le CSV
- taille / mémoire / conseils
- distinction données brutes vs données processed

7. Pipeline d’utilisation (commandes réelles)
Créer une section “Quickstart” avec commandes réellement valides, dans l’ordre :
- build_processed_data.py (si présent)
- train_mmvae.py (avec options réelles `--help`)
- eval_mmvae.py (avec options réelles)
- launch_streamlit.sh (si présent)
- préciser mode smoke vs mode réel

⚠️ IMPORTANT : utiliser les VRAIES options CLI (ex: `--batch-size`, `--output-dir`, etc.), pas des noms inventés.

8. Exemples de commandes (copier-coller)
Inclure au minimum :
- mini smoke test
- entraînement réel (exemple)
- évaluation
- lancement app Streamlit
- (si dispo) démo MAP-BE / recommandation

9. Description de l’app Streamlit
- fonctionnalités UI actuelles
- mode a priori / a posteriori (si présent)
- limites/fallback si MAP-BE échoue
- captures non obligatoires (si pas disponibles)

10. Anti-data leakage / méthodologie (résumé)
- split par ID
- distinction inputs observables vs outcomes
- mode déploiement vs mode recherche/génératif
- rappeler que certaines variables (`efficacy_*`, `%fT*`, `neurotox_prob`) sont des outcomes/dérivées

11. Tests / validation
- commandes de smoke tests disponibles (pytest ou scripts)
- ce que valident les tests
- comment interpréter un échec

12. Sorties / artefacts générés
- checkpoints
- métriques
- plots (latent / eval)
- scalers/encoders
- outputs demo (si présent)

13. Dépannage (FAQ courte)
Inclure au moins des cas fréquents :
- `ModuleNotFoundError: torch`
- `zsh: command not found: streamlit`
- erreurs d’arguments CLI (`--run-dir` vs `--output-dir`, `--batch` vs `--batch-size`)
- script introuvable (`No such file or directory`)
- problème mapbayr / Rscript (si applicable)

14. Limites actuelles
- prototype de recherche
- non validé cliniquement
- qualité dépend de l’entraînement réel
- performances/temps CPU
- robustesse MAP-BE / TDM selon environnement

15. Roadmap courte (optionnelle mais utile)
- optimisation MMVAE multi-run
- score composite recon + downstream
- amélioration UI démo congrès
- packaging demo pack
- validation externe

16. Licence / usage (si info dispo)
- si pas de licence explicite, l’indiquer

EXIGENCES DE QUALITÉ DU README
- Markdown propre, lisible
- sections claires
- commandes en code blocks
- ton technique/pro, concis
- refléter l’état réel du repo
- ne pas masquer les limites

BONUS (si possible)
- Ajouter une section “Commandes de démo congrès”
- Ajouter un tableau “scripts -> rôle -> commande exemple”
- Ajouter une checklist “avant démo” (venv actif, checkpoint présent, streamlit ok)

DÉMARRAGE IMMÉDIAT
Commence par auditer le repo, tester `--help` des scripts clés, puis rédige `README.md`.