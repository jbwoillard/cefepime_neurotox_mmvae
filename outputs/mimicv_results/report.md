# Rapport Pipeline MIMIC-IV Cefepime

Généré: 2026-02-26T17:24:41
Mode: FULL

## 1. Population
- **Épisodes cefepime (total)**: 53369
- **Patients uniques**: 26340
- Source emar: 28085
- Source prescription: 25284
- **Cohorte eligible_exposure=1**: 30813 (durée ≥48h OU n_doses ≥3)
- **Confounders neurologiques (neuro_confounder_flag=1)**: 6257
- **Cohorte filtrée** (eligible=1 ET confounders=0): 26051

## 2. Couverture des covariables
- Poids (WT_kg): 40504/53369 (75.9%)
- Âge (AGE_y): 53369/53369 (100.0%)
- Créatinine: 53364/53369 (100.0%)
- CLCR (TBW): 40503/53369 (75.9%)
- MIC: 9454/53369 (17.7%)

## 3. Qualité / Fallbacks
- tinf imputée (défaut): 53369/53369 (100.0%)
- ii inférée (pas de 2ème dose): 130/53369 (0.2%)
- Poids manquant: 12865/53369 (24.1%)
- Unité SCr inconnue: 5/53369 (0.0%)
- MIC manquante: 43915/53369 (82.3%)

## 4. Labels neurotox — Prévalence par définition

### 4a. Labels ICD (discharge diagnoses — 'weak label')
- **neurotox_icd_strict** (G40*/R56*/G41*) = 1: 2169 épisodes (100.0%)
- **neurotox_icd_intermediate** (+G93.4*/G92*/myoclonus) = 1: 8134 épisodes
- **neurotox_label** (legacy large) = 1: 9969 épisodes

### 4b. Proxy temporel post-cefepime [+6h, +96h]
- **neurotox_post_cefepime_proxy** (AED OU benzo IV new start) = 1: 11246
  - Proxy A (AED new start): 5279 épisodes
  - Proxy C (Benzo IV new start): 6984 épisodes
  - Proxy B (EEG hadm-level): 55 épisodes (sans timestamp précis)
  - Coverage proxy (non-NA): 53369/53369 (100.0%)

### 4c. Avertissements définitions
- **neurotox_icd_strict**: haute spécificité (crises convulsives/SE), sensibilité réduite
- **neurotox_icd_intermediate**: compromis spec/sensibilité (+encéphalopathie métabolique)
- **neurotox_post_cefepime_proxy**: plausibilité temporelle ↑ MAIS confondeurs non contrôlés
  (ex: initiation AED pour autre raison que cefepime; crises préexistantes non documentées)
- **Label ICD = 'weak label'** : non timestampé, biais de codage, manque sensibilité

## 5. Posologie initiale
- dose_per_admin_mg_init: median=2000.00, IQR [2000.00–2000.00], min=100.00, max=3000.00
- ii_h_init: median=12.00, IQR [8.00–24.00], min=1.00, max=47.87
- tinf_h_init: median=0.50, IQR [0.50–0.50], min=0.50, max=0.50
- dose_daily_mg_init: median=3966.94, IQR [2000.00–5977.58], min=100.00, max=24000.00
  - short_0.5h: 53369 (100.0%)

## 6. Posologie recommandée
- dose_per_admin_mg_best: median=250.00, IQR [250.00–500.00], min=250.00, max=2500.00
- ii_h_best: median=24.00, IQR [12.00–36.00], min=6.00, max=48.00
- tinf_h_best: median=3.00, IQR [1.00–24.00], min=0.50, max=24.00
- dose_daily_mg_best: median=500.00, IQR [250.00–666.67], min=125.00, max=2000.00
  - continuous_24h: 22106 (41.4%)
  - extended_3h: 11457 (21.5%)
  - short_1.0h: 9996 (18.7%)
  - short_0.5h: 9810 (18.4%)

## 7. Prédictions PK/PD sous posologie initiale
- Cmin_pred_init: median=24.99, IQR [12.00–45.81], min=0.00, max=1094.17
- Cmean_pred_init: median=59.20, IQR [39.94–86.20], min=1.39, max=1221.69
- fT_gt_MIC_pct_init: median=100.00, IQR [61.30–100.00], min=0.00, max=100.00

## 8. Prédictions PK/PD sous posologie recommandée
- Cmin_pred_best: median=4.67, IQR [2.13–9.00], min=0.00, max=80.04
- Cmean_pred_best: median=7.34, IQR [3.94–12.89], min=0.01, max=102.47
- fT_gt_MIC_pct_best: median=100.00, IQR [0.00–100.00], min=0.00, max=100.00
- neurotox_risk_pred_best: median=0.15, IQR [0.13–0.17], min=0.05, max=0.20
- score_best: median=1.23, IQR [1.21–1.25], min=1.01, max=1.37

## 9. Efficacité
- efficacy_label=1 (survie): 44972 épisodes

## 10. Avertissements méthodologiques
- **Label ICD neurotox**: discharge codes non timestampés → 'weak label' pour causalité cefepime.
  Préférer neurotox_icd_strict (convulsions/SE) pour haute spécificité.
- **MIC**: majorité des cas MIC non disponible → fallback MIC=1.0 µg/mL (EUCAST S ≤ 8).
- **Proxy efficacité**: survie hospitalière (hospital_expire_flag=0). Confondeur sévérité ++.
- **Pas de TDM**: concentrations prédites par PK simulateur (paramètres typiques, ETAs=0).
- **CRRT**: données ICU absentes → CRRT=0 pour tous.
- **Poids**: si absent (OMR), fallback 70 kg.
- **Modèle MMVAE**: entraîné sur données simulées (PK synthétiques). Validation clinique requise.
- **Proxy temporel**: plausibilité causale améliorée mais confondeurs non totalement contrôlés.
- **neuro_confounder_flag**: ICD de la même hospitalisation → ne distingue pas pré-existant vs incident.
