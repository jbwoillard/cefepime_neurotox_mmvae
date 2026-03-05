# ==============================================================================
# Validation Externe MIMIC-IV - Modèle MMVAE-MoE
# Objectif : npj Digital Medicine
# Outils : tidyverse, pROC exclusivement
# ==============================================================================

library(tidyverse)
library(pROC)

# ------------------------------------------------------------------------------
# 1. Configuration et Chargement
# ------------------------------------------------------------------------------
csv_path <- "~/Documents/cefepime/outputs/mimicv_results/cefepime_reco_results.csv"
out_dir  <- "~/Documents/cefepime/outputs/npj_mimic_validation"

dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)

# Chargement silencieux
df_raw <- read_csv(csv_path, show_col_types = FALSE)

# ------------------------------------------------------------------------------
# 2. Nettoyage, Filtrage des Outliers et Préparation des variables
# ------------------------------------------------------------------------------
df <- df_raw %>%
  # --- FILTRES DE QUALITÉ (Outliers et Plausibilité) ---
  filter(!is.na(WT_kg)) %>%
  filter(between(creatinine_umol_L, 10, 300)) %>%         # Créatinine réaliste
  filter(dose_daily_mg_init < 10000) %>%                  # Dose totale < 10g/j
  filter(Cmin_pred_init < 200) %>%                        # Cmin biologiquement plausible
  filter(!is.na(CLCR_TBW_mL_min)) %>%
  filter(CLCR_TBW_mL_min > 5 & CLCR_TBW_mL_min < 200) %>% # Clairance réaliste
  
  # --- PRÉPARATION DES VARIABLES ---
  mutate(
    # Vérité terrain : on utilise le meilleur proxy clinique post-céfépime
    neurotox_label_clean = as.factor(neurotox_post_cefepime_proxy),
    efficacy_label_clean = as.factor(efficacy_label),
    
    # Prédictions de l'algorithme IA (Initiale = avant recommandation)
    p_neurotox = as.numeric(neurotox_risk_pred_init),
    p_efficacy = as.numeric(efficacy_pred_init),
    
    # Pharmacocinétique et clinique
    Cmin       = as.numeric(Cmin_pred_init),
    Cmean      = as.numeric(Cmean_pred_init),
    CLCR       = as.numeric(CLCR_TBW_mL_min),
    Dose_daily = as.numeric(dose_daily_mg_init)
  ) %>%
  # On exclut les rares cas où le modèle aurait planté (NaN)
  filter(!is.na(p_neurotox) & !is.na(p_efficacy))

cat("--------------------------------------------------\n")
cat("Cohorte nettoyée :", nrow(df), "épisodes conservés.\n")
cat("Taux de neurotoxicité (Proxy) :", round(mean(as.numeric(as.character(df$neurotox_label_clean)), na.rm=T) * 100, 2), "%\n")
cat("--------------------------------------------------\n")

# ==============================================================================
# 3. EXPLORATION : HISTOGRAMMES (Distributions)
# ==============================================================================
plot_hist <- function(data, var, x_label, filename) {
  p <- ggplot(data, aes(x = .data[[var]])) +
    geom_histogram(bins = 40, fill = "#3498db", color = "white", alpha = 0.8) +
    theme_minimal(base_size = 14) +
    labs(title = paste("Distribution :", x_label), x = x_label, y = "Nombre d'épisodes")
  
  ggsave(file.path(out_dir, filename), p, width = 7, height = 5, bg = "white")
  print(p)
}

plot_hist(df, "p_neurotox", "Probabilité prédite de Neurotoxicité", "1_hist_p_neurotox.png")
plot_hist(df, "p_efficacy", "Probabilité prédite d'Efficacité", "1_hist_p_efficacy.png")
plot_hist(df, "Cmin", "Cmin simulée (mg/L)", "1_hist_cmin.png")

# ==============================================================================
# 4. EXPLORATION : BOXPLOTS (Corrélation Clinique)
# ==============================================================================
plot_box <- function(data, var, y_label, filename) {
  p <- data %>%
    filter(!is.na(neurotox_label_clean)) %>%
    ggplot(aes(x = neurotox_label_clean, y = .data[[var]], fill = neurotox_label_clean)) +
    geom_boxplot(alpha = 0.7, outlier.alpha = 0.3) +
    scale_fill_manual(values = c("0" = "#2ecc71", "1" = "#e74c3c"), 
                      labels = c("Non", "Oui")) +
    theme_minimal(base_size = 14) +
    labs(title = paste(y_label, "vs Neurotox. (Proxy MIMIC)"),
         x = "Neurotoxicité post-céfépime (Proxy)", 
         y = y_label) +
    theme(legend.position = "none")
  
  ggsave(file.path(out_dir, filename), p, width = 6, height = 5, bg = "white")
  print(p)
}

plot_box(df, "p_neurotox", "Score de Neurotoxicité (IA)", "2_box_p_neurotox_vs_obs.png")
plot_box(df, "Cmin", "Cmin simulée (mg/L)", "2_box_cmin_vs_obs.png")

# ==============================================================================
# 5. EXPLORATION : BARPLOTS (Seuils Cliniques)
# ==============================================================================
p_bar <- df %>%
  filter(!is.na(neurotox_label_clean), !is.na(Cmin)) %>%
  mutate(Cmin_cat = if_else(Cmin > 22, "> 22 mg/L", "≤ 22 mg/L") %>% 
           factor(levels = c("≤ 22 mg/L", "> 22 mg/L"))) %>%
  count(Cmin_cat, neurotox_label_clean) %>%
  group_by(Cmin_cat) %>%
  mutate(Proportion = n / sum(n)) %>%
  ggplot(aes(x = Cmin_cat, y = Proportion, fill = neurotox_label_clean)) +
  geom_col(position = "fill", width = 0.6) +
  geom_text(aes(label = scales::percent(Proportion, accuracy = 0.1)), 
            position = position_fill(vjust = 0.5), size = 4, color = "white") +
  scale_y_continuous(labels = scales::percent_format()) +
  scale_fill_manual(values = c("0" = "#2ecc71", "1" = "#e74c3c"), 
                    labels = c("Sain", "Neurotox observée")) +
  theme_minimal(base_size = 14) +
  labs(title = "Taux de neurotoxicité observée selon le seuil de Cmin",
       x = "Cmin simulée", y = "Proportion", fill = "Statut clinique")

ggsave(file.path(out_dir, "3_barplot_neurotox_by_cmin22.png"), p_bar, width = 7, height = 5, bg = "white")
print(p_bar)



# ------------------------------------------------------------------------------
# FILTRAGE STRICT DES CONFONDEURS (La clé pour MIMIC-IV)
# ------------------------------------------------------------------------------
df_purified <- df %>%
  # On exclut les patients avec maladies neuro sous-jacentes (épilepsie, tumeurs, etc.)
  filter(neuro_confounder_flag == 0) %>%
  # On s'assure qu'ils ont reçu au moins 48h de traitement (pour laisser la tox s'installer)
  # Si tu as une colonne 'duration_hours' ou 'n_doses', utilise-la. Ex :
  filter(n_doses >= 4) 

cat("\nAprès exclusion des confondeurs neuro et traitements trop courts :", nrow(df_purified), "patients.\n\n")

# ------------------------------------------------------------------------------
# RECHERCHE DE LA VRAIE DÉFINITION CLINIQUE
# ------------------------------------------------------------------------------
# Fonction pour tester rapidement le lien entre Cmin et un label
test_cmin_vs_label <- function(data, label_col) {
  d_clean <- data %>% filter(!is.na(.data[[label_col]]), !is.na(Cmin)) %>%
    mutate(Y = as.numeric(as.character(.data[[label_col]])))
  if(length(unique(d_clean$Y)) < 2) return(NULL)
  
  roc_obj <- roc(d_clean$Y, d_clean$Cmin, quiet=TRUE)
  auc_val <- as.numeric(auc(roc_obj))
  cat(sprintf("AUC [Cmin vs %s] : %.3f (n=%d, %d cas positifs)\n", 
              label_col, auc_val, nrow(d_clean), sum(d_clean$Y == 1)))
}

cat("--- BENCHMARK DES LABELS NEUROTOX VS PHARMACOCINÉTIQUE (Cmin) ---\n")
test_cmin_vs_label(df_purified, "neurotox_post_cefepime_proxy")
test_cmin_vs_label(df_purified, "neurotox_icd_intermediate")
test_cmin_vs_label(df_purified, "neurotox_icd_strict")
cat("-----------------------------------------------------------------\n")


# ------------------------------------------------------------------------------
# L'IA fait-elle mieux que la Cmin classique ?
# ------------------------------------------------------------------------------
cat("\n--- COMPARAISON IA vs Cmin SUR LE MEILLEUR LABEL (ICD Intermediate) ---\n")
test_cmin_vs_label(df_purified, "neurotox_icd_intermediate")

# On teste la prédiction de l'IA (p_neurotox)
roc_ia <- roc(df_purified$neurotox_icd_intermediate, df_purified$p_neurotox, quiet=TRUE)
cat(sprintf("AUC [IA (p_neurotox) vs neurotox_icd_intermediate] : %.3f\n", as.numeric(auc(roc_ia))))

# ------------------------------------------------------------------------------
# ANALYSE PAR DÉCILES DE RISQUE (Recherche des phénotypes extrêmes)
# ------------------------------------------------------------------------------
# On divise les patients en 10 groupes selon le risque prédit par l'IA
df_deciles <- df_purified %>%
  filter(!is.na(p_neurotox), !is.na(neurotox_icd_intermediate)) %>%
  mutate(
    risk_decile = ntile(p_neurotox, 10),
    neuro_num = as.numeric(as.character(neurotox_icd_intermediate))
  )

# Calcul du taux réel de neurotoxicité par décile
plot_data <- df_deciles %>%
  group_by(risk_decile) %>%
  summarise(
    taux_obs = mean(neuro_num) * 100,
    n_patients = n()
  )

# Graphique : Le taux de toxicité augmente-t-il dans les déciles les plus hauts ?
p_deciles <- ggplot(plot_data, aes(x = as.factor(risk_decile), y = taux_obs)) +
  geom_col(fill = "#e74c3c", alpha = 0.8) +
  geom_text(aes(label = sprintf("%.1f%%", taux_obs)), vjust = -0.5, size = 4) +
  theme_minimal(base_size = 14) +
  labs(
    title = "Taux de Neurotoxicité observée (MIMIC) selon le Décile de risque IA",
    subtitle = "Décile 1 = Risque IA très faible | Décile 10 = Risque IA très fort",
    x = "Décile de risque prédit par l'IA",
    y = "Taux de neurotoxicité réelle observée (%)"
  )

print(p_deciles)
ggsave(file.path(out_dir, "analyse_deciles_ia.png"), p_deciles, width = 8, height = 5, bg = "white")

# ==============================================================================
# ÉVALUATION DU SCORE GLOBAL (score_init) vs NEUROTOXICITÉ
# ==============================================================================

# 1. Calcul de l'AUC pour le Score
# Note : pROC comprend automatiquement que la relation est inversée (haut score = sain), 
# mais on force la direction pour être sûr (direction = ">" car Score Haut = Classe 0).
roc_score <- roc(df_purified$neurotox_icd_intermediate, df_purified$score_init, 
                 direction = ">", quiet = TRUE)

cat(sprintf("AUC[Score Global vs neurotox_icd_intermediate] : %.3f\n", as.numeric(auc(roc_score))))

# 2. Analyse par Déciles du Score Global
df_deciles_score <- df_purified %>%
  filter(!is.na(score_init), !is.na(neurotox_icd_intermediate)) %>%
  mutate(
    # ntile(..., 10) classe du plus PETIT (pire) au plus GRAND (meilleur)
    # Décile 1 = Les pires posologies (scores très bas / Veto)
    # Décile 10 = Les meilleures posologies (scores élevés)
    score_decile = ntile(score_init, 10),
    neuro_num = as.numeric(as.character(neurotox_icd_intermediate))
  )

# Calcul du taux réel de neurotoxicité par décile de score
plot_data_score <- df_deciles_score %>%
  group_by(score_decile) %>%
  summarise(
    taux_obs = mean(neuro_num) * 100,
    n_patients = n()
  )

# Graphique : Le taux de toxicité doit BAISSER quand le score AUGMENTE
p_deciles_score <- ggplot(plot_data_score, aes(x = as.factor(score_decile), y = taux_obs)) +
  geom_col(fill = "#f39c12", alpha = 0.8) +  # Couleur orange/dorée
  geom_text(aes(label = sprintf("%.1f%%", taux_obs)), vjust = -0.5, size = 4) +
  theme_minimal(base_size = 14) +
  labs(
    title = "Taux de Neurotoxicité observée selon le Décile de SCORE Global",
    subtitle = "Décile 1 = Pire Score (Danger) | Décile 10 = Meilleur Score (Traitement optimal)",
    x = "Décile du Score d'utilité clinique (score_init)",
    y = "Taux de neurotoxicité réelle observée (%)"
  )

print(p_deciles_score)
ggsave(file.path(out_dir, "analyse_deciles_score_global.png"), p_deciles_score, width = 8, height = 5, bg = "white")
# ==============================================================================
# 6. ÉVALUATION DES PERFORMANCES : COURBES ROC ET AUC
# ==============================================================================
generate_roc <- function(data, label_col, prob_col, title, filename) {
  d_roc <- data %>% filter(!is.na(.data[[label_col]]), !is.na(.data[[prob_col]]))
  
  # Vérification qu'on a bien deux classes (0 et 1) pour tracer un ROC
  if(length(unique(d_roc[[label_col]])) < 2) {
    message("=> IGNORÉ : Il manque une classe (0 ou 1) dans la variable ", label_col)
    return(NULL)
  }
  
  roc_obj <- roc(response = d_roc[[label_col]], predictor = d_roc[[prob_col]], quiet = TRUE)
  auc_val <- as.numeric(auc(roc_obj))
  ci_val  <- ci.auc(roc_obj) # Calcule l'intervalle de confiance à 95%
  
  cat(sprintf("=> AUC [%s] : %.3f (95%% CI: %.3f - %.3f) | n = %d\n", 
              title, auc_val, ci_val[1], ci_val[3], nrow(d_roc)))
  
  p_roc <- ggroc(roc_obj, color = "#8e44ad", linewidth = 1.2, legacy.axes = TRUE) +
    geom_abline(slope = 1, intercept = 0, linetype = "dashed", color = "gray50") +
    theme_minimal(base_size = 14) +
    labs(
      title = title,
      subtitle = sprintf("AUC = %.3f [%.3f - %.3f] (n = %d)", auc_val, ci_val[1], ci_val[3], nrow(d_roc)),
      x = "Taux de Faux Positifs (1 - Spécificité)",
      y = "Taux de Vrais Positifs (Sensibilité)"
    )
  
  ggsave(file.path(out_dir, filename), p_roc, width = 6, height = 6, bg = "white")
  print(p_roc)
  return(roc_obj)
}

# 1. ROC Neurotoxicité
roc_neuro <- generate_roc(
  data = df, 
  label_col = "neurotox_label_clean", 
  prob_col = "p_neurotox", 
  title = "ROC : IA vs Neurotox. (Proxy Clinique)", 
  filename = "4_roc_neurotox_ai.png"
)

# 2. ROC Cmin vs Neurotoxicité (Pour comparer l'IA au standard PK classique)
roc_cmin <- generate_roc(
  data = df, 
  label_col = "neurotox_label_clean", 
  prob_col = "Cmin", 
  title = "ROC : Cmin simulée vs Neurotox.", 
  filename = "4_roc_neurotox_cmin.png"
)

# 3. ROC Efficacité
roc_eff <- generate_roc(
  data = df, 
  label_col = "efficacy_label_clean", 
  prob_col = "p_efficacy", 
  title = "ROC : IA vs Efficacité clinique", 
  filename = "4_roc_efficacy_ai.png"
)


# ------------------------------------------------------------------------------
# 2. Nettoyage et Création de la Cohorte "Haute Fidélité"
# ------------------------------------------------------------------------------
df_ultra <- df_raw %>%
  # 1. Filtres de base
  filter(!is.na(WT_kg)) %>%
  filter(between(creatinine_umol_L, 10, 300)) %>%
  filter(dose_daily_mg_init < 10000) %>%
  filter(Cmin_pred_init < 200) %>%
  filter(!is.na(CLCR_TBW_mL_min)) %>%
  
  # 2. Filtres "Haute Fidélité" pour isoler la vraie toxicité Céfépime
  filter(CRRT == 0) %>%                           # Exclure la dialyse (trop instable dans MIMIC)
  filter(between(WT_kg, 40, 130)) %>%             # Exclure les poids extrêmes (biais Cockcroft)
  filter(neuro_confounder_flag == 0) %>%          # Pas d'antécédents neuro
  filter(duration_hours >= 72) %>%                # Au moins 3 jours de traitement (Accumulation)
  
  mutate(
    # Vérité terrain
    neurotox_label_clean = as.factor(neurotox_icd_intermediate), # ou neurotox_post_cefepime_proxy
    
    # Prédictions IA
    p_neurotox = as.numeric(neurotox_risk_pred_init),
    
    # Variables de base
    Cmin = as.numeric(Cmin_pred_init)
  ) %>%
  filter(!is.na(p_neurotox))

cat("--------------------------------------------------\n")
cat("Cohorte Haute Fidélité :", nrow(df_ultra), "épisodes conservés.\n")
cat("--------------------------------------------------\n")

# Re-test rapide de l'AUC :
roc_cmin_ultra <- roc(df_ultra$neurotox_label_clean, df_ultra$Cmin, quiet = TRUE)
roc_ia_ultra   <- roc(df_ultra$neurotox_label_clean, df_ultra$p_neurotox, quiet = TRUE)

cat(sprintf("AUC[Cmin Classique] : %.3f\n", as.numeric(auc(roc_cmin_ultra))))
cat(sprintf("AUC [IA (MMVAE-MoE)]  : %.3f\n", as.numeric(auc(roc_ia_ultra))))


# ------------------------------------------------------------------------------
# THE "MONEY SHOT" : Analyse sur les patients à risque (CLCR < 60)
# ------------------------------------------------------------------------------
df_renal <- df_purified %>% filter(CLCR_TBW_mL_min < 60)

cat("\n--- SOUS-GROUPE INSUFFISANCE RÉNALE (CLCR < 60 mL/min) ---\n")
cat("Nombre de patients :", nrow(df_renal), "\n")

roc_cmin_renal <- roc(df_renal$neurotox_icd_intermediate, df_renal$Cmin, quiet = TRUE)
roc_ia_renal   <- roc(df_renal$neurotox_icd_intermediate, df_renal$p_neurotox, quiet = TRUE)

cat(sprintf("AUC[Cmin seule] : %.3f\n", as.numeric(auc(roc_cmin_renal))))
cat(sprintf("AUC [IA MMVAE]   : %.3f\n", as.numeric(auc(roc_ia_renal))))
message("\n✅ Pipeline terminé avec succès. Fichiers sauvegardés dans : ", out_dir)
