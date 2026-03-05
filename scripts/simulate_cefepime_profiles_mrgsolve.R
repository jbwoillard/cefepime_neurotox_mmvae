# ============================================================
# Cefepime simulation (An et al. JAC PopPK) + efficacy + neurotox
# Output: cefepime_simulated_profiles_dataset.csv
#
# Requirements: mrgsolve, dplyr, tidyr
# ============================================================

library(mrgsolve)
library(dplyr)
library(tidyr)

set.seed(20260223)

# -----------------------------
# 1) mrgsolve model (An et al. JAC 2023)
# -----------------------------
code <- "
$PROB Cefepime PopPK (An et al. JAC 2023) - simulation

$PARAM @annotated
TVCLR    : 2.00  : Renal CL (L/h) per 54 mL/min CLCR_LBW (non-CRRT)
TVCLCRRT : 1.64  : CL by CRRT (L/h)
TVCLNR   : 0.526 : Non-renal CL (L/h)
TVV1     : 13.4  : V1 (L) per 90 kg TBW
TVV2     : 7.52  : V2 (L)
TVQ      : 12.0  : Q  (L/h)

ETA1 : 0 : ETA on CL
ETA2 : 0 : ETA on V1
ETA3 : 0 : ETA on V2

$PARAM @annotated @covariates
WT          : 90   : Total body weight (kg)
CRRT        : 0    : CRRT (0/1)
CLCR_LBW_IN : 54   : CLCR Cockcroft-Gault using LBW (mL/min)

$CMT @annotated
CENT   : Central (mg)
PERIPH : Peripheral (mg)

$OMEGA @diagonal
0.0856280  // CL  (29.9% CV -> var ln(1+cv^2))
0.3560760  // V1  (65.4% CV)
0.0294899  // V2  (17.3% CV)

$SIGMA
0 0   // no observation error for dense profiles

$MAIN
double REF_CLCR = 54.0;
double REF_WT   = 90.0;

double FCRRT = (CRRT > 0.5) ? 1.0 : 0.0;

// typical parameters
double CL_typ = TVCLR*(CLCR_LBW_IN/REF_CLCR)*(1.0 - FCRRT) + TVCLNR + TVCLCRRT*FCRRT;
double V1_typ = TVV1*(WT/REF_WT);

// individual parameters (mapbayr-compatible pattern)
double CLi = CL_typ * exp(ETA1 + ETA(1));
double V1i = V1_typ * exp(ETA2 + ETA(2));
double V2i = TVV2   * exp(ETA3 + ETA(3));
double Qi  = TVQ;

double k10 = CLi / V1i;
double k12 = Qi  / V1i;
double k21 = Qi  / V2i;

$ODE
dxdt_CENT   = -(k10 + k12) * CENT + k21 * PERIPH;
dxdt_PERIPH =  k12 * CENT - k21 * PERIPH;

$TABLE
double CP = CENT / V1i;

$CAPTURE CP CLi V1i V2i Qi
"
mod <- mcode("cefepime_an_sim", code)

# -----------------------------
# 2) Utils
# -----------------------------
iqr_to_sd <- function(iqr) iqr/1.349
rtruncnorm <- function(n, mean, sd, low=-Inf, high=Inf) {
  x <- rnorm(n, mean, sd)
  while(any(x < low | x > high)) {
    idx <- which(x < low | x > high)
    x[idx] <- rnorm(length(idx), mean, sd)
  }
  x
}

# -----------------------------
# 3) Population (N patients)
# -----------------------------
N <- 10000
dt <- 0.25
t_end <- 168

CLCR_TBW <- rtruncnorm(N, 86, iqr_to_sd(126-52), low=5, high=250)
WT       <- rtruncnorm(N, 90, iqr_to_sd(110-70), low=40, high=200)
AGE      <- rtruncnorm(N, 65, iqr_to_sd(72-52),  low=18, high=95)
SEX_F    <- rbinom(N, 1, 0.42)
CRRT     <- rbinom(N, 1, 0.05)

# Force low CLCR for CRRT patients (per requirement)
CLCR_TBW <- ifelse(CRRT==1, rtruncnorm(N, 20, 10, low=0, high=60), CLCR_TBW)

# Derive CLCR_LBW from TBW (median ratio 54/86 ~ 0.63) + noise
CLCR_LBW <- pmax(0, 0.63*CLCR_TBW + rnorm(N, 0, 8))
CLCR_LBW <- ifelse(CRRT==1, rtruncnorm(N, 10, 5, low=0, high=25), CLCR_LBW)

# -----------------------------
# 4) MIC distribution (Enterobacterales, derived from ICU isolate categories)
#    <=1: 37/43 ; =4: 2/43 ; >8: 4/43
# -----------------------------
u <- runif(N)
MIC <- numeric(N)
p_le1 <- 37/43
p_eq4 <- 2/43

idx <- which(u < p_le1)
MIC[idx] <- sample(c(0.25,0.5,1.0), length(idx), replace=TRUE, prob=c(0.30,0.40,0.30))

idx <- which(u >= p_le1 & u < (p_le1 + p_eq4))
MIC[idx] <- 4.0

idx <- which(u >= (p_le1 + p_eq4))
MIC[idx] <- sample(c(16.0,32.0), length(idx), replace=TRUE, prob=c(0.70,0.30))

# -----------------------------
# 5) Regimens: 150-10000 mg/day ; tinf = 0.5h / 3h / 24h ; ii in {6,8,12,24}
# -----------------------------
tinf_choices <- c(0.5, 3, 24)
tinf <- sapply(CRRT, function(c) if(c==1) sample(tinf_choices, 1, prob=c(0.35,0.25,0.40))
                              else sample(tinf_choices, 1, prob=c(0.52,0.33,0.15)))

ii_choices <- c(6,8,12,24)
ii <- numeric(N)
for(i in 1:N) {
  if(tinf[i] >= 24) {
    ii[i] <- 24
  } else {
    cr <- CLCR_TBW[i]
    w <- if(cr>=150) c(0.45,0.35,0.15,0.05) else
         if(cr>=90)  c(0.25,0.45,0.25,0.05) else
         if(cr>=60)  c(0.10,0.40,0.35,0.15) else c(0.05,0.20,0.40,0.35)
    ii[i] <- sample(ii_choices, 1, prob=w/sum(w))
  }
}

renal_factor <- pmin(pmax(CLCR_TBW/86, 0.2), 2.5)
daily_dose <- 3000*renal_factor*exp(rnorm(N,0,0.35))
daily_dose <- ifelse(CRRT==1, 4500*exp(rnorm(N,0,0.35)), daily_dose)
daily_dose <- pmin(pmax(daily_dose,150),10000)

amt  <- ifelse(tinf>=24, daily_dose, daily_dose*(ii/24))
rate <- amt/tinf

idata <- data.frame(
  ID=1:N,
  WT=WT,
  CRRT=CRRT,
  CLCR_LBW_IN=CLCR_LBW,
  CLCR_TBW=CLCR_TBW,
  AGE=AGE,
  SEX_F=SEX_F,
  MIC=MIC,
  dose_daily_mg=daily_dose,
  ii_h=ii,
  tinf_h=tinf,
  dose_per_admin_mg=amt,
  rate_mg_h=rate
)

# Dosing events (1 line per ID; addl expands over 7 days)
evdata <- idata %>%
  transmute(
    ID,
    time = 0,
    evid = 1,
    cmt  = 1,
    amt  = dose_per_admin_mg,
    rate = rate_mg_h,
    ii   = ii_h,
    addl = floor(t_end/ii_h) - 1
  )

# -----------------------------
# 6) Simulation
# -----------------------------
out <- mod %>%
  data_set(evdata) %>%
  idata_set(idata) %>%
  mrgsim(end = t_end, delta = dt) %>%
  as.data.frame() %>%
  left_join(idata, by="ID") %>%
  rename(
    time_h = time,
    CP_mg_L = CP,
    CL_L_h = CLi,
    V1_L = V1i,
    V2_L = V2i,
    Q_L_h = Qi
  ) %>%
  mutate(
    Cfree_mg_L = 0.8*CP_mg_L,
    infusion_type = case_when(
      tinf_h >= 24 ~ "continuous_24h",
      abs(tinf_h-3) < 1e-9 ~ "extended_3h",
      TRUE ~ "short_0.5h"
    )
  )

### grpahiques
ggplot(out, aes(x = time_h, y = Cfree_mg_L, group = ID)) +
  geom_line(color = "steelblue", alpha = 0.15, linewidth = 0.4) +
  labs(
    title = "Profils simulés de céfépime libre (fu = 0.8)",
    x = "Temps (h)",
    y = "Concentration libre (mg/L)"
  ) +
  theme_bw(base_size = 12)


ggplot(out, aes(x = time_h, y = CP_mg_L, group = ID)) +
  geom_line(color = "steelblue", alpha = 0.12, linewidth = 0.35) +
  facet_wrap(~ infusion_type, scales = "free_y") +
  labs(
    title = "Profils simulés de céfépime par type de perfusion",
    x = "Temps (h)",
    y = "Concentration totale (mg/L)"
  ) +
  theme_bw(base_size = 12)

# -----------------------------
# 7) Efficacy + Neurotox
# -----------------------------
library(dplyr)
library(tibble)

# ------------------------------------------------------------
# Helpers robustes
# ------------------------------------------------------------

# % du temps au-dessus d'un seuil (pondéré par le temps entre points)
# -> robuste si grille pas strictement régulière
pct_time_above <- function(time, conc, threshold, idx) {
  idx[is.na(idx)] <- FALSE
  if (sum(idx) < 2) return(NA_real_)
  
  t <- time[idx]
  c <- conc[idx]
  
  # ordre de sécurité
  ord <- order(t)
  t <- t[ord]
  c <- c[ord]
  
  # pas de temps (pondération)
  dt <- c(diff(t), NA_real_)
  
  # estimer le dernier dt avec la médiane des dt positifs
  dt_pos <- dt[is.finite(dt) & dt > 0]
  dt_last <- if (length(dt_pos) > 0) median(dt_pos) else 0
  dt[length(dt)] <- dt_last
  
  # nettoyage
  dt[!is.finite(dt) | dt < 0] <- 0
  
  den <- sum(dt, na.rm = TRUE)
  if (den <= 0) return(NA_real_)
  
  100 * sum(dt[c >= threshold], na.rm = TRUE) / den
}

# Binaire strict = 1 seulement si TOUS les points de la fenêtre sont au-dessus du seuil
# (c'est ton critère "100% fT > seuil")
strict_all_above <- function(conc, threshold, idx) {
  idx[is.na(idx)] <- FALSE
  x <- conc[idx]
  if (length(x) == 0) return(NA_integer_)
  as.integer(all(x >= threshold, na.rm = TRUE))
}

# ------------------------------------------------------------
# Résumé par patient
# ------------------------------------------------------------
summary_pt <- out %>%
  group_by(ID) %>%
  summarise({
    # ---- Récupération des infos "patient" (constantes dans chaque ID)
    MIC_i   <- first(MIC)
    ii_i    <- first(ii_h)
    tinf_i  <- first(tinf_h)
    inf_i   <- first(infusion_type)
    
    # ---- [ANNOTATION CONTINUE] perfusion continue 24h ?
    # robuste: basé sur infusion_type OU tinf_h
    is_continuous_24h_flag <- (!is.na(inf_i) && inf_i == "continuous_24h") ||
      (!is.na(tinf_i) && tinf_i >= 23.999)
    
    # ---- Fenêtre "dernier intervalle"
    # [ANNOTATION CONTINUE] pour perfusion continue, on force à 24h
    # (sinon ii_h pourrait être 24 mais on veut l'expliciter clairement)
    last_interval_h <- if (is_continuous_24h_flag) 24 else ii_i
    
    # ---- Fenêtres temporelles
    idx_last24 <- time_h >= (t_end - 24)
    idx_last_interval <- time_h >= (t_end - last_interval_h)
    
    # ---- Seuils PK/PD (sur concentration libre)
    thr_MIC  <- MIC_i
    thr_4MIC <- 4 * MIC_i
    
    tibble(
      # =============================
      # Meta / audit de la logique
      # =============================
      MIC_i = MIC_i,
      ii_i = ii_i,
      tinf_i = tinf_i,
      infusion_type_i = inf_i,
      
      # [ANNOTATION CONTINUE] 1 = perfusion continue 24h
      is_continuous_24h = as.integer(is_continuous_24h_flag),
      
      # [ANNOTATION CONTINUE] fenêtre réellement utilisée pour "dernier intervalle"
      window_last_interval_h = last_interval_h,
      
      threshold_MIC_free_mg_L = thr_MIC,
      threshold_4MIC_free_mg_L = thr_4MIC,
      
      # =============================
      # Exposition (totale) - dernières 24h
      # =============================
      Cmin_last24_mg_L  = min(CP_mg_L[idx_last24], na.rm = TRUE),
      Cmean_last24_mg_L = mean(CP_mg_L[idx_last24], na.rm = TRUE),
      
      # =============================
      # Exposition (totale) - dernier intervalle
      # =============================
      Cmin_last_interval_mg_L  = min(CP_mg_L[idx_last_interval], na.rm = TRUE),
      Cmean_last_interval_mg_L = mean(CP_mg_L[idx_last_interval], na.rm = TRUE),
      
      # =============================
      # %fT > MIC (concentration libre)
      # =============================
      fT_gt_MIC_pct_last24 = pct_time_above(
        time = time_h,
        conc = Cfree_mg_L,
        threshold = thr_MIC,
        idx = idx_last24
      ),
      fT_gt_MIC_pct_last_interval = pct_time_above(
        time = time_h,
        conc = Cfree_mg_L,
        threshold = thr_MIC,
        idx = idx_last_interval
      ),
      
      # =============================
      # %fT > 4xMIC (concentration libre)
      # =============================
      fT_gt_4MIC_pct_last24 = pct_time_above(
        time = time_h,
        conc = Cfree_mg_L,
        threshold = thr_4MIC,
        idx = idx_last24
      ),
      fT_gt_4MIC_pct_last_interval = pct_time_above(
        time = time_h,
        conc = Cfree_mg_L,
        threshold = thr_4MIC,
        idx = idx_last_interval
      ),
      
      # =========================================================
      # [ANNOTATION BINAIRE STRICT]
      # 1 = TOUS les points de la fenêtre sont au-dessus du seuil
      # =========================================================
      
      # ---- Binaire strict sur MIC
      efficacy_100pct_fT_gt_MIC_last24 = strict_all_above(
        conc = Cfree_mg_L,
        threshold = thr_MIC,
        idx = idx_last24
      ),
      efficacy_100pct_fT_gt_MIC_last_interval = strict_all_above(
        conc = Cfree_mg_L,
        threshold = thr_MIC,
        idx = idx_last_interval
      ),
      
      # ---- Binaire strict sur 4xMIC (critère principal habituel dans ton script)
      efficacy_100pct_fT_gt_4MIC_last24 = strict_all_above(
        conc = Cfree_mg_L,
        threshold = thr_4MIC,
        idx = idx_last24
      ),
      efficacy_100pct_fT_gt_4MIC_last_interval = strict_all_above(
        conc = Cfree_mg_L,
        threshold = thr_4MIC,
        idx = idx_last_interval
      )
    )
  }) %>%
  ungroup()

# ------------------------------------------------------------
# (Optionnel) Compatibilité avec ton ancien nom de colonne
# -> on choisit ici le "dernier intervalle" comme définition principale
# ------------------------------------------------------------
summary_pt <- summary_pt %>%
  mutate(
    efficacy_100pct_fT_gt_4MIC = efficacy_100pct_fT_gt_4MIC_last_interval
  )

# =========================================================
# Modèle neurotoxicité (Emax-Hill) basé sur Cmean (+ info Cmin)
# =========================================================

# Probabilité de neurotoxicité

# Helpers
expit <- plogis
logit <- qlogis

renal_pd_factor <- function(CLCR_TBW) ifelse(CLCR_TBW < 60, 1.3, 1.0)
sdlog_from_cv   <- function(cv) sqrt(log(1 + cv^2))

neurotox_prob_fun <- function(
    Cmean_last24_mg_L,
    Cmin_last24_mg_L,
    AGE,
    CLCR_TBW,
    Emax,
    EC50_pop,
    Hill,
    theta_age = 0.25,
    w        = 0.25,
    cmin_thr = 22
) {
  EC50_i <- EC50_pop / renal_pd_factor(CLCR_TBW) / ((AGE / 65)^theta_age)
  Ctox   <- Cmean_last24_mg_L + w * pmax(Cmin_last24_mg_L - cmin_thr, 0)
  
  p <- Emax * (Ctox^Hill) / (EC50_i^Hill + Ctox^Hill)
  pmin(1, pmax(0, p))
}

# Optionnel pour reproductibilité
 set.seed(123)

# 1) Tirage IIV UNE FOIS par patient
iiv_by_id <- summary_pt %>%
  distinct(ID) %>%
  mutate(
    Emax_i     = expit(rnorm(n(), mean = logit(0.70), sd = 0.20)),
    EC50_pop_i = 60 * exp(rnorm(n(), mean = 0, sd = sdlog_from_cv(0.20))),
    Hill_i     = 3  * exp(rnorm(n(), mean = 0, sd = sdlog_from_cv(0.20)))
  )

# 2) Join + calcul proba pour chaque ligne (temps) du patient
summary_pt <- summary_pt %>%
  left_join(iiv_by_id, by = "ID") %>%
  mutate(
    neurotox_prob = neurotox_prob_fun(
      Cmean_last24_mg_L, Cmin_last24_mg_L, AGE, CLCR_TBW,
      Emax = Emax_i, EC50_pop = EC50_pop_i, Hill = Hill_i,
      theta_age = 0.25, w = 0.25, cmin_thr = 22
    )
  )

# 3) Nettoyage 
 summary_pt <- summary_pt %>%
   select(-any_of(c("Emax_i","EC50_pop_i","Hill_i","sat","Ceff","Emax","EC50","Hill","renal_pd_factor")))


# # Définition des fonctions (gardées en dehors pour plus de propreté)
# logit <- function(p) log(p / (1 - p))
# expit <- function(x) 1 / (1 + exp(-x))
# 
# # On s'assure d'avoir l'âge ET la fonction rénale (ex: eGFR ou CrCl) depuis idata
# summary_pt <- summary_pt %>%
#   left_join(
#     idata %>% dplyr::select(dplyr::any_of(c("ID", "AGE", "CLCR_TBW"))), # Ajout eGFR si disponible
#     by = "ID"
#   ) %>%
#   mutate(
#     # 1. Gestion des valeurs manquantes pour les covariables
#     AGE = replace_na(AGE, 65),
#     CLCR_TBW = if("CLCR_TBW" %in% names(.)) replace_na(CLCR_TBW, 90) else 90, # 90 par défaut si non fourni
#     
#     # 2. Facteur de perméabilité de la Barrière Hémato-Encéphalique (BHE)
#     # L'urémie augmente la pénétration dans le LCR (Payne 2017, Hardi 2025). 
#     # On majore la Ceff perçue par le cerveau de 30% si eGFR < 60 mL/min.
#     renal_pd_factor = ifelse(CLCR_TBW < 60, 1.3, 1.0),
#     
#     # 3. Modèle de saturation / accumulation (sur Cmean des 24 dernières heures)
#     sat = 1 / (1 + exp(-(Cmean_last24_mg_L - 25) / 5)),
#     
#     # 4. Concentration effective modifiée par l'Âge et la Fonction rénale (PD)
#     Ceff = (Cmean_last24_mg_L * (1 + 0.7 * sat) +
#               0.25 * pmax(Cmin_last24_mg_L - 22, 0)) * 
#       (AGE / 65)^0.25 * renal_pd_factor,
#     
#     # 5. Génération sécurisée des paramètres de variabilité inter-individuelle (IIV)
#     # n() garantit que la taille du vecteur correspond exactement au nombre de lignes
#     Emax = expit(rnorm(n(), logit(0.6), 0.7)),
#     EC50 = 35 * exp(rnorm(n(), 0, sqrt(log(1 + 0.30^2)))),
#     Hill = 3  * exp(rnorm(n(), 0, sqrt(log(1 + 0.30^2)))),
#     
#     # 6. Calcul de la probabilité finale
#     neurotox_prob = pmin(1, pmax(0, Emax * (Ceff^Hill) / (EC50^Hill + Ceff^Hill)))
#   ) %>%
#   # Nettoyage des colonnes intermédiaires (optionnel)
#   dplyr::select(-AGE, -CLCR_TBW, -renal_pd_factor, -sat, -Ceff, -Emax, -EC50, -Hill)

## visualisaitons

 # ============================================================
 # FIGURE 1 — Courbe théorique p(Ctox) (Emax) selon âge/CLCR
 # ============================================================
 
 # Courbe à paramètres "pop" (sans IIV) pour visualiser la forme du modèle
 p_from_Ctox <- function(Ctox, AGE, CLCR_TBW, Emax = 0.90, EC50_pop = 40, Hill = 5, theta_age = 0.25) {
   EC50_i <- EC50_pop / renal_pd_factor(CLCR_TBW) / ((AGE / 65)^theta_age)
   p <- Emax * (Ctox^Hill) / (EC50_i^Hill + Ctox^Hill)
   pmin(1, pmax(0, p))
 }
 
 df_curve <- expand.grid(
   Ctox = seq(0, 160, by = 0.5),
   AGE = c(40, 75),
   CLCR_TBW = c(40, 100)
 ) %>%
   as_tibble() %>%
   mutate(
     neurotox_prob = p_from_Ctox(Ctox, AGE, CLCR_TBW),
     scenario = paste0("AGE=", AGE, " ; CLCR=", CLCR_TBW)
   )
 
 p1 <- ggplot(df_curve, aes(x = Ctox, y = neurotox_prob, color = scenario)) +
   geom_line(linewidth = 1) +
   labs(
     title = "Courbe Emax de neurotoxicité vs exposition toxique (Ctox)",
     subtitle = "Ctox = Cmean + w·max(Cmin − 22, 0) ; EC50 modulé par âge et clairance rénale",
     x = "Ctox (mg/L, dernières 24 h)",
     y = "Probabilité de neurotoxicité"
   ) +
   coord_cartesian(ylim = c(0, 1)) +
   theme_bw(base_size = 12)
 
 print(p1)
 
 # ============================================================
 # 2) Exposition (Cmin / Cmean / Ctox) vs probabilité de neurotoxicité
 # ============================================================
 
 # A) Cmin (24 dernières heures) — avec seuil 22 mg/L
 cmin_thr = 22
 p_neurotox_cmin <- ggplot(summary_pt, aes(x = Cmin_last24_mg_L, y = neurotox_prob)) +
   geom_point(alpha = 0.55, size = 2, color = "blue") +
   geom_smooth(method = "loess", se = TRUE, linewidth = 0.8, color = "black") +
   geom_vline(xintercept = cmin_thr, linetype = 2) +
   labs(
     title = "Probabilité de neurotoxicité vs Cmin (24 dernières heures)",
     subtitle = "Ligne pointillée = seuil Cmin 22 mg/L",
     x = "Cmin (mg/L, dernières 24 h)",
     y = "Probabilité de neurotoxicité"
   ) +
   coord_cartesian(ylim = c(0, 1)) +
   theme_bw(base_size = 12)
 
 print(p_neurotox_cmin)
 
 # B) Cmean (24 dernières heures)
 p_neurotox_cmean <- ggplot(summary_pt, aes(x = Cmean_last24_mg_L, y = neurotox_prob)) +
   geom_point(alpha = 0.55, size = 2) +
   geom_smooth(method = "loess", se = TRUE, linewidth = 0.8, color = "black") +
   labs(
     title = "Probabilité de neurotoxicité vs Cmean (24 dernières heures)",
     x = "Cmean (mg/L, dernières 24 h)",
     y = "Probabilité de neurotoxicité"
   ) +
   coord_cartesian(ylim = c(0, 1)) +
   theme_bw(base_size = 12)
 
 print(p_neurotox_cmean)
 


# ============================================================
# 3) Proportion efficacité / inefficacité
# ============================================================

eff_bar <- summary_pt %>%
  mutate(
    statut_efficacite = if_else(
      efficacy_100pct_fT_gt_4MIC == 1,
      "Efficace (100% fT > 4xMIC)",
      "Inefficace"
    )
  ) %>%
  count(statut_efficacite) %>%
  mutate(
    proportion = n / sum(n),
    label = paste0(n, " (", percent(proportion, accuracy = 0.1), ")")
  )

p_eff <- ggplot(eff_bar, aes(x = statut_efficacite, y = proportion)) +
  geom_col(fill = "steelblue", alpha = 0.85, width = 0.65) +
  geom_text(aes(label = label), vjust = -0.4, size = 4) +
  scale_y_continuous(labels = percent_format(accuracy = 1), limits = c(0, 1)) +
  labs(
    title = "Proportion de profils efficaces vs inefficaces",
    x = NULL,
    y = "Proportion"
  ) +
  theme_bw(base_size = 12) +
  theme(axis.text.x = element_text(angle = 10, hjust = 1))

print(p_eff)


ggplot(summary_pt, aes(x = Cmean_last24_mg_L, y = neurotox_prob,
                       color = factor(efficacy_100pct_fT_gt_4MIC))) +
  geom_point(alpha = 0.65, size = 2) +
  scale_color_manual(values = c("0" = "tomato", "1" = "steelblue"),
                     labels = c("0" = "Inefficace", "1" = "Efficace"),
                     name = "Efficacité") +
  labs(
    title = "Neurotoxicité vs exposition (coloré par efficacité)",
    x = "Cmean (mg/L, dernières 24 h)",
    y = "Probabilité de neurotoxicité"
  ) +
  coord_cartesian(ylim = c(0, 1)) +
  theme_bw(base_size = 12)



# ============================================================

out2 <- out %>%
  left_join(summary_pt, by = "ID") %>%
  dplyr::transmute(
    ID, time_h, CP_mg_L, Cfree_mg_L,
    dose_daily_mg, ii_h, tinf_h, dose_per_admin_mg,
    
    CLCR_TBW_mL_min = .data$CLCR_TBW,
    CLCR_LBW_mL_min = .data$CLCR_LBW_IN,
    
    CRRT = .data$CRRT,
    WT_kg = .data$WT,
    AGE_y = .data$AGE,
    SEX_F = .data$SEX_F,
    MIC_mg_L = .data$MIC,
    
    # ----- efficacité (ancienne compatibilité + nouvelles versions)
    efficacy_100pct_fT_gt_4MIC,
    efficacy_100pct_fT_gt_MIC_last24,
    efficacy_100pct_fT_gt_MIC_last_interval,
    efficacy_100pct_fT_gt_4MIC_last24,
    efficacy_100pct_fT_gt_4MIC_last_interval,
    
    # ----- %fT (continu)
    fT_gt_MIC_pct_last24,
    fT_gt_MIC_pct_last_interval,
    fT_gt_4MIC_pct_last24,
    fT_gt_4MIC_pct_last_interval,
    
    # ----- audit fenêtre / type perf
    is_continuous_24h,
    window_last_interval_h,
    
    # ----- expo + neurotox
    Cmin_last24_mg_L, Cmean_last24_mg_L,
    Cmin_last_interval_mg_L, Cmean_last_interval_mg_L,
    neurotox_prob,
    
    infusion_type,
    CL_L_h, V1_L, V2_L, Q_L_h
  )

write.csv(out2, "~/Documents/cefepime/data/raw/cefepime_simulated_profiles_dataset.csv", row.names = FALSE)

write.csv(out2 %>% filter(ID<3), "~/Documents/cefepime/data/raw/test_cefepime_simulated_profiles_dataset.csv", row.names = FALSE)
message("Done -> cefepime_simulated_profiles_dataset.csv")
