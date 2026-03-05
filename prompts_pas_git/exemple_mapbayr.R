library(mrgsolve)
library(mapbayr)
library(dplyr)

# ---- 1) Compiler le modele --------------------------------------------------
code <- '$PROB
# Modele : Cefepime PopPK (An et al., JAC 2023) - version mapbayr-ready
# Structure : 2 compartiments, perfusion IV (zero-order input via RATE/TINF)
# Covariables finales :
#   - CLCR_LBW (Cockcroft-Gault sur LBW) sur CLR
#   - CRRT sur CL totale
#   - TBW sur V1
#
# IMPORTANT mapbayr:
# - ETAs population nommes ETA1/ETA2/ETA3 dans $PARAM
# - Utiliser ETA1 + ETA(1), etc. pour compatibilite use_posterior()

$PARAM @annotated
TVCLR       : 2.00   : Renal clearance typique (L/h) pour CLCR_LBW = 54 mL/min (non-CRRT)
TVCLCRRT    : 1.64   : Clearance par CRRT (L/h)
TVCLNR      : 0.526  : Clairance non-renale (L/h)
TVV1        : 13.4   : Volume central typique (L) pour TBW = 90 kg
TVV2        : 7.52   : Volume peripherique typique (L)
TVQ         : 12.0   : Clairance inter-compartimentale (L/h)

// mapbayr ETAs (obligatoire pour use_posterior)
ETA1        : 0      : ETA sur CLT
ETA2        : 0      : ETA sur V1
ETA3        : 0      : ETA sur V2

$PARAM @annotated @covariates
AGE         : 65     : Age (annees)
WT          : 90     : Poids total (kg)
HT          : 170    : Taille (cm) - pour calcul LBW si CLCR_LBW_IN non fourni
SCR         : 70     : Creatinine serique (umol/L)
SEX         : 0      : Sexe (0=Homme, 1=Femme)
CRRT        : 0      : CRRT (0=Non, 1=Oui)

// Optionnel : si fourni, ce CLCR_LBW est utilise tel quel (mL/min)
CLCR_LBW_IN : -1     : CLCR Cockcroft-Gault sur LBW (mL/min), si <0 => calculee en interne

$CMT @annotated
CENT        : Compartiment central (mg)
PERIPH      : Compartiment peripherique (mg)

$OMEGA @annotated @diagonal
// IIV publiees en %CV -> variances log-normales : ln(CV^2 + 1)
ETA_CLT : 0.0856280  : IIV CLT (29.9% CV)
ETA_V1  : 0.3560760  : IIV V1  (65.4% CV)
ETA_V2  : 0.0294899  : IIV V2  (17.3% CV)

$SIGMA @annotated
// Erreur residuelle combinee (CVCP 22.4%, SDCP 6.44 mg/L)
PROP : 0.050176 : Proportionnelle (0.224^2)
ADD  : 41.4736  : Additive (6.44^2)

$GLOBAL
// Constantes de normalisation (hors $PARAM pour eviter les soucis mapbayr)
const double REF_CLCR = 54.0;   // mL/min
const double REF_WT   = 90.0;   // kg

// Variables partagees entre blocs
double LBW_calc = 0.0;
double CLCR_LBW = 0.0;
double CL_typ   = 0.0;
double CLR_typ  = 0.0;
double V1_typ   = 0.0;
double FCRRT    = 0.0;

// Parametres individuels / micro-constantes (declares ici pour reuse sans collision)
double CL = 0.0;
double V1 = 0.0;
double V2 = 0.0;
double Q  = 0.0;
double k10 = 0.0;
double k12 = 0.0;
double k21 = 0.0;

$MAIN
// ------------------------------
// 1) Lean body weight (Janmahasatian) si CLCR_LBW_IN non fourni
// ------------------------------
double ht_m = HT / 100.0;
double bmi  = (ht_m > 0.0) ? WT / (ht_m * ht_m) : 0.0;

if(ht_m > 0.0) {
  if(SEX == 1) {
    // Femme
    LBW_calc = (9270.0 * WT) / (8780.0 + 244.0 * bmi);
  } else {
    // Homme
    LBW_calc = (9270.0 * WT) / (6680.0 + 216.0 * bmi);
  }
} else {
  LBW_calc = WT; // fallback
}

// ------------------------------
// 2) CLCR_LBW (Cockcroft-Gault) en mL/min
//    creatinine en umol/L ; coeff 1.23 H / 1.04 F
// ------------------------------
if(CLCR_LBW_IN > 0.0) {
  CLCR_LBW = CLCR_LBW_IN;
} else {
  if(SEX == 1) {
    CLCR_LBW = (1.04 * (140.0 - AGE) * LBW_calc) / SCR;
  } else {
    CLCR_LBW = (1.23 * (140.0 - AGE) * LBW_calc) / SCR;
  }
}

if(CLCR_LBW < 0.0) CLCR_LBW = 0.0;

// ------------------------------
// 3) Covariates sur les parametres (An et al.)
// CL = (TVCLR * CLCR/54)*(1-FCRRT) + TVCLNR + TVCLCRRT*FCRRT
// V1 = TVV1 * (WT/90)^1
// ------------------------------
FCRRT   = (CRRT > 0.5) ? 1.0 : 0.0;
CLR_typ = TVCLR * (CLCR_LBW / REF_CLCR);
CL_typ  = CLR_typ * (1.0 - FCRRT) + TVCLNR + TVCLCRRT * FCRRT;
V1_typ  = TVV1 * (WT / REF_WT);

// ------------------------------
// 4) Parametres individuels (mapbayr-ready)
// ------------------------------
CL = CL_typ * exp(ETA1 + ETA(1));
V1 = V1_typ * exp(ETA2 + ETA(2));
V2 = TVV2   * exp(ETA3 + ETA(3));
Q  = TVQ;

// ------------------------------
// 5) Micro-constantes
// ------------------------------
k10 = CL / V1;
k12 = Q  / V1;
k21 = Q  / V2;

$ODE
// Input perfusion IV gere par mrgsolve via RATE ou TINF dans les evenements
dxdt_CENT   = -(k10 + k12) * CENT + k21 * PERIPH;
dxdt_PERIPH =  k12 * CENT - k21 * PERIPH;

$TABLE
double CP    = CENT / V1;
double IPRED = CP;
double DV    = IPRED * (1.0 + EPS(1)) + EPS(2);

$CAPTURE @annotated
DV        : Observation simulee (mg/L)
CP        : Concentration plasmatique (mg/L)

CL        : Clairance individuelle totale (L/h)
V1        : Volume central individuel (L)
V2        : Volume peripherique individuel (L)
Q         : Clairance inter-compartimentale (L/h)

CL_typ    : Clairance typique totale (L/h)
CLR_typ   : Composante renale typique (L/h)
LBW_calc  : Lean body weight calculee (kg)
CLCR_LBW  : CLCR Cockcroft-Gault sur LBW (mL/min)
FCRRT     : Flag CRRT (0/1)'
mod <- mcode("cefepime_an_mapbayr", code)

# 2 g q8h perfusion 3h (2000 mg, pas 2000 g)
reg <- ev(
  amt  = 2000,
  ii   = 8,
  addl = 7,
  tinf = 3,
  cmt  = 1
)

out <- mod %>%
  param(AGE = 65, WT = 90, HT = 170, SCR = 70, SEX = 0, CRRT = 0) %>%
  ev(reg) %>%
  mrgsim(end = 64, delta = 0.1) %>%
  as.data.frame()

plot(out$time, out$CP, type = "l", xlab = "Time (h)", ylab = "CP (mg/L)")
tail(out[, c("time","CP","CL","V1","CLCR_LBW")])


library(mapbayr)
library(dplyr)

# Dataset d'exemple (1 patient) : doses + observations
dose_times <- seq(0, 56, by = 8)
obs_times  <- c(4, 12, 20, 28, 31.5)  # exemple

# on prend des "DV" simulées depuis le profil ci-dessus
dv_obs <- approx(out$time, out$CP, xout = obs_times, rule = 2)$y

dose_df <- data.frame(
  ID   = 1,
  time = dose_times,
  evid = 1,
  cmt  = 1,
  amt  = 2000,
  rate = 2000/0.5,   # mg/h pour perfusion 3h
  DV   = NA_real_,
  mdv  = 1,
  AGE  = 65, WT = 90, HT = 170, SCR = 70, SEX = 0, CRRT = 0
)

obs_df <- data.frame(
  ID   = 1,
  time = obs_times,
  evid = 0,
  cmt  = 1,
  amt  = 0,
  rate = 0,
  DV   = dv_obs,
  mdv  = 0,
  AGE  = 65, WT = 90, HT = 170, SCR = 70, SEX = 0, CRRT = 0
)

data_map <- bind_rows(dose_df, obs_df) %>%
  arrange(time, desc(evid))

fit_map <- mapbayest(mod, data = data_map)

print(fit_map)
get_eta(fit_map)
plot(fit_map)

# Posterior simulation
sim_post <- fit_map %>%
  use_posterior() %>%
  ev(ev(amt = 2000, ii = 8, addl = 7, tinf = 3, cmt = 1)) %>%
  mrgsim(end = 64, delta = 0.1) %>%
  as.data.frame()

plot(sim_post$time, sim_post$CP, type = "l", xlab = "Time (h)", ylab = "CP (mg/L)")
points(obs_times, dv_obs, pch = 16)
