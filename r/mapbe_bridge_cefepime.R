#!/usr/bin/env Rscript
# r/mapbe_bridge_cefepime.R
# Bridge MAP-BE appele par Python via subprocess
# Usage: Rscript r/mapbe_bridge_cefepime.R <input.json> <output.json>

suppressPackageStartupMessages({
  library(mrgsolve)
  library(mapbayr)
  library(dplyr)
  library(jsonlite)
})

# ---------------------------------------------------------------------------
# 0) Arguments
# ---------------------------------------------------------------------------
args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 2) stop("Usage: Rscript mapbe_bridge_cefepime.R <input.json> <output.json>")
input_path  <- args[1]
output_path <- args[2]

write_error <- function(msg) {
  res <- list(status = "error", message = as.character(msg),
              pk_individual = NULL, eta_map = list(ETA1=0, ETA2=0, ETA3=0),
              pred_profile = NULL, pred_profile_apriori = NULL,
              diagnostics = list(warnings = list(as.character(msg))))
  write(toJSON(res, auto_unbox = TRUE, null = "null", na = "null"), output_path)
  cat("[BRIDGE ERROR]", msg, "\n", file = stderr())
  quit(status = 1)
}

inp <- tryCatch(
  fromJSON(input_path, simplifyVector = TRUE),
  error = function(e) write_error(paste("JSON parse error:", e$message))
)

# ---------------------------------------------------------------------------
# 1) Modele mrgsolve mapbayr-ready (An et al. JAC 2023)
# ---------------------------------------------------------------------------
model_code <- '
$PROB Cefepime PopPK - An et al. JAC 2023 - mapbayr bridge

$PARAM @annotated
TVCLR       : 2.00   : Renal CL typique (L/h) CLCR=54 non-CRRT
TVCLCRRT    : 1.64   : CL par CRRT (L/h)
TVCLNR      : 0.526  : CL non-renale (L/h)
TVV1        : 13.4   : V1 typique (L) WT=90 kg
TVV2        : 7.52   : V2 typique (L)
TVQ         : 12.0   : Q (L/h)
ETA1        : 0      : ETA_CL (mapbayr)
ETA2        : 0      : ETA_V1 (mapbayr)
ETA3        : 0      : ETA_V2 (mapbayr)

$PARAM @annotated @covariates
AGE         : 65     : Age (ans)
WT          : 90     : Poids (kg)
HT          : 170    : Taille (cm)
SCR         : 70     : Creatinine (umol/L)
SEX         : 0      : Sexe (0=H,1=F)
CRRT        : 0      : CRRT (0/1)
CLCR_LBW_IN : -1     : CLCR LBW externe (<0=calc interne)

$CMT @annotated
CENT   : Central (mg)
PERIPH : Peripherique (mg)

$OMEGA @annotated @diagonal
ETA_CLT : 0.0856280 : IIV CL (29.9%CV)
ETA_V1  : 0.3560760 : IIV V1 (65.4%CV)
ETA_V2  : 0.0294899 : IIV V2 (17.3%CV)

$SIGMA @annotated
PROP : 0.050176 : Erreur prop (0.224^2)
ADD  : 41.4736  : Erreur add (6.44^2)

$GLOBAL
const double REF_CLCR = 54.0;
const double REF_WT   = 90.0;

double LBW_calc, CLCR_LBW, CL_typ, CLR_typ, V1_typ, FCRRT;
double CL, V1, V2, Q, k10, k12, k21;

$MAIN
// LBW Janmahasatian
double ht_m = HT / 100.0;
double bmi  = (ht_m > 0.01) ? WT / (ht_m * ht_m) : 0.0;
if (ht_m > 0.01) {
  LBW_calc = (SEX == 1) ?
    (9270.0 * WT) / (8780.0 + 244.0 * bmi) :
    (9270.0 * WT) / (6680.0 + 216.0 * bmi);
} else { LBW_calc = WT; }

// CLCR Cockcroft-Gault sur LBW
if (CLCR_LBW_IN > 0.0) {
  CLCR_LBW = CLCR_LBW_IN;
} else {
  CLCR_LBW = (SEX == 1) ?
    (1.04 * (140.0 - AGE) * LBW_calc) / SCR :
    (1.23 * (140.0 - AGE) * LBW_calc) / SCR;
}
if (CLCR_LBW < 0.0) CLCR_LBW = 0.0;

// Params typiques
FCRRT   = (CRRT > 0.5) ? 1.0 : 0.0;
CLR_typ = TVCLR * (CLCR_LBW / REF_CLCR);
CL_typ  = CLR_typ * (1.0 - FCRRT) + TVCLNR + TVCLCRRT * FCRRT;
V1_typ  = TVV1 * (WT / REF_WT);

// Params individuels
CL = CL_typ * exp(ETA1 + ETA(1));
V1 = V1_typ * exp(ETA2 + ETA(2));
V2 = TVV2   * exp(ETA3 + ETA(3));
Q  = TVQ;

k10 = CL / V1;
k12 = Q  / V1;
k21 = Q  / V2;

$ODE
dxdt_CENT   = -(k10 + k12) * CENT + k21 * PERIPH;
dxdt_PERIPH =  k12 * CENT - k21 * PERIPH;

$TABLE
double CP    = CENT / V1;
double IPRED = CP;
double DV    = IPRED * (1.0 + EPS(1)) + EPS(2);

$CAPTURE @annotated
DV     : Observation simulee (mg/L)
CP     : Concentration (mg/L)
CL     : CL individuelle (L/h)
V1     : V1 individuel (L)
V2     : V2 individuel (L)
Q      : Q (L/h)
CL_typ : CL typique (L/h)
FCRRT  : Flag CRRT
'

cat("[BRIDGE] Compilation modele...\n", file = stderr())
mod <- tryCatch(
  mcode("cefepime_an_mapbayr", model_code, quiet = TRUE),
  error = function(e) write_error(paste("mcode() failed:", e$message))
)
cat("[BRIDGE] Modele compile OK\n", file = stderr())

# ---------------------------------------------------------------------------
# 2) Construire data MAP depuis JSON
# ---------------------------------------------------------------------------
pat   <- inp$patient
doses <- as.data.frame(inp$doses)
obs   <- as.data.frame(inp$observations)

get_cov <- function(x, name, default) {
  v <- x[[name]]
  if (is.null(v) || (length(v) == 1 && is.na(v))) return(default)
  as.numeric(v)
}

ID_v  <- get_cov(pat, "ID", 1)
AGE_v <- get_cov(pat, "AGE", 65)
WT_v  <- get_cov(pat, "WT", 90)
HT_v  <- get_cov(pat, "HT", 170)
SCR_v <- get_cov(pat, "SCR", 70)
SEX_v <- get_cov(pat, "SEX", 0)
CRRT_v  <- get_cov(pat, "CRRT", 0)
CLCR_v  <- get_cov(pat, "CLCR_LBW_IN", -1)

make_cov_row <- function(n) data.frame(
  AGE = rep(AGE_v, n), WT = rep(WT_v, n), HT = rep(HT_v, n),
  SCR = rep(SCR_v, n), SEX = rep(SEX_v, n), CRRT = rep(CRRT_v, n),
  CLCR_LBW_IN = rep(CLCR_v, n)
)

dose_rows <- cbind(
  data.frame(
    ID   = ID_v,
    time = as.numeric(doses$time),
    evid = 1L,
    cmt  = if ("cmt" %in% names(doses)) as.integer(doses$cmt) else 1L,
    amt  = as.numeric(doses$amt),
    rate = as.numeric(doses$amt) / as.numeric(doses$tinf_h),
    DV   = NA_real_,
    mdv  = 1L
  ),
  make_cov_row(nrow(doses))
)

obs_rows <- cbind(
  data.frame(
    ID   = ID_v,
    time = as.numeric(obs$time),
    evid = 0L,
    cmt  = 1L,
    amt  = 0,
    rate = 0,
    DV   = as.numeric(obs$DV),
    mdv  = 0L
  ),
  make_cov_row(nrow(obs))
)

data_map <- bind_rows(dose_rows, obs_rows) %>% arrange(time, desc(evid))
cat("[BRIDGE] Dataset MAP:", nrow(data_map), "lignes,",
    sum(data_map$evid == 0), "obs\n", file = stderr())

# ---------------------------------------------------------------------------
# 3) MAP-BE
# ---------------------------------------------------------------------------
cat("[BRIDGE] mapbayest()...\n", file = stderr())
fit_map <- tryCatch(
  mapbayest(mod, data = data_map, verbose = FALSE),
  error = function(e) write_error(paste("mapbayest() failed:", e$message))
)
cat("[BRIDGE] MAP-BE OK\n", file = stderr())

# Extraction ETAs — get_eta() retourne un vecteur nomme
etas_raw <- tryCatch(get_eta(fit_map), error = function(e) NULL)
eta1_v <- tryCatch(as.numeric(etas_raw["ETA1"]), error = function(e) 0.0)
eta2_v <- tryCatch(as.numeric(etas_raw["ETA2"]), error = function(e) 0.0)
eta3_v <- tryCatch(as.numeric(etas_raw["ETA3"]), error = function(e) 0.0)
if (is.na(eta1_v)) eta1_v <- 0.0
if (is.na(eta2_v)) eta2_v <- 0.0
if (is.na(eta3_v)) eta3_v <- 0.0

cat("[BRIDGE] ETAs: ETA1=", eta1_v, " ETA2=", eta2_v, " ETA3=", eta3_v, "\n", file = stderr())

# ---------------------------------------------------------------------------
# 4) Build ev depuis doses pour simulation
# ---------------------------------------------------------------------------
build_dose_ev <- function(dr) {
  ev_list <- lapply(seq_len(nrow(dr)), function(i) {
    ev(time = dr$time[i], amt = dr$amt[i], rate = dr$rate[i], cmt = dr$cmt[i])
  })
  Reduce(c, ev_list)
}
dose_ev <- tryCatch(build_dose_ev(dose_rows), error = function(e) {
  cat("[BRIDGE WARNING] build_dose_ev failed:", e$message, "\n", file = stderr())
  ev(amt = dose_rows$amt[1], rate = dose_rows$rate[1], cmt = 1)
})

# ---------------------------------------------------------------------------
# 5) Simulation a posteriori (MAP ETAs)
# ---------------------------------------------------------------------------
pred_times <- if (!is.null(inp$pred_times) && length(inp$pred_times) > 0) {
  as.numeric(inp$pred_times)
} else {
  seq(0, 48, by = 0.5)
}
end_t <- max(pred_times, na.rm = TRUE)

cat("[BRIDGE] Simulation a posteriori...\n", file = stderr())
sim_post <- tryCatch({
  fit_map %>%
    use_posterior() %>%
    ev(dose_ev) %>%
    mrgsim(tgrid = pred_times) %>%
    as.data.frame()
}, error = function(e) {
  cat("[BRIDGE WARNING] sim_post failed:", e$message, "\n", file = stderr())
  NULL
})

# Extraire CL, V1, V2, Q depuis la simulation
if (!is.null(sim_post) && nrow(sim_post) > 1 && "CL" %in% names(sim_post)) {
  cl_vals <- sim_post$CL[sim_post$CL > 0]
  CL_ind <- if (length(cl_vals) > 0) cl_vals[1] else NA
  V1_ind <- sim_post$V1[sim_post$V1 > 0][1]
  V2_ind <- sim_post$V2[sim_post$V2 > 0][1]
  Q_ind  <- sim_post$Q[sim_post$Q > 0][1]
} else {
  # Fallback calcul depuis ETAs
  CLCR_use <- if (CLCR_v > 0) CLCR_v else 54.0
  FCRRT_use <- if (CRRT_v > 0.5) 1.0 else 0.0
  CL_typ_fb <- (2.00 * CLCR_use / 54.0) * (1 - FCRRT_use) + 0.526 + 1.64 * FCRRT_use
  V1_typ_fb <- 13.4 * WT_v / 90.0
  CL_ind <- CL_typ_fb * exp(eta1_v)
  V1_ind <- V1_typ_fb * exp(eta2_v)
  V2_ind <- 7.52 * exp(eta3_v)
  Q_ind  <- 12.0
}
if (is.na(CL_ind) || is.null(CL_ind)) CL_ind <- 2.0
if (is.na(V1_ind) || is.null(V1_ind)) V1_ind <- 13.4
if (is.na(V2_ind) || is.null(V2_ind)) V2_ind <- 7.52
if (is.na(Q_ind)  || is.null(Q_ind))  Q_ind  <- 12.0

# ---------------------------------------------------------------------------
# 6) Simulation a priori (ETAs = 0)
# ---------------------------------------------------------------------------
cat("[BRIDGE] Simulation a priori...\n", file = stderr())
sim_apriori <- tryCatch({
  mod %>%
    param(AGE = AGE_v, WT = WT_v, HT = HT_v, SCR = SCR_v,
          SEX = SEX_v, CRRT = CRRT_v, CLCR_LBW_IN = CLCR_v,
          ETA1 = 0, ETA2 = 0, ETA3 = 0) %>%
    ev(dose_ev) %>%
    mrgsim(tgrid = pred_times) %>%
    as.data.frame()
}, error = function(e) {
  cat("[BRIDGE WARNING] sim_apriori failed:", e$message, "\n", file = stderr())
  NULL
})

# ---------------------------------------------------------------------------
# 7) Construire output
# ---------------------------------------------------------------------------
build_profile <- function(df) {
  if (is.null(df) || nrow(df) == 0) return(NULL)
  list(times = round(df$time, 4), CP = round(df$CP, 6))
}

result <- list(
  status  = "ok",
  message = "",
  pk_individual = list(
    CL = round(as.numeric(CL_ind), 4),
    V1 = round(as.numeric(V1_ind), 4),
    V2 = round(as.numeric(V2_ind), 4),
    Q  = round(as.numeric(Q_ind),  4)
  ),
  eta_map = list(ETA1 = round(eta1_v, 6),
                 ETA2 = round(eta2_v, 6),
                 ETA3 = round(eta3_v, 6)),
  pred_profile         = build_profile(sim_post),
  pred_profile_apriori = build_profile(sim_apriori),
  diagnostics = list(
    n_obs   = nrow(obs_rows),
    n_doses = nrow(dose_rows),
    warnings = list()
  )
)

write(toJSON(result, auto_unbox = TRUE, null = "null", na = "null"), output_path)
cat("[BRIDGE] Output:", output_path, "\n", file = stderr())
cat("[BRIDGE] CL=", CL_ind, " V1=", V1_ind, " V2=", V2_ind,
    " Q=", Q_ind, "\n", file = stderr())
