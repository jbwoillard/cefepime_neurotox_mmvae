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
