# Refresh Predictions Report

**Date**: 2026-03-04 09:54:58
**Checkpoint**: `/Users/woillp01/Documents/cefepime/data/models/mmvae_best.pt`
**Artifacts**: `/Users/woillp01/Documents/cefepime/data/artifacts`
**Episodes processed**: 53369
**Inference errors**: 0
**Elapsed**: 952.1s
**--recommend**: True

## Score config
```yaml
neurotox_veto_threshold: 0.2
neurotox_quadratic_weight: 5.0
efficacy_weight: 1.0
pkpd_weight: 0.5
dose_penalty_per_gram: 0.1
dose_penalty_veto_multiplier: 5.0
```

## Init predictions
- **neurotox_risk_pred_init**: min=0.0612 / median=0.3277 / max=0.6682  (n=53369)
- **efficacy_pred_init**: min=0.0000 / median=1.0000 / max=1.0000  (n=53369)
- **pkpd_pred_init**: min=0.0388 / median=0.9994 / max=1.0000  (n=53369)
- **Cmin_pred_init**: min=0.0000 / median=24.3060 / max=1095.2740  (n=53369)
- **Cmean_pred_init**: min=0.5790 / median=58.6470 / max=1221.6890  (n=53369)
- **Cmax_pred_init**: min=5.0330 / median=160.8720 / max=1425.7770  (n=53369)
- **score_init**: min=-27.5723 / median=-15.1037 / max=1.4203  (n=53369)

## Best predictions
- **neurotox_risk_pred_best**: min=0.0257 / median=0.1298 / max=0.3989  (n=53369)
- **efficacy_pred_best**: min=0.0000 / median=0.9999 / max=1.0000  (n=53369)
- **pkpd_pred_best**: min=0.0119 / median=0.9988 / max=1.0000  (n=53369)
- **Cmin_pred_best**: min=0.0000 / median=4.7310 / max=226.0090  (n=53369)
- **Cmean_pred_best**: min=0.0110 / median=5.4180 / max=250.1250  (n=53369)
- **Cmax_pred_best**: min=0.2280 / median=6.3800 / max=342.5350  (n=53369)
- **score_best**: min=-14.1144 / median=1.3760 / max=1.4840  (n=53369)
- **dose_per_admin_mg_best**: min=250.0000 / median=250.0000 / max=6000.0000  (n=53369)
- **ii_h_best**: min=6.0000 / median=24.0000 / max=48.0000  (n=53369)
- **tinf_h_best**: min=0.5000 / median=24.0000 / max=24.0000  (n=53369)

### Infusion type (best regimen)
- continuous_24h: 44735 (83.8%)
- short_1.0h: 3625 (6.8%)
- short_0.5h: 3600 (6.7%)
- extended_3h: 1409 (2.6%)

## Delta vs previous output
- Previous rows: 53369 / Current rows: 53369
- **neurotox_risk_pred_init**: 0/53369 values changed
- **efficacy_pred_init**: 0/53369 values changed
- **score_init**: 0/53369 values changed
- **score_best**: 0/53369 values changed
