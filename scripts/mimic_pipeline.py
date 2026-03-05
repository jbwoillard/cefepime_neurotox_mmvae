#!/usr/bin/env python3
"""
ÉTAPE 0-7 — ORCHESTRATEUR PIPELINE MIMIC-IV CEFEPIME
Enchaîne : audit → extraction → features → inférence → rapport → tests

Usage:
  python scripts/mimic_pipeline.py --data-dir data_mimicv --output-dir outputs/mimicv_results
  python scripts/mimic_pipeline.py --data-dir data_mimicv --output-dir outputs/mimicv_results --smoke
"""
from __future__ import annotations

import argparse
import sys
import os
import json
import traceback
from pathlib import Path
from datetime import datetime

# Ensure project root on path
ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))


def log(msg: str):
    ts = datetime.now().strftime("%H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def log_step(step: str, status: str, detail: str = ""):
    icon = "✓" if status == "ok" else ("⚠" if status == "warn" else "✗")
    print(f"  {icon} {step}: {detail}", flush=True)


def write_progress(output_dir: Path, step: str, status: str, detail: str = ""):
    p = output_dir / "progress_log.md"
    mode = "a" if p.exists() else "w"
    ts = datetime.now().isoformat(timespec="seconds")
    with open(p, mode) as f:
        if not p.stat().st_size if p.exists() else True:
            f.write("# Pipeline MIMIC-IV Cefepime — Progress Log\n\n")
        status_icon = {"ok": "✅", "warn": "⚠️", "error": "❌"}.get(status, "ℹ️")
        f.write(f"- {ts} {status_icon} **{step}**: {detail}\n")


def run_step(name: str, fn, output_dir: Path, **kwargs):
    """Run a pipeline step with error handling."""
    log(f"--- {name} ---")
    try:
        result = fn(**kwargs)
        write_progress(output_dir, name, "ok", str(result)[:200] if result else "done")
        log_step(name, "ok", "done")
        return result
    except Exception as e:
        msg = f"{type(e).__name__}: {e}"
        write_progress(output_dir, name, "error", msg)
        log_step(name, "error", msg)
        traceback.print_exc()
        raise


# ---------------------------------------------------------------------------
# Step wrappers
# ---------------------------------------------------------------------------

def step_audit(data_dir: Path, out_dir: Path):
    from scripts.mimic_audit import main as audit_main
    import sys
    sys_argv_backup = sys.argv
    sys.argv = ["mimic_audit.py", "--data-dir", str(data_dir), "--output-dir", str(out_dir)]
    try:
        audit_main()
    finally:
        sys.argv = sys_argv_backup
    return "audit done"


def step_extract(data_dir: Path, out_dir: Path, smoke: bool):
    from scripts.mimic_extract_cefepime import main as extract_main
    import sys
    args_list = ["mimic_extract_cefepime.py", "--data-dir", str(data_dir), "--output-dir", str(out_dir)]
    if smoke:
        args_list.append("--smoke")
    sys_argv_backup = sys.argv
    sys.argv = args_list
    try:
        df = extract_main()
    finally:
        sys.argv = sys_argv_backup
    return f"{len(df)} episodes extracted"


def step_features(data_dir: Path, out_dir: Path, smoke: bool):
    from scripts.mimic_build_episode_features import main as feat_main
    import sys
    args_list = ["mimic_build_episode_features.py", "--data-dir", str(data_dir), "--output-dir", str(out_dir)]
    if smoke:
        args_list.append("--smoke")
    sys_argv_backup = sys.argv
    sys.argv = args_list
    try:
        df = feat_main()
    finally:
        sys.argv = sys_argv_backup
    return f"{len(df)} episodes with features"


def step_infer(out_dir: Path, smoke: bool):
    from scripts.mimic_infer_and_recommend import main as infer_main
    import sys
    args_list = ["mimic_infer_and_recommend.py", "--output-dir", str(out_dir)]
    if smoke:
        args_list.append("--smoke")
    sys_argv_backup = sys.argv
    sys.argv = args_list
    try:
        df = infer_main()
    finally:
        sys.argv = sys_argv_backup
    return f"{len(df)} episodes with predictions"


def step_report(out_dir: Path, smoke: bool):
    """Generate markdown report from results CSV — includes new neurotox label definitions."""
    import pandas as pd
    import numpy as np

    csv_path = out_dir / "cefepime_reco_results.csv"
    if not csv_path.exists():
        return "no results CSV found"

    df = pd.read_csv(csv_path)
    report_path = out_dir / "report.md"

    n_ep = len(df)
    n_subj = df["subject_id"].nunique() if "subject_id" in df else "N/A"

    def coverage(col):
        if col not in df:
            return "N/A"
        n = df[col].notna().sum()
        return f"{n}/{n_ep} ({100*n/max(n_ep,1):.1f}%)"

    def stats(col):
        if col not in df:
            return "N/A"
        vals = df[col].dropna()
        if len(vals) == 0:
            return "N/A (all missing)"
        return (f"median={vals.median():.2f}, "
                f"IQR [{vals.quantile(0.25):.2f}–{vals.quantile(0.75):.2f}], "
                f"min={vals.min():.2f}, max={vals.max():.2f}")

    def pct_flag(col):
        if col not in df:
            return "N/A"
        try:
            n = (df[col].fillna(0).astype(float) == 1).sum()
        except Exception:
            n = 0
        return f"{n}/{n_ep} ({100*n/max(n_ep,1):.1f}%)"

    def n_label(col, val=1):
        if col not in df:
            return "N/A"
        try:
            return str((df[col].fillna(0).astype(float) == val).sum())
        except Exception:
            return "N/A"

    # Cohort counts
    n_eligible = (df.get("eligible_exposure", pd.Series(dtype=float)).fillna(0) == 1).sum() if "eligible_exposure" in df else "N/A"
    n_conf = (df.get("neuro_confounder_flag", pd.Series(dtype=float)).fillna(0) == 1).sum() if "neuro_confounder_flag" in df else "N/A"
    n_filtered = "N/A"
    if "eligible_exposure" in df and "neuro_confounder_flag" in df:
        n_filtered = (
            (df["eligible_exposure"].fillna(0) == 1) &
            (df["neuro_confounder_flag"].fillna(0) == 0)
        ).sum()

    lines = [
        "# Rapport Pipeline MIMIC-IV Cefepime",
        "",
        f"Généré: {datetime.now().isoformat(timespec='seconds')}",
        f"Mode: {'SMOKE' if smoke else 'FULL'}",
        "",
        "## 1. Population",
        f"- **Épisodes cefepime (total)**: {n_ep}",
        f"- **Patients uniques**: {n_subj}",
        f"- Source emar: {(df.get('source', pd.Series(dtype=str)) == 'emar').sum() if 'source' in df else 'N/A'}",
        f"- Source prescription: {(df.get('source', pd.Series(dtype=str)) == 'prescription').sum() if 'source' in df else 'N/A'}",
        f"- **Cohorte eligible_exposure=1**: {n_eligible} (durée ≥48h OU n_doses ≥3)",
        f"- **Confounders neurologiques (neuro_confounder_flag=1)**: {n_conf}",
        f"- **Cohorte filtrée** (eligible=1 ET confounders=0): {n_filtered}",
        "",
        "## 2. Couverture des covariables",
        f"- Poids (WT_kg): {coverage('WT_kg')}",
        f"- Âge (AGE_y): {coverage('AGE_y')}",
        f"- Créatinine: {coverage('creatinine_umol_L')}",
        f"- CLCR (TBW): {coverage('CLCR_TBW_mL_min')}",
        f"- MIC: {coverage('MIC_mg_L')}",
        "",
        "## 3. Qualité / Fallbacks",
        f"- tinf imputée (défaut): {pct_flag('tinf_imputed')}",
        f"- ii inférée (pas de 2ème dose): {pct_flag('ii_inferred')}",
        f"- Poids manquant: {pct_flag('weight_missing')}",
        f"- Unité SCr inconnue: {pct_flag('scr_unit_unknown')}",
        f"- MIC manquante: {pct_flag('mic_missing')}",
        "",
        "## 4. Labels neurotox — Prévalence par définition",
        "",
        "### 4a. Labels ICD (discharge diagnoses — 'weak label')",
        f"- **neurotox_icd_strict** (G40*/R56*/G41*) = 1: {n_label('neurotox_icd_strict')} épisodes ({coverage('neurotox_icd_strict').split('(')[1].split(')')[0] if 'neurotox_icd_strict' in df else 'N/A'})",
        f"- **neurotox_icd_intermediate** (+G93.4*/G92*/myoclonus) = 1: {n_label('neurotox_icd_intermediate')} épisodes",
        f"- **neurotox_label** (legacy large) = 1: {n_label('neurotox_label')} épisodes",
        "",
        "### 4b. Proxy temporel post-cefepime [+6h, +96h]",
        f"- **neurotox_post_cefepime_proxy** (AED OU benzo IV new start) = 1: {n_label('neurotox_post_cefepime_proxy')}",
        f"  - Proxy A (AED new start): {n_label('proxy_aed_new_start')} épisodes",
        f"  - Proxy C (Benzo IV new start): {n_label('proxy_benzo_iv_new_start')} épisodes",
        f"  - Proxy B (EEG hadm-level): {n_label('proxy_eeg_hadm')} épisodes (sans timestamp précis)",
        f"  - Coverage proxy (non-NA): {coverage('neurotox_post_cefepime_proxy')}",
        "",
        "### 4c. Avertissements définitions",
        "- **neurotox_icd_strict**: haute spécificité (crises convulsives/SE), sensibilité réduite",
        "- **neurotox_icd_intermediate**: compromis spec/sensibilité (+encéphalopathie métabolique)",
        "- **neurotox_post_cefepime_proxy**: plausibilité temporelle ↑ MAIS confondeurs non contrôlés",
        "  (ex: initiation AED pour autre raison que cefepime; crises préexistantes non documentées)",
        "- **Label ICD = 'weak label'** : non timestampé, biais de codage, manque sensibilité",
        "",
        "## 5. Posologie initiale",
        f"- dose_per_admin_mg_init: {stats('dose_per_admin_mg_init')}",
        f"- ii_h_init: {stats('ii_h_init')}",
        f"- tinf_h_init: {stats('tinf_h_init')}",
        f"- dose_daily_mg_init: {stats('dose_daily_mg_init')}",
    ]

    if "infusion_type_init" in df:
        for it, cnt in df["infusion_type_init"].value_counts().items():
            lines.append(f"  - {it}: {cnt} ({100*cnt/n_ep:.1f}%)")

    lines += [
        "",
        "## 6. Posologie recommandée",
        f"- dose_per_admin_mg_best: {stats('dose_per_admin_mg_best')}",
        f"- ii_h_best: {stats('ii_h_best')}",
        f"- tinf_h_best: {stats('tinf_h_best')}",
        f"- dose_daily_mg_best: {stats('dose_daily_mg_best')}",
    ]

    if "infusion_type_best" in df:
        for it, cnt in df["infusion_type_best"].value_counts().items():
            lines.append(f"  - {it}: {cnt} ({100*cnt/n_ep:.1f}%)")

    lines += [
        "",
        "## 7. Prédictions PK/PD sous posologie initiale",
        f"- Cmin_pred_init: {stats('Cmin_pred_init')}",
        f"- Cmean_pred_init: {stats('Cmean_pred_init')}",
        f"- fT_gt_MIC_pct_init: {stats('fT_gt_MIC_pct_init')}",
        "",
        "## 8. Prédictions PK/PD sous posologie recommandée",
        f"- Cmin_pred_best: {stats('Cmin_pred_best')}",
        f"- Cmean_pred_best: {stats('Cmean_pred_best')}",
        f"- fT_gt_MIC_pct_best: {stats('fT_gt_MIC_pct_best')}",
        f"- neurotox_risk_pred_best: {stats('neurotox_risk_pred_best')}",
        f"- score_best: {stats('score_best')}",
        "",
        "## 9. Efficacité",
        f"- efficacy_label=1 (survie): {n_label('efficacy_label')} épisodes",
        "",
        "## 10. Avertissements méthodologiques",
        "- **Label ICD neurotox**: discharge codes non timestampés → 'weak label' pour causalité cefepime.",
        "  Préférer neurotox_icd_strict (convulsions/SE) pour haute spécificité.",
        "- **MIC**: majorité des cas MIC non disponible → fallback MIC=1.0 µg/mL (EUCAST S ≤ 8).",
        "- **Proxy efficacité**: survie hospitalière (hospital_expire_flag=0). Confondeur sévérité ++.",
        "- **Pas de TDM**: concentrations prédites par PK simulateur (paramètres typiques, ETAs=0).",
        "- **CRRT**: données ICU absentes → CRRT=0 pour tous.",
        "- **Poids**: si absent (OMR), fallback 70 kg.",
        "- **Modèle MMVAE**: entraîné sur données simulées (PK synthétiques). Validation clinique requise.",
        "- **Proxy temporel**: plausibilité causale améliorée mais confondeurs non totalement contrôlés.",
        "- **neuro_confounder_flag**: ICD de la même hospitalisation → ne distingue pas pré-existant vs incident.",
    ]

    with open(report_path, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"  Report saved: {report_path}")
    return f"report: {n_ep} episodes"


def step_stratified_analysis(out_dir: Path, smoke: bool):
    """Produce stratified summary tables by CLCR, age, dose quartiles, exposure quartiles."""
    import pandas as pd
    import numpy as np
    import os

    csv_path = out_dir / "cefepime_reco_results.csv"
    if not csv_path.exists():
        return "no results CSV — skip stratified analysis"

    df = pd.read_csv(csv_path)
    strat_dir = out_dir / "stratified_tables"
    strat_dir.mkdir(parents=True, exist_ok=True)

    # Helper: aggregate summary (no raw data)
    def summarize(grp, label_cols):
        row = {}
        row["n_episodes"] = len(grp)
        row["n_patients"] = grp["subject_id"].nunique() if "subject_id" in grp else np.nan
        for col in ["CLCR_TBW_mL_min", "AGE_y", "WT_kg", "dose_daily_mg_init",
                    "Cmin_pred_init", "Cmean_pred_init", "fT_gt_MIC_pct_init",
                    "neurotox_risk_pred_init", "score_init",
                    "Cmin_pred_best", "Cmean_pred_best", "fT_gt_MIC_pct_best",
                    "neurotox_risk_pred_best", "score_best"]:
            if col in grp:
                vals = grp[col].dropna()
                row[f"{col}_median"] = vals.median() if len(vals) > 0 else np.nan
                row[f"{col}_q25"] = vals.quantile(0.25) if len(vals) > 0 else np.nan
                row[f"{col}_q75"] = vals.quantile(0.75) if len(vals) > 0 else np.nan
        for lc in label_cols:
            if lc in grp:
                vals = grp[lc].fillna(0)
                row[f"{lc}_n"] = int((vals == 1).sum())
                row[f"{lc}_pct"] = float(100 * (vals == 1).sum() / max(len(vals), 1))
        return row

    label_cols = [
        "neurotox_icd_strict", "neurotox_icd_intermediate",
        "neurotox_post_cefepime_proxy", "neurotox_label",
        "neuro_confounder_flag", "eligible_exposure", "efficacy_label",
    ]

    tables_written = []

    # --- 1. CLCR strata ---
    if "CLCR_TBW_mL_min" in df:
        bins = [0, 30, 60, 90, float("inf")]
        labels_b = ["<30", "30-59", "60-89", "≥90"]
        df["clcr_strata"] = pd.cut(df["CLCR_TBW_mL_min"], bins=bins, labels=labels_b, right=False)
        rows = []
        for strat, grp in df.groupby("clcr_strata", observed=True):
            r = summarize(grp, label_cols)
            r["clcr_strata"] = str(strat)
            rows.append(r)
        if rows:
            t = pd.DataFrame(rows).set_index("clcr_strata")
            t.to_csv(strat_dir / "by_clcr_strata.csv")
            tables_written.append("by_clcr_strata.csv")

    # --- 2. Age strata ---
    if "AGE_y" in df:
        df["age_strata"] = pd.cut(df["AGE_y"], bins=[0, 65, float("inf")],
                                  labels=["<65", "≥65"], right=False)
        rows = []
        for strat, grp in df.groupby("age_strata", observed=True):
            r = summarize(grp, label_cols)
            r["age_strata"] = str(strat)
            rows.append(r)
        if rows:
            t = pd.DataFrame(rows).set_index("age_strata")
            t.to_csv(strat_dir / "by_age_strata.csv")
            tables_written.append("by_age_strata.csv")

    # --- 3. Dose initiale quartiles ---
    if "dose_daily_mg_init" in df:
        df["dose_q"] = pd.qcut(df["dose_daily_mg_init"].dropna().reindex(df.index),
                                q=4, labels=["Q1", "Q2", "Q3", "Q4"], duplicates="drop")
        rows = []
        for strat, grp in df.groupby("dose_q", observed=True):
            r = summarize(grp, label_cols)
            r["dose_quartile"] = str(strat)
            rows.append(r)
        if rows:
            t = pd.DataFrame(rows).set_index("dose_quartile")
            t.to_csv(strat_dir / "by_dose_quartile.csv")
            tables_written.append("by_dose_quartile.csv")

    # --- 4. Cmin_pred_init quartiles ---
    if "Cmin_pred_init" in df:
        df["cmin_q"] = pd.qcut(df["Cmin_pred_init"].dropna().reindex(df.index),
                                q=4, labels=["Q1", "Q2", "Q3", "Q4"], duplicates="drop")
        rows = []
        for strat, grp in df.groupby("cmin_q", observed=True):
            r = summarize(grp, label_cols)
            r["cmin_quartile"] = str(strat)
            rows.append(r)
        if rows:
            t = pd.DataFrame(rows).set_index("cmin_quartile")
            t.to_csv(strat_dir / "by_cmin_pred_quartile.csv")
            tables_written.append("by_cmin_pred_quartile.csv")

    # --- 5. Eligible exposure filter ---
    if "eligible_exposure" in df:
        rows = []
        for strat, grp in df.groupby("eligible_exposure", observed=True):
            r = summarize(grp, label_cols)
            r["eligible_exposure"] = int(strat)
            rows.append(r)
        if rows:
            t = pd.DataFrame(rows).set_index("eligible_exposure")
            t.to_csv(strat_dir / "by_eligible_exposure.csv")
            tables_written.append("by_eligible_exposure.csv")

    # --- 6. Confounder filter ---
    if "neuro_confounder_flag" in df:
        rows = []
        for strat, grp in df.groupby(df["neuro_confounder_flag"].fillna(0).astype(int), observed=True):
            r = summarize(grp, label_cols)
            r["neuro_confounder_flag"] = int(strat)
            rows.append(r)
        if rows:
            t = pd.DataFrame(rows).set_index("neuro_confounder_flag")
            t.to_csv(strat_dir / "by_confounder_flag.csv")
            tables_written.append("by_confounder_flag.csv")

    print(f"  Stratified tables saved: {tables_written}")
    return f"stratified: {len(tables_written)} tables"


def step_smoke_test(output_dir: Path):
    """Smoke test: check output file and all required columns (posologie + labels + PK)."""
    import pandas as pd
    csv_path = output_dir / "cefepime_reco_results.csv"
    assert csv_path.exists(), f"Output CSV not found: {csv_path}"
    df = pd.read_csv(csv_path)
    assert len(df) > 0, "Output CSV is empty"

    # Core columns (always required)
    required_cols = [
        "subject_id", "hadm_id",
        "dose_per_admin_mg_init", "ii_h_init", "tinf_h_init",
        "Cmin_pred_init", "Cmean_pred_init",
        "neurotox_risk_pred_init",
        "dose_per_admin_mg_best", "ii_h_best", "tinf_h_best",
        "Cmin_pred_best", "Cmean_pred_best",
        "neurotox_risk_pred_best",
        "CLCR_TBW_mL_min",
        "neurotox_label",            # legacy
    ]
    # New label columns (warn if missing, don't fail — may be missing in old CSV)
    new_label_cols = [
        "neurotox_icd_strict",
        "neurotox_icd_intermediate",
        "neurotox_post_cefepime_proxy",
        "neuro_confounder_flag",
        "eligible_exposure",
    ]

    missing_core = [c for c in required_cols if c not in df.columns]
    missing_new = [c for c in new_label_cols if c not in df.columns]

    if missing_core:
        raise AssertionError(f"Missing CORE columns: {missing_core}")
    if missing_new:
        print(f"  [WARN] New label columns not yet in CSV (run full pipeline): {missing_new}")
    else:
        print(f"  New label columns present: {new_label_cols}")

    print(f"  Smoke test OK: {len(df)} rows, {len(df.columns)} columns")
    # Print label prevalences (no raw data)
    for col in ["neurotox_label", "neurotox_icd_strict", "neurotox_icd_intermediate",
                "neurotox_post_cefepime_proxy", "neuro_confounder_flag", "eligible_exposure"]:
        if col in df.columns:
            n1 = int((df[col].fillna(0) == 1).sum())
            print(f"    {col}=1: {n1}/{len(df)} ({100*n1/max(len(df),1):.1f}%)")
    return "smoke test passed"


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Pipeline MIMIC-IV cefepime")
    parser.add_argument("--data-dir", default="data_mimicv", help="MIMIC data directory")
    parser.add_argument("--output-dir", default="outputs/mimicv_results", help="Output directory")
    parser.add_argument("--smoke", action="store_true", help="Run on small subset (50 episodes)")
    parser.add_argument("--skip-audit", action="store_true", help="Skip table audit")
    parser.add_argument("--start-from", default="audit",
                        choices=["audit", "extract", "features", "infer", "report"],
                        help="Start from this step (skip previous)")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (ROOT / "outputs").mkdir(exist_ok=True)

    smoke_tag = " [SMOKE MODE]" if args.smoke else ""
    log(f"=== Pipeline MIMIC-IV Cefepime{smoke_tag} ===")
    log(f"Data: {data_dir.resolve()}")
    log(f"Output: {output_dir.resolve()}")

    # Write header to progress log
    p = output_dir / "progress_log.md"
    with open(p, "w") as f:
        f.write(f"# Pipeline MIMIC-IV Cefepime — Progress Log\n\n")
        f.write(f"Started: {datetime.now().isoformat()}\n")
        f.write(f"Mode: {'SMOKE' if args.smoke else 'FULL'}\n\n")

    steps_order = ["audit", "extract", "features", "infer", "report"]
    start_idx = steps_order.index(args.start_from)

    try:
        if steps_order.index("audit") >= start_idx and not args.skip_audit:
            run_step("ÉTAPE 0 — Audit", step_audit, output_dir,
                     data_dir=data_dir, out_dir=output_dir)

        if steps_order.index("extract") >= start_idx:
            run_step("ÉTAPE 1 — Extraction cefepime", step_extract, output_dir,
                     data_dir=data_dir, out_dir=output_dir, smoke=args.smoke)

        if steps_order.index("features") >= start_idx:
            run_step("ÉTAPE 2+3 — Covariables + Labels (strict/intermediate/proxy/confounder)",
                     step_features, output_dir,
                     data_dir=data_dir, out_dir=output_dir, smoke=args.smoke)

        if steps_order.index("infer") >= start_idx:
            run_step("ÉTAPE 5+6 — Inférence + Recommandation", step_infer, output_dir,
                     out_dir=output_dir, smoke=args.smoke)

        if steps_order.index("report") >= start_idx:
            run_step("ÉTAPE 7 — Rapport", step_report, output_dir,
                     out_dir=output_dir, smoke=args.smoke)
            run_step("ÉTAPE 8 — Stratified Analysis", step_stratified_analysis, output_dir,
                     out_dir=output_dir, smoke=args.smoke)

        # Always run smoke test at the end
        log("--- Smoke Test ---")
        step_smoke_test(output_dir)
        write_progress(output_dir, "Smoke Test", "ok", "all checks passed")

    except Exception as e:
        write_progress(output_dir, "PIPELINE", "error", str(e))
        log(f"PIPELINE FAILED: {e}")
        sys.exit(1)

    log("=== Pipeline completed successfully ===")
    log(f"Results: {output_dir / 'cefepime_reco_results.csv'}")
    log(f"Report:  {output_dir / 'report.md'}")
    log(f"Log:     {output_dir / 'progress_log.md'}")


if __name__ == "__main__":
    main()
