#!/usr/bin/env python3
"""
ÉTAPE 0 — AUDIT LOCAL
Audite les tables MIMIC-IV dans data_mimicv/ et produit outputs/mimic_audit.md
Usage: python scripts/mimic_audit.py --data-dir data_mimicv
"""
import argparse
import gzip
import csv
import os
from pathlib import Path
from datetime import datetime

import duckdb


def get_columns_gz(path: Path) -> list:
    with gzip.open(path, "rt") as f:
        reader = csv.reader(f)
        return next(reader)


def count_rows_duckdb(con, path: Path) -> int:
    try:
        result = con.execute(
            f"SELECT COUNT(*) FROM read_csv_auto('{path}', compression='gzip')"
        ).fetchone()
        return result[0]
    except Exception as e:
        return f"ERROR: {e}"


def audit_table(con, path: Path) -> dict:
    name = path.stem.replace(".csv", "")
    cols = get_columns_gz(path)
    n_rows = count_rows_duckdb(con, path)
    size_mb = path.stat().st_size / 1024 / 1024
    return {
        "name": name,
        "path": str(path),
        "size_mb": round(size_mb, 1),
        "n_rows": n_rows,
        "n_cols": len(cols),
        "columns": cols,
    }


def check_cefepime_presence(con, path: Path, column: str) -> dict:
    try:
        q = f"""
        SELECT COUNT(*) as n
        FROM read_csv_auto('{path}', compression='gzip')
        WHERE lower("{column}") LIKE '%cefepime%'
           OR lower("{column}") LIKE '%maxipime%'
        """
        n = con.execute(q).fetchone()[0]
        return {"column": column, "n_cefepime": n}
    except Exception as e:
        return {"column": column, "n_cefepime": f"ERROR: {e}"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data_mimicv")
    parser.add_argument("--output-dir", default="outputs")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    con = duckdb.connect(":memory:")
    con.execute("SET threads=4; SET memory_limit='4GB';")

    gz_files = sorted(data_dir.glob("*.csv.gz"))
    print(f"Found {len(gz_files)} .csv.gz files in {data_dir}")

    tables = []
    for p in gz_files:
        print(f"  Auditing {p.name} ...", flush=True)
        info = audit_table(con, p)
        tables.append(info)
        print(f"    {info['n_rows']:,} rows × {info['n_cols']} cols ({info['size_mb']} MB)")

    # Check cefepime presence in drug-related tables
    cef_checks = {}
    drug_tables = {
        "emar.csv.gz": "medication",
        "prescriptions.csv.gz": "drug",
        "pharmacy.csv.gz": "medication",
        "poe.csv.gz": "order_type",
    }
    for fname, col in drug_tables.items():
        p = data_dir / fname
        if p.exists():
            print(f"  Checking cefepime in {fname}:{col} ...", flush=True)
            r = check_cefepime_presence(con, p, col)
            cef_checks[fname] = r
            print(f"    -> {r['n_cefepime']} cefepime records")

    # Write audit markdown
    audit_path = output_dir / "mimic_audit.md"
    with open(audit_path, "w") as f:
        f.write(f"# MIMIC-IV Audit\n\n")
        f.write(f"Generated: {datetime.now().isoformat()}\n\n")
        f.write(f"Data directory: `{data_dir}`\n\n")
        f.write(f"## Summary\n\n")
        f.write(f"| Table | Rows | Cols | Size (MB) |\n")
        f.write(f"|-------|------|------|----------|\n")
        for t in tables:
            n = t['n_rows'] if isinstance(t['n_rows'], int) else f"ERR"
            f.write(f"| {t['name']} | {n:,} | {t['n_cols']} | {t['size_mb']} |\n")
        f.write(f"\n## Cefepime Detection\n\n")
        for fname, r in cef_checks.items():
            f.write(f"- **{fname}** (col: `{r['column']}`): {r['n_cefepime']} records\n")
        f.write(f"\n## Table Details\n\n")
        for t in tables:
            f.write(f"### {t['name']}\n")
            f.write(f"- Path: `{t['path']}`\n")
            f.write(f"- Rows: {t['n_rows']:,}\n" if isinstance(t['n_rows'], int) else f"- Rows: {t['n_rows']}\n")
            f.write(f"- Size: {t['size_mb']} MB\n")
            f.write(f"- Columns ({t['n_cols']}):\n")
            for c in t['columns']:
                f.write(f"  - `{c}`\n")
            f.write("\n")

    print(f"\nAudit saved to {audit_path}")

    # Print tables available vs expected
    available = {p.stem.replace(".csv", "") for p in gz_files}
    expected = {
        "emar", "emar_detail", "prescriptions", "pharmacy",
        "patients", "admissions", "diagnoses_icd", "d_icd_diagnoses",
        "labevents", "d_labitems", "microbiologyevents",
        "transfers", "omr",
    }
    missing = expected - available
    if missing:
        print(f"\nExpected but missing tables: {missing}")
    extra = available - expected
    if extra:
        print(f"Extra tables found: {extra}")

    con.close()
    return tables, cef_checks


if __name__ == "__main__":
    main()
