from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    out_dir = root / "outputs"
    csv_path = out_dir / "master_dataset.csv"

    if not csv_path.exists():
        raise FileNotFoundError(f"Missing: {csv_path}")

    df = pd.read_csv(csv_path)

    issues = pd.DataFrame(index=df.index)
    issues["missing_pdb_id"] = df["pdb_id"].astype(str).str.strip().eq("")
    issues["duplicate_pdb_id"] = df["pdb_id"].astype(str).str.upper().duplicated(keep=False)
    issues["missing_delta_g"] = pd.to_numeric(df["delta_g_kcal_mol"], errors="coerce").isna()
    issues["missing_rna_class"] = df["rna_class"].astype(str).str.strip().eq("")
    issues["has_any_issue"] = issues.any(axis=1)

    issue_rows = df.loc[issues["has_any_issue"], ["record_id", "pdb_id", "delta_g_kcal_mol", "rna_class", "quality_flag"]].copy()
    tags = []
    cols = [c for c in issues.columns if c != "has_any_issue"]
    for idx in issue_rows.index:
        row_tags = [c for c in cols if bool(issues.at[idx, c])]
        tags.append("|".join(row_tags))
    issue_rows["issue_tags"] = tags

    summary = {
        "rows_total": int(len(df)),
        "rows_with_issues": int(issues["has_any_issue"].sum()),
        "issue_counts": {k: int(issues[k].sum()) for k in cols},
    }

    out_summary = out_dir / "step3_quality_audit_summary.json"
    out_csv = out_dir / "step3_quality_audit_issues.csv"
    out_summary.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    issue_rows.to_csv(out_csv, index=False)

    print("Saved:")
    print(out_summary)
    print(out_csv)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
