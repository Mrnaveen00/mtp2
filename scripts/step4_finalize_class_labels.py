from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ALLOWED = {
    "class_I_single_stranded",
    "class_II_duplex",
    "class_III_tRNA",
    "class_IV_loop",
    "class_V_small_fragment",
    "class_VI_misc",
}


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    out_dir = root / "outputs"

    in_csv = out_dir / "master_dataset.csv"
    out_csv = out_dir / "master_dataset_classified.csv"
    out_summary = out_dir / "step4_class_assignment_summary.json"

    if not in_csv.exists():
        raise FileNotFoundError(f"Missing: {in_csv}")

    df = pd.read_csv(in_csv)
    cls = df["rna_class"].fillna("").astype(str).str.strip()
    non_empty = cls.ne("")
    invalid = non_empty & ~cls.isin(ALLOWED)

    df.to_csv(out_csv, index=False)

    summary = {
        "rows_total": int(len(df)),
        "rows_classified": int(non_empty.sum()),
        "rows_unclassified": int((~non_empty).sum()),
        "rows_invalid_class": int(invalid.sum()),
        "class_counts": cls[non_empty].value_counts().to_dict(),
        "output_csv": str(out_csv),
    }

    out_summary.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("Saved:")
    print(out_csv)
    print(out_summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
