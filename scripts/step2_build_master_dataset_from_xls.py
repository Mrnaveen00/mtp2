from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


MASTER_COLUMNS = [
    "record_id",
    "pdb_id",
    "pkd",
    "delta_g_kcal_mol",
    "temperature_k",
    "ph",
    "protein_chains",
    "rna_chains",
    "rna_class",
    "source",
    "quality_flag",
    "include_in_training",
    "notes",
]

CLASS_MAP = {
    "complexes with single-stranded rna": "class_I_single_stranded",
    "complexes with duplex rna": "class_II_duplex",
    "complexes with trna": "class_III_tRNA",
    "complexes with rna loop structure": "class_IV_loop",
    "complexes with small rna fragment": "class_V_small_fragment",
    "miscellaneous complexes": "class_VI_misc",
    "miscellaneous": "class_VI_misc",
}


def _to_float_or_nan(value: object) -> float:
    text = str(value).strip()
    if text == "" or text.lower() in {"nan", "none", "unstated"}:
        return np.nan
    text = text.replace("pH", "").strip()
    try:
        return float(text)
    except ValueError:
        return np.nan


def _extract_base_pdb_id(value: object) -> str:
    token = str(value).strip().upper()
    if token == "" or token.lower() == "nan":
        return ""
    return token.split("_")[0][:4]


def _extract_chain_parts(value: object) -> tuple[str | pd._libs.missing.NAType, str | pd._libs.missing.NAType]:
    token = str(value).strip()
    if "_" not in token:
        return pd.NA, pd.NA

    suffix = token.split("_", 1)[1]
    if ":" not in suffix:
        return pd.NA, pd.NA

    left, right = suffix.split(":", 1)
    protein = left.strip() if left.strip() else pd.NA
    rna = right.strip() if right.strip() else pd.NA
    return protein, rna


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    out_dir = root / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    xls_path = root / "Datasets" / "data_table.xls"
    if not xls_path.exists():
        raise FileNotFoundError(f"Missing file: {xls_path}")

    df = pd.read_excel(xls_path)

    required = {
        "PDB ID",
        "Class",
        "pH",
        "T(k)",
        "Experimental  Kd(mol)",
        "Experimental △G（kcal/mol)",
    }
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    out = pd.DataFrame()
    out["pdb_id"] = df["PDB ID"].apply(_extract_base_pdb_id)
    out["pkd"] = -np.log10(pd.to_numeric(df["Experimental  Kd(mol)"], errors="coerce"))
    out["delta_g_kcal_mol"] = pd.to_numeric(df["Experimental △G（kcal/mol)"], errors="coerce")
    out["temperature_k"] = df["T(k)"].apply(_to_float_or_nan)
    out["ph"] = df["pH"].apply(_to_float_or_nan)

    chains = df["PDB ID"].apply(_extract_chain_parts)
    out["protein_chains"] = [c[0] for c in chains]
    out["rna_chains"] = [c[1] for c in chains]

    out["rna_class"] = (
        df["Class"]
        .astype(str)
        .str.strip()
        .str.lower()
        .map(CLASS_MAP)
    )

    out["source"] = "data_table.xls"
    out["quality_flag"] = "ok"
    out["include_in_training"] = True
    out["notes"] = pd.NA

    out = out[(out["pdb_id"] != "") & out["pkd"].notna()].copy()
    out = out.drop_duplicates(subset=["pdb_id"], keep="first").reset_index(drop=True)
    out.insert(0, "record_id", [f"MTP2_{i:04d}" for i in range(1, len(out) + 1)])
    out = out[MASTER_COLUMNS]

    out_csv = out_dir / "master_dataset.csv"
    out_schema = out_dir / "master_dataset_schema.json"
    out_snapshot = out_dir / "step2_master_snapshot.json"

    out.to_csv(out_csv, index=False)

    schema = {
        "columns": MASTER_COLUMNS,
        "target_primary": "delta_g_kcal_mol",
        "target_secondary": "pkd",
        "notes": "Built from PredPRBA-like data_table.xls (103 non-redundant complexes).",
    }
    snapshot = {
        "rows_total": int(len(out)),
        "unique_pdb_ids": int(out["pdb_id"].nunique()),
        "missing_delta_g": int(out["delta_g_kcal_mol"].isna().sum()),
        "missing_temperature_k": int(out["temperature_k"].isna().sum()),
        "missing_ph": int(out["ph"].isna().sum()),
        "missing_rna_class": int(out["rna_class"].isna().sum()),
        "class_counts": out["rna_class"].value_counts(dropna=False).to_dict(),
    }

    out_schema.write_text(json.dumps(schema, indent=2), encoding="utf-8")
    out_snapshot.write_text(json.dumps(snapshot, indent=2), encoding="utf-8")

    print("Step 2 artifacts saved:")
    print(out_csv)
    print(out_schema)
    print(out_snapshot)
    print("\\nSnapshot:")
    print(json.dumps(snapshot, indent=2))


if __name__ == "__main__":
    main()
