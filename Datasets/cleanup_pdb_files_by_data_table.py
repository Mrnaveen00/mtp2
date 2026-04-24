from __future__ import annotations

from pathlib import Path
import argparse

import pandas as pd


def extract_base_pdb_id(raw: str) -> str:
    """Extract 4-letter base PDB id from values like '1A9N_AB:Q'."""
    token = str(raw).strip().upper()
    if not token:
        return ""
    return token.split("_")[0][:4]


def load_allowed_ids(xls_path: Path, pdb_column: str = "PDB ID") -> set[str]:
    df = pd.read_excel(xls_path)
    if pdb_column not in df.columns:
        raise ValueError(f"Column '{pdb_column}' not found in {xls_path.name}. Columns: {list(df.columns)}")

    allowed = {
        extract_base_pdb_id(v)
        for v in df[pdb_column].astype(str)
        if extract_base_pdb_id(v)
    }
    return allowed


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Delete PDB files not present in data_table.xls PDB list."
    )
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Actually delete files. Without this flag, script only prints what would be deleted.",
    )
    args = parser.parse_args()

    root = Path(__file__).resolve().parent
    xls_path = root / "data_table.xls"
    pdb_dir = root / "pdb_files"

    if not xls_path.exists():
        raise FileNotFoundError(f"Missing file: {xls_path}")
    if not pdb_dir.exists():
        raise FileNotFoundError(f"Missing folder: {pdb_dir}")

    allowed_ids = load_allowed_ids(xls_path=xls_path, pdb_column="PDB ID")

    pdb_files = sorted([p for p in pdb_dir.glob("*.pdb") if p.is_file()])
    to_delete: list[Path] = []

    for f in pdb_files:
        stem = f.stem.strip().upper()
        base_id = stem[:4]
        if base_id not in allowed_ids:
            to_delete.append(f)

    print(f"Allowed IDs from xls: {len(allowed_ids)}")
    print(f"PDB files found: {len(pdb_files)}")
    print(f"Extra files to delete: {len(to_delete)}")

    for p in to_delete[:20]:
        print(f"  - {p.name}")
    if len(to_delete) > 20:
        print(f"  ... and {len(to_delete) - 20} more")

    if not args.apply:
        print("\nDry run only. Re-run with --apply to delete files.")
        return

    for p in to_delete:
        p.unlink(missing_ok=True)

    print("\nDeletion completed.")


if __name__ == "__main__":
    main()
