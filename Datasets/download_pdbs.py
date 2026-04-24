import argparse
import csv
import re
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


def extract_pdb_code(raw: str) -> str | None:
    if not raw:
        return None
    token = raw.strip().split("_", 1)[0].split(":", 1)[0]
    return token.upper() if re.fullmatch(r"[0-9A-Za-z]{4}", token) else None


def find_pdb_column(fieldnames: list[str]) -> str:
    candidates = ["pdb_id", "PDB ID", "pdb_code", "PDB_ID_Complex", "PDB"]
    name_map = {name.lower(): name for name in fieldnames}

    for c in candidates:
        key = c.lower()
        if key in name_map:
            return name_map[key]

    for name in fieldnames:
        if "pdb" in name.lower():
            return name

    raise ValueError(f"No PDB ID-like column found. Found: {fieldnames}")


def read_unique_pdb_ids(csv_path: Path) -> list[str]:
    ids: list[str] = []
    seen: set[str] = set()

    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            raise ValueError("CSV header not found")

        pdb_col = find_pdb_column(reader.fieldnames)

        for row in reader:
            code = extract_pdb_code(row.get(pdb_col, ""))
            if code and code not in seen:
                seen.add(code)
                ids.append(code)

    return ids


def download_file(url: str, out_path: Path) -> bool:
    try:
        req = Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urlopen(req, timeout=30) as r:
            data = r.read()
        out_path.write_bytes(data)
        return True
    except (HTTPError, URLError, TimeoutError):
        return False


def main() -> None:
    parser = argparse.ArgumentParser(description="Download unique PDB/mmCIF files from CSV PDB ID column.")
    parser.add_argument(
        "--csv",
        default="pdb_pkd_simple.csv",
        help="Input CSV path (supports columns like pdb_id, PDB ID, pdb_code)",
    )
    parser.add_argument("--out", default="pdb_files", help="Output directory")
    args = parser.parse_args()

    csv_path = Path(args.csv)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    if not csv_path.exists():
        raise FileNotFoundError(f"CSV not found: {csv_path}")

    pdb_ids = read_unique_pdb_ids(csv_path)
    print(f"Found {len(pdb_ids)} unique PDB IDs")

    failed: list[str] = []
    downloaded_pdb = 0
    downloaded_cif = 0
    skipped = 0

    for pdb_id in pdb_ids:
        pdb_out = out_dir / f"{pdb_id}.pdb"
        cif_out = out_dir / f"{pdb_id}.cif"

        if pdb_out.exists() or cif_out.exists():
            skipped += 1
            print(f"[SKIP] {pdb_id} already exists")
            continue

        ok = download_file(f"https://files.rcsb.org/download/{pdb_id}.pdb", pdb_out)
        if ok:
            downloaded_pdb += 1
            print(f"[OK]   {pdb_id}.pdb")
            continue

        ok = download_file(f"https://files.rcsb.org/download/{pdb_id}.cif", cif_out)
        if ok:
            downloaded_cif += 1
            print(f"[OK]   {pdb_id}.cif (PDB not available)")
            continue

        failed.append(pdb_id)
        print(f"[FAIL] {pdb_id}")

    report = out_dir / "download_report.txt"
    with report.open("w", encoding="utf-8") as f:
        f.write(f"Total unique IDs: {len(pdb_ids)}\n")
        f.write(f"Downloaded .pdb: {downloaded_pdb}\n")
        f.write(f"Downloaded .cif: {downloaded_cif}\n")
        f.write(f"Skipped existing: {skipped}\n")
        f.write(f"Failed: {len(failed)}\n")
        if failed:
            f.write("Failed IDs:\n")
            for x in failed:
                f.write(f"{x}\n")

    print("\nDone.")
    print(f"Report: {report}")
    if failed:
        print("Some IDs failed (possibly obsolete/replaced IDs).")


if __name__ == "__main__":
    main()