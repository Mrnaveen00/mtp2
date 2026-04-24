from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import LeaveOneOut

AA_WEIGHTS = {
    "ALA": 89.09,
    "ARG": 174.20,
    "ASN": 132.12,
    "ASP": 133.10,
    "CYS": 121.16,
    "GLN": 146.15,
    "GLU": 147.13,
    "GLY": 75.07,
    "HIS": 155.16,
    "ILE": 131.18,
    "LEU": 131.18,
    "LYS": 146.19,
    "MET": 149.21,
    "PHE": 165.19,
    "PRO": 115.13,
    "SER": 105.09,
    "THR": 119.12,
    "TRP": 204.23,
    "TYR": 181.19,
    "VAL": 117.15,
}

RNA_BASE_WEIGHTS = {"A": 329.2, "U": 306.2, "C": 305.2, "G": 345.2}
AVG_AA_WEIGHT = 136.0
HBOND_CAPACITY = {
    "ALA": 0,
    "ARG": 5,
    "ASN": 3,
    "ASP": 4,
    "CYS": 1,
    "GLN": 4,
    "GLU": 4,
    "GLY": 1,
    "HIS": 4,
    "ILE": 0,
    "LEU": 0,
    "LYS": 3,
    "MET": 0,
    "PHE": 0,
    "PRO": 0,
    "SER": 2,
    "THR": 2,
    "TRP": 1,
    "TYR": 2,
    "VAL": 0,
}
HYDROPHOBIC = {"ALA", "VAL", "ILE", "LEU", "MET", "PHE", "TRP", "PRO"}
HYDROPHILIC = {"ARG", "ASN", "ASP", "GLN", "GLU", "HIS", "LYS", "SER", "THR", "TYR", "CYS", "GLY"}
CHARGED = {"ARG", "LYS", "ASP", "GLU", "HIS"}
POLAR = {"SER", "THR", "ASN", "GLN", "TYR", "CYS", "HIS"}
AROMATIC_POSITIVE = {"PHE", "TRP", "TYR", "ARG", "LYS", "HIS"}
RNA_RESCODE_MAP = {"A": "A", "U": "U", "C": "C", "G": "G", "RA": "A", "RU": "U", "RC": "C", "RG": "G"}
PAIRING = {("A", "U"), ("U", "A"), ("G", "C"), ("C", "G"), ("G", "U"), ("U", "G")}


def _is_atom(line: str) -> bool:
    return line.startswith("ATOM") or line.startswith("HETATM")


def _rid(line: str) -> tuple[str, str, str]:
    chain = line[21].strip() or "_"
    resseq = line[22:26].strip()
    icode = line[26].strip() or "_"
    return chain, resseq, icode


def _parse_chain_set(raw: Any) -> set[str]:
    if pd.isna(raw):
        return set()
    text = str(raw).strip().upper()
    if text == "":
        return set()
    return {c for c in text if c.strip() != ""}


def _safe_int(text: str) -> int | None:
    s = str(text).strip()
    if s == "":
        return None
    try:
        return int(s)
    except ValueError:
        return None


def _safe_float(text: str) -> float | None:
    s = str(text).strip()
    if s == "":
        return None
    try:
        return float(s)
    except ValueError:
        return None


def _rid_sort_key(rid: tuple[str, str, str]) -> tuple[str, int, str, str]:
    seq = _safe_int(rid[1])
    seq_val = seq if seq is not None else 10**9
    return rid[0], seq_val, rid[2], rid[1]


def _can_pair(a: str, b: str) -> bool:
    return (a, b) in PAIRING


def _nussinov_max_pairs(rna_seq: str, min_loop: int = 3) -> int:
    n = len(rna_seq)
    if n < 2:
        return 0

    dp = [[0] * n for _ in range(n)]
    for span in range(1, n):
        for i in range(0, n - span):
            j = i + span
            best = max(dp[i + 1][j], dp[i][j - 1])
            if j - i > min_loop and _can_pair(rna_seq[i], rna_seq[j]):
                best = max(best, dp[i + 1][j - 1] + 1)
            for k in range(i + 1, j):
                best = max(best, dp[i][k] + dp[k + 1][j])
            dp[i][j] = best
    return dp[0][n - 1]


def _dist(p: tuple[float, float, float], q: tuple[float, float, float]) -> float:
    return float(np.sqrt((p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2 + (p[2] - q[2]) ** 2))


def _centroid(points: list[tuple[float, float, float]]) -> tuple[float, float, float] | None:
    if not points:
        return None
    arr = np.asarray(points, dtype=float)
    c = arr.mean(axis=0)
    return float(c[0]), float(c[1]), float(c[2])


def _extract_features(pdb_path: Path, protein_chain_filter: set[str], rna_chain_filter: set[str]) -> dict[str, float]:
    keys = [
        "atom_count", "protein_residue_count", "rna_residue_count", "protein_chain_count", "rna_chain_count",
        "protein_mw_proxy", "hydrophobic_count", "hydrophilic_count", "charged_count", "polar_count",
        "aromatic_positive_count", "hydrophobic_pct", "hydrophilic_pct", "charged_pct", "polar_pct",
        "aromatic_positive_pct", "rna_a_count", "rna_u_count", "rna_c_count", "rna_g_count", "rna_mw_proxy",
        "protein_chain_match_ratio", "rna_chain_match_ratio",
        "helix_residue_count", "sheet_residue_count", "helix_pct", "sheet_pct",
        "helix_mw_proxy", "sheet_mw_proxy",
        "protein_hbond_capacity", "protein_hbond_capacity_pct",
        "rna_gc_pct", "rna_au_pct", "rna_gc_count", "rna_au_count",
        "rna_max_bp", "rna_bp_density", "rna_mfe_proxy",
        "interface_residue_pairs", "interface_residue_pair_ratio",
        "min_interface_residue_dist", "mean_top5_interface_residue_dist",
        "interface_hbond_capacity_proxy",
    ]
    if not pdb_path.exists():
        return {k: np.nan for k in keys}

    prot: dict[tuple[str, str, str], str] = {}
    rna: dict[tuple[str, str, str], str] = {}
    prot_coords: dict[tuple[str, str, str], list[tuple[float, float, float]]] = {}
    rna_coords: dict[tuple[str, str, str], list[tuple[float, float, float]]] = {}
    pchains: set[str] = set()
    rchains: set[str] = set()
    atom_count = 0

    all_pchains: set[str] = set()
    all_rchains: set[str] = set()
    helix_count = 0
    sheet_count = 0

    with pdb_path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            rec = line[:6].strip().upper()
            if rec == "HELIX":
                chain = (line[19].strip() or "_").upper()
                s = _safe_int(line[21:25])
                e = _safe_int(line[33:37])
                if s is not None and e is not None:
                    if not protein_chain_filter or chain in protein_chain_filter:
                        helix_count += max(0, abs(e - s) + 1)
                continue

            if rec == "SHEET":
                chain = (line[21].strip() or "_").upper()
                s = _safe_int(line[22:26])
                e = _safe_int(line[33:37])
                if s is not None and e is not None:
                    if not protein_chain_filter or chain in protein_chain_filter:
                        sheet_count += max(0, abs(e - s) + 1)
                continue

            if not _is_atom(line):
                continue
            atom_count += 1
            res = line[17:20].strip().upper()
            rid = _rid(line)
            chain = rid[0]
            x = _safe_float(line[30:38])
            y = _safe_float(line[38:46])
            z = _safe_float(line[46:54])
            coord = None
            if x is not None and y is not None and z is not None:
                coord = (x, y, z)
            if res in AA_WEIGHTS:
                all_pchains.add(chain)
                if protein_chain_filter and chain not in protein_chain_filter:
                    continue
                prot[rid] = res
                if coord is not None:
                    prot_coords.setdefault(rid, []).append(coord)
                pchains.add(chain)
            else:
                base = RNA_RESCODE_MAP.get(res)
                if base is not None:
                    all_rchains.add(chain)
                    if rna_chain_filter and chain not in rna_chain_filter:
                        continue
                    rna[rid] = base
                    if coord is not None:
                        rna_coords.setdefault(rid, []).append(coord)
                    rchains.add(chain)

    aa = list(prot.values())
    nprot = len(aa)

    hc = sum(1 for x in aa if x in HYDROPHOBIC)
    hpc = sum(1 for x in aa if x in HYDROPHILIC)
    cc = sum(1 for x in aa if x in CHARGED)
    pc = sum(1 for x in aa if x in POLAR)
    apc = sum(1 for x in aa if x in AROMATIC_POSITIVE)

    def _pct(v: int, t: int) -> float:
        return float(v / t) if t > 0 else np.nan

    bases = list(rna.values())
    a = bases.count("A")
    u = bases.count("U")
    c = bases.count("C")
    g = bases.count("G")

    rna_len = len(bases)
    gc_count = c + g
    au_count = a + u
    rna_seq_ordered = "".join(rna[rid] for rid in sorted(rna.keys(), key=_rid_sort_key))
    max_bp = _nussinov_max_pairs(rna_seq_ordered)

    prot_centroids = {rid: _centroid(coords) for rid, coords in prot_coords.items()}
    rna_centroids = {rid: _centroid(coords) for rid, coords in rna_coords.items()}
    prot_centroids = {k: v for k, v in prot_centroids.items() if v is not None}
    rna_centroids = {k: v for k, v in rna_centroids.items() if v is not None}

    contact_pairs = 0
    dists: list[float] = []
    interface_hbond_capacity = 0.0
    seen_contacting_prot: set[tuple[str, str, str]] = set()
    if prot_centroids and rna_centroids:
        for prid, pcent in prot_centroids.items():
            for _, rcent in rna_centroids.items():
                d = _dist(pcent, rcent)
                dists.append(d)
                if d <= 8.0:
                    contact_pairs += 1
                    if prid not in seen_contacting_prot:
                        seen_contacting_prot.add(prid)
                        interface_hbond_capacity += float(HBOND_CAPACITY.get(prot.get(prid, ""), 0))

    min_dist = float(min(dists)) if dists else np.nan
    top5_mean_dist = float(np.mean(sorted(dists)[:5])) if dists else np.nan
    pair_space = max(len(prot_centroids) * len(rna_centroids), 1)
    protein_hbond_capacity = float(sum(HBOND_CAPACITY.get(x, 0) for x in aa))

    return {
        "atom_count": float(atom_count),
        "protein_residue_count": float(len(prot)),
        "rna_residue_count": float(len(rna)),
        "protein_chain_count": float(len(pchains)),
        "rna_chain_count": float(len(rchains)),
        "protein_mw_proxy": float(sum(AA_WEIGHTS.get(x, 0.0) for x in aa)),
        "hydrophobic_count": float(hc),
        "hydrophilic_count": float(hpc),
        "charged_count": float(cc),
        "polar_count": float(pc),
        "aromatic_positive_count": float(apc),
        "hydrophobic_pct": _pct(hc, nprot),
        "hydrophilic_pct": _pct(hpc, nprot),
        "charged_pct": _pct(cc, nprot),
        "polar_pct": _pct(pc, nprot),
        "aromatic_positive_pct": _pct(apc, nprot),
        "rna_a_count": float(a),
        "rna_u_count": float(u),
        "rna_c_count": float(c),
        "rna_g_count": float(g),
        "rna_mw_proxy": float(RNA_BASE_WEIGHTS["A"] * a + RNA_BASE_WEIGHTS["U"] * u + RNA_BASE_WEIGHTS["C"] * c + RNA_BASE_WEIGHTS["G"] * g + 159.0),
        "protein_chain_match_ratio": float(len(pchains) / max(len(all_pchains), 1)),
        "rna_chain_match_ratio": float(len(rchains) / max(len(all_rchains), 1)),
        "helix_residue_count": float(helix_count),
        "sheet_residue_count": float(sheet_count),
        "helix_pct": float(helix_count / max(nprot, 1)),
        "sheet_pct": float(sheet_count / max(nprot, 1)),
        "helix_mw_proxy": float(helix_count * AVG_AA_WEIGHT),
        "sheet_mw_proxy": float(sheet_count * AVG_AA_WEIGHT),
        "protein_hbond_capacity": protein_hbond_capacity,
        "protein_hbond_capacity_pct": _pct(int(protein_hbond_capacity), nprot),
        "rna_gc_pct": _pct(gc_count, rna_len),
        "rna_au_pct": _pct(au_count, rna_len),
        "rna_gc_count": float(gc_count),
        "rna_au_count": float(au_count),
        "rna_max_bp": float(max_bp),
        "rna_bp_density": _pct(max_bp, rna_len),
        "rna_mfe_proxy": float(-max_bp),
        "interface_residue_pairs": float(contact_pairs),
        "interface_residue_pair_ratio": float(contact_pairs / pair_space),
        "min_interface_residue_dist": min_dist,
        "mean_top5_interface_residue_dist": top5_mean_dist,
        "interface_hbond_capacity_proxy": interface_hbond_capacity,
    }


def _pearson(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if len(y_true) < 2:
        return np.nan
    if np.isclose(np.std(y_true), 0.0) or np.isclose(np.std(y_pred), 0.0):
        return np.nan
    return float(np.corrcoef(y_true, y_pred)[0, 1])


def _loocv_predict(X: pd.DataFrame, y: pd.Series, seed: int = 42) -> np.ndarray:
    loo = LeaveOneOut()
    preds = np.zeros(len(y), dtype=float)
    for tr, te in loo.split(X):
        model = GradientBoostingRegressor(random_state=seed)
        model.fit(X.iloc[tr], y.iloc[tr])
        preds[te[0]] = model.predict(X.iloc[[te[0]]])[0]
    return preds


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    out_dir = root / "outputs"
    pdb_dir = root / "Datasets" / "pdb_files"

    master_csv = out_dir / "master_dataset_classified.csv"
    if not master_csv.exists():
        master_csv = out_dir / "master_dataset.csv"

    df = pd.read_csv(master_csv)
    df["delta_g_kcal_mol"] = pd.to_numeric(df["delta_g_kcal_mol"], errors="coerce")
    df = df.dropna(subset=["delta_g_kcal_mol"]).reset_index(drop=True)

    feat_rows = []
    for _, row in df.iterrows():
        pdb_id = str(row["pdb_id"]).strip().upper()
        protein_filter = _parse_chain_set(row.get("protein_chains", ""))
        rna_filter = _parse_chain_set(row.get("rna_chains", ""))
        feat_rows.append(
            {
                "record_id": row["record_id"],
                "pdb_id": pdb_id,
                "temperature_k_feature": float(pd.to_numeric(row.get("temperature_k", np.nan), errors="coerce")),
                "ph_feature": float(pd.to_numeric(row.get("ph", np.nan), errors="coerce")),
                **_extract_features(pdb_dir / f"{pdb_id}.pdb", protein_filter, rna_filter),
            }
        )

    feat_df = pd.DataFrame(feat_rows)
    merged = df.merge(feat_df, on=["record_id", "pdb_id"], how="left")
    feat_cols = [c for c in feat_df.columns if c not in {"record_id", "pdb_id"}]
    merged[feat_cols] = merged[feat_cols].fillna(merged[feat_cols].median(numeric_only=True))

    metrics_rows: list[dict[str, Any]] = []
    pred_rows: list[dict[str, Any]] = []

    for gname, gdf in merged.groupby("rna_class"):
        if len(gdf) < 2:
            continue

        X = gdf[feat_cols]
        y = gdf["delta_g_kcal_mol"]
        pred = _loocv_predict(X, y, seed=42)

        metrics_rows.append(
            {
                "group": str(gname),
                "n_samples": int(len(gdf)),
                "pearson_r": _pearson(y.to_numpy(), pred),
                "mae": float(mean_absolute_error(y, pred)),
                "r2": float(r2_score(y, pred)),
            }
        )

        for i in range(len(gdf)):
            pred_rows.append(
                {
                    "group": str(gname),
                    "record_id": gdf.iloc[i]["record_id"],
                    "pdb_id": gdf.iloc[i]["pdb_id"],
                    "y_true": float(y.iloc[i]),
                    "y_pred": float(pred[i]),
                }
            )

    out_feat = out_dir / "step5_features.csv"
    out_metrics = out_dir / "step5_metrics_by_group.csv"
    out_preds = out_dir / "step5_loocv_predictions.csv"
    out_summary = out_dir / "step5_summary.json"

    feat_df.to_csv(out_feat, index=False)
    pd.DataFrame(metrics_rows).to_csv(out_metrics, index=False)
    pd.DataFrame(pred_rows).to_csv(out_preds, index=False)

    summary = {
        "target": "delta_g_kcal_mol",
        "master_csv_used": str(master_csv),
        "n_rows_used": int(len(merged)),
        "n_groups_evaluated": int(len(metrics_rows)),
        "feature_count": int(len(feat_cols)),
        "outputs": {
            "features": str(out_feat),
            "metrics": str(out_metrics),
            "predictions": str(out_preds),
        },
    }
    out_summary.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("Saved:")
    print(out_feat)
    print(out_metrics)
    print(out_preds)
    print(out_summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
