from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import LeaveOneOut


def _pearson(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if len(y_true) < 2:
        return np.nan
    if np.isclose(np.std(y_true), 0.0) or np.isclose(np.std(y_pred), 0.0):
        return np.nan
    return float(np.corrcoef(y_true, y_pred)[0, 1])


def _loocv_predict(X: pd.DataFrame, y: pd.Series) -> np.ndarray:
    loo = LeaveOneOut()
    pred = np.zeros(len(y), dtype=float)
    for tr, te in loo.split(X):
        m = GradientBoostingRegressor(random_state=42)
        m.fit(X.iloc[tr], y.iloc[tr])
        pred[te[0]] = m.predict(X.iloc[[te[0]]])[0]
    return pred


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    out_dir = root / "outputs"

    master = pd.read_csv(out_dir / "master_dataset_classified.csv")
    feats = pd.read_csv(out_dir / "step5_features.csv")
    df = master.merge(feats, on=["record_id", "pdb_id"], how="inner")

    df["delta_g_kcal_mol"] = pd.to_numeric(df["delta_g_kcal_mol"], errors="coerce")
    df = df.dropna(subset=["delta_g_kcal_mol"]).reset_index(drop=True)

    fcols = [c for c in feats.columns if c not in {"record_id", "pdb_id"}]
    df[fcols] = df[fcols].fillna(df[fcols].median(numeric_only=True))

    protein_cols = [c for c in fcols if c.startswith("protein_") or c.startswith("hydro") or c.startswith("charged") or c.startswith("polar") or c.startswith("aromatic")]
    rna_cols = [c for c in fcols if c.startswith("rna_")]
    seq_like = [c for c in fcols if c not in {"atom_count", "protein_chain_count", "rna_chain_count"}]
    struct_like = [c for c in fcols if c in {"atom_count", "protein_chain_count", "rna_chain_count"}]

    subsets = {
        "full_features": fcols,
        "protein_only": protein_cols,
        "rna_only": rna_cols,
        "sequence_like_only": seq_like,
        "structure_like_only": struct_like,
    }

    metrics = []
    preds = []

    for cname, gdf in df.groupby("rna_class"):
        if len(gdf) < 6:
            continue
        y = gdf["delta_g_kcal_mol"]

        for sname, cols in subsets.items():
            if not cols:
                continue
            X = gdf[cols]
            yp = _loocv_predict(X, y)
            metrics.append({
                "group": str(cname),
                "subset": sname,
                "n_samples": int(len(gdf)),
                "n_features": int(len(cols)),
                "pearson_r": _pearson(y.to_numpy(), yp),
                "mae": float(mean_absolute_error(y, yp)),
                "r2": float(r2_score(y, yp)),
            })
            for i in range(len(gdf)):
                preds.append({
                    "group": str(cname),
                    "subset": sname,
                    "record_id": gdf.iloc[i]["record_id"],
                    "pdb_id": gdf.iloc[i]["pdb_id"],
                    "y_true": float(y.iloc[i]),
                    "y_pred": float(yp[i]),
                })

    out_metrics = out_dir / "step7_ablation_metrics.csv"
    out_preds = out_dir / "step7_ablation_predictions.csv"
    out_summary = out_dir / "step7_ablation_summary.json"

    pd.DataFrame(metrics).to_csv(out_metrics, index=False)
    pd.DataFrame(preds).to_csv(out_preds, index=False)

    summary = {
        "target": "delta_g_kcal_mol",
        "n_metric_rows": int(len(metrics)),
        "feature_subsets": {k: len(v) for k, v in subsets.items()},
        "outputs": {"metrics": str(out_metrics), "predictions": str(out_preds)},
    }
    out_summary.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("Saved:")
    print(out_metrics)
    print(out_preds)
    print(out_summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
