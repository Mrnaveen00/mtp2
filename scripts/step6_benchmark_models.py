from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor, GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import LeaveOneOut
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor


def _pearson(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if len(y_true) < 2:
        return np.nan
    if np.isclose(np.std(y_true), 0.0) or np.isclose(np.std(y_pred), 0.0):
        return np.nan
    return float(np.corrcoef(y_true, y_pred)[0, 1])


def _loocv_predict(X: pd.DataFrame, y: pd.Series, make_model: Callable[[], Any]) -> np.ndarray:
    loo = LeaveOneOut()
    pred = np.zeros(len(y), dtype=float)
    for tr, te in loo.split(X):
        m = make_model()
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

    models: dict[str, Callable[[], Any]] = {
        "LR": lambda: make_pipeline(StandardScaler(), LinearRegression()),
        "KNNR": lambda: make_pipeline(StandardScaler(), KNeighborsRegressor(n_neighbors=3)),
        "SVR": lambda: make_pipeline(StandardScaler(), SVR(C=10.0, epsilon=0.1, kernel="rbf")),
        "DTR": lambda: DecisionTreeRegressor(random_state=42),
        "RFR": lambda: RandomForestRegressor(n_estimators=300, random_state=42),
        "ERRT": lambda: ExtraTreesRegressor(n_estimators=300, random_state=42),
        "PredPRBA_GBRT": lambda: GradientBoostingRegressor(random_state=42),
    }

    metrics = []
    preds = []

    for cname, gdf in df.groupby("rna_class"):
        if len(gdf) < 6:
            continue
        X = gdf[fcols]
        y = gdf["delta_g_kcal_mol"]
        for mname, make_m in models.items():
            yp = _loocv_predict(X, y, make_m)
            metrics.append({
                "group": str(cname),
                "model": mname,
                "n_samples": int(len(gdf)),
                "pearson_r": _pearson(y.to_numpy(), yp),
                "mae": float(mean_absolute_error(y, yp)),
                "r2": float(r2_score(y, yp)),
            })
            for i in range(len(gdf)):
                preds.append({
                    "group": str(cname),
                    "model": mname,
                    "record_id": gdf.iloc[i]["record_id"],
                    "pdb_id": gdf.iloc[i]["pdb_id"],
                    "y_true": float(y.iloc[i]),
                    "y_pred": float(yp[i]),
                })

    out_metrics = out_dir / "step6_benchmark_metrics.csv"
    out_preds = out_dir / "step6_benchmark_predictions.csv"
    out_summary = out_dir / "step6_benchmark_summary.json"

    pd.DataFrame(metrics).to_csv(out_metrics, index=False)
    pd.DataFrame(preds).to_csv(out_preds, index=False)

    summary = {
        "target": "delta_g_kcal_mol",
        "n_metric_rows": int(len(metrics)),
        "models_tested": list(models.keys()),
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
