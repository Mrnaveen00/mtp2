from __future__ import annotations

import json
from pathlib import Path
from typing import Any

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


def _loocv_predict(X: pd.DataFrame, y: pd.Series, seed: int = 42) -> np.ndarray:
    loo = LeaveOneOut()
    pred = np.zeros(len(y), dtype=float)
    for tr, te in loo.split(X):
        model = GradientBoostingRegressor(random_state=seed)
        model.fit(X.iloc[tr], y.iloc[tr])
        pred[te[0]] = model.predict(X.iloc[[te[0]]])[0]
    return pred


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    out_dir = root / "outputs"

    master = pd.read_csv(out_dir / "master_dataset_classified.csv")
    feats = pd.read_csv(out_dir / "step5_features.csv")
    sel_summary = json.loads((out_dir / "step8_feature_selection_summary.json").read_text(encoding="utf-8"))

    df = master.merge(feats, on=["record_id", "pdb_id"], how="inner")
    df["delta_g_kcal_mol"] = pd.to_numeric(df["delta_g_kcal_mol"], errors="coerce")
    df = df.dropna(subset=["delta_g_kcal_mol"]).reset_index(drop=True)

    feature_cols = [c for c in feats.columns if c not in {"record_id", "pdb_id"}]
    df[feature_cols] = df[feature_cols].fillna(df[feature_cols].median(numeric_only=True))

    selected_map = {k: v.get("selected_features", []) for k, v in sel_summary.get("final_selected", {}).items()}

    metric_rows: list[dict[str, Any]] = []
    pred_rows: list[dict[str, Any]] = []

    for group_name, gdf in df.groupby("rna_class"):
        gname = str(group_name)
        selected = [f for f in selected_map.get(gname, []) if f in feature_cols]
        if len(gdf) < 2 or not selected:
            continue

        X = gdf[selected]
        y = gdf["delta_g_kcal_mol"]
        pred = _loocv_predict(X, y, seed=42)

        metric_rows.append(
            {
                "group": gname,
                "n_samples": int(len(gdf)),
                "n_selected_features": int(len(selected)),
                "selected_features": "|".join(selected),
                "pearson_r": _pearson(y.to_numpy(), pred),
                "mae": float(mean_absolute_error(y, pred)),
                "r2": float(r2_score(y, pred)),
            }
        )

        for i in range(len(gdf)):
            pred_rows.append(
                {
                    "group": gname,
                    "record_id": gdf.iloc[i]["record_id"],
                    "pdb_id": gdf.iloc[i]["pdb_id"],
                    "y_true": float(y.iloc[i]),
                    "y_pred": float(pred[i]),
                }
            )

    metrics_df = pd.DataFrame(metric_rows)
    preds_df = pd.DataFrame(pred_rows)

    out_metrics = out_dir / "step9_selected_model_metrics.csv"
    out_preds = out_dir / "step9_selected_model_predictions.csv"
    out_summary = out_dir / "step9_selected_model_summary.json"

    metrics_df.to_csv(out_metrics, index=False)
    preds_df.to_csv(out_preds, index=False)

    # Optional comparison with Step 5 full-feature metrics
    comparison = []
    step5_metrics_path = out_dir / "step5_metrics_by_group.csv"
    if step5_metrics_path.exists() and not metrics_df.empty:
        step5 = pd.read_csv(step5_metrics_path)
        for _, row in metrics_df.iterrows():
            g = row["group"]
            base = step5.loc[step5["group"] == g, "pearson_r"]
            if not base.empty:
                comparison.append(
                    {
                        "group": g,
                        "pearson_step5_full": float(base.iloc[0]),
                        "pearson_step9_selected": float(row["pearson_r"]),
                        "delta": float(row["pearson_r"] - float(base.iloc[0])),
                    }
                )

    summary = {
        "target": "delta_g_kcal_mol",
        "n_groups_evaluated": int(len(metrics_df)),
        "comparison_vs_step5": comparison,
        "outputs": {
            "metrics": str(out_metrics),
            "predictions": str(out_preds),
        },
    }
    out_summary.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("Saved:")
    print(out_metrics)
    print(out_preds)
    print(out_summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
