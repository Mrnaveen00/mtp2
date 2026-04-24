from __future__ import annotations

import itertools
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


def _loocv_predict(X: pd.DataFrame, y: pd.Series, params: dict[str, Any]) -> np.ndarray:
    loo = LeaveOneOut()
    pred = np.zeros(len(y), dtype=float)
    for tr, te in loo.split(X):
        model = GradientBoostingRegressor(random_state=42, **params)
        model.fit(X.iloc[tr], y.iloc[tr])
        pred[te[0]] = model.predict(X.iloc[[te[0]]])[0]
    return pred


def _augment(df: pd.DataFrame, selected: list[str]) -> pd.DataFrame:
    X = df[selected].copy()

    # Single-feature transforms.
    for c in selected:
        s = X[c].astype(float)
        X[f"{c}__sq"] = s * s
        X[f"{c}__log1p_abs"] = np.log1p(np.abs(s))

    # Pairwise interactions/ratios.
    for a, b in itertools.combinations(selected, 2):
        sa = X[a].astype(float)
        sb = X[b].astype(float)
        X[f"{a}__x__{b}"] = sa * sb
        X[f"{a}__div__{b}"] = sa / (np.abs(sb) + 1e-6)

    # Replace inf/nan from divisions.
    X = X.replace([np.inf, -np.inf], np.nan)
    X = X.fillna(X.median(numeric_only=True))
    return X


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    out_dir = root / "outputs"

    master = pd.read_csv(out_dir / "master_dataset_classified.csv")
    feats = pd.read_csv(out_dir / "step5_features.csv")
    step8 = json.loads((out_dir / "step8_feature_selection_summary.json").read_text(encoding="utf-8"))

    df = master.merge(feats, on=["record_id", "pdb_id"], how="inner")
    df["delta_g_kcal_mol"] = pd.to_numeric(df["delta_g_kcal_mol"], errors="coerce")
    df = df.dropna(subset=["delta_g_kcal_mol"]).reset_index(drop=True)

    all_feature_cols = [c for c in feats.columns if c not in {"record_id", "pdb_id"}]
    df[all_feature_cols] = df[all_feature_cols].fillna(df[all_feature_cols].median(numeric_only=True))

    selected_map = {k: v.get("selected_features", []) for k, v in step8.get("final_selected", {}).items()}

    grid = {
        "n_estimators": [100, 200, 300],
        "learning_rate": [0.03, 0.05, 0.1],
        "max_depth": [2, 3],
        "subsample": [0.8, 1.0],
        "min_samples_leaf": [1, 2],
    }
    keys = list(grid.keys())
    configs = [dict(zip(keys, vals)) for vals in itertools.product(*[grid[k] for k in keys])]

    rows: list[dict[str, Any]] = []
    preds_rows: list[dict[str, Any]] = []

    for group_name, gdf in df.groupby("rna_class"):
        gname = str(group_name)
        selected = [f for f in selected_map.get(gname, []) if f in all_feature_cols]
        if len(gdf) < 2 or not selected:
            continue

        y = gdf["delta_g_kcal_mol"]
        X_aug = _augment(gdf, selected)

        best_score = -np.inf
        best_params: dict[str, Any] | None = None
        best_pred: np.ndarray | None = None

        for params in configs:
            pred = _loocv_predict(X_aug, y, params)
            score = _pearson(y.to_numpy(), pred)
            if pd.isna(score):
                continue
            if score > best_score:
                best_score = float(score)
                best_params = params
                best_pred = pred

        if best_params is None or best_pred is None:
            continue

        rows.append(
            {
                "group": gname,
                "n_samples": int(len(gdf)),
                "base_selected_features": "|".join(selected),
                "n_aug_features": int(X_aug.shape[1]),
                "pearson_r": float(best_score),
                "mae": float(mean_absolute_error(y, best_pred)),
                "r2": float(r2_score(y, best_pred)),
                "best_params_json": json.dumps(best_params, sort_keys=True),
            }
        )

        for i in range(len(gdf)):
            preds_rows.append(
                {
                    "group": gname,
                    "record_id": gdf.iloc[i]["record_id"],
                    "pdb_id": gdf.iloc[i]["pdb_id"],
                    "y_true": float(y.iloc[i]),
                    "y_pred": float(best_pred[i]),
                }
            )

    metrics_df = pd.DataFrame(rows)
    preds_df = pd.DataFrame(preds_rows)

    out_metrics = out_dir / "step11_augmented_tuned_metrics.csv"
    out_preds = out_dir / "step11_augmented_tuned_predictions.csv"
    out_summary = out_dir / "step11_augmented_tuned_summary.json"

    metrics_df.to_csv(out_metrics, index=False)
    preds_df.to_csv(out_preds, index=False)

    comparison = []
    step10_path = out_dir / "step10_tuned_metrics.csv"
    if step10_path.exists() and not metrics_df.empty:
        step10 = pd.read_csv(step10_path)
        for _, row in metrics_df.iterrows():
            g = row["group"]
            prev = step10.loc[step10["group"] == g, "pearson_r"]
            if not prev.empty:
                comparison.append(
                    {
                        "group": g,
                        "pearson_step10": float(prev.iloc[0]),
                        "pearson_step11": float(row["pearson_r"]),
                        "delta": float(row["pearson_r"] - float(prev.iloc[0])),
                    }
                )

    summary = {
        "target": "delta_g_kcal_mol",
        "n_groups_evaluated": int(len(metrics_df)),
        "grid_size": int(len(configs)),
        "comparison_vs_step10": comparison,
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
