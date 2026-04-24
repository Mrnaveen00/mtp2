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


TUNING_SEEDS = [11, 42, 99]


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


def _loocv_predict_with_seed(X: pd.DataFrame, y: pd.Series, params: dict[str, Any], seed: int) -> np.ndarray:
    loo = LeaveOneOut()
    pred = np.zeros(len(y), dtype=float)
    for tr, te in loo.split(X):
        model = GradientBoostingRegressor(random_state=seed, **params)
        model.fit(X.iloc[tr], y.iloc[tr])
        pred[te[0]] = model.predict(X.iloc[[te[0]]])[0]
    return pred


def _loocv_predict_ensemble(X: pd.DataFrame, y: pd.Series, params: dict[str, Any], seeds: list[int]) -> np.ndarray:
    all_preds = []
    for seed in seeds:
        all_preds.append(_loocv_predict_with_seed(X, y, params, seed=seed))
    return np.mean(np.vstack(all_preds), axis=0)


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    out_dir = root / "outputs"

    master = pd.read_csv(out_dir / "master_dataset_classified.csv")
    feats = pd.read_csv(out_dir / "step5_features.csv")
    step8 = json.loads((out_dir / "step8_feature_selection_summary.json").read_text(encoding="utf-8"))

    df = master.merge(feats, on=["record_id", "pdb_id"], how="inner")
    df["delta_g_kcal_mol"] = pd.to_numeric(df["delta_g_kcal_mol"], errors="coerce")
    df = df.dropna(subset=["delta_g_kcal_mol"]).reset_index(drop=True)

    feat_cols = [c for c in feats.columns if c not in {"record_id", "pdb_id"}]
    df[feat_cols] = df[feat_cols].fillna(df[feat_cols].median(numeric_only=True))

    selected_map = {k: v.get("selected_features", []) for k, v in step8.get("final_selected", {}).items()}

    grid = {
        "n_estimators": [100, 200, 300, 500],
        "learning_rate": [0.03, 0.05, 0.1],
        "max_depth": [2, 3],
        "subsample": [0.8, 1.0],
        "min_samples_leaf": [1, 2],
        "min_samples_split": [2, 4],
    }

    param_names = list(grid.keys())
    all_param_dicts = [
        dict(zip(param_names, values))
        for values in itertools.product(*[grid[k] for k in param_names])
    ]

    best_rows: list[dict[str, Any]] = []
    pred_rows: list[dict[str, Any]] = []

    for group_name, gdf in df.groupby("rna_class"):
        gname = str(group_name)
        selected = [f for f in selected_map.get(gname, []) if f in feat_cols]
        if len(gdf) < 2 or not selected:
            continue

        X = gdf[selected]
        y = gdf["delta_g_kcal_mol"]

        best_score = -np.inf
        best_params: dict[str, Any] | None = None
        best_pred: np.ndarray | None = None
        best_seed_scores: list[float] = []

        for params in all_param_dicts:
            seed_scores: list[float] = []
            for seed in TUNING_SEEDS:
                seed_pred = _loocv_predict_with_seed(X, y, params, seed=seed)
                seed_score = _pearson(y.to_numpy(), seed_pred)
                if pd.notna(seed_score):
                    seed_scores.append(float(seed_score))

            if not seed_scores:
                continue
            robust_score = float(np.mean(seed_scores))

            if robust_score > best_score:
                best_score = robust_score
                best_params = params
                best_pred = _loocv_predict_ensemble(X, y, params, seeds=TUNING_SEEDS)
                best_seed_scores = seed_scores

        if best_params is None or best_pred is None:
            continue

        best_rows.append(
            {
                "group": gname,
                "n_samples": int(len(gdf)),
                "n_selected_features": int(len(selected)),
                "selected_features": "|".join(selected),
                "pearson_r": float(_pearson(y.to_numpy(), best_pred)),
                "robust_pearson_mean": float(best_score),
                "robust_pearson_min": float(np.min(best_seed_scores)) if best_seed_scores else np.nan,
                "robust_pearson_max": float(np.max(best_seed_scores)) if best_seed_scores else np.nan,
                "mae": float(mean_absolute_error(y, best_pred)),
                "r2": float(r2_score(y, best_pred)),
                "best_params_json": json.dumps(best_params, sort_keys=True),
            }
        )

        for i in range(len(gdf)):
            pred_rows.append(
                {
                    "group": gname,
                    "record_id": gdf.iloc[i]["record_id"],
                    "pdb_id": gdf.iloc[i]["pdb_id"],
                    "y_true": float(y.iloc[i]),
                    "y_pred": float(best_pred[i]),
                }
            )

    metrics_df = pd.DataFrame(best_rows)
    preds_df = pd.DataFrame(pred_rows)

    out_metrics = out_dir / "step10_tuned_metrics.csv"
    out_preds = out_dir / "step10_tuned_predictions.csv"
    out_summary = out_dir / "step10_tuned_summary.json"

    metrics_df.to_csv(out_metrics, index=False)
    preds_df.to_csv(out_preds, index=False)

    comparison = []
    step9_path = out_dir / "step9_selected_model_metrics.csv"
    if step9_path.exists() and not metrics_df.empty:
        step9 = pd.read_csv(step9_path)
        for _, row in metrics_df.iterrows():
            g = row["group"]
            prev = step9.loc[step9["group"] == g, "pearson_r"]
            if not prev.empty:
                comparison.append(
                    {
                        "group": g,
                        "pearson_step9": float(prev.iloc[0]),
                        "pearson_step10": float(row["pearson_r"]),
                        "delta": float(row["pearson_r"] - float(prev.iloc[0])),
                    }
                )

    summary = {
        "target": "delta_g_kcal_mol",
        "grid_size": int(len(all_param_dicts)),
        "tuning_seeds": TUNING_SEEDS,
        "n_groups_evaluated": int(len(metrics_df)),
        "comparison_vs_step9": comparison,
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
