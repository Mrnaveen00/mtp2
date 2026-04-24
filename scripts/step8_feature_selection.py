from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import LeaveOneOut


SELECTION_SEEDS = [11, 42, 99]
MAX_SELECTED_FEATURES = 6


def _pearson(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if len(y_true) < 2:
        return np.nan
    if np.isclose(np.std(y_true), 0.0) or np.isclose(np.std(y_pred), 0.0):
        return np.nan
    return float(np.corrcoef(y_true, y_pred)[0, 1])


def _loocv_pearson(X: pd.DataFrame, y: pd.Series, seed: int = 42) -> float:
    loo = LeaveOneOut()
    pred = np.zeros(len(y), dtype=float)
    for tr, te in loo.split(X):
        model = GradientBoostingRegressor(random_state=seed)
        model.fit(X.iloc[tr], y.iloc[tr])
        pred[te[0]] = model.predict(X.iloc[[te[0]]])[0]
    return _pearson(y.to_numpy(), pred)


def _loocv_pearson_multi_seed(X: pd.DataFrame, y: pd.Series, seeds: list[int]) -> float:
    scores: list[float] = []
    for seed in seeds:
        score = _loocv_pearson(X, y, seed=seed)
        if pd.notna(score):
            scores.append(float(score))
    if not scores:
        return np.nan
    return float(np.mean(scores))


def _feature_select_group(group_name: str, gdf: pd.DataFrame, feature_cols: list[str], seeds: list[int]) -> tuple[pd.DataFrame, pd.DataFrame]:
    y = gdf["delta_g_kcal_mol"]

    single_rows: list[dict[str, Any]] = []
    for col in feature_cols:
        score = _loocv_pearson_multi_seed(gdf[[col]], y, seeds=seeds)
        single_rows.append({"group": group_name, "feature": col, "single_feature_pearson_r": score})

    single_df = pd.DataFrame(single_rows).sort_values("single_feature_pearson_r", ascending=False).reset_index(drop=True)
    shortlist = single_df["feature"].head(10).tolist()

    selected: list[str] = []
    progress_rows: list[dict[str, Any]] = []
    best = -np.inf
    step = 0

    remaining = shortlist.copy()
    while remaining and len(selected) < MAX_SELECTED_FEATURES:
        cand_scores: list[tuple[str, float]] = []
        for feat in remaining:
            cols = selected + [feat]
            score = _loocv_pearson_multi_seed(gdf[cols], y, seeds=seeds)
            cand_scores.append((feat, score))

        cand_scores.sort(key=lambda x: (x[1] if pd.notna(x[1]) else -np.inf), reverse=True)
        best_feat, best_score = cand_scores[0]

        if pd.isna(best_score) or best_score <= best:
            break

        selected.append(best_feat)
        remaining.remove(best_feat)
        best = best_score
        step += 1

        progress_rows.append(
            {
                "group": group_name,
                "step": step,
                "added_feature": best_feat,
                "selected_features": "|".join(selected),
                "pearson_r": best,
            }
        )

    return single_df, pd.DataFrame(progress_rows)


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    out_dir = root / "outputs"

    master = pd.read_csv(out_dir / "master_dataset_classified.csv")
    feats = pd.read_csv(out_dir / "step5_features.csv")

    df = master.merge(feats, on=["record_id", "pdb_id"], how="inner")
    df["delta_g_kcal_mol"] = pd.to_numeric(df["delta_g_kcal_mol"], errors="coerce")
    df = df.dropna(subset=["delta_g_kcal_mol"]).reset_index(drop=True)

    feature_cols = [c for c in feats.columns if c not in {"record_id", "pdb_id"}]
    df[feature_cols] = df[feature_cols].fillna(df[feature_cols].median(numeric_only=True))

    all_single: list[pd.DataFrame] = []
    all_progress: list[pd.DataFrame] = []

    for group_name, gdf in df.groupby("rna_class"):
        if len(gdf) < 8:
            continue
        single_df, prog_df = _feature_select_group(
            str(group_name),
            gdf.reset_index(drop=True),
            feature_cols,
            seeds=SELECTION_SEEDS,
        )
        all_single.append(single_df)
        all_progress.append(prog_df)

    single_out = pd.concat(all_single, ignore_index=True) if all_single else pd.DataFrame()
    prog_out = pd.concat(all_progress, ignore_index=True) if all_progress else pd.DataFrame()

    out_single = out_dir / "step8_single_feature_ranking.csv"
    out_prog = out_dir / "step8_greedy_selection_progress.csv"
    out_summary = out_dir / "step8_feature_selection_summary.json"

    single_out.to_csv(out_single, index=False)
    prog_out.to_csv(out_prog, index=False)

    final_selected: dict[str, dict[str, Any]] = {}
    if not prog_out.empty:
        for group_name, g in prog_out.groupby("group"):
            last = g.sort_values("step").iloc[-1]
            final_selected[str(group_name)] = {
                "selected_features": str(last["selected_features"]).split("|"),
                "final_pearson_r": float(last["pearson_r"]),
                "n_selected_features": int(len(str(last["selected_features"]).split("|"))),
            }

    summary = {
        "target": "delta_g_kcal_mol",
        "n_groups_completed": int(len(final_selected)),
        "selection_seeds": SELECTION_SEEDS,
        "max_selected_features": int(MAX_SELECTED_FEATURES),
        "final_selected": final_selected,
        "outputs": {
            "single_feature_ranking": str(out_single),
            "greedy_progress": str(out_prog),
        },
    }
    out_summary.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("Saved:")
    print(out_single)
    print(out_prog)
    print(out_summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
