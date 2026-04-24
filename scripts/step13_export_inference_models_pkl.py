from __future__ import annotations

import json
import pickle
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor


def _parse_selected_features(raw: str) -> list[str]:
    if not isinstance(raw, str) or not raw.strip():
        return []
    return [part for part in raw.split("|") if part]


def _mode_param_dict(step10: pd.DataFrame) -> dict[str, Any]:
    parsed = step10["best_params_json"].apply(json.loads)
    keys = sorted({k for row in parsed for k in row.keys()})
    mode_params: dict[str, Any] = {}
    for key in keys:
        vals = [row.get(key) for row in parsed if key in row]
        if not vals:
            continue
        mode_params[key] = pd.Series(vals).mode().iloc[0]
    return mode_params

def default_converter(obj):
    if isinstance(obj, (np.integer, np.int64)):
        return int(obj)
    if isinstance(obj, (np.floating, np.float64)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(f"Object of type {obj.__class__.__name__} is not JSON serializable")


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    out_dir = root / "outputs"
    artifact_dir = out_dir / "model_artifacts"
    artifact_dir.mkdir(parents=True, exist_ok=True)

    master = pd.read_csv(out_dir / "master_dataset_classified.csv")
    feats = pd.read_csv(out_dir / "step5_features.csv")
    step10 = pd.read_csv(out_dir / "step10_tuned_metrics.csv")

    df = master.merge(feats, on=["record_id", "pdb_id"], how="inner")
    df["delta_g_kcal_mol"] = pd.to_numeric(df["delta_g_kcal_mol"], errors="coerce")
    df = df.dropna(subset=["delta_g_kcal_mol"]).reset_index(drop=True)

    feature_cols = [c for c in feats.columns if c not in {"record_id", "pdb_id"}]
    medians = df[feature_cols].median(numeric_only=True)
    df[feature_cols] = df[feature_cols].fillna(medians)

    group_models: dict[str, dict[str, Any]] = {}

    for _, row in step10.iterrows():
        group = str(row["group"])
        selected = [f for f in _parse_selected_features(row["selected_features"]) if f in feature_cols]
        if not selected:
            continue

        params = json.loads(row["best_params_json"]) if isinstance(row["best_params_json"], str) else {}
        gdf = df.loc[df["rna_class"] == group].copy()
        if gdf.empty:
            continue

        X = gdf[selected]
        y = gdf["delta_g_kcal_mol"]

        model = GradientBoostingRegressor(random_state=42, **params)
        model.fit(X, y)

        group_models[group] = {
            "selected_features": selected,
            "params": params,
            "n_samples": int(len(gdf)),
            "model": model,
        }

    # Global fallback model for cases where rna_class is unknown at inference time.
    global_features = sorted(
        {
            feat
            for payload in group_models.values()
            for feat in payload["selected_features"]
        }
    )
    global_params = _mode_param_dict(step10)
    if not global_features:
        global_features = feature_cols

    X_global = df[global_features]
    y_global = df["delta_g_kcal_mol"]
    global_model = GradientBoostingRegressor(random_state=42, **global_params)
    global_model.fit(X_global, y_global)

    bundle = {
        "artifact_name": "affinity_models_bundle",
        "version": "1.0",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "target": "delta_g_kcal_mol",
        "feature_columns": feature_cols,
        "feature_medians": medians.to_dict(),
        "group_models": group_models,
        "global_fallback": {
            "selected_features": global_features,
            "params": global_params,
            "n_samples": int(len(df)),
            "model": global_model,
        },
    }

    pkl_path = artifact_dir / "affinity_models_bundle.pkl"
    manifest_path = artifact_dir / "affinity_models_manifest.json"

    with pkl_path.open("wb") as fp:
        pickle.dump(bundle, fp)

    manifest = {
        "artifact_name": bundle["artifact_name"],
        "version": bundle["version"],
        "created_at_utc": bundle["created_at_utc"],
        "target": bundle["target"],
        "n_total_samples": int(len(df)),
        "n_feature_columns": int(len(feature_cols)),
        "n_group_models": int(len(group_models)),
        "groups": {
            group: {
                "n_samples": payload["n_samples"],
                "selected_features": payload["selected_features"],
                "params": payload["params"],
            }
            for group, payload in group_models.items()
        },
        "global_fallback": {
            "n_samples": int(len(df)),
            "selected_features": global_features,
            "params": global_params,
        },
        "outputs": {
            "pkl": str(pkl_path),
            "manifest": str(manifest_path),
        },
    }

    manifest_path.write_text(json.dumps(manifest, indent=2, default=default_converter), encoding="utf-8")

    print("Saved:")
    print(pkl_path)
    print(manifest_path)
    print(json.dumps({"n_group_models": len(group_models)}, indent=2))


if __name__ == "__main__":
    main()
