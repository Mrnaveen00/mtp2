from __future__ import annotations

import json
from pathlib import Path


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    out_dir = root / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    spec = {
        "step": "Step 1",
        "paper_mode": "PredPRBA-like",
        "dataset_source": "Datasets/data_table.xls",
        "objective": "Predict protein-RNA binding affinity as regression",
        "target": {
            "primary": "delta_g_kcal_mol",
            "secondary": "pkd",
            "notes": "PredPRBA reports DeltaG as main target. We keep pKd for comparison runs.",
        },
        "metrics": {
            "primary": "pearson_r",
            "secondary": ["mae", "r2"],
        },
        "validation_protocol": {
            "primary": "class-wise LOOCV",
            "notes": "Six RNA-structure classes as in PredPRBA.",
        },
        "model_family": "GBRT",
        "random_seed": 42,
    }

    out_file = out_dir / "step1_experiment_spec.json"
    out_file.write_text(json.dumps(spec, indent=2), encoding="utf-8")

    print("Saved:")
    print(out_file)


if __name__ == "__main__":
    main()
