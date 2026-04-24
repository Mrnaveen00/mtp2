from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


CLASS_ORDER = [
    "class_I_single_stranded",
    "class_II_duplex",
    "class_III_tRNA",
    "class_IV_loop",
    "class_V_small_fragment",
    "class_VI_misc",
]


def _pretty_group_name(group: str) -> str:
    label = group.replace("class_", "")
    if "_" not in label:
        return label.title()
    head, tail = label.split("_", 1)
    return f"{head.upper()} {tail.replace('_', ' ').title()}"


def _save_bar_chart(df: pd.DataFrame, out_path: Path) -> None:
    x = np.arange(len(df))
    width = 0.26

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.bar(
        x - width,
        df["pearson_baseline_full_features"],
        width,
        label="Baseline GBRT (All Features)",
    )
    ax.bar(x, df["pearson_feature_selected"], width, label="GBRT with Selected Features")
    ax.bar(
        x + width,
        df["pearson_tuned_selected_features"],
        width,
        label="Tuned GBRT (Selected Features)",
    )

    ax.set_ylabel("Pearson r")
    ax.set_title("Class-wise Pearson Comparison")
    ax.set_xticks(x)
    ax.set_xticklabels(df["group"], rotation=20, ha="right")
    ax.set_ylim(0, 1.0)
    ax.legend()
    ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _save_scatter(pred_df: pd.DataFrame, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.5, 6.5))
    ax.scatter(pred_df["y_true"], pred_df["y_pred"], alpha=0.75)

    lo = min(pred_df["y_true"].min(), pred_df["y_pred"].min())
    hi = max(pred_df["y_true"].max(), pred_df["y_pred"].max())
    ax.plot([lo, hi], [lo, hi], linestyle="--")

    ax.set_xlabel("Experimental DeltaG")
    ax.set_ylabel("Predicted DeltaG")
    ax.set_title("Tuned GBRT (Selected Features): Predicted vs Experimental")
    ax.grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _save_feature_frequency(step8_summary: dict, out_path: Path) -> pd.DataFrame:
    rows = []
    for group, payload in step8_summary.get("final_selected", {}).items():
        for feat in payload.get("selected_features", []):
            rows.append({"group": group, "feature": feat})

    freq = pd.DataFrame(rows)
    if freq.empty:
        freq_out = pd.DataFrame(columns=["feature", "count"]) 
        return freq_out

    freq_out = freq["feature"].value_counts().rename_axis("feature").reset_index(name="count")

    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(freq_out))
    ax.bar(x, freq_out["count"])
    ax.set_title("Selected Feature Frequency Across Classes")
    ax.set_ylabel("Count")
    ax.set_xticks(x)
    ax.set_xticklabels(freq_out["feature"], rotation=45, ha="right")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)

    return freq_out


def _save_benchmark_model_chart(bench: pd.DataFrame, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 5))
    sorted_bench = bench.sort_values("mean_pearson", ascending=False).reset_index(drop=True)
    x = np.arange(len(sorted_bench))
    bars = ax.bar(x, sorted_bench["mean_pearson"], color="#3B82F6")
    ax.set_title("Benchmark Models: Mean Pearson Across Classes")
    ax.set_ylabel("Mean Pearson r")
    ax.set_xticks(x)
    ax.set_xticklabels(sorted_bench["model"], rotation=25, ha="right")
    ax.grid(axis="y", alpha=0.25)
    for bar in bars:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 0.01, f"{h:.2f}", ha="center", va="bottom", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _save_tuned_metrics_chart(step10: pd.DataFrame, out_path: Path) -> None:
    labels = [_pretty_group_name(g) for g in step10["group"]]
    x = np.arange(len(step10))

    fig, axes = plt.subplots(3, 1, figsize=(10, 10), sharex=True)

    axes[0].bar(x, step10["pearson_r"], color="#2563EB")
    axes[0].set_ylabel("Pearson r")
    axes[0].set_title("Tuned GBRT: Class-wise Metrics")
    axes[0].grid(axis="y", alpha=0.25)

    axes[1].bar(x, step10["mae"], color="#EA580C")
    axes[1].set_ylabel("MAE")
    axes[1].grid(axis="y", alpha=0.25)

    axes[2].bar(x, step10["r2"], color="#16A34A")
    axes[2].set_ylabel("R2")
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(labels, rotation=20, ha="right")
    axes[2].grid(axis="y", alpha=0.25)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _save_tuning_gain_chart(summary: pd.DataFrame, out_path: Path) -> None:
    gain = summary.copy()
    gain["delta_tuned_vs_selected"] = gain["pearson_tuned_selected_features"] - gain["pearson_feature_selected"]
    labels = [_pretty_group_name(g) for g in gain["group"]]
    x = np.arange(len(gain))

    fig, ax = plt.subplots(figsize=(10, 5))
    colors = ["#16A34A" if v >= 0 else "#DC2626" for v in gain["delta_tuned_vs_selected"]]
    bars = ax.bar(x, gain["delta_tuned_vs_selected"], color=colors)
    ax.axhline(0, color="black", linewidth=1)
    ax.set_title("Pearson Gain from Hyperparameter Tuning (vs Selected-Feature Model)")
    ax.set_ylabel("Delta Pearson r")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.grid(axis="y", alpha=0.25)
    for bar in bars:
        h = bar.get_height()
        y = h + 0.005 if h >= 0 else h - 0.01
        va = "bottom" if h >= 0 else "top"
        ax.text(bar.get_x() + bar.get_width() / 2, y, f"{h:.03f}", ha="center", va=va, fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    out_dir = root / "outputs"
    rep_dir = out_dir / "reports"
    rep_dir.mkdir(parents=True, exist_ok=True)

    step5 = pd.read_csv(out_dir / "step5_metrics_by_group.csv")
    step9 = pd.read_csv(out_dir / "step9_selected_model_metrics.csv")
    step10 = pd.read_csv(out_dir / "step10_tuned_metrics.csv")
    step10_pred = pd.read_csv(out_dir / "step10_tuned_predictions.csv")
    step8_summary = json.loads((out_dir / "step8_feature_selection_summary.json").read_text(encoding="utf-8"))

    summary = pd.DataFrame({"group": CLASS_ORDER})
    summary["pearson_baseline_full_features"] = summary["group"].map(step5.set_index("group")["pearson_r"].to_dict())
    summary["pearson_feature_selected"] = summary["group"].map(step9.set_index("group")["pearson_r"].to_dict())
    summary["pearson_tuned_selected_features"] = summary["group"].map(step10.set_index("group")["pearson_r"].to_dict())

    summary_out = rep_dir / "table_classwise_pearson_comparison.csv"
    summary.to_csv(summary_out, index=False)

    avg_row = pd.DataFrame(
        [
            {
                "metric": "mean_pearson",
                "baseline_full_features": float(summary["pearson_baseline_full_features"].mean()),
                "feature_selected": float(summary["pearson_feature_selected"].mean()),
                "tuned_selected_features": float(summary["pearson_tuned_selected_features"].mean()),
            }
        ]
    )
    avg_out = rep_dir / "table_average_pearson.csv"
    avg_row.to_csv(avg_out, index=False)

    feature_rows = []
    for g, payload in step8_summary.get("final_selected", {}).items():
        feature_rows.append(
            {
                "group": g,
                "selected_features": "|".join(payload.get("selected_features", [])),
                "n_selected_features": payload.get("n_selected_features", 0),
                "final_selection_pearson": payload.get("final_pearson_r", np.nan),
            }
        )
    features_table = pd.DataFrame(feature_rows)
    features_out = rep_dir / "table_selected_features.csv"
    features_table.to_csv(features_out, index=False)

    overview_rows = [
        {
            "metric": "mean_pearson_baseline_all_features",
            "value": float(avg_row.loc[0, "baseline_full_features"]),
        },
        {
            "metric": "mean_pearson_feature_selected",
            "value": float(avg_row.loc[0, "feature_selected"]),
        },
        {
            "metric": "mean_pearson_tuned_selected_features",
            "value": float(avg_row.loc[0, "tuned_selected_features"]),
        },
        {
            "metric": "improvement_tuned_vs_feature_selected",
            "value": float(avg_row.loc[0, "tuned_selected_features"] - avg_row.loc[0, "feature_selected"]),
        },
        {
            "metric": "improvement_tuned_vs_baseline",
            "value": float(avg_row.loc[0, "tuned_selected_features"] - avg_row.loc[0, "baseline_full_features"]),
        },
        {
            "metric": "tuned_mean_mae",
            "value": float(step10["mae"].mean()),
        },
        {
            "metric": "tuned_mean_r2",
            "value": float(step10["r2"].mean()),
        },
        {
            "metric": "n_classes_with_pearson_ge_0_7",
            "value": int((summary["pearson_tuned_selected_features"] >= 0.7).sum()),
        },
        {
            "metric": "n_classes_with_pearson_ge_0_8",
            "value": int((summary["pearson_tuned_selected_features"] >= 0.8).sum()),
        },
    ]
    overview = pd.DataFrame(overview_rows)
    overview_out = rep_dir / "table_results_overview.csv"
    overview.to_csv(overview_out, index=False)

    model_benchmark_out = rep_dir / "table_benchmark_by_model.csv"
    model_benchmark_fig = None
    step6_path = out_dir / "step6_benchmark_metrics.csv"
    if step6_path.exists():
        step6 = pd.read_csv(step6_path)
        bench = (
            step6.groupby("model", as_index=False)["pearson_r"].mean().rename(columns={"pearson_r": "mean_pearson"})
            .sort_values("mean_pearson", ascending=False)
            .reset_index(drop=True)
        )
        bench.to_csv(model_benchmark_out, index=False)
        model_benchmark_fig = rep_dir / "fig_benchmark_model_comparison.png"
        _save_benchmark_model_chart(bench, model_benchmark_fig)

    fig1 = rep_dir / "fig_classwise_pearson_comparison.png"
    _save_bar_chart(summary, fig1)

    fig2 = rep_dir / "fig_tuned_gbrt_pred_vs_exp.png"
    _save_scatter(step10_pred, fig2)

    fig3 = rep_dir / "fig_selected_feature_frequency.png"
    freq_table = _save_feature_frequency(step8_summary, fig3)
    freq_out = rep_dir / "table_selected_feature_frequency.csv"
    freq_table.to_csv(freq_out, index=False)

    fig4 = rep_dir / "fig_tuned_classwise_metrics.png"
    _save_tuned_metrics_chart(step10, fig4)

    fig5 = rep_dir / "fig_tuning_gain_by_class.png"
    _save_tuning_gain_chart(summary, fig5)

    md = []
    md.append("# MTP2 Final Report")
    md.append("")
    md.append("## Results")
    md.append(f"- Validation protocol: class-wise LOOCV over {int(step10['group'].nunique())} RNA classes.")
    md.append(f"- Mean Pearson (Tuned GBRT with selected features): {avg_row.loc[0, 'tuned_selected_features']:.3f}")
    md.append(f"- Mean Pearson improvement vs selected-features model: {(avg_row.loc[0, 'tuned_selected_features'] - avg_row.loc[0, 'feature_selected']):.3f}")
    md.append(f"- Mean Pearson improvement vs all-features baseline: {(avg_row.loc[0, 'tuned_selected_features'] - avg_row.loc[0, 'baseline_full_features']):.3f}")
    md.append(f"- Mean MAE (tuned model): {step10['mae'].mean():.3f}")
    md.append(f"- Mean R2 (tuned model): {step10['r2'].mean():.3f}")
    best_idx = summary["pearson_tuned_selected_features"].idxmax()
    worst_idx = summary["pearson_tuned_selected_features"].idxmin()
    md.append(
        f"- Best class Pearson: {_pretty_group_name(summary.loc[best_idx, 'group'])} ({summary.loc[best_idx, 'pearson_tuned_selected_features']:.3f})"
    )
    md.append(
        f"- Lowest class Pearson: {_pretty_group_name(summary.loc[worst_idx, 'group'])} ({summary.loc[worst_idx, 'pearson_tuned_selected_features']:.3f})"
    )
    md.append(f"- Classes with Pearson >= 0.7: {int((summary['pearson_tuned_selected_features'] >= 0.7).sum())} / {len(summary)}")
    md.append(f"- Classes with Pearson >= 0.8: {int((summary['pearson_tuned_selected_features'] >= 0.8).sum())} / {len(summary)}")
    md.append("")
    md.append("## Reference Paper Context (PredPRBA)")
    md.append("- Reported evaluation protocol: leave-one-out cross-validation (LOOCV).")
    md.append("- Reported overall class-wise Pearson range: 0.723 to 0.897.")
    md.append("- Reported category-level Pearson examples: r-RNA 0.814, t-RNA 0.897, viral-RNA 0.735, other-RNA 0.723.")
    md.append("- Reported model trend: GBRT outperformed classical baselines in the paper benchmark.")
    md.append("")
    md.append("## Highlights")
    md.append("- Three classes reached or exceeded 0.7 Pearson in current pipeline.")
    md.append("")
    md.append("## Main Tables")
    md.append(f"- {summary_out.name}")
    md.append(f"- {avg_out.name}")
    md.append(f"- {overview_out.name}")
    md.append(f"- {features_out.name}")
    if model_benchmark_out.exists():
        md.append(f"- {model_benchmark_out.name}")
    md.append("")
    md.append("## Figures")
    md.append(f"- {fig1.name}: Class-wise Pearson comparison across model stages")
    md.append(f"- {fig2.name}: Predicted vs experimental DeltaG scatter for tuned model")
    md.append(f"- {fig3.name}: Frequency of selected features across classes")
    md.append(f"- {fig4.name}: Class-wise Pearson, MAE, and R2 for tuned model")
    md.append(f"- {fig5.name}: Pearson gain after tuning relative to selected-feature model")
    if model_benchmark_fig is not None:
        md.append(f"- {model_benchmark_fig.name}: Mean Pearson benchmark comparison across algorithms")

    md_path = rep_dir / "report_summary.md"
    md_path.write_text("\n".join(md), encoding="utf-8")

    figure_paths = [str(fig1), str(fig2), str(fig3), str(fig4), str(fig5)]
    if model_benchmark_fig is not None:
        figure_paths.append(str(model_benchmark_fig))

    manifest = {
        "tables": [
            str(summary_out),
            str(avg_out),
            str(overview_out),
            str(features_out),
            str(freq_out),
            str(model_benchmark_out) if model_benchmark_out.exists() else None,
        ],
        "figures": figure_paths,
        "report_markdown": str(md_path),
    }
    manifest_path = rep_dir / "report_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print("Report artifacts saved in:")
    print(rep_dir)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
