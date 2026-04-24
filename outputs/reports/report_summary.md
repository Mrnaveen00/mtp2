# MTP2 Final Report

## Results
- Validation protocol: class-wise LOOCV over 6 RNA classes.
- Mean Pearson (Tuned GBRT with selected features): 0.715
- Mean Pearson improvement vs selected-features model: 0.064
- Mean Pearson improvement vs all-features baseline: 0.811
- Mean MAE (tuned model): 1.169
- Mean R2 (tuned model): 0.436
- Best class Pearson: I Single Stranded (0.829)
- Lowest class Pearson: II Duplex (0.615)
- Classes with Pearson >= 0.7: 3 / 6
- Classes with Pearson >= 0.8: 2 / 6

## Reference Paper Context (PredPRBA)
- Reported evaluation protocol: leave-one-out cross-validation (LOOCV).
- Reported overall class-wise Pearson range: 0.723 to 0.897.
- Reported category-level Pearson examples: r-RNA 0.814, t-RNA 0.897, viral-RNA 0.735, other-RNA 0.723.
- Reported model trend: GBRT outperformed classical baselines in the paper benchmark.

## Highlights
- Three classes reached or exceeded 0.7 Pearson in current pipeline.

## Main Tables
- table_classwise_pearson_comparison.csv
- table_average_pearson.csv
- table_results_overview.csv
- table_selected_features.csv
- table_benchmark_by_model.csv

## Figures
- fig_classwise_pearson_comparison.png: Class-wise Pearson comparison across model stages
- fig_tuned_gbrt_pred_vs_exp.png: Predicted vs experimental DeltaG scatter for tuned model
- fig_selected_feature_frequency.png: Frequency of selected features across classes
- fig_tuned_classwise_metrics.png: Class-wise Pearson, MAE, and R2 for tuned model
- fig_tuning_gain_by_class.png: Pearson gain after tuning relative to selected-feature model
- fig_benchmark_model_comparison.png: Mean Pearson benchmark comparison across algorithms