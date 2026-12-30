# Decision Log

- 2026-12-30: Selected `oktayrdeki/heart-disease` (10,000 rows, 21 columns) to test Random Forest against Logistic Regression, KNN, and XGBoost on an 80/20 imbalanced target.
- 2026-12-30: Treated missing values in `Alcohol Consumption` (2,586 rows) as an explicit `"None"` level (`None < Low < Medium < High`) in the clean pipeline instead of dropping rows or imputing the mean.
- 2026-12-30: Kept a pre-split oversampling experiment alongside the clean 80/20 split so the effect of duplicate train/test rows is measured directly rather than assumed.
- 2026-12-30: Used Pixi tasks (`pixi run reproduce`) instead of Snakemake or Nextflow because the full pipeline finishes in under 25 seconds on CPU; all parameters live in `config/config.yaml`.
- 2026-12-30: Expanded `pixi.toml` platforms to `linux-64`, `osx-arm64`, `osx-64`, and `win-64` because all Python and Quarto dependencies have native conda-forge builds across operating systems.
- 2026-12-30: Added a positive-control test in `tests/test_pipeline.py` (synthetic table with real signal, verifying `ROC-AUC > 0.90`) to confirm that chance-level results on the Kaggle table reflect the data rather than a pipeline bug.
