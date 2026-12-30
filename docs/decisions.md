# Decision Log

- 2026-12-30: Selected `oktayrdeki/heart-disease` (10,000 rows, 21 columns) to test Random Forest against Logistic Regression, KNN, and XGBoost on an 80/20 imbalanced target.
- 2026-12-30: Treated missing values in `Alcohol Consumption` (2,586 rows) as an explicit `"None"` level (`None < Low < Medium < High`) in the clean pipeline instead of dropping rows or imputing the mean.
- 2026-12-30: Kept a pre-split oversampling experiment alongside the clean 80/20 split so the effect of duplicate train/test rows is measured directly rather than assumed.
- 2026-12-30: Used Pixi tasks (`pixi run reproduce`) instead of Snakemake or Nextflow because the full pipeline finishes in under 25 seconds on CPU; all parameters live in `config/config.yaml`.
- 2026-12-30: Set `platforms = ["linux-64"]` in `pixi.toml` to match WSL2 Ubuntu, GitHub Actions `ubuntu-latest`, and `linux/amd64` Docker images.
