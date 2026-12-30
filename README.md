# heart-disease-rf

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25775535.svg)](https://doi.org/10.5281/zenodo.25775535)

Heart disease risk classification using Random Forest (`rf`) alongside Logistic Regression, KNN, and XGBoost on the Kaggle [`oktayrdeki/heart-disease`](https://www.kaggle.com/datasets/oktayrdeki/heart-disease) dataset (`10,000` rows, `21` columns, 80% `No` / 20% `Yes`).

This project tests two questions on an imbalanced clinical table:
1. What happens when minority oversampling runs before `train_test_split` versus strictly inside training folds.
2. Whether any of the four tabular model families can beat a majority-class baseline once train/test leakage is removed.

On the pre-split oversampled split, `2,171` of `2,286` positive test rows (`94.97%`) already exist in the training set, so Random Forest scores `0.9744` accuracy and `0.9497` positive recall. On a clean 80/20 stratified split (`0` shared rows), all nine models stay near chance (`ROC-AUC 0.4680 to 0.5118`, `Balanced Accuracy 0.4725 to 0.5094`). Default models still reach `~80.0%` accuracy only because they predict `"No"` for every row (`Recall Yes = 0.0000`). Univariate checks confirm that all 20 features have near-zero correlation with the target (`univariate ROC-AUC <= 0.5142`, `Cramér's V <= 0.0278`), while a positive-control unit test confirms the same clean pipeline reaches `ROC-AUC > 0.90` on synthetic data with real signal.

Author: Luthfi Paundra (`upipio`)

## Publication

None yet. Built as my individual capstone project for CBIO7501 (*The Art of Reproducible Research*). The data leakage comparison follows Kapoor and Narayanan (2023), *Patterns* 4:100804 (<https://doi.org/10.1016/j.patter.2023.100804>).

## Reproduce the results

Requirements: [Pixi](https://pixi.prefix.dev/latest/) and internet access. Locked for `linux-64`, `osx-arm64`, `osx-64`, and `win-64`. No manual package installation is needed.

```bash
git clone https://github.com/upipio/heart-disease-rf.git
cd heart-disease-rf
pixi install --locked
pixi run reproduce
```

`pixi run reproduce` runs four tasks in order using the locked environment in `pixi.lock`:

| Task | Command | What it does |
| --- | --- | --- |
| `download` | `pixi run download` | Download `heart_disease.csv` from Kaggle (with retry), verify SHA-256 against `metadata/checksums.sha256`, lock read-only (`0444`) |
| `test` | `pixi run test` | Run `pytest` checks for preprocessing, split isolation, positive-control learning, and determinism |
| `train` | `pixi run train` | Run pre-split vs. clean-split experiments, compute feature statistics, and save figures |
| `report` | `pixi run report` | Render `reports/report.html` with Quarto |

GitHub Actions (`.github/workflows/reproduce.yml`) runs `pixi install --locked`, `pixi run reproduce`, `sha256sum -c metadata/checksums.sha256`, and `cffconvert --validate` on every push and pull request.

- **Docker:** `containers/Dockerfile` defines a two-stage Linux container built from `pixi.lock` (`docker build --platform linux/amd64 -f containers/Dockerfile -t heart-disease-rf:0.1.0 .`).
- **Conda export:** `envs/environment.yml` lists the environment for Conda or Mamba users.

## Hardware

Measured on 2026-12-30 (WSL2 Ubuntu on AMD Ryzen 7 5800X, CPU only, no GPU required):
- Runtime: under 25 seconds for `pixi run reproduce` once the environment is installed.
- Disk space: `1.5 MB` raw dataset (`data/raw`), `504 KB` generated metrics and plots (`results`), `2.7 MB` HTML report (`reports/report.html`), and `2.2 GB` for `.pixi/envs/default`.
- Memory: under 1 GB RAM.

## Outputs

| Path | Description |
| --- | --- |
| `reports/report.html` | Rendered Quarto report with tables, plots, alt text, and software versions |
| `results/metrics/model_results.csv` | Metrics for all pre-split and clean-split models |
| `results/metrics/feature_stats.csv` | Univariate ROC-AUC, Pearson $|r|$, Cramér's V, and $\chi^2$ $p$-values |
| `results/metrics/split_summary.json` | Raw data checksum and train/test row overlap counts |
| `results/figures/fig1_oversampling_effect.png` | Pre-split vs. train-only oversampling for Random Forest |
| `results/figures/fig2_model_comparison.png` | Accuracy, Balanced Accuracy, ROC-AUC, and positive Recall across clean models |
| `results/figures/fig3_confusion_matrices.png` | Confusion matrices for pre-split RF vs. clean RF variants |
| `results/figures/fig4_feature_signal.png` | Univariate feature association plots |

Expected numbers (`random_state=42`):
- Pre-split oversampled RF (tuned): `Accuracy = 0.9744`, `Recall (Yes) = 0.9497`, `2,171 / 2,286` positive test rows shared with train.
- Clean 80/20 split (`0 / 2,000` shared rows): Default RF `Accuracy = 0.8000`, `Balanced Accuracy = 0.5000`, `Recall (Yes) = 0.0000`, `ROC-AUC = 0.5118`.

## Data availability

The raw dataset (`heart_disease.csv`, `10,000` rows, `21` columns) is hosted on Kaggle at <https://www.kaggle.com/datasets/oktayrdeki/heart-disease> under Kaggle's dataset terms. It is not committed to Git. `scripts/download_data.py` downloads it from the URL in `metadata/sources.tsv`, verifies its SHA-256 (`976a5729633b503a782a8778812fd0c2114f9e35bb2c798ba5efa6477e4efdab` in `metadata/checksums.sha256`), and sets the file read-only (`0444`). All derived metrics, plots, and reports are regenerated by `pixi run reproduce`.

## Repository contents

See [`docs/structure.md`](docs/structure.md) for the directory layout and [`docs/decisions.md`](docs/decisions.md) for modeling notes.

## Cite

See [`CITATION.cff`](CITATION.cff) or use the "Cite this repository" button on GitHub:

> Paundra, L. (2026). *Heart Disease Risk Classification with Random Forest* (v1.0.1). Zenodo. <https://doi.org/10.5281/zenodo.25775535>

## License

- Code: MIT ([`LICENSE`](LICENSE)).
- Report text and figures: CC BY 4.0.
- Raw dataset: subject to the original Kaggle provider's terms (see Data availability).

## AI usage

Gemini was used to assist with repository scaffolding, Pixi and GitHub Actions setup, test drafting, and English language editing. All code, tests, outputs, and interpretations were run, checked, and verified by the author.

## Contact

Questions or issues: open a [GitHub Issue](https://github.com/upipio/heart-disease-rf/issues) or email `luthfipaundra01@gmail.com`. See [`CONTRIBUTING.md`](CONTRIBUTING.md) and [`CODE_OF_CONDUCT.md`](CODE_OF_CONDUCT.md).
