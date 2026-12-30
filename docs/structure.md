# Project Structure

| Path | Contents | Git policy |
| --- | --- | --- |
| `config/config.yaml` | Seeds, split ratios, CV folds, feature schema, model settings | Committed |
| `metadata/` | `sources.tsv`, `checksums.sha256`, data dictionary (`README.md`) | Committed |
| `data/raw/` | Raw `heart_disease.csv` downloaded by script and locked `0444` | Ignored (except `README.md`) |
| `data/processed/` | Intermediate derived files if added later | Ignored (except `README.md`) |
| `src/heart_rf/` | Python modules (`data.py`, `modeling.py`, `plots.py`) | Committed |
| `scripts/` | CLI scripts (`download_data.py`, `run_experiments.py`, `render_report.py`) | Committed |
| `tests/` | `pytest` checks for preprocessing, split isolation, and determinism | Committed |
| `reports/` | Quarto source (`report.qmd`) and `references.bib` | Source committed; HTML ignored |
| `results/` | Generated CSV/JSON metrics and PNG figures | Ignored (except `README.md`) |
| `containers/` | `Dockerfile` built from `pixi.lock` | Committed |
| `envs/` | Exported Conda `environment.yml` | Committed |
| `docs/` | `structure.md`, `decisions.md`, `software-versions.txt` | Committed |
| `.github/workflows/reproduce.yml` | Clean-clone CI reproduction and citation validation | Committed |
| `pixi.toml`, `pixi.lock` | Declared and locked dependencies plus Pixi tasks | Committed together |
