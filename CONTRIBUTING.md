# Contributing

1. Open an issue describing the bug or improvement before large changes.
2. Create a branch from `main`, make focused commits, and verify locally with `pixi run reproduce`.
3. Open a pull request. The **Reproduce** GitHub Action must pass before merging.

Rules:
- Never commit raw data (`data/raw/*.csv`) or generated results (`results/`, `reports/*.html`).
- Always commit `pixi.toml` and `pixi.lock` together.
- Record methodological decisions in `docs/decisions.md`.
