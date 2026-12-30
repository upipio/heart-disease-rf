# metadata

Files describing the raw dataset. Small, human-written, and committed to Git.

## sources.tsv

Download source for the raw dataset: Kaggle dataset `oktayrdeki/heart-disease` (`heart_disease.csv`), retrieved via Kaggle's public download API endpoint.

## checksums.sha256

SHA-256 checksum of `data/raw/heart_disease.csv`. Verify from the project root with:

```bash
sha256sum -c metadata/checksums.sha256
```

## Data dictionary (`heart_disease.csv`)

| Column | Type | Missing (of 10,000) | Description |
| --- | --- | ---: | --- |
| `Age` | Numeric | 29 | Age in years (18–80) |
| `Gender` | Nominal | 19 | `Male`, `Female` |
| `Blood Pressure` | Numeric | 19 | Systolic blood pressure (120–180) |
| `Cholesterol Level` | Numeric | 30 | Total cholesterol (150–300) |
| `Exercise Habits` | Ordinal | 25 | `Low`, `Medium`, `High` |
| `Smoking` | Nominal | 25 | `Yes`, `No` |
| `Family Heart Disease` | Nominal | 21 | `Yes`, `No` |
| `Diabetes` | Nominal | 30 | `Yes`, `No` |
| `BMI` | Numeric | 22 | Body mass index (18–40) |
| `High Blood Pressure` | Nominal | 26 | `Yes`, `No` |
| `Low HDL Cholesterol` | Nominal | 25 | `Yes`, `No` |
| `High LDL Cholesterol` | Nominal | 26 | `Yes`, `No` |
| `Alcohol Consumption` | Ordinal | 2,586 | `Low`, `Medium`, `High` (`NaN` treated as `"None"` in clean pipeline) |
| `Stress Level` | Ordinal | 22 | `Low`, `Medium`, `High` |
| `Sleep Hours` | Numeric | 25 | Sleep duration per day (4–10) |
| `Sugar Consumption` | Ordinal | 30 | `Low`, `Medium`, `High` |
| `Triglyceride Level` | Numeric | 26 | Triglycerides (100–400) |
| `Fasting Blood Sugar` | Numeric | 22 | Fasting glucose (80–160) |
| `CRP Level` | Numeric | 26 | C-reactive protein (0–15) |
| `Homocysteine Level` | Numeric | 20 | Homocysteine (5–20) |
| `Heart Disease Status` | Target | 0 | `No` (8,000; 80%) vs `Yes` (2,000; 20%) |
